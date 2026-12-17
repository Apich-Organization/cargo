//! Only substitute the compiler invocation. In particular a fresh unit
//! must not start a daemon, and a failed compilation must never be replayed.
use super::{
    DaemonEvent, connect_or_spawn, default_endpoint_for_workspace, read_frame, write_frame,
};
use crate::compiler::{CompileMode, DefaultExecutor, Executor};
use crate::util::CargoResult;
use crate::workspace::{PackageId, Target, Workspace};
use cargo_util::ProcessBuilder;
use std::collections::BTreeMap;
#[cfg(unix)]
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;

struct Native {
    endpoint: String,
    logs: PathBuf,
}

pub(super) fn run(ws: &Workspace<'_>, opts: &crate::ops::CompileOptions) -> CargoResult<()> {
    let exec: Arc<dyn Executor> = Arc::new(Native {
        endpoint: default_endpoint_for_workspace(ws.root()),
        logs: ws.target_dir().as_path_unlocked().join("jit"),
    });
    crate::ops::compile_with_exec(ws, opts, &exec).map(drop)
}

#[derive(serde::Serialize)]
#[serde(tag = "type")]
enum Request<'a> {
    Compile {
        rustc: &'a str,
        cwd: &'a str,
        args: Vec<&'a str>,
        env: BTreeMap<String, String>,
    },
}

fn request(cmd: &ProcessBuilder) -> Option<Request<'_>> {
    if cmd.get_env("CARGO_JIT_RESIDENT").is_some() {
        return None;
    }
    let rustc = Path::new(cmd.get_program());
    if !rustc.is_absolute()
        || !rustc.ends_with(if cfg!(windows) {
            "bin/rustc.exe"
        } else {
            "bin/rustc"
        })
        || cmd.get_arg0().is_some()
    {
        return None;
    }
    let args: Vec<_> = cmd.get_args().map(|a| a.to_str()).collect::<Option<_>>()?;
    // Proc macros may retain process state and dlopen stale libraries.
    if args.first() != Some(&"--crate-name")
        || args.iter().any(|a| {
            a.ends_with(std::env::consts::DLL_SUFFIX)
                || a.starts_with('@')
                || a.contains("codegen-backend")
                || a.starts_with("--print")
                || a.starts_with("--sysroot")
        })
    {
        return None;
    }
    let mut vars: BTreeMap<_, _> = std::env::vars_os().collect();
    for (k, v) in cmd.get_envs() {
        if let Some(v) = v {
            vars.insert(k.into(), v.clone());
        } else {
            vars.remove(std::ffi::OsStr::new(k));
        }
    }
    // Cargo already holds the token for this unit. Descriptor numbers
    // inherited by an unrelated daemon do not identify Cargo's jobserver.
    vars.remove(std::ffi::OsStr::new("CARGO_MAKEFLAGS"));
    let env = vars
        .into_iter()
        .map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?)))
        .collect::<Option<_>>()?;
    Some(Request::Compile {
        rustc: rustc.to_str()?,
        cwd: cmd.get_cwd()?.to_str()?,
        args,
        env,
    })
}

impl Native {
    fn dispatch(
        &self,
        cmd: &ProcessBuilder,
        req: Request<'_>,
        stdout: &mut dyn FnMut(&str) -> CargoResult<()>,
        stderr: &mut dyn FnMut(&str) -> CargoResult<()>,
    ) -> CargoResult<bool> {
        let Ok(mut ipc) = connect_or_spawn(&self.endpoint, &self.logs) else {
            return Ok(false);
        };
        write_frame(&mut ipc, &req)?;
        match read_frame::<_, bool>(&mut ipc)? {
            Some(false) => return Ok(false),
            Some(true) => {}
            None => anyhow::bail!("jit-daemon disconnected before accepting compilation"),
        }
        let mut out = String::new();
        let mut err = String::new();
        while let Some(event) = read_frame(&mut ipc)? {
            match event {
                DaemonEvent::Stdout { data } => lines(&mut out, data, stdout)?,
                DaemonEvent::Stderr { data } => lines(&mut err, data, stderr)?,
                DaemonEvent::ExitCode { code, .. } => {
                    if !out.is_empty() {
                        stdout(&out)?;
                    }
                    if !err.is_empty() {
                        stderr(&err)?;
                    }
                    if code != 0 {
                        // Cargo hides simple exit codes unless -v was requested.
                        return Err(cargo_util::ProcessError::new_raw(
                            &format!("process didn't exit successfully: {cmd}"),
                            Some(code),
                            &format!("exit status: {code}"),
                            None,
                            None,
                        )
                        .into());
                    }
                    return Ok(true);
                }
                _ => anyhow::bail!("unexpected native compiler response"),
            }
        }
        anyhow::bail!("resident compiler disconnected before reporting its exit status")
    }
}

fn lines(
    pending: &mut String,
    data: String,
    emit: &mut dyn FnMut(&str) -> CargoResult<()>,
) -> CargoResult<()> {
    pending.push_str(&data);
    if let Some(end) = pending.rfind('\n') {
        for line in pending[..=end].lines() {
            emit(line)?;
        }
        pending.drain(..=end);
    }
    Ok(())
}

impl Executor for Native {
    fn exec(
        &self,
        cmd: &ProcessBuilder,
        id: PackageId,
        target: &Target,
        mode: CompileMode,
        stdout: &mut dyn FnMut(&str) -> CargoResult<()>,
        stderr: &mut dyn FnMut(&str) -> CargoResult<()>,
    ) -> CargoResult<()> {
        if id.source_id().is_path()
            && !target.proc_macro()
            && !target.is_custom_build()
            && matches!(mode, CompileMode::Build | CompileMode::Check { .. })
            && let Some(req) = request(cmd)
        {
            match self.dispatch(cmd, req, stdout, stderr) {
                Ok(false) => {}
                result => return result.map(drop),
            }
        }
        DefaultExecutor.exec(cmd, id, target, mode, stdout, stderr)
    }
}

#[cfg(target_os = "linux")]
pub(super) fn same_user(ipc: &super::IpcStream) -> bool {
    let mut cred = libc::ucred {
        pid: 0,
        uid: 0,
        gid: 0,
    };
    let mut size = size_of_val(&cred) as libc::socklen_t;
    // SAFETY: the live socket and output buffer are valid for this call.
    unsafe {
        libc::getsockopt(
            ipc.inner.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            (&raw mut cred).cast(),
            &mut size,
        ) == 0
            && cred.uid == libc::geteuid()
    }
}
#[cfg(target_os = "macos")]
pub(super) fn same_user(ipc: &super::IpcStream) -> bool {
    let (mut uid, mut gid) = (0, 0);
    // SAFETY: the connected Unix socket and both output values are live.
    unsafe {
        libc::getpeereid(ipc.inner.as_raw_fd(), &mut uid, &mut gid) == 0 && uid == libc::geteuid()
    }
}

#[cfg(windows)]
pub(super) fn same_user(ipc: &super::IpcStream) -> bool {
    use windows_sys::Win32::System::Threading::PROCESS_QUERY_LIMITED_INFORMATION;
    server_process(ipc, PROCESS_QUERY_LIMITED_INFORMATION).is_ok_and(|p| same_token_user(&p))
}

#[cfg(windows)]
pub(super) fn server_process(
    ipc: &super::IpcStream,
    access: u32,
) -> std::io::Result<std::os::windows::io::OwnedHandle> {
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    use windows_sys::Win32::System::{Pipes::GetNamedPipeServerProcessId, Threading::OpenProcess};
    let mut pid = 0;
    // SAFETY: the pipe stays open while resolving the server process.
    unsafe {
        if GetNamedPipeServerProcessId(ipc.inner.as_raw_handle(), &mut pid) == 0 {
            return Err(std::io::Error::last_os_error());
        }
        let process = OpenProcess(access, 0, pid);
        if process.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        Ok(OwnedHandle::from_raw_handle(process))
    }
}

#[cfg(windows)]
fn same_token_user(peer: &std::os::windows::io::OwnedHandle) -> bool {
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    use windows_sys::Win32::Security::{
        EqualSid, GetTokenInformation, TOKEN_QUERY, TOKEN_USER, TokenUser,
    };
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};
    // TOKEN_USER is followed by the SID it points into. Keep both aligned
    // buffers alive and unmoved through EqualSid.
    let mut users = [[0usize; 32]; 2];
    // SAFETY: handles are borrowed, returned tokens are closed by OwnedHandle.
    unsafe {
        for (process, user) in [GetCurrentProcess(), peer.as_raw_handle()]
            .into_iter()
            .zip(&mut users)
        {
            let mut token = std::ptr::null_mut();
            if OpenProcessToken(process, TOKEN_QUERY, &mut token) == 0 {
                return false;
            }
            let token = OwnedHandle::from_raw_handle(token);
            let mut len = 0;
            if GetTokenInformation(
                token.as_raw_handle(),
                TokenUser,
                user.as_mut_ptr().cast(),
                size_of_val(user) as u32,
                &mut len,
            ) == 0
            {
                return false;
            }
        }
        let [a, b] = users
            .each_ref()
            .map(|u| (*u.as_ptr().cast::<TOKEN_USER>()).User.Sid);
        EqualSid(a, b) != 0
    }
}
