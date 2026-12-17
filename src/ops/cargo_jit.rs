//! Built-in `cargo jit` operations: classifies workspace hot crates vs. cold
//! third-party dependencies, captures compiler inputs, connects/spawns `jit-daemon`,
//! and streams execution & test results over Unix Domain Socket (Unix) or
//! Named Pipe (Windows).

use std::collections::{BTreeMap, HashSet};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime};

use serde::{Deserialize, Serialize};

use crate::util::CargoResult;
use crate::workspace::Workspace;

#[cfg(any(target_os = "linux", target_os = "macos", windows))]
mod compile;

/// Cargo owns the unit graph, fingerprints, pipelining, and final artifacts.
pub fn compile(ws: &Workspace<'_>, opts: &crate::ops::CompileOptions) -> CargoResult<()> {
    #[cfg(any(target_os = "linux", target_os = "macos", windows))]
    if std::env::var("CARGO_JIT_NATIVE_WORKERS").as_deref() != Ok("0") {
        return compile::run(ws, opts);
    }
    crate::ops::compile(ws, opts).map(drop)
}

const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone, Debug)]
pub struct JitOptions {
    pub is_test: bool,
    pub package: Option<String>,
    pub bin: Option<String>,
    pub target_kind: Option<String>,
    pub target: Option<String>,
    pub args: Vec<String>,
    pub test_args: Vec<String>,
    pub test_filter: Option<String>,
    pub precision_depgraph: bool,
    pub use_cranelift: bool,
    pub jit_opt_level: Option<String>,
    pub features: crate::resolver::CliFeatures,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DaemonAction {
    Status,
    Start,
    Stop,
    Restart,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct CrateUnit {
    name: String,
    #[serde(default)]
    crate_name: String,
    #[serde(default)]
    crate_type: String,
    manifest_path: PathBuf,
    source_root: PathBuf,
    crate_root: PathBuf,
    is_hot: bool,
    edition: String,
    rmeta_path: Option<PathBuf>,
    dylib_path: Option<PathBuf>,
    rustc_args: Vec<String>,
    #[serde(default)]
    env: BTreeMap<String, String>,
    #[serde(default)]
    hot_deps: Vec<String>,
    #[serde(default)]
    is_primary: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct WorkspaceSnapshot {
    workspace_root: PathBuf,
    #[serde(default)]
    cwd: PathBuf,
    target_dir: PathBuf,
    rustc_path: PathBuf,
    target_triple: String,
    hot_crates: Vec<CrateUnit>,
    cold_crates: Vec<CrateUnit>,
    changed_files: Vec<PathBuf>,
    binary_or_test_target: Option<String>,
    #[serde(default)]
    target_kind: Option<String>,
    args: Vec<String>,
    #[serde(default)]
    test_args: Vec<String>,
    env: BTreeMap<String, String>,
    test_filter: Option<String>,
    precision_depgraph: bool,
    use_cranelift: bool,
    #[serde(default)]
    features_key: String,
    #[serde(default)]
    jit_opt_level: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type")]
enum ClientRequest {
    Run { snapshot: WorkspaceSnapshot },
    Test { snapshot: WorkspaceSnapshot },
    Status,
    InvalidateCache { workspace_root: Option<PathBuf> },
    Shutdown,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "event")]
enum DaemonEvent {
    Stdout {
        data: String,
    },
    Stderr {
        data: String,
    },
    Diagnostic {
        message: String,
        is_error: bool,
    },
    AsyncBorrowckWarning {
        diagnostics: Vec<String>,
    },
    TestSummary {
        passed: usize,
        failed: usize,
        skipped_clean: usize,
        isolation_mode: String,
    },
    CompileMetrics {
        frontend_ms: u64,
        jit_ms: u64,
        exec_ms: u64,
        tier0_functions: usize,
        tier1_functions: usize,
        poly_functions: usize,
        mono_fallback_functions: usize,
        cache_hits: usize,
        hot_arena_bytes: usize,
    },
    Status(serde_json::Value),
    ExitCode {
        code: i32,
        invalidated_by_borrowck: bool,
    },
    Error {
        message: String,
    },
}

fn dispatch_to_daemon(
    extra_verbose: bool,
    snapshot: WorkspaceSnapshot,
    is_test: bool,
    snapshot_started: Instant,
    reused_snapshot: bool,
) -> CargoResult<()> {
    let dispatch = Instant::now();
    let endpoint = default_endpoint_for_workspace(&snapshot.workspace_root);
    let log_dir = snapshot.target_dir.join("jit");
    let mut stream = connect_or_spawn(&endpoint, &log_dir)?;

    let connected = Instant::now();
    let req = if is_test {
        ClientRequest::Test { snapshot }
    } else {
        ClientRequest::Run { snapshot }
    };
    write_frame(&mut stream, &req)?;
    let sent = Instant::now();
    let mut stream = io::BufReader::new(stream);

    let mut exit_code = 0i32;
    let mut invalidated = false;
    let mut saw_exit_code = false;

    let mut buffer = Vec::new();
    while let Some(ev) = read_frame_into::<_, DaemonEvent>(&mut stream, &mut buffer)? {
        match ev {
            DaemonEvent::Stdout { data } => {
                let mut out = io::stdout().lock();
                let _ = out.write_all(data.as_bytes());
                let _ = out.flush();
            }
            DaemonEvent::Stderr { data } => {
                let mut err = io::stderr().lock();
                let _ = err.write_all(data.as_bytes());
                let _ = err.flush();
            }
            DaemonEvent::Diagnostic { message, is_error } => {
                let kind = if is_error { "error" } else { "warning" };
                eprintln!("[cargo-jit {kind}] {message}");
            }
            DaemonEvent::AsyncBorrowckWarning { diagnostics } => {
                invalidated = true;
                for d in diagnostics {
                    eprintln!("[cargo-jit async-borrowck] {d}");
                }
            }
            DaemonEvent::TestSummary {
                passed,
                failed,
                skipped_clean,
                isolation_mode,
            } => {
                println!(
                    "test result: {} passed; {} failed; {} skipped (clean) [isolation: {}]",
                    passed, failed, skipped_clean, isolation_mode
                );
            }
            DaemonEvent::CompileMetrics {
                frontend_ms,
                jit_ms,
                exec_ms,
                tier0_functions,
                tier1_functions,
                poly_functions,
                mono_fallback_functions,
                cache_hits,
                hot_arena_bytes,
            } => {
                if extra_verbose {
                    eprintln!(
                        "[cargo-jit] frontend={}ms jit={}ms exec={}ms tier0={} tier1={} poly={} mono_fallback={} cache_hits={} arena_bytes={}",
                        frontend_ms,
                        jit_ms,
                        exec_ms,
                        tier0_functions,
                        tier1_functions,
                        poly_functions,
                        mono_fallback_functions,
                        cache_hits,
                        hot_arena_bytes
                    );
                }
            }
            DaemonEvent::Status(val) => {
                println!("{val}");
            }
            DaemonEvent::ExitCode {
                code,
                invalidated_by_borrowck,
            } => {
                exit_code = code;
                invalidated |= invalidated_by_borrowck;
                saw_exit_code = true;
                break;
            }
            DaemonEvent::Error { message } => {
                anyhow::bail!("jit-daemon error: {message}");
            }
        }
    }

    if let Some(path) = std::env::var_os("CARGO_JIT_TRACE")
        && let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
    {
        let line = format!(
            "cargo pid={} reused_snapshot={reused_snapshot} snapshot_us={} connect_us={} send_us={} response_us={}\n",
            std::process::id(),
            dispatch.duration_since(snapshot_started).as_micros(),
            connected.duration_since(dispatch).as_micros(),
            sent.duration_since(connected).as_micros(),
            sent.elapsed().as_micros()
        );
        let _ = file.write_all(line.as_bytes());
    }
    if !saw_exit_code {
        anyhow::bail!("jit-daemon closed the connection unexpectedly before sending ExitCode");
    }
    if invalidated && exit_code == 0 {
        anyhow::bail!("cargo jit run invalidated by background borrowck error");
    }
    if exit_code != 0 {
        anyhow::bail!("jit process exited with code {exit_code}");
    }
    Ok(())
}

fn fnv1a_path_hash(path: &Path) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in path.to_string_lossy().as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

pub fn try_run_jit_fast(
    gctx: &crate::util::GlobalContext,
    manifest_path: &Path,
    opts: &JitOptions,
) -> CargoResult<Option<()>> {
    let started = Instant::now();
    let jit_dir = if let Some(td) = gctx.target_dir()? {
        td.as_path_unlocked().join("jit")
    } else {
        let mut found = None;
        let mut cur = manifest_path.parent();
        while let Some(dir) = cur {
            let cand = dir.join("target").join("jit");
            if cand.is_dir() {
                found = Some(cand);
                break;
            }
            cur = dir.parent();
        }
        match found {
            Some(p) => p,
            None => return Ok(None),
        }
    };
    if !jit_dir.is_dir() {
        return Ok(None);
    }

    let target_pkg_name = if let Some(ref pkg) = opts.package {
        pkg.clone()
    } else if opts.bin.is_none() {
        let mut candidates = vec![manifest_path.to_path_buf()];
        if let Some(parent) = manifest_path.parent() {
            candidates.push(parent.to_path_buf());
        }
        let mut resolved = None;
        for cand in candidates {
            let mh = fnv1a_path_hash(&cand);
            let pkg_file = jit_dir.join(format!("default_pkg_{mh:016x}.txt"));
            if let Ok(text) = std::fs::read_to_string(&pkg_file) {
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    resolved = Some(trimmed.to_string());
                    break;
                }
            }
        }
        match resolved {
            Some(p) => p,
            None => return Ok(None),
        }
    } else {
        return Ok(None);
    };

    let features_key = features_cache_key(&opts.features);
    let cache_path = jit_dir.join(snapshot_cache_filename(
        manifest_path,
        &target_pkg_name,
        opts,
        &features_key,
    ));
    let Ok(bytes) = std::fs::read(&cache_path) else {
        return Ok(None);
    };
    let Ok(c) = serde_json::from_slice::<SnapshotCache>(&bytes) else {
        return Ok(None);
    };

    let valid = snapshot_matches(
        &c,
        gctx.cwd(),
        manifest_path,
        &jit_dir,
        opts,
        &target_pkg_name,
        &features_key,
    );
    if !valid {
        return Ok(None);
    }

    let cwd = std::env::current_dir().unwrap_or_else(|_| c.workspace_root.clone());
    let snapshot = WorkspaceSnapshot {
        workspace_root: c.workspace_root,
        cwd,
        target_dir: c.target_dir,
        rustc_path: c.rustc_path,
        target_triple: c.target_triple,
        hot_crates: c.hot_crates,
        cold_crates: c.cold_crates,
        changed_files: Vec::new(), // The daemon owns source discovery for both backends.
        binary_or_test_target: Some(target_pkg_name),
        target_kind: opts.target_kind.clone(),
        args: opts.args.clone(),
        test_args: opts.test_args.clone(),
        env: collect_live_caller_env(gctx)?,
        test_filter: opts.test_filter.clone(),
        precision_depgraph: opts.precision_depgraph,
        use_cranelift: opts.use_cranelift,
        features_key,
        jit_opt_level: opts.jit_opt_level.clone(),
    };
    dispatch_to_daemon(gctx.extra_verbose(), snapshot, opts.is_test, started, true)?;
    Ok(Some(()))
}

pub fn run_jit(ws: &Workspace<'_>, opts: &JitOptions) -> CargoResult<()> {
    let started = Instant::now();
    let snapshot = build_snapshot(ws, opts)?;
    dispatch_to_daemon(
        ws.gctx().extra_verbose(),
        snapshot,
        opts.is_test,
        started,
        false,
    )
}

fn shutdown_daemon(mut stream: IpcStream) -> CargoResult<()> {
    // Capture the process before sending shutdown. On Windows the executable
    // remains locked until process exit, even after the final response.
    #[cfg(windows)]
    let process = compile::server_process(
        &stream,
        windows_sys::Win32::System::Threading::PROCESS_SYNCHRONIZE,
    )?;
    write_frame(&mut stream, &ClientRequest::Shutdown)?;
    let _ = read_frame::<_, DaemonEvent>(&mut stream);
    drop(stream);
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::{Foundation::*, System::Threading::WaitForSingleObject};
        // SAFETY: the owned process handle remains open throughout the wait.
        match unsafe { WaitForSingleObject(process.as_raw_handle(), 5000) } {
            WAIT_OBJECT_0 => {}
            WAIT_TIMEOUT => anyhow::bail!("timed out waiting for jit-daemon to exit"),
            _ => return Err(io::Error::last_os_error().into()),
        }
    }
    Ok(())
}

pub fn manage_daemon(ws: &Workspace<'_>, action: DaemonAction) -> CargoResult<()> {
    let endpoint = default_endpoint_for_workspace(ws.root());
    let log_dir = ws.target_dir().as_path_unlocked().join("jit");
    match action {
        DaemonAction::Start => {
            let _ = connect_or_spawn(&endpoint, &log_dir)?;
            println!("jit-daemon running at {endpoint}");
        }
        DaemonAction::Status => {
            let mut stream = connect_raw(&endpoint)
                .map_err(|e| anyhow::anyhow!("jit-daemon not running at {endpoint}: {e}"))?;
            write_frame(&mut stream, &ClientRequest::Status)?;
            if let Some(DaemonEvent::Status(v)) = read_frame::<_, DaemonEvent>(&mut stream)? {
                println!("{}", serde_json::to_string_pretty(&v)?);
            }
        }
        DaemonAction::Stop => {
            if let Ok(stream) = connect_raw(&endpoint) {
                shutdown_daemon(stream)?;
                println!("jit-daemon stopped ({endpoint})");
            } else {
                println!("jit-daemon is not running ({endpoint})");
            }
        }
        DaemonAction::Restart => {
            if let Ok(stream) = connect_raw(&endpoint) {
                shutdown_daemon(stream)?;
                #[cfg(unix)]
                std::thread::sleep(Duration::from_millis(50));
            }
            let _ = connect_or_spawn(&endpoint, &log_dir)?;
            println!("jit-daemon restarted at {endpoint}");
        }
    }
    Ok(())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct SnapshotCache {
    // Required fields intentionally reject snapshots from older capture logic.
    invocation_manifest: PathBuf,
    use_cranelift: bool,
    invocation_dir: PathBuf,
    tracked_env: BTreeMap<String, u64>,
    #[serde(default)]
    members_mtime_hash: u64,
    #[serde(default)]
    rustflags_env: String,
    rustc_env: String,
    is_test: bool,
    package: Option<String>,
    bin: Option<String>,
    #[serde(default)]
    target_kind: Option<String>,
    #[serde(default)]
    features_key: String,
    #[serde(default)]
    jit_opt_level: Option<String>,
    rustc_path: PathBuf,
    target_triple: String,
    #[serde(default)]
    workspace_root: PathBuf,
    #[serde(default)]
    target_dir: PathBuf,
    #[serde(default)]
    watched_files: Vec<(PathBuf, u128)>,
    #[serde(default)]
    watched_exists: Vec<(PathBuf, bool)>,
    hot_crates: Vec<CrateUnit>,
    cold_crates: Vec<CrateUnit>,
}

fn capture_environment() -> String {
    // Use structured pairs so unset values and flags containing separators
    // cannot alias. Only store the digest in the snapshot.
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut vars: Vec<_> = std::env::vars_os()
        .filter(|(key, _)| {
            let key = key.to_string_lossy();
            matches!(
                key.as_ref(),
                "RUSTFLAGS"
                    | "RUSTUP_TOOLCHAIN"
                    | "RUSTC_WRAPPER"
                    | "RUSTC_WORKSPACE_WRAPPER"
                    | "CARGO_HOME"
                    | "CARGO_ENCODED_RUSTFLAGS"
                    | "CARGO_JIT_DEBUGINFO"
                    | "CARGO_JIT_COLD_DEFAULTS"
                    | "PATH"
            ) || key.starts_with("CARGO_BUILD_")
                || key.starts_with("CARGO_TARGET_")
                || key.starts_with("CARGO_PROFILE_")
        })
        .collect();
    vars.sort_unstable();
    let mut h = DefaultHasher::new();
    vars.hash(&mut h);
    format!("{:016x}", h.finish())
}

fn snapshot_matches(
    c: &SnapshotCache,
    cwd: &Path,
    manifest: &Path,
    jit_dir: &Path,
    opts: &JitOptions,
    target_pkg_name: &str,
    features_key: &str,
) -> bool {
    let rustflags_env = capture_environment();
    let rustc_env = std::env::var("RUSTC").unwrap_or_default();

    c.tracked_env
        .iter()
        .all(|(name, hash)| tracked_env_hash(name) == *hash)
        && c.invocation_dir == cwd
        && c.invocation_manifest == manifest
        && c.use_cranelift == opts.use_cranelift
        && c.target_dir.join("jit") == jit_dir
        && !c.workspace_root.as_os_str().is_empty()
        && !c.target_dir.as_os_str().is_empty()
        && !c.rustc_path.as_os_str().is_empty()
        && c.rustc_path.exists()
        && !c.watched_files.is_empty()
        && c.watched_files.iter().all(|(p, ns)| file_stamp(p) == *ns)
        && c.watched_exists.iter().all(|(p, ex)| p.exists() == *ex)
        && c.rustflags_env == rustflags_env
        && c.rustc_env == rustc_env
        && c.is_test == opts.is_test
        && c.package.as_deref() == Some(target_pkg_name)
        && c.bin == opts.bin
        && c.target_kind == opts.target_kind
        && c.features_key == features_key
        && c.jit_opt_level == opts.jit_opt_level
        && c.hot_crates.iter().all(|u| u.crate_root.exists())
        && opts
            .target
            .as_deref()
            .map_or(true, |t| t == c.target_triple)
}

fn features_cache_key(features: &crate::resolver::CliFeatures) -> String {
    let mut list: Vec<String> = features.features.iter().map(|f| f.to_string()).collect();
    list.sort();
    format!(
        "all={};def={};f={}",
        features.all_features,
        features.uses_default_features,
        list.join(",")
    )
}

fn snapshot_cache_filename(
    manifest: &Path,
    package: &str,
    opts: &JitOptions,
    features: &str,
) -> String {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut h = DefaultHasher::new();
    (
        manifest,
        package,
        opts.use_cranelift,
        opts.is_test,
        &opts.target_kind,
        &opts.bin,
        features,
        &opts.target,
        &opts.jit_opt_level,
    )
        .hash(&mut h);
    format!("snapshot_cache_v2_{:016x}.json", h.finish())
}

#[derive(Clone, Debug)]
struct CapturedHotUnit {
    pkg_name: String,
    crate_name: String,
    crate_type: String,
    crate_root: PathBuf,
    rustc_args: Vec<String>,
    env: BTreeMap<String, String>,
    is_final_target: bool,
}

struct JitCaptureExecutor {
    target_pkg: String,
    target_kind: Option<String>,
    target_name: Option<String>,
    has_lib: bool,
    is_test: bool,
    hot_pkgs: HashSet<String>,
    force_local: bool,
    inited: std::sync::atomic::AtomicBool,
    linked_units: std::sync::Mutex<Vec<(PathBuf, PathBuf)>>,
    needs_cargo: std::sync::atomic::AtomicBool,
    target_hot_units: std::sync::Mutex<HashSet<(String, String)>>,
    must_compile_units: std::sync::Mutex<HashSet<(String, String)>>,
    captured: std::sync::Mutex<Vec<CapturedHotUnit>>,
}

impl JitCaptureExecutor {
    fn is_final_target_unit(
        &self,
        pkg_name: &str,
        target: &crate::workspace::Target,
        mode: crate::compiler::CompileMode,
    ) -> bool {
        if pkg_name != self.target_pkg {
            return false;
        }
        match self.target_kind.as_deref() {
            Some("lib") => mode.is_rustc_test() && target.is_lib(),
            Some("test") => {
                mode.is_rustc_test()
                    && target.is_test()
                    && self
                        .target_name
                        .as_deref()
                        .map_or(true, |n| n == target.name())
            }
            Some("example") => {
                (if self.is_test {
                    mode.is_rustc_test()
                } else {
                    !mode.is_rustc_test()
                }) && target.is_example()
                    && self
                        .target_name
                        .as_deref()
                        .map_or(true, |n| n == target.name())
            }
            Some("bin") => {
                (if self.is_test {
                    mode.is_rustc_test()
                } else {
                    !mode.is_rustc_test()
                }) && target.is_bin()
                    && self
                        .target_name
                        .as_deref()
                        .map_or(true, |n| n == target.name())
            }
            _ if self.is_test => {
                if self.has_lib {
                    mode.is_rustc_test() && target.is_lib()
                } else {
                    mode.is_rustc_test() && target.is_bin()
                }
            }
            _ => {
                !mode.is_rustc_test()
                    && target.is_bin()
                    && self
                        .target_name
                        .as_deref()
                        .map_or(true, |n| n == target.name())
            }
        }
    }
}

impl crate::compiler::Executor for JitCaptureExecutor {
    fn init(
        &self,
        build_runner: &crate::compiler::BuildRunner<'_, '_>,
        _unit: &crate::compiler::Unit,
    ) {
        if self.inited.swap(true, std::sync::atomic::Ordering::AcqRel) {
            return;
        }
        let graph = &build_runner.bcx.unit_graph;
        let mut target_hot = HashSet::new();
        let mut must_compile = HashSet::new();
        let mut visited_hot = HashSet::new();
        let mut queue_hot = std::collections::VecDeque::new();
        for root in &build_runner.bcx.roots {
            if self.is_final_target_unit(root.pkg.name().as_str(), &root.target, root.mode) {
                if visited_hot.insert(root.clone()) {
                    queue_hot.push_back(root.clone());
                }
            }
        }
        while let Some(u) = queue_hot.pop_front() {
            if let Some(deps) = graph.get(&u) {
                for dep in deps {
                    let du = &dep.unit;
                    if !du.target.is_custom_build()
                        && !du.target.proc_macro()
                        && !du.mode.is_rustc_test()
                        && du.target.is_lib()
                        && self.hot_pkgs.contains(du.pkg.name().as_str())
                    {
                        target_hot.insert((du.pkg.name().to_string(), du.target.crate_name()));
                        if visited_hot.insert(du.clone()) {
                            queue_hot.push_back(du.clone());
                        }
                    }
                }
            }
        }
        let mut visited_must = HashSet::new();
        let mut queue_must = std::collections::VecDeque::new();
        for u in graph.keys() {
            if !self.hot_pkgs.contains(u.pkg.name().as_str())
                || u.target.proc_macro()
                || u.target.is_custom_build()
                || u.mode.is_run_custom_build()
            {
                if visited_must.insert(u.clone()) {
                    queue_must.push_back(u.clone());
                }
            }
        }
        while let Some(u) = queue_must.pop_front() {
            if let Some(deps) = graph.get(&u) {
                for dep in deps {
                    let du = &dep.unit;
                    must_compile.insert((du.pkg.name().to_string(), du.target.crate_name()));
                    if visited_must.insert(du.clone()) {
                        queue_must.push_back(du.clone());
                    }
                }
            }
        }
        // A warm capture may bypass Cargo only while all local inputs of the
        // linked graph are unchanged. Registry and git packages are immutable.
        let mut linked = self.linked_units.lock().unwrap();
        for unit in graph
            .keys()
            .filter(|u| u.pkg.package_id().source_id().is_path())
        {
            if unit.pkg.has_custom_build() {
                self.needs_cargo
                    .store(true, std::sync::atomic::Ordering::Release);
                continue;
            }
            let name = unit.pkg.name().as_str();
            let key = (name.to_owned(), unit.target.crate_name());
            if self.is_final_target_unit(name, &unit.target, unit.mode)
                || (target_hot.contains(&key) && !must_compile.contains(&key))
            {
                continue;
            }
            let files = build_runner.files();
            let mut filename = unit.target.crate_name();
            if let Some(extra) = files.metadata(unit).c_extra_filename() {
                filename.push_str(&format!("-{extra}"));
            }
            linked.push((
                unit.pkg.manifest_path().to_owned(),
                files.output_dir(unit).join(format!("{filename}.d")),
            ));
        }
        if let Ok(mut g) = self.target_hot_units.lock() {
            *g = target_hot;
        }
        if let Ok(mut g) = self.must_compile_units.lock() {
            *g = must_compile;
        }
    }

    fn capture_only(
        &self,
        runner: &crate::compiler::BuildRunner<'_, '_>,
        unit: &crate::compiler::Unit,
    ) -> bool {
        self.init(runner, unit);
        let package = unit.pkg.name().as_str();
        if self.is_final_target_unit(package, &unit.target, unit.mode) {
            return true;
        }
        let key = (package.to_owned(), unit.target.crate_name());
        unit.target.is_lib()
            && !unit.target.proc_macro()
            && !unit.mode.is_rustc_test()
            && self.target_hot_units.lock().unwrap().contains(&key)
            && !self.must_compile_units.lock().unwrap().contains(&key)
    }

    fn force_rebuild(&self, unit: &crate::compiler::Unit) -> bool {
        let pkg_name = unit.pkg.name().as_str();
        (self.force_local && unit.pkg.package_id().source_id().is_path())
            || self.is_final_target_unit(pkg_name, &unit.target, unit.mode)
            || (self.hot_pkgs.contains(pkg_name)
                && !unit.target.is_custom_build()
                && !unit.target.proc_macro()
                && !unit.mode.is_rustc_test()
                && unit.target.is_lib())
    }

    fn exec(
        &self,
        cmd: &cargo_util::ProcessBuilder,
        id: crate::workspace::PackageId,
        target: &crate::workspace::Target,
        mode: crate::compiler::CompileMode,
        on_stdout_line: &mut dyn FnMut(&str) -> CargoResult<()>,
        on_stderr_line: &mut dyn FnMut(&str) -> CargoResult<()>,
    ) -> CargoResult<()> {
        let pkg_name = id.name().as_str();
        let is_final = self.is_final_target_unit(pkg_name, target, mode);
        let in_target_hot = if self.inited.load(std::sync::atomic::Ordering::Acquire) {
            self.target_hot_units
                .lock()
                .ok()
                .is_none_or(|g| g.contains(&(pkg_name.to_string(), target.crate_name())))
        } else {
            true
        };
        let is_hot_dep = !is_final
            && self.hot_pkgs.contains(pkg_name)
            && !target.is_custom_build()
            && !target.proc_macro()
            && !mode.is_rustc_test()
            && target.is_lib()
            && in_target_hot;

        if is_final || is_hot_dep {
            let rustc_args: Vec<String> = cmd
                .get_args()
                .map(|a| a.to_string_lossy().into_owned())
                .collect();
            let mut env = BTreeMap::new();
            for (k, v) in cmd.get_envs() {
                if let Some(val) = v
                    && k != "CARGO_MAKEFLAGS"
                {
                    env.insert(k.clone(), val.to_string_lossy().into_owned());
                }
            }
            let crate_root = target
                .src_path()
                .path()
                .map(Path::to_path_buf)
                .unwrap_or_default();
            let crate_type = if target.is_test() {
                "test"
            } else if target.is_example() {
                "example"
            } else if target.is_bin() {
                "bin"
            } else {
                "lib"
            }
            .to_string();
            if let Ok(mut guard) = self.captured.lock() {
                guard.push(CapturedHotUnit {
                    pkg_name: pkg_name.to_string(),
                    crate_name: target.crate_name(),
                    crate_type,
                    crate_root,
                    rustc_args,
                    env,
                    is_final_target: is_final,
                });
            }
            let must_compile = self
                .must_compile_units
                .lock()
                .ok()
                .is_some_and(|g| g.contains(&(pkg_name.to_string(), target.crate_name())));
            if is_final || (is_hot_dep && !must_compile) {
                return Ok(());
            }
        }
        let mut fast_cmd = cmd.clone();
        if !mode.is_run_custom_build()
            && !mode.is_doc()
            && !mode.is_doc_test()
            && std::env::var("CARGO_JIT_COLD_DEFAULTS").as_deref() == Ok("1")
        {
            let cold_threads = std::env::var("CARGO_JIT_COLD_THREADS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&n| n >= 1)
                .unwrap_or_else(|| {
                    std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(4)
                        .clamp(2, 4)
                });
            fast_cmd.env("RUSTC_BOOTSTRAP", "1");
            fast_cmd.arg("-Z").arg(format!("threads={cold_threads}"));
            if std::env::var("CARGO_JIT_DEBUGINFO").as_deref() != Ok("1") {
                fast_cmd.arg("-C").arg("debuginfo=0");
            }
        }
        crate::compiler::DefaultExecutor.exec(
            &fast_cmd,
            id,
            target,
            mode,
            on_stdout_line,
            on_stderr_line,
        )
    }
}

fn collect_live_caller_env(
    gctx: &crate::util::GlobalContext,
) -> CargoResult<BTreeMap<String, String>> {
    const ALLOWED_JIT_VARS: &[&str] = &[
        "CARGO_JIT_SYNC_BORROWCK",
        "CARGO_JIT_EXPERIMENTAL_FLAGS",
        "CARGO_JIT_THREADS",
        "CARGO_JIT_DEBUGINFO",
        "CARGO_JIT_ARENA_RESET_MB",
        "CARGO_JIT_OPT_LEVEL",
        "CARGO_JIT_TRACE",
        "CARGO_JIT_FORK_ISOLATION",
        "CARGO_JIT_UNSAFE_PROCMACRO_CACHE",
    ];
    let mut env = BTreeMap::new();
    for (k, v) in std::env::vars_os() {
        let (Ok(k), Ok(v)) = (k.into_string(), v.into_string()) else {
            continue;
        };
        if k == "CARGO_MAKEFLAGS"
            || (k.starts_with("CARGO_JIT_") && !ALLOWED_JIT_VARS.contains(&k.as_str()))
        {
            continue;
        }
        env.insert(k, v);
    }
    for (key, value) in gctx.env_config()?.iter() {
        env.insert(key.clone(), value.to_string_lossy().into_owned());
    }
    Ok(env)
}

fn extract_hot_deps(rustc_args: &[String], hot_crate_names: &HashSet<String>) -> Vec<String> {
    let mut deps = Vec::new();
    let mut i = 0;
    while i < rustc_args.len() {
        let arg = &rustc_args[i];
        let val = if arg == "--extern" && i + 1 < rustc_args.len() {
            i += 1;
            Some(rustc_args[i].as_str())
        } else {
            arg.strip_prefix("--extern=")
        };
        if let Some(v) = val
            && let Some((name, _path)) = v.split_once('=')
            && !name.starts_with("noprelude:")
        {
            let bare = name.split_once(':').map(|(_, r)| r).unwrap_or(name);
            let norm = bare.replace('-', "_");
            if hot_crate_names.contains(&norm) && !deps.contains(&norm) {
                deps.push(norm);
            }
        }
        i += 1;
    }
    deps
}

fn tracked_env_hash(key: &str) -> u64 {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut h = DefaultHasher::new();
    std::env::var_os(key).hash(&mut h);
    h.finish()
}

#[cfg(windows)]
fn file_stamp(path: &Path) -> u128 {
    use std::hash::{DefaultHasher, Hash, Hasher};
    use std::os::windows::{fs::OpenOptionsExt, io::AsRawHandle};
    use windows_sys::Win32::Storage::FileSystem::*;

    // Compare identity and change time even if an editor restores the mtime.
    // Read all fields from the same handle, including for directory watches.
    let Ok(file) = std::fs::File::options()
        .access_mode(FILE_READ_ATTRIBUTES)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(path)
    else {
        return 0;
    };
    // SAFETY: both queries write to their matching fixed-size records.
    unsafe {
        let mut info: BY_HANDLE_FILE_INFORMATION = std::mem::zeroed();
        let mut basic: FILE_BASIC_INFO = std::mem::zeroed();
        if GetFileInformationByHandle(file.as_raw_handle(), &mut info) == 0
            || GetFileInformationByHandleEx(
                file.as_raw_handle(),
                FileBasicInfo,
                (&raw mut basic).cast(),
                size_of_val(&basic) as u32,
            ) == 0
        {
            return SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
        }
        let mut h = DefaultHasher::new();
        (
            info.dwVolumeSerialNumber,
            info.nFileIndexHigh,
            info.nFileIndexLow,
            info.nFileSizeHigh,
            info.nFileSizeLow,
            basic.ChangeTime,
        )
            .hash(&mut h);
        (u128::from(h.finish()) << 64) | u128::from(basic.LastWriteTime as u64)
    }
}

#[cfg(not(windows))]
fn file_stamp(path: &Path) -> u128 {
    let Ok(meta) = path.metadata() else { return 0 };
    let modified = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    #[cfg(unix)]
    {
        use std::hash::{DefaultHasher, Hash, Hasher};
        use std::os::unix::fs::MetadataExt;
        let mut h = DefaultHasher::new();
        (
            meta.dev(),
            meta.ino(),
            meta.len(),
            meta.ctime(),
            meta.ctime_nsec(),
        )
            .hash(&mut h);
        return (u128::from(h.finish()) << 64) | (modified & u128::from(u64::MAX));
    }
    #[cfg(not(unix))]
    {
        modified | (u128::from(meta.len()) << 64)
    }
}

fn watch_linked_units(
    executor: &JitCaptureExecutor,
    root: &Path,
    files: &mut Vec<(PathBuf, u128)>,
    env: &mut BTreeMap<String, u64>,
) -> bool {
    if executor
        .needs_cargo
        .load(std::sync::atomic::Ordering::Acquire)
    {
        return false;
    }
    for (manifest, path) in executor.linked_units.lock().unwrap().iter() {
        let Ok(info) = crate::compiler::fingerprint::parse_rustc_dep_info(path) else {
            return false;
        };
        if info.files.is_empty() {
            return false;
        }
        for file in info.files.keys().chain([manifest, path]) {
            let input = root.join(file);
            let stamp = file_stamp(&input);
            if stamp == 0 {
                return false;
            }
            files.push((input, stamp));
        }
        for (name, _) in info.env {
            env.insert(name.clone(), tracked_env_hash(&name));
        }
    }
    true
}

fn build_snapshot(ws: &Workspace<'_>, opts: &JitOptions) -> CargoResult<WorkspaceSnapshot> {
    let target_dir = ws.target_dir().as_path_unlocked().to_path_buf();
    let target_pkg_name = opts
        .package
        .clone()
        .or_else(|| ws.current_opt().map(|p| p.name().to_string()))
        .or_else(|| {
            let bin_name = opts.bin.as_deref()?;
            ws.members()
                .find(|p| {
                    p.targets().iter().any(|t| {
                        t.name() == bin_name
                            && match opts.target_kind.as_deref() {
                                Some("example") => t.is_example(),
                                Some("test") => t.is_test(),
                                Some("bin") => t.is_bin(),
                                _ => t.is_bin() || t.is_example() || t.is_test(),
                            }
                    })
                })
                .map(|p| p.name().to_string())
        })
        .or_else(|| ws.default_members().next().map(|p| p.name().to_string()))
        .or_else(|| ws.members().next().map(|p| p.name().to_string()))
        .ok_or_else(|| anyhow::anyhow!("workspace has no package members"))?;
    let features_key = features_cache_key(&opts.features);
    let invocation_manifest = ws
        .current_opt()
        .map(|p| p.manifest_path())
        .unwrap_or(ws.root_manifest());
    let cache_path = target_dir.join("jit").join(snapshot_cache_filename(
        invocation_manifest,
        &target_pkg_name,
        opts,
        &features_key,
    ));
    let toml_path = ws.root().join("Cargo.toml");
    let lock_path = ws.root().join("Cargo.lock");
    let toml_ns = file_stamp(&toml_path);
    let lock_ns = file_stamp(&lock_path);
    let mut watched_files: Vec<(PathBuf, u128)> =
        vec![(toml_path, toml_ns), (lock_path.clone(), lock_ns)];
    let mut watched_exists: Vec<(PathBuf, bool)> = Vec::new();
    let mut members_mtime_hash: u64 = 0xcbf29ce484222325;
    let mut mix_u64 = |v: u64| {
        members_mtime_hash ^= v;
        members_mtime_hash = members_mtime_hash.wrapping_mul(0x100000001b3);
    };
    for pkg in ws.members() {
        let mp = pkg.manifest_path().to_path_buf();
        let mp_ns = file_stamp(&mp);
        mix_u64(mp_ns as u64);
        watched_files.push((mp, mp_ns));
        let build_rs = pkg.root().join("build.rs");
        let br_ns = file_stamp(&build_rs);
        if br_ns != 0 {
            mix_u64(br_ns as u64);
        }
        watched_files.push((build_rs, br_ns));
        for rel in ["src/bin", "examples", "tests", "benches"] {
            let dir = pkg.root().join(rel);
            watched_files.push((dir.clone(), file_stamp(&dir)));
        }
        for rel in ["src/lib.rs", "src/main.rs"] {
            let p = pkg.root().join(rel);
            let exists = p.exists();
            if exists {
                mix_u64(1);
            }
            watched_exists.push((p, exists));
        }
    }
    for dir in ws.gctx().cwd().ancestors() {
        for name in [
            ".cargo/config.toml",
            ".cargo/config",
            "rust-toolchain.toml",
            "rust-toolchain",
        ] {
            let path = dir.join(name);
            watched_files.push((path.clone(), file_stamp(&path)));
        }
    }
    for name in ["config.toml", "config"] {
        let path = ws.gctx().home().as_path_unlocked().join(name);
        watched_files.push((path.clone(), file_stamp(&path)));
    }
    let rustflags_env = capture_environment();
    let rustc_env = std::env::var("RUSTC").unwrap_or_default();

    let previous = std::fs::read(&cache_path)
        .ok()
        .and_then(|b| serde_json::from_slice::<SnapshotCache>(&b).ok());
    let mut force_local = false;
    let cached = previous.filter(|c| {
        // Cargo normally uses mtimes for linked units. An editor or
        // checkout can restore an older timestamp on changed sources.
        // Force the local graph in this rare case, including dependents
        // (Cargo's force_rebuild flag does not propagate).
        force_local = c.watched_files.iter().any(|(path, old)| {
            let new = file_stamp(path);
            new != *old && new != 0 && (new as u64) <= (*old as u64) && path.is_file()
        });
        c.workspace_root == ws.root()
            && c.members_mtime_hash == members_mtime_hash
            && snapshot_matches(
                c,
                ws.gctx().cwd(),
                invocation_manifest,
                &target_dir.join("jit"),
                opts,
                &target_pkg_name,
                &features_key,
            )
    });

    let (rustc_path, target_triple, hot_crates, cold_crates) = if let Some(c) = cached {
        (c.rustc_path, c.target_triple, c.hot_crates, c.cold_crates)
    } else {
        let rustc_info = ws.gctx().load_global_rustc(Some(ws))?;
        let mut rustc_path = cargo_util::paths::resolve_executable(&rustc_info.path)?;
        // A rustup proxy has neither a neighboring driver nor the toolchain's
        // change stamp. Resolve it once on capture, preserving explicit wrappers.
        if rustc_info.path == Path::new("rustc")
            || rustc_path
                .canonicalize()
                .ok()
                .and_then(|p| p.file_stem().map(|n| n == "rustup"))
                .unwrap_or(false)
        {
            watched_files.push((rustc_path.clone(), file_stamp(&rustc_path)));
            if let Some(home) = std::env::var_os("RUSTUP_HOME")
                .map(PathBuf::from)
                .or_else(|| std::env::home_dir().map(|p| p.join(".rustup")))
            {
                let settings = home.join("settings.toml");
                watched_files.push((settings.clone(), file_stamp(&settings)));
            }
            let output = Command::new(&rustc_path)
                .args(["--print", "sysroot"])
                .output()?;
            if output.status.success() {
                let bin = PathBuf::from(String::from_utf8(output.stdout)?.trim())
                    .join("bin")
                    .join(format!("rustc{}", std::env::consts::EXE_SUFFIX));
                if bin.is_file() {
                    rustc_path = bin;
                }
            }
        }
        let target_triple = opts
            .target
            .clone()
            .unwrap_or_else(|| rustc_info.host.to_string());

        let mut hot_pkgs = HashSet::new();
        let mut hot_crates = Vec::new();
        for pkg in ws.members() {
            // LLVM links real rlibs. Only the resident backend substitutes hot metadata.
            if opts.use_cranelift {
                hot_pkgs.insert(pkg.name().to_string());
            }
            let target_obj = if opts.is_test && pkg.name().as_str() == target_pkg_name {
                match opts.target_kind.as_deref() {
                    Some("lib") => pkg.targets().iter().find(|t| t.is_lib()),
                    Some("test") => pkg.targets().iter().find(|t| {
                        t.is_test() && opts.bin.as_deref().map_or(true, |n| n == t.name())
                    }),
                    Some("example") => pkg.targets().iter().find(|t| {
                        t.is_example() && opts.bin.as_deref().map_or(true, |n| n == t.name())
                    }),
                    Some("bin") => pkg.targets().iter().find(|t| {
                        t.is_bin() && opts.bin.as_deref().map_or(true, |n| n == t.name())
                    }),
                    _ => pkg
                        .targets()
                        .iter()
                        .find(|t| t.is_lib())
                        .or_else(|| pkg.targets().iter().find(|t| t.is_bin())),
                }
            } else if !opts.is_test && pkg.name().as_str() == target_pkg_name {
                match opts.target_kind.as_deref() {
                    Some("example") => pkg.targets().iter().find(|t| {
                        t.is_example() && opts.bin.as_deref().map_or(true, |n| n == t.name())
                    }),
                    _ => pkg
                        .targets()
                        .iter()
                        .find(|t| t.is_bin() && opts.bin.as_deref().map_or(true, |b| b == t.name()))
                        .or_else(|| pkg.targets().iter().find(|t| t.is_lib())),
                }
            } else {
                pkg.targets()
                    .iter()
                    .find(|t| t.is_lib())
                    .or_else(|| pkg.targets().iter().find(|t| t.is_bin()))
            };
            let crate_name = target_obj
                .map(|t| t.crate_name())
                .unwrap_or_else(|| pkg.name().replace('-', "_"));
            let crate_type = target_obj
                .map(|t| {
                    if t.is_test() {
                        "test"
                    } else if t.is_example() {
                        "example"
                    } else if t.is_bin() {
                        "bin"
                    } else {
                        "lib"
                    }
                })
                .unwrap_or("lib")
                .to_string();
            let crate_root = target_obj
                .and_then(|t| t.src_path().path())
                .map(Path::to_path_buf)
                .unwrap_or_else(|| pkg.root().join("src").join("main.rs"));
            hot_crates.push(CrateUnit {
                name: pkg.name().to_string(),
                crate_name,
                crate_type,
                manifest_path: pkg.manifest_path().to_path_buf(),
                source_root: pkg.root().to_path_buf(),
                crate_root,
                is_hot: true,
                edition: pkg.manifest().edition().to_string(),
                rmeta_path: None,
                dylib_path: None,
                rustc_args: Vec::new(),
                env: BTreeMap::new(),
                hot_deps: Vec::new(),
                is_primary: pkg.name().as_str() == target_pkg_name,
            });
        }

        let cold_crates = Vec::new();
        let mut tracked_env = BTreeMap::new();
        let cacheable;

        // Compile cold dependencies via Cargo and capture exact rustc args/env for all hot crates.
        {
            let intent = if opts.is_test {
                crate::compiler::UserIntent::Test
            } else {
                crate::compiler::UserIntent::Build
            };
            let mut compile_opts = crate::ops::CompileOptions::new(ws.gctx(), intent)?;
            if opts.is_test {
                compile_opts.build_config.requested_profile = "test".into();
            }
            compile_opts.spec = crate::ops::Packages::Packages(vec![target_pkg_name.clone()]);
            compile_opts.cli_features = opts.features.clone();
            if let Some(ref target) = opts.target {
                compile_opts.build_config.requested_kinds =
                    crate::compiler::CompileKind::from_requested_targets(
                        ws.gctx(),
                        std::slice::from_ref(target),
                    )?;
            }
            let has_lib = ws
                .members()
                .find(|p| p.name().as_str() == target_pkg_name)
                .is_some_and(|p| p.targets().iter().any(|t| t.is_lib()));
            if let Some(ref kind) = opts.target_kind {
                compile_opts.filter = match kind.as_str() {
                    "lib" => crate::ops::CompileFilter::Only {
                        all_targets: false,
                        lib: crate::ops::LibRule::True,
                        bins: crate::ops::FilterRule::Just(Vec::new()),
                        examples: crate::ops::FilterRule::Just(Vec::new()),
                        tests: crate::ops::FilterRule::Just(Vec::new()),
                        benches: crate::ops::FilterRule::Just(Vec::new()),
                    },
                    "test" => crate::ops::CompileFilter::Only {
                        all_targets: false,
                        lib: crate::ops::LibRule::False,
                        bins: crate::ops::FilterRule::Just(Vec::new()),
                        examples: crate::ops::FilterRule::Just(Vec::new()),
                        tests: opts
                            .bin
                            .as_ref()
                            .map(|t| crate::ops::FilterRule::Just(vec![t.clone()]))
                            .unwrap_or(crate::ops::FilterRule::All),
                        benches: crate::ops::FilterRule::Just(Vec::new()),
                    },
                    "example" => crate::ops::CompileFilter::Only {
                        all_targets: false,
                        lib: crate::ops::LibRule::False,
                        bins: crate::ops::FilterRule::Just(Vec::new()),
                        examples: opts
                            .bin
                            .as_ref()
                            .map(|e| crate::ops::FilterRule::Just(vec![e.clone()]))
                            .unwrap_or(crate::ops::FilterRule::All),
                        tests: crate::ops::FilterRule::Just(Vec::new()),
                        benches: crate::ops::FilterRule::Just(Vec::new()),
                    },
                    "bin" => crate::ops::CompileFilter::Only {
                        all_targets: false,
                        lib: crate::ops::LibRule::False,
                        bins: opts
                            .bin
                            .as_ref()
                            .map(|b| crate::ops::FilterRule::Just(vec![b.clone()]))
                            .unwrap_or(crate::ops::FilterRule::All),
                        examples: crate::ops::FilterRule::Just(Vec::new()),
                        tests: crate::ops::FilterRule::Just(Vec::new()),
                        benches: crate::ops::FilterRule::Just(Vec::new()),
                    },
                    _ => compile_opts.filter,
                };
            } else if opts.is_test {
                compile_opts.filter = crate::ops::CompileFilter::Only {
                    all_targets: false,
                    lib: if has_lib {
                        crate::ops::LibRule::True
                    } else {
                        crate::ops::LibRule::False
                    },
                    bins: if has_lib {
                        crate::ops::FilterRule::Just(Vec::new())
                    } else {
                        crate::ops::FilterRule::All
                    },
                    examples: crate::ops::FilterRule::Just(Vec::new()),
                    tests: crate::ops::FilterRule::Just(Vec::new()),
                    benches: crate::ops::FilterRule::Just(Vec::new()),
                };
            }
            let exec_impl = std::sync::Arc::new(JitCaptureExecutor {
                target_pkg: target_pkg_name.clone(),
                target_kind: opts.target_kind.clone(),
                target_name: opts.bin.clone(),
                has_lib,
                is_test: opts.is_test,
                hot_pkgs,
                force_local,
                inited: std::sync::atomic::AtomicBool::new(false),
                linked_units: Default::default(),
                needs_cargo: Default::default(),
                target_hot_units: std::sync::Mutex::new(HashSet::new()),
                must_compile_units: std::sync::Mutex::new(HashSet::new()),
                captured: std::sync::Mutex::new(Vec::new()),
            });
            let exec: std::sync::Arc<dyn crate::compiler::Executor> = exec_impl.clone();
            crate::ops::compile_with_exec(ws, &compile_opts, &exec)?;
            cacheable =
                watch_linked_units(&exec_impl, ws.root(), &mut watched_files, &mut tracked_env);
            let captured_list = exec_impl
                .captured
                .lock()
                .ok()
                .map(|mut g| std::mem::take(&mut *g))
                .unwrap_or_default();
            match captured_list.iter().filter(|c| c.is_final_target).count() {
                0 => anyhow::bail!("no JIT target captured for {target_pkg_name}"),
                1 => {}
                _ => anyhow::bail!(
                    "multiple JIT targets for {target_pkg_name}, select one with --bin, --example or --test"
                ),
            }
            {
                let by_pkg: BTreeMap<String, CrateUnit> = hot_crates
                    .into_iter()
                    .map(|u| (u.name.clone(), u))
                    .collect();
                let mut dedup_idx: BTreeMap<(String, String, String, PathBuf), usize> =
                    BTreeMap::new();
                let mut ordered_hot: Vec<CrateUnit> = Vec::new();
                let hot_crate_names: HashSet<String> = captured_list
                    .iter()
                    .filter(|c| !c.is_final_target)
                    .map(|c| c.crate_name.clone())
                    .collect();
                for cap in captured_list {
                    if let Some(base) = by_pkg.get(&cap.pkg_name) {
                        let mut unit = base.clone();
                        if !cap.crate_root.as_os_str().is_empty() {
                            unit.crate_root = cap.crate_root.clone();
                        }
                        unit.crate_name = cap.crate_name.clone();
                        unit.crate_type = cap.crate_type.clone();
                        unit.hot_deps = extract_hot_deps(&cap.rustc_args, &hot_crate_names);
                        unit.rustc_args = cap.rustc_args;
                        unit.env = cap.env;
                        unit.is_primary = cap.is_final_target;
                        let key = (
                            cap.pkg_name,
                            cap.crate_type,
                            cap.crate_name,
                            unit.crate_root.clone(),
                        );
                        if let Some(&idx) = dedup_idx.get(&key) {
                            ordered_hot[idx] = unit;
                        } else {
                            let idx = ordered_hot.len();
                            dedup_idx.insert(key, idx);
                            ordered_hot.push(unit);
                        }
                    }
                }
                // Topologically sort non-primary hot crates via Kahn's algorithm, placing primary last.
                // Cargo jobs finish in arbitrary order. Stable tie breaking keeps
                // the daemon's dependency fingerprints reproducible on recapture.
                ordered_hot.sort_by(|a, b| {
                    (&a.crate_name, &a.crate_root).cmp(&(&b.crate_name, &b.crate_root))
                });
                let n = ordered_hot.len();
                let mut non_primary_idx = Vec::new();
                let mut primary_idx = Vec::new();
                for (i, u) in ordered_hot.iter().enumerate() {
                    if u.is_primary {
                        primary_idx.push(i);
                    } else {
                        non_primary_idx.push(i);
                    }
                }
                let mut lib_by_crate: std::collections::HashMap<String, Vec<usize>> =
                    std::collections::HashMap::new();
                for &i in &non_primary_idx {
                    let u = &ordered_hot[i];
                    if u.crate_type == "lib" || u.crate_type == "rlib" {
                        lib_by_crate
                            .entry(u.crate_name.clone())
                            .or_default()
                            .push(i);
                    }
                }
                let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
                let mut indeg: Vec<usize> = vec![0; n];
                for &v in &non_primary_idx {
                    for dep_name in &ordered_hot[v].hot_deps {
                        if let Some(us) = lib_by_crate.get(dep_name) {
                            for &u in us {
                                if u != v {
                                    adj[u].push(v);
                                    indeg[v] += 1;
                                }
                            }
                        }
                    }
                }
                let mut ready: std::collections::BTreeSet<usize> = non_primary_idx
                    .iter()
                    .copied()
                    .filter(|&i| indeg[i] == 0)
                    .collect();
                let mut sorted_order: Vec<usize> = Vec::with_capacity(n);
                while let Some(u) = ready.pop_first() {
                    sorted_order.push(u);
                    for &v in &adj[u] {
                        indeg[v] -= 1;
                        if indeg[v] == 0 {
                            ready.insert(v);
                        }
                    }
                }
                if sorted_order.len() != non_primary_idx.len() {
                    anyhow::bail!("cycle in captured JIT dependencies for {target_pkg_name}");
                }
                sorted_order.extend(primary_idx);
                let mut slots: Vec<Option<CrateUnit>> = ordered_hot.into_iter().map(Some).collect();
                hot_crates = sorted_order
                    .into_iter()
                    .filter_map(|i| slots[i].take())
                    .collect();
            }
        }

        if let Some(parent) = cache_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let lock_ns = file_stamp(&lock_path);
        if let Some(slot) = watched_files.iter_mut().find(|(p, _)| *p == lock_path) {
            slot.1 = lock_ns;
        }
        watched_files.push((rustc_path.clone(), file_stamp(&rustc_path)));
        for unit in &hot_crates {
            let mut args = unit.rustc_args.iter();
            while let Some(arg) = args.next() {
                let spec = if arg == "--extern" {
                    args.next().map(String::as_str)
                } else {
                    arg.strip_prefix("--extern=")
                };
                if let Some((name, path)) = spec.and_then(|s| s.split_once('='))
                    && !unit
                        .hot_deps
                        .iter()
                        .any(|dep| dep == name.rsplit(':').next().unwrap_or(name))
                {
                    let path = ws.root().join(path);
                    watched_files.push((path.clone(), file_stamp(&path)));
                }
            }
        }
        watched_files.sort_unstable();
        watched_files.dedup();
        let entry = SnapshotCache {
            tracked_env,
            invocation_manifest: invocation_manifest.to_owned(),
            use_cranelift: opts.use_cranelift,
            invocation_dir: ws.gctx().cwd().to_owned(),
            members_mtime_hash,
            rustflags_env,
            rustc_env,
            is_test: opts.is_test,
            package: Some(target_pkg_name.clone()),
            bin: opts.bin.clone(),
            target_kind: opts.target_kind.clone(),
            features_key: features_key.clone(),
            jit_opt_level: opts.jit_opt_level.clone(),
            rustc_path: rustc_path.clone(),
            target_triple: target_triple.clone(),
            workspace_root: ws.root().to_path_buf(),
            target_dir: target_dir.clone(),
            watched_files,
            watched_exists,
            hot_crates: hot_crates.clone(),
            cold_crates: cold_crates.clone(),
        };
        if opts.package.is_none()
            && let Some(manifest) = ws
                .current_opt()
                .map(|p| p.manifest_path())
                .or(Some(ws.root()))
        {
            let mut mh: u64 = 0xcbf29ce484222325;
            for &b in manifest.to_string_lossy().as_bytes() {
                mh ^= b as u64;
                mh = mh.wrapping_mul(0x100000001b3);
            }
            let default_pkg_file = target_dir
                .join("jit")
                .join(format!("default_pkg_{mh:016x}.txt"));
            let _ = std::fs::write(default_pkg_file, &target_pkg_name);
        }
        if cacheable && let Ok(bytes) = serde_json::to_vec(&entry) {
            let tmp_path = cache_path.with_extension(format!("json.tmp.{}", std::process::id()));
            if std::fs::write(&tmp_path, bytes).is_ok() {
                if std::fs::rename(&tmp_path, &cache_path).is_err() {
                    let _ = std::fs::remove_file(&tmp_path);
                }
            }
        }
        (rustc_path, target_triple, hot_crates, cold_crates)
    };

    let binary_or_test_target = Some(target_pkg_name);

    let cwd = std::env::current_dir().unwrap_or_else(|_| ws.root().to_path_buf());
    Ok(WorkspaceSnapshot {
        workspace_root: ws.root().to_path_buf(),
        cwd,
        target_dir,
        rustc_path,
        target_triple,
        hot_crates,
        cold_crates,
        changed_files: Vec::new(), // The daemon owns source discovery for both backends.
        binary_or_test_target,
        target_kind: opts.target_kind.clone(),
        args: opts.args.clone(),
        test_args: opts.test_args.clone(),
        env: collect_live_caller_env(ws.gctx())?,
        test_filter: opts.test_filter.clone(),
        precision_depgraph: opts.precision_depgraph,
        use_cranelift: opts.use_cranelift,
        features_key,
        jit_opt_level: opts.jit_opt_level.clone(),
    })
}

fn default_endpoint_for_workspace(workspace_root: &Path) -> String {
    let canonical =
        std::fs::canonicalize(workspace_root).unwrap_or_else(|_| workspace_root.to_path_buf());
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in canonical.to_string_lossy().as_bytes() {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    #[cfg(windows)]
    {
        format!(r"\\.\pipe\cargo-jit-{hash:016x}")
    }
    #[cfg(not(windows))]
    {
        let runtime_dir = std::env::var_os("XDG_RUNTIME_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let sock = runtime_dir.join(format!("cargo-jit-{hash:016x}.sock"));
        let sock_str = sock.to_string_lossy().into_owned();
        if sock_str.len() > 96 {
            format!("/tmp/cargo-jit-{hash:016x}.sock")
        } else {
            sock_str
        }
    }
}

fn resolve_daemon_bin() -> PathBuf {
    if let Ok(env_bin) = std::env::var("CARGO_JIT_DAEMON") {
        return PathBuf::from(env_bin);
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let exe_name = if cfg!(windows) {
            "jit-daemon.exe"
        } else {
            "jit-daemon"
        };
        let sibling = dir.join(exe_name);
        if sibling.exists() {
            return sibling;
        }
    }
    PathBuf::from(if cfg!(windows) {
        "jit-daemon.exe"
    } else {
        "jit-daemon"
    })
}

struct IpcStream {
    #[cfg(unix)]
    inner: std::os::unix::net::UnixStream,
    #[cfg(windows)]
    inner: std::fs::File,
}

impl Read for IpcStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.inner.read(buf)
    }
}

impl Write for IpcStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.inner.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

fn connect_raw(endpoint: &str) -> io::Result<IpcStream> {
    let stream = open_stream(endpoint)?;
    // Authenticate before sending any workspace data or inherited environment.
    #[cfg(any(target_os = "linux", target_os = "macos", windows))]
    if !compile::same_user(&stream) {
        return Err(io::Error::from(io::ErrorKind::PermissionDenied));
    }
    Ok(stream)
}

#[cfg(unix)]
fn open_stream(endpoint: &str) -> io::Result<IpcStream> {
    Ok(IpcStream {
        inner: std::os::unix::net::UnixStream::connect(endpoint)?,
    })
}

#[cfg(windows)]
fn open_stream(endpoint: &str) -> io::Result<IpcStream> {
    use std::os::windows::ffi::OsStrExt;
    const ERROR_PIPE_BUSY: i32 = 231;
    unsafe extern "system" {
        fn WaitNamedPipeW(name: *const u16, timeout_ms: u32) -> i32;
    }

    for attempt in 0..8 {
        match std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(endpoint)
        {
            Ok(inner) => return Ok(IpcStream { inner }),
            Err(err) if err.raw_os_error() == Some(ERROR_PIPE_BUSY) && attempt < 7 => {
                let wide: Vec<u16> = std::ffi::OsStr::new(endpoint)
                    .encode_wide()
                    .chain(std::iter::once(0))
                    .collect();
                unsafe {
                    WaitNamedPipeW(wide.as_ptr(), 250);
                }
            }
            Err(err) => return Err(err),
        }
    }
    let inner = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(endpoint)?;
    Ok(IpcStream { inner })
}

#[cfg(windows)]
fn spawn_detached(cmd: &mut Command) -> io::Result<std::process::Child> {
    use windows_sys::Win32::Foundation::{
        GetHandleInformation, HANDLE, HANDLE_FLAG_INHERIT, SetHandleInformation,
    };
    use windows_sys::Win32::System::Console::{
        GetStdHandle, STD_ERROR_HANDLE, STD_INPUT_HANDLE, STD_OUTPUT_HANDLE,
    };

    // An inherited capture pipe prevents the caller from seeing EOF until
    // the daemon exits. Serialize changes to these process-wide flags and
    // restore them on every exit path, including a failed CreateProcess.
    static SPAWN: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = SPAWN.lock().unwrap_or_else(|e| e.into_inner());
    struct Inherited(HANDLE);
    impl Drop for Inherited {
        fn drop(&mut self) {
            // SAFETY: this borrowed standard handle was inheritable on entry.
            unsafe {
                SetHandleInformation(self.0, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT);
            }
        }
    }
    let _restore = [STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE].map(|id| {
        let mut flags = 0;
        // SAFETY: no handle is closed. Invalid and redirected handles that
        // cannot be queried are left unchanged.
        unsafe {
            let handle = GetStdHandle(id);
            if GetHandleInformation(handle, &mut flags) != 0
                && flags & HANDLE_FLAG_INHERIT != 0
                && SetHandleInformation(handle, HANDLE_FLAG_INHERIT, 0) != 0
            {
                Some(Inherited(handle))
            } else {
                None
            }
        }
    });
    cmd.spawn()
}

fn connect_or_spawn(endpoint: &str, log_dir: &Path) -> CargoResult<IpcStream> {
    if let Ok(s) = connect_raw(endpoint) {
        return Ok(s);
    }
    // Concurrent first requests must not start competing daemons, truncate
    // each other's logs or unlink a socket that just started listening.
    std::fs::create_dir_all(log_dir)?;
    let startup = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(log_dir.join("startup.lock"))?;
    startup.lock()?;
    if let Ok(stream) = connect_raw(endpoint) {
        return Ok(stream);
    }
    let bin = resolve_daemon_bin();
    let log_path = log_dir.join("daemon.log");
    let stderr_cfg = std::fs::File::create(&log_path)
        .map(Stdio::from)
        .unwrap_or_else(|_| Stdio::null());

    let mut cmd = Command::new(&bin);
    // A bootstrap rustc_driver can require initial-exec TLS even when
    // dlopened. glibc reserves this space at process startup. Scope it to
    // the daemon and respect an explicit loader setting.
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        let mut tunables = std::env::var("GLIBC_TUNABLES").unwrap_or_default();
        if !tunables
            .split(':')
            .any(|s| s.starts_with("glibc.rtld.optional_static_tls="))
        {
            if !tunables.is_empty() {
                tunables.push(':');
            }
            tunables.push_str("glibc.rtld.optional_static_tls=65536");
            cmd.env("GLIBC_TUNABLES", tunables);
        }
    }
    cmd.arg("--endpoint")
        .arg(endpoint)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(stderr_cfg);

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const DETACHED_PROCESS: u32 = 0x0000_0008;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        cmd.creation_flags(DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP);
    }

    #[cfg(windows)]
    let spawned = spawn_detached(&mut cmd);
    #[cfg(not(windows))]
    let spawned = cmd.spawn();
    let mut child = spawned
        .map_err(|e| anyhow::anyhow!("failed to spawn jit-daemon ({}): {e}", bin.display()))?;

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut backoff_ms = 2u64;
    loop {
        if let Ok(s) = connect_raw(endpoint) {
            return Ok(s);
        }
        if let Ok(Some(status)) = child.try_wait() {
            let log_tail = std::fs::read_to_string(&log_path).unwrap_or_default();
            anyhow::bail!(
                "jit-daemon exited prematurely ({status}) at {endpoint} (log: {}):\n{}",
                log_path.display(),
                log_tail
            );
        }
        if Instant::now() >= deadline {
            let log_tail = std::fs::read_to_string(&log_path).unwrap_or_default();
            anyhow::bail!(
                "timed out waiting for jit-daemon at {endpoint} (log: {}):\n{}",
                log_path.display(),
                log_tail
            );
        }
        std::thread::sleep(Duration::from_millis(backoff_ms));
        backoff_ms = (backoff_ms * 2).min(25);
    }
}

fn write_frame<W: Write, T: Serialize>(writer: &mut W, value: &T) -> io::Result<()> {
    let mut payload = Vec::with_capacity(4096);
    payload.extend_from_slice(&[0; 4]);
    serde_json::to_writer(&mut payload, value)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let len = payload.len() - 4;
    if len > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "outgoing frame exceeds maximum allowed size",
        ));
    }
    payload[..4].copy_from_slice(&(len as u32).to_le_bytes());
    writer.write_all(&payload)?;
    writer.flush()
}

fn read_frame<R: Read, T: for<'de> Deserialize<'de>>(reader: &mut R) -> io::Result<Option<T>> {
    read_frame_into(reader, &mut Vec::new())
}

fn read_frame_into<R: Read, T: for<'de> Deserialize<'de>>(
    reader: &mut R,
    buf: &mut Vec<u8>,
) -> io::Result<Option<T>> {
    let mut len_buf = [0u8; 4];
    let count = loop {
        match reader.read(&mut len_buf) {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            result => break result?,
        }
    };
    if count == 0 {
        return Ok(None);
    }
    reader.read_exact(&mut len_buf[count..])?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("incoming frame length {len} exceeds maximum"),
        ));
    }
    buf.resize(len, 0);
    reader.read_exact(buf)?;
    let value =
        serde_json::from_slice(buf).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    Ok(Some(value))
}
