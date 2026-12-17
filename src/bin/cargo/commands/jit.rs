use std::ffi::OsString;

use cargo::ops::cargo_jit::{DaemonAction, JitOptions, manage_daemon, run_jit, try_run_jit_fast};

use crate::command_prelude::*;

pub fn cli() -> Command {
    subcommand("jit")
        .about("Check, build, run or test workspace code via cargo-jit")
        .subcommand(super::check::cli())
        .subcommand(super::build::cli())
        .subcommand_required(true)
        .arg_required_else_help(true)
        .subcommand(
            subcommand("run")
                .about("Compile and execute a binary target via cargo-jit")
                .arg(
                    Arg::new("args")
                        .value_name("ARGS")
                        .help("Arguments for the JIT-executed binary")
                        .value_parser(value_parser!(OsString))
                        .num_args(0..)
                        .trailing_var_arg(true),
                )
                .arg(
                    Arg::new("cranelift")
                        .long("cranelift")
                        .action(ArgAction::SetTrue)
                        .hide(true)
                        .help("Use rustc_codegen_cranelift backend (default)"),
                )
                .arg(
                    Arg::new("llvm")
                        .long("llvm")
                        .action(ArgAction::SetTrue)
                        .help("Use LLVM subprocess fallback instead of resident Cranelift JIT"),
                )
                .arg(
                    Arg::new("jit-opt")
                        .long("jit-opt")
                        .value_name("LEVEL")
                        .help(
                            "JIT optimization level: 0|none (default), 1|2|speed, s|speed_and_size",
                        ),
                )
                .arg_features()
                .arg_package("Package with the target to run")
                .arg_targets_bin_example(
                    "Name of the bin target to run",
                    "Name of the example target to run",
                )
                .arg_target_triple("Build for the target triple")
                .arg_manifest_path(),
        )
        .subcommand(
            subcommand("test")
                .about("Run tests via cargo-jit")
                .arg(
                    Arg::new("args")
                        .value_name("TESTNAME")
                        .help("Optional test filter and test harness arguments (after --)")
                        .value_parser(value_parser!(OsString))
                        .num_args(0..)
                        .trailing_var_arg(true),
                )
                .arg(
                    Arg::new("changed-tests")
                        .long("changed-tests")
                        .conflicts_with("all-tests")
                        .action(ArgAction::SetTrue)
                        .help("Only rerun tests affected by compiler-visible changes (experimental, misses runtime inputs)"),
                )
                .arg(
                    Arg::new("all-tests")
                        .long("all-tests")
                        .action(ArgAction::SetTrue)
                        .help("Run all selected tests (default)"),
                )
                .arg(
                    Arg::new("cranelift")
                        .long("cranelift")
                        .action(ArgAction::SetTrue)
                        .hide(true)
                        .help("Use rustc_codegen_cranelift backend (default)"),
                )
                .arg(
                    Arg::new("llvm")
                        .long("llvm")
                        .action(ArgAction::SetTrue)
                        .help("Use LLVM subprocess fallback instead of resident Cranelift JIT"),
                )
                .arg(
                    Arg::new("jit-opt")
                        .long("jit-opt")
                        .value_name("LEVEL")
                        .help(
                            "JIT optimization level: 0|none (default), 1|2|speed, s|speed_and_size",
                        ),
                )
                .arg(
                    Arg::new("lib")
                        .long("lib")
                        .action(ArgAction::SetTrue)
                        .help("Test only this package's library"),
                )
                .arg(
                    Arg::new("bin")
                        .long("bin")
                        .value_name("NAME")
                        .help("Test only the specified binary"),
                )
                .arg(
                    Arg::new("test")
                        .long("test")
                        .value_name("NAME")
                        .help("Test only the specified integration test target"),
                )
                .arg(
                    Arg::new("example")
                        .long("example")
                        .value_name("NAME")
                        .help("Test only the specified example"),
                )
                .arg_features()
                .arg_package("Package to test")
                .arg_target_triple("Build for the target triple")
                .arg_manifest_path(),
        )
        .subcommand(
            subcommand("status")
                .about("Query the resident jit-daemon status for this workspace")
                .arg_manifest_path(),
        )
        .subcommand(
            subcommand("daemon")
                .about("Manage the resident jit-daemon process")
                .arg(
                    Arg::new("action")
                        .value_name("ACTION")
                        .value_parser(["start", "stop", "restart", "status"])
                        .default_value("status"),
                )
                .arg_manifest_path(),
        )
}

pub fn exec(gctx: &mut GlobalContext, args: &ArgMatches) -> CliResult {
    match args.subcommand() {
        Some(("check", args)) => return super::check::exec_impl(gctx, args, true),
        Some(("build", args)) => return super::build::exec_impl(gctx, args, true),
        Some(("run", sub_args)) => {
            let pass_args = sub_args
                .get_many::<OsString>("args")
                .map(|vals| vals.map(|v| v.to_string_lossy().into_owned()).collect())
                .unwrap_or_default();
            let package = sub_args.get_one::<String>("package").cloned();
            let bin = sub_args
                .get_many::<String>("bin")
                .and_then(|mut it| it.next().cloned());
            let example = sub_args
                .get_many::<String>("example")
                .and_then(|mut it| it.next().cloned());
            let target = sub_args.targets()?.into_iter().next();
            let use_cranelift = !sub_args.flag("llvm");
            let jit_opt_level = sub_args.get_one::<String>("jit-opt").cloned().or_else(|| {
                std::env::var("CARGO_JIT_OPT_LEVEL")
                    .ok()
                    .filter(|s| !s.is_empty())
            });
            let cli_features = sub_args.cli_features()?;
            let (target_kind, target_name) = if let Some(ex) = example {
                (Some("example".to_string()), Some(ex))
            } else if let Some(b) = bin {
                (Some("bin".to_string()), Some(b))
            } else {
                (None, None)
            };
            let opts = JitOptions {
                is_test: false,
                package,
                bin: target_name,
                target_kind,
                target,
                args: pass_args,
                test_args: Vec::new(),
                test_filter: None,
                precision_depgraph: false,
                use_cranelift,
                jit_opt_level,
                features: cli_features,
            };
            let manifest_path = sub_args.root_manifest(gctx)?;
            if try_run_jit_fast(gctx, &manifest_path, &opts)?.is_none() {
                let ws = sub_args.workspace(gctx)?;
                run_jit(&ws, &opts)?;
            }
        }
        Some(("test", sub_args)) => {
            let raw_args: Vec<String> = sub_args
                .get_many::<OsString>("args")
                .map(|vals| vals.map(|v| v.to_string_lossy().into_owned()).collect())
                .unwrap_or_default();
            let mut filter: Option<String> = None;
            let mut test_args: Vec<String> = Vec::new();
            let mut expect_value = false;
            for a in raw_args {
                if a == "--" {
                    expect_value = false;
                    continue;
                }
                if expect_value {
                    test_args.push(a);
                    expect_value = false;
                    continue;
                }
                if matches!(
                    a.as_str(),
                    "--test-threads" | "--format" | "--color" | "--logfile" | "--skip" | "-Z"
                ) {
                    test_args.push(a);
                    expect_value = true;
                    continue;
                }
                if filter.is_none() && !a.starts_with('-') {
                    filter = Some(a);
                } else {
                    test_args.push(a);
                }
            }
            let precision_depgraph = sub_args.flag("changed-tests");
            let package = sub_args.get_one::<String>("package").cloned();
            let target = sub_args.targets()?.into_iter().next();
            let use_cranelift = !sub_args.flag("llvm");
            let jit_opt_level = sub_args.get_one::<String>("jit-opt").cloned().or_else(|| {
                std::env::var("CARGO_JIT_OPT_LEVEL")
                    .ok()
                    .filter(|s| !s.is_empty())
            });
            let cli_features = sub_args.cli_features()?;
            let (target_kind, target_name) = if sub_args.flag("lib") {
                (Some("lib".to_string()), None)
            } else if let Some(t) = sub_args.get_one::<String>("test").cloned() {
                (Some("test".to_string()), Some(t))
            } else if let Some(b) = sub_args.get_one::<String>("bin").cloned() {
                (Some("bin".to_string()), Some(b))
            } else if let Some(ex) = sub_args.get_one::<String>("example").cloned() {
                (Some("example".to_string()), Some(ex))
            } else {
                (None, None)
            };
            let opts = JitOptions {
                is_test: true,
                package,
                bin: target_name,
                target_kind,
                target,
                args: Vec::new(),
                test_args,
                test_filter: filter,
                precision_depgraph,
                use_cranelift,
                jit_opt_level,
                features: cli_features,
            };
            let manifest_path = sub_args.root_manifest(gctx)?;
            if try_run_jit_fast(gctx, &manifest_path, &opts)?.is_none() {
                let ws = sub_args.workspace(gctx)?;
                run_jit(&ws, &opts)?;
            }
        }
        Some(("status", sub_args)) => {
            let ws = sub_args.workspace(gctx)?;
            manage_daemon(&ws, DaemonAction::Status)?;
        }
        Some(("daemon", sub_args)) => {
            let ws = sub_args.workspace(gctx)?;
            let action = match sub_args
                .get_one::<String>("action")
                .map(String::as_str)
                .unwrap_or("status")
            {
                "start" => DaemonAction::Start,
                "stop" => DaemonAction::Stop,
                "restart" => DaemonAction::Restart,
                _ => DaemonAction::Status,
            };
            manage_daemon(&ws, action)?;
        }
        _ => unreachable!("subcommand_required(true)"),
    }
    Ok(())
}
