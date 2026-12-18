//! Linux ROCm startup settings that must precede the first HIP call.

use std::{env, fs, io, os::unix::process::CommandExt, process::Command};

use crate::Commands;

fn uses_rocm(command: &Commands, selector: Option<&str>) -> bool {
    fn rocm(s: &str) -> bool {
        let s = s.trim();
        s.split_once(':')
            .map_or(s, |(backend, _)| backend)
            .eq_ignore_ascii_case("rocm")
    }
    match command {
        // The UI can select a device after startup. Enumeration also opens HIP.
        Commands::Serve(_) | Commands::Devices(_) => true,
        #[cfg(feature = "remote-server")]
        Commands::RemoteServer(args) => {
            if args.devices.is_empty() {
                selector.is_some_and(rocm)
            } else {
                args.devices.iter().any(|s| rocm(s))
            }
        }
        Commands::Train(_) | Commands::Eval(_) | Commands::Generate(_) | Commands::Export(_) => {
            selector.is_some_and(rocm)
        }
        _ => false,
    }
}

fn limited_sdma(nodes: &[String]) -> bool {
    // HSA_ENABLE_SDMA applies to every GPU in the process. Leave mixed
    // systems and incomplete topology information alone.
    let mut gpus = nodes
        .iter()
        .filter(|p| !p.lines().any(|l| l == "simd_count 0"));
    let Some(properties) = gpus.next() else {
        return false;
    };
    gpus.next().is_none()
        && [
            "gfx_target_version 100306",
            "local_mem_size 0",
            "num_sdma_engines 1",
            "num_sdma_queues_per_engine 2",
        ]
        .iter()
        .all(|&field| properties.lines().any(|line| line == field))
}

pub(super) fn configure_copies(command: &Commands, selector: Option<&str>) -> io::Result<()> {
    if env::var_os("HSA_ENABLE_SDMA").is_some() || !uses_rocm(command, selector) {
        return Ok(());
    }
    let Ok(nodes) = fs::read_dir("/sys/class/kfd/kfd/topology/nodes") else {
        return Ok(());
    };
    let properties = nodes
        .map(|node| fs::read_to_string(node?.path().join("properties")))
        .collect::<io::Result<Vec<_>>>();
    if !properties.is_ok_and(|p| limited_sdma(&p)) {
        return Ok(());
    }

    // Each HIP process otherwise reserves one of the APU's two SDMA queues.
    // Use compute copies. Re-exec once with the same PID and arguments so
    // HSA sees the setting at initialization without unsafe env mutation.
    let mut args = env::args_os();
    let mut process = Command::new("/proc/self/exe");
    if let Some(name) = args.next() {
        process.arg0(name);
    }
    Err(process.args(args).env("HSA_ENABLE_SDMA", "0").exec())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn only_configure_commands_that_can_open_hip() {
        let eval = crate::Cli::parse_from(["noctambulo", "eval"]).command;
        assert!(uses_rocm(&eval, Some(" ROCm:0 ")));
        assert!(uses_rocm(&eval, Some("rocm")));
        assert!(!uses_rocm(&eval, Some("vulkan:discrete(0)")));
        assert!(!uses_rocm(&eval, Some("flex")));
        assert!(!uses_rocm(&eval, None));
        assert!(!uses_rocm(&Commands::Stats, Some("rocm:0")));
        let devices = crate::Cli::parse_from(["noctambulo", "devices"]).command;
        assert!(uses_rocm(&devices, None));
    }

    #[test]
    fn only_a_single_two_queue_gfx1036_apu_uses_compute_copies() {
        let cpu = "simd_count 0".to_string();
        let apu = "simd_count 4\ngfx_target_version 100306\nlocal_mem_size 0\n\
                   num_sdma_engines 1\nnum_sdma_queues_per_engine 2\n"
            .to_string();
        assert!(limited_sdma(&[cpu.clone(), apu.clone()]));
        assert!(!limited_sdma(&[cpu]));
        assert!(!limited_sdma(&[apu.clone(), "simd_count 32".into()]));
        assert!(!limited_sdma(&[apu.replace("100306", "110000")]));
        assert!(!limited_sdma(
            &[apu.replace("per_engine 2", "per_engine 8")]
        ));
        assert!(!limited_sdma(&[apu.replace("local_mem_size 0", "")]));
    }
}
