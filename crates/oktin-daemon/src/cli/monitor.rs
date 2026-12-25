use super::parse_flag_value;
use oktin_hw::governor::{read_psi_memory, sample_live_plan, GovernorMode};
use oktin_hw::HardwareProfile;
use oktin_ipc::{default_socket_path, IpcClient};
use std::thread;
use std::time::Duration;

pub fn cmd_monitor(args: &[String]) {
    let as_json = args.iter().any(|a| a == "--json");
    let once = args.iter().any(|a| a == "--once") || !args.iter().any(|a| a == "--interval");
    let interval_ms: u64 = parse_flag_value(args, "--interval")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1000)
        .max(100);

    loop {
        let profile = HardwareProfile::detect();
        let psi = read_psi_memory();
        let plan = sample_live_plan(GovernorMode::Auto, profile.memory.total_mb);
        let daemon_online = IpcClient::connect_at(default_socket_path()).is_ok();
        let temp_str = match plan.thermal_c {
            Some(t) => format!("{t:.1}"),
            None => "null".to_string(),
        };

        if as_json {
            println!(
                "{{\"daemon_online\":{},\"ram_total_mb\":{},\"ram_avail_mb\":{},\"hot_budget_mb\":{},\"psi_mem_some\":{:.2},\"thermal_c\":{},\"trim_level\":{},\"kv_recommended\":\"{}\"}}",
                daemon_online,
                profile.memory.total_mb,
                profile.memory.available_mb,
                profile.budget.hot_ram_budget_mb,
                psi.some_avg10,
                temp_str,
                plan.trim_level.as_u8(),
                plan.recommended_kv_quant
            );
        } else {
            println!(
                "daemon={} ram={}/{}MB budget={}MB psi={:.2} temp={}C trim=L{} kv={}",
                if daemon_online { "up" } else { "down" },
                profile.memory.available_mb,
                profile.memory.total_mb,
                profile.budget.hot_ram_budget_mb,
                psi.some_avg10,
                temp_str,
                plan.trim_level.as_u8(),
                plan.recommended_kv_quant
            );
        }

        if once {
            break;
        }
        thread::sleep(Duration::from_millis(interval_ms));
    }
}
