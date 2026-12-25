use super::parse_flag_value;
use oktin_hw::governor::{read_psi_memory, sample_live_plan, GovernorMode};
use oktin_hw::HardwareProfile;
use oktin_ipc::{default_socket_path, IpcClient};

pub fn cmd_metrics(args: &[String]) {
    let format = parse_flag_value(args, "--format").unwrap_or_else(|| "prometheus".to_string());
    let profile = HardwareProfile::detect();
    let psi = read_psi_memory();
    let plan = sample_live_plan(GovernorMode::Auto, profile.memory.total_mb);
    let daemon_up = if IpcClient::connect_at(default_socket_path()).is_ok() {
        1
    } else {
        0
    };

    if format.eq_ignore_ascii_case("json") {
        println!(
            "{{\"oktin_daemon_up\":{},\"oktin_ram_total_mb\":{},\"oktin_ram_available_mb\":{},\"oktin_psi_memory_some\":{:.2},\"oktin_trim_level\":{}}}",
            daemon_up,
            profile.memory.total_mb,
            profile.memory.available_mb,
            psi.some_avg10,
            plan.trim_level.as_u8()
        );
        return;
    }

    println!("# HELP oktin_daemon_up Whether the local Oktin daemon socket is reachable.");
    println!("# TYPE oktin_daemon_up gauge");
    println!("oktin_daemon_up {daemon_up}");
    println!("# HELP oktin_ram_available_mb Available host RAM in MiB.");
    println!("# TYPE oktin_ram_available_mb gauge");
    println!("oktin_ram_available_mb {}", profile.memory.available_mb);
    println!("# HELP oktin_psi_memory_some Linux PSI memory some_avg10 percentage.");
    println!("# TYPE oktin_psi_memory_some gauge");
    println!("oktin_psi_memory_some {:.2}", psi.some_avg10);
    println!("# HELP oktin_trim_level Current Adaptive Governor trim level (0-4).");
    println!("# TYPE oktin_trim_level gauge");
    println!("oktin_trim_level {}", plan.trim_level.as_u8());
}
