use super::parse_flag_value;
use oktin_ipc::{default_socket_path, IpcClient};
use std::path::PathBuf;
use std::process;
use std::thread;
use std::time::{Duration, Instant};

pub fn cmd_health(args: &[String]) {
    let as_json = args.iter().any(|a| a == "--json");
    let wait = args.iter().any(|a| a == "--wait");
    let timeout_s: u64 = parse_flag_value(args, "--timeout")
        .and_then(|s| s.parse().ok())
        .unwrap_or(10);
    let socket = parse_flag_value(args, "--socket")
        .map(PathBuf::from)
        .unwrap_or_else(default_socket_path);

    let deadline = Instant::now() + Duration::from_secs(timeout_s);
    let ready = loop {
        if IpcClient::connect_at(&socket).is_ok() {
            break true;
        }
        if !wait || Instant::now() >= deadline {
            break false;
        }
        thread::sleep(Duration::from_millis(50));
    };

    if as_json {
        println!(
            "{{\"ready\":{},\"socket\":\"{}\"}}",
            ready,
            socket.display()
        );
    } else if ready {
        println!("ready ({})", socket.display());
    } else {
        println!("not ready ({})", socket.display());
    }

    if !ready {
        process::exit(1);
    }
}
