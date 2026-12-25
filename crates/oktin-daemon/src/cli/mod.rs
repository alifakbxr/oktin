pub mod bench;
pub mod cache;
pub mod doctor;
pub mod health;
pub mod help;
pub mod launch;
pub mod metrics;
pub mod models;
pub mod monitor;
pub mod parity;
pub mod runs;
pub mod schema;
pub mod zdr;

pub fn parse_flag_value(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}
