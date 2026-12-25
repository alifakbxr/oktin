# Zero Data Retention (ZDR) Policy

Oktin is **Zero Data Retention by default** (`ZdrMode::Strict`). Users must explicitly opt in to persistence features rather than opting out.

## Modes (`oktin_protocol::ZdrMode`)

| Behavior | `strict` (Default) | `ephemeral` | `standard` (Opt-In) |
| :--- | :--- | :--- | :--- |
| `.kv` disk spill (`ColdNvme`) | Hard-blocked | Hard-blocked | Opt-in (`--allow-kv-spill`) |
| `runs.jsonl` telemetry | OFF | OFF | Opt-in (`--allow-runs-log`, `0600`) |
| Cross-request prefix cache | OFF | OFF | Opt-in (`--allow-prefix-cache`) |
| Prompt/token logging | Banned | Banned | Banned |
| Host buffer wipe (`zeroize_*`) | ON | ON + `mlock` hint | Best-effort |
| Outbound network (`OKTIN_OFFLINE=1`) | Blocked | Blocked | Blocked |

## Verification

```bash
oktin zdr --check --json
oktin zdr --purge
cargo test -p oktin-engine --test zdr_canary
```

## Honest Residual Risks

Userspace software cannot protect against OS swap/hibernation without `mlock`, physical cold-boot attacks, hypervisor RAM inspection, or external clients/gateways that choose to log prompts on their own side.
