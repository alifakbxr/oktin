#!/usr/bin/env python3
"""Validate release metadata, README/docs version sync, local markdown links, and CLI coverage."""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def fail(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def check_metadata() -> dict:
    meta_path = ROOT / "release-metadata.json"
    if not meta_path.is_file():
        fail("missing release-metadata.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for key in ("version", "crate_version", "msrv", "binary_caps_bytes", "prebuilt_assets"):
        if key not in meta:
            fail(f"release-metadata.json missing key: {key}")
    ver = meta["version"]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    if ver not in readme:
        fail(f"README.md does not reference version {ver}")
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    if ver not in changelog:
        fail(f"CHANGELOG.md does not reference version {ver}")
    print(f"OK   metadata version sync ({ver})")
    return meta


def check_markdown_links() -> None:
    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    files = [ROOT / "README.md"] + sorted((ROOT / "docs").glob("*.md"))
    broken = []
    for md in files:
        text = md.read_text(encoding="utf-8")
        for target in link_re.findall(text):
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            rel = target.split("#", 1)[0].split("?", 1)[0]
            if not rel:
                continue
            resolved = (md.parent / rel).resolve()
            if not resolved.exists():
                broken.append(f"{md.relative_to(ROOT)} -> {target}")
    if broken:
        fail("broken local markdown links:\n  " + "\n  ".join(broken))
    print(f"OK   local markdown links ({len(files)} files checked)")


def check_cli_reference() -> None:
    help_rs = (ROOT / "crates/oktin-daemon/src/cli/help.rs").read_text(encoding="utf-8")
    cli_ref = (ROOT / "docs/CLI_REFERENCE.md").read_text(encoding="utf-8")
    # Extract primary command names from print_usage() lines.
    usage_section = help_rs.split("Available Commands:", 1)[1].split("Flags:", 1)[0]
    missing = []
    for line in usage_section.splitlines():
        line = line.strip().strip('"').strip("\\n\\").strip()
        if not line:
            continue
        cmd = line.split()[0]
        if cmd.isalpha() or "-" in cmd:
            if f"oktin {cmd}" not in cli_ref:
                missing.append(cmd)
    if missing:
        fail(f"docs/CLI_REFERENCE.md missing commands from help.rs: {missing}")
    print("OK   CLI_REFERENCE.md covers all top-level commands in help.rs")


def main() -> None:
    check_metadata()
    check_markdown_links()
    check_cli_reference()
    print("ALL DOCS SYNC CHECKS PASSED")


if __name__ == "__main__":
    main()
