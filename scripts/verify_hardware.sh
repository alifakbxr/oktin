#!/usr/bin/env bash
set -euo pipefail

# Hardware acceptance harness for Oktin v0.1.2+
OUT_DIR="${1:-receipts}"
mkdir -p "$OUT_DIR"

HOST_TAG="$(uname -s | tr '[:upper:]' '[:lower:]')_$(uname -m)"
echo "=== Oktin Hardware Verification ($HOST_TAG) ==="

oktin zdr --check --json > "$OUT_DIR/${HOST_TAG}_zdr.json"
oktin monitor --once --json > "$OUT_DIR/${HOST_TAG}_monitor.json"
oktin parity --all-backends > "$OUT_DIR/${HOST_TAG}_parity.txt"
oktin schema > "$OUT_DIR/${HOST_TAG}_schema.json"

echo "Saved receipts to $OUT_DIR/"
