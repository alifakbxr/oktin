#!/usr/bin/env bash
# Runs the competitor side (Ollama + llama-server) of the CPU / GPU / Hybrid head-to-head.
# Same GGUF blob for both, ctx 2048, greedy, 6 threads (= physical cores of the test CPU).
set -euo pipefail
cd "$(dirname "$0")/../.."

OLLAMA_MODEL="${OLLAMA_MODEL:-qwen2.5-coder:1.5b}"
GGUF="${GGUF:-$HOME/.ollama/models/blobs/sha256-29d8c98fa6b098e200069bfb88b9508dc3e85586d20cba59f8dda9a808165104}"
THREADS="${THREADS:-6}"
HYBRID_GPU_LAYERS="${HYBRID_GPU_LAYERS:-18}"
RUNS="${RUNS:-3}"
OUT="${OUT:-docs/benchmarks/h2h_raw.csv}"
PY=benches/h2h/run_h2h.py

vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1; }

run_llama() { # $1=device $2=ngl
  local port=8081
  llama-server -m "$GGUF" -c 2048 -ngl "$2" -t "$THREADS" --port "$port" --host 127.0.0.1 \
    >/tmp/llama-h2h.log 2>&1 &
  local pid=$!
  for _ in $(seq 1 60); do curl -sf "http://127.0.0.1:$port/health" >/dev/null && break; sleep 1; done
  python3 "$PY" --engine llama --url "http://127.0.0.1:$port" --label "llama-server-$1" \
    --device "$1" --quant Q4_K_M --runs "$RUNS" --vram "$(vram)" --out "$OUT"
  kill "$pid"; wait "$pid" 2>/dev/null || true
  sleep 2
}

run_ollama() { # $1=device $2=num_gpu
  python3 "$PY" --engine ollama --url http://127.0.0.1:11434 --model "$OLLAMA_MODEL" \
    --label "ollama-$1" --device "$1" --quant Q4_K_M --num-gpu "$2" --threads "$THREADS" \
    --runs "$RUNS" --vram "" --out "$OUT"
  curl -s http://127.0.0.1:11434/api/generate -d "{\"model\":\"$OLLAMA_MODEL\",\"keep_alive\":0}" >/dev/null || true
  sleep 3
}

for dev in ${DEVICES:-cpu gpu hybrid}; do
  case "$dev" in
    cpu)    run_llama cpu 0;    run_ollama cpu 0 ;;
    gpu)    run_llama gpu 99;   run_ollama gpu 99 ;;
    hybrid) run_llama hybrid "$HYBRID_GPU_LAYERS"; run_ollama hybrid "$HYBRID_GPU_LAYERS" ;;
  esac
done
echo "idle VRAM: $(vram) MiB"
