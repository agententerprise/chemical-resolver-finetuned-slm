#!/usr/bin/env bash
# llm-inference: 3090 27B on port 8080
set -Eeuo pipefail

LLAMA="/home/avinash/Documents/Avi-Work/llamAmpere/build/bin/llama-server"
MODEL="/media/avinash/WindowsSSD/llms/ATX-Swift-1.5-Qwen3.8-27B-Uncensored-IQ4_XS-M.gguf"
LORA="/media/avinash/WindowsSSD/llms/Qwen3.8-27B-pi-lora-F16.gguf"
MMPROJ="/home/avinash/Documents/Avi-Work/models/mmproj-Qwen3.8-27B-Q8_0.gguf"
PORT=8080

# Wait for model storage
until [[ -f "$MODEL" ]]; do
    echo "[STARTUP] Waiting for model storage..."
    sleep 5
done

# Power limit (non-interactive: fails fast if no passwordless sudo)
sudo -n nvidia-smi -i 0 -pl 320 >/dev/null 2>&1 || echo "[WARN] Could not set GPU0 power limit (no passwordless sudo)"

echo "[GPU0] Starting Swift Qwen 3.8 27B on port $PORT..."

CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES=0 \
"$LLAMA" \
    --model "$MODEL" \
    --lora "$LORA" \
    --mmproj "$MMPROJ" \
    --sleep-idle-seconds -1 \
    -c 196608 \
    -ngl 99 \
    -fa on \
    -ctk q8_0 \
    -ctv turbo4 \
    --cache-ram 0 \
    --ctx-checkpoints 0 \
    --spec-draft-n-max 6 \
    -b 4096 \
    -ub 1024 \
    --parallel 1 \
    --temp 0.1 \
    --top-k 20 \
    --top-p 0.95 \
    --min-p 0.02 \
    --jinja \
    --reasoning off \
    --host 127.0.0.1 \
    --port "$PORT" &

PID=$!
echo "[GPU0] Server PID: $PID"

# Wait for readiness
for i in $(seq 1 120); do
    if curl -fsS --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
        echo "[READY] 27B ready on port $PORT"
        break
    fi
    if ! kill -0 "$PID" 2>/dev/null; then
        echo "[ERROR] Server process exited."
        exit 1
    fi
    sleep 2
done

# Desktop notification
USER_UID=$(id -u)
USER_RUNTIME="/run/user/$USER_UID"
USER_BUS="$USER_RUNTIME/bus"
(
    for attempt in $(seq 1 180); do
        if [[ -S "$USER_BUS" ]]; then
            if env XDG_RUNTIME_DIR="$USER_RUNTIME" \
                DBUS_SESSION_BUS_ADDRESS="unix:path=$USER_BUS" \
                /usr/bin/notify-send -a "LLM Inference" -u normal -t 10000 \
                "LLM Inference Ready" "Swift Qwen 3.8 27B on port $PORT"; then
                echo "[NOTIFY] Delivered"
                exit 0
            fi
        fi
        sleep 10
    done
    echo "[NOTIFY] Failed after 30 minutes"
) &

# Monitor
wait "$PID"
exit $?
