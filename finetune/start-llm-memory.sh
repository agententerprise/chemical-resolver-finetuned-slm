#!/usr/bin/env bash
# llm-memory: 1660 Qwen 4B MTP on port 8081
set -Eeuo pipefail

LLAMA="/home/avinash/Documents/Avi-Work/llama.cpp/build/bin/llama-server"
MODEL="/media/avinash/WindowsSSD/llms/Qwen3.5-4B-MTP-Q4_K_M.gguf"
PORT=8081

# Wait for model storage
until [[ -f "$MODEL" ]]; do
    echo "[STARTUP] Waiting for model storage..."
    sleep 5
done

echo "[GPU1] Starting Qwen 3.5 4B MTP on port $PORT..."

CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES=1 \
"$LLAMA" \
    --model "$MODEL" \
    --spec-type draft-mtp \
    --spec-draft-n-max 4 \
    --sleep-idle-seconds -1 \
    -c 65536 \
    -ngl 99 \
    -fa on \
    -ctk q8_0 \
    -ctv q8_0 \
    --kv-unified \
    -b 2048 \
    --threads 10 \
    --threads-batch 16 \
    --cache-ram 0 \
    --temp 0.2 \
    --top-k 20 \
    --top-p 0.95 \
    --presence-penalty 1.0 \
    --parallel 1 \
    --jinja \
    --host 127.0.0.1 \
    --port "$PORT" &

PID=$!
echo "[GPU1] Server PID: $PID"

# Wait for readiness
for i in $(seq 1 60); do
    if curl -fsS --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
        echo "[READY] Qwen 4B MTP ready on port $PORT"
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
                /usr/bin/notify-send -a "LLM Memory" -u normal -t 10000 \
                "LLM Memory Ready" "Qwen 3.5 4B MTP on port $PORT"; then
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
