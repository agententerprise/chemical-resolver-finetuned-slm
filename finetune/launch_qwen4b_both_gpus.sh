#!/bin/bash
# Launch Qwen 4B on both GPUs
# GPU 1 (1660): Port 8081 - Observational memory (slow)
# GPU 0 (3090): Port 8082 - REACH inference/monitoring (fast)

set -e

echo "=== Launching Qwen 4B on GPU 1 (1660) - Port 8081 ==="
echo "This instance will handle blackhole observational memory tasks"
echo "Starting llama-server on port 8081..."

# GPU 1 (1660) - Qwen 4B for observational memory (same params as original llm-servers)
CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES=1 \
/home/avinash/Documents/Avi-Work/llama.cpp/build/bin/llama-server \
    --model /media/avinash/WindowsSSD/llms/Qwen3.5-4B-Q4_K_M.gguf \
    --sleep-idle-seconds -1 \
    -c 98304 \
    -ngl 99 \
    -fa on \
    -b 2048 \
    --threads 10 \
    --threads-batch 16 \
    --cache-type-k q8_0 \
    --cache-type-v q8_0 \
    --cache-ram 0 \
    --temp 0.2 \
    --top-k 20 \
    --top-p 0.95 \
    --presence-penalty 1.0 \
    --parallel 1 \
    --jinja \
    --host 127.0.0.1 \
    --port 8081 &

GPU1_PID=$!
echo "GPU 1 (1660) Qwen 4B started with PID: $GPU1_PID"

echo ""
echo "=== Launching Qwen 4B on GPU 0 (3090) - Port 8082 ==="
echo "This instance will handle REACH inference and monitoring"
echo "Starting llama-server on port 8082..."

# GPU 0 (3090) - Qwen 4B for REACH inference (using 27B parameters)
CUDA_VISIBLE_DEVICES=0 /home/avinash/Documents/Avi-Work/llamAmpere/build/bin/llama-server \
    --model /media/avinash/WindowsSSD/llms/Qwen3.5-4B-Q4_K_M.gguf \
    --sleep-idle-seconds -1 \
    -c 153600 \
    -ngl 99 \
    -fa on \
    -ctk q8_0 \
    -ctv turbo4 \
    --cache-ram 0 \
    --ctx-checkpoints 0 \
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
    --port 8082 &

GPU0_PID=$!
echo "GPU 0 (3090) Qwen 4B started with PID: $GPU0_PID"

echo ""
echo "=== Both Qwen 4B instances launched ==="
echo "GPU 1 (1660) - Port 8081: PID $GPU1_PID (observational memory)"
echo "GPU 0 (3090) - Port 8082: PID $GPU0_PID (REACH inference)"
echo ""
echo "Next steps:"
echo "  1. Wait for both servers to be ready"
echo "  2. Use Qwen 4B on port 8082 to ingest REACH model"
echo "  3. Launch REACH model on port 8083"
echo ""
echo "To stop both servers:"
echo "  kill $GPU1_PID $GPU0_PID"
