# Chemical ID Resolver: Fine-Tuned SLM

A fine-tuned Qwen3 4B small language model (SLM) that resolves chemical names to EC/CAS identifiers in seconds. The first step in REACH compliance. Fully on-prem.

**Website:** [agententerprise.github.io](https://agententerprise.github.io)

## What it does

Given a chemical substance name, the model returns:
- **EC number** (European Community number)
- **CAS number** (Chemical Abstracts Service number)
- **Confidence score** (high / medium / low)

The model is a fine-tuned Qwen3 4B, trained on 7,450 substance-to-identifier mappings. It runs on llama.cpp, needs ~6GB GPU memory, and exposes an OpenAI-compatible API.

## Quick start

### Prerequisites
- NVIDIA GPU with 6GB+ VRAM (tested on RTX 3090)
- [llama.cpp](https://github.com/ggml-org/llama.cpp) with `llama-server`
- The GGUF model file (see [Model](#model) section)

### Start the server

```bash
llama-server \
  -m reach-4b-lora-merged-q4_k_m.gguf \
  -ngl 99 \
  -c 16000 \
  -p 8084
```

### Query the model

```bash
curl http://localhost:8084/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "reach-4b",
    "messages": [
      {
        "role": "user",
        "content": "Identify this substance: Ammonium selenite"
      }
    ],
    "max_tokens": 100
  }'
```

Expected response:
```json
{
  "ec_no": "231-983-6",
  "cas_no": "7783-19-9",
  "confidence": "high"
}
```

## Model

| Quantization | Size | Accuracy (smoke test) |
|---|---|---|
| F16 | 8.06 GB | 22/25 (88%) |
| Q8_0 | 4.08 GB | 22/25 (88%) |
| Q4_K_M | 2.38 GB | 21/25 (84%) |

The Q4_K_M quantization is the recommended default — 70% smaller than F16 with minimal accuracy loss.

Model files are available as [GitHub Releases](https://github.com/agententerprise/reach-compliance-ai-assistant/releases).

## Training

The model was fine-tuned from Qwen3-4B-Instruct-2507 using LoRA (rank 128) on 7,450 substance name → EC/CAS mappings.

Key training details:
- **Base model:** Qwen3-4B-Instruct-2507
- **Method:** LoRA (rank 128, alpha 256)
- **Training pairs:** 7,450
- **Epochs:** ~10
- **Final loss:** 0.2079
- **GPU:** NVIDIA RTX 3090 (24GB)

Training scripts and data generation pipelines are in `finetune/`.

### Data

Training data was generated from ECHA open data (SVHC Candidate List, Annex XIV, Annex XVII). The `finetune/generate_data.py` script creates the base mappings, and `generate_variants.py` / `generate_negatives.py` add name variants and negative examples.

## Project structure

```
├── src/reach/          # Python package (check, scan modules)
├── finetune/           # Training scripts, data generation, model conversion
│   ├── train.py        # LoRA fine-tuning script
│   ├── merge_lora.py   # Merge LoRA adapter into base model
│   ├── smoke_test.py   # Accuracy evaluation
│   ├── generate_data.py
│   ├── generate_variants.py
│   ├── generate_negatives.py
│   └── start-llm-inference.sh  # Systemd service script
├── data/               # ECHA regulatory data (SQLite)
├── eval/               # Evaluation scripts
├── tests/              # Unit tests
└── docs/               # Documentation
```

## Systemd service

For production use, the model server runs as a systemd service:

```bash
sudo cp finetune/llm-inference.service /etc/systemd/system/
sudo systemctl enable llm-inference
sudo systemctl start llm-inference
```

The service starts `llama-server` on port 8084 with GPU offloading.

## Limitations

- The model only knows substances in its training set (7,450 mappings). Unknown substances return low confidence or abstain.
- Some chemical names are ambiguous (e.g., "Tin alloy" can refer to multiple compounds). The model returns the most common match.
- This is a first-pass identifier, not a replacement for regulatory expert review.

## License

[TODO]
