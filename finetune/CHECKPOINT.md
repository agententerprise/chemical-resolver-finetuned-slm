# REACH Fine-Tune — Checkpoint (Nov 26, 2026)

## Current state: BLOCKED on tokenizer bug

### Root cause
CAS/EC tokens were added to the **base model** tokenizer by direct file edit
(`tokenizer.json` vocab dict + `vocab.json` + `config.json`), NOT via `add_tokens()`.
This puts them in the lookup table but does NOT wire them into the BPE encoder.

Result: `encode('79-94-7')` → `[22, 24, 12, 24, 19, 12, 22]` (7 digit tokens)
but `convert_tokens_to_ids('79-94-7')` → `154397` (single ID).
The tokenizer is internally inconsistent.

### Verified on disk (Nov 26, 2026)

| Artifact | `encode('79-94-7')` | `added_tokens_encoder` CAS count | State |
|---|---|---|---|
| Instruct (`models/Qwen3-4B-Instruct-2507`) | `[151926]` single token | 2,683 | **healthy** |
| Base (`/media/avinash/WindowsSSD/llms/Qwen3-4B-Base`) | `[22,24,12,24,19,12,22]` 7 digits | 0 | **broken** |
| Merged (`models/reach-4b-lora-merged`) | `[22,24,12,24,19,12,22]` 7 digits | 0 | **broken** |

### Cascading failures
1. Training data (11,915 examples) max token ID = 99,149. Zero CAS tokens (≥151,936) appeared.
2. `trainable_token_indices` trained embedding rows for IDs 151,936+ that never fired.
3. Model still generates CAS numbers digit-by-digit. Smoke test: 0/25.
4. GGUF conversion fails: merged tokenizer `len=154,345` but max ID = 154,611 (> embedding dim).

### Why the instruct run was fine
Instruct tokens were added with `add_tokens()` (correct method) → encoder and vocab agree.
Base tokens were added by direct file edit (wrong method) → encoder and vocab diverge.

### Fix required
1. Rebuild base model tokenizer with `add_tokens()` (like the instruct one).
2. Retrain LoRA on `train_combined.jsonl` (11,915 examples) with `trainable_token_indices`.
3. Merge LoRA into base.
4. Convert to GGUF.
5. Smoke test.

### Key files
- Training script: `train.py`
- Merge script: `merge_lora.py`
- Training data: `data/train_combined.jsonl` (11,915 examples, messages format)
- Base model: `/media/avinash/WindowsSSD/llms/Qwen3-4B-Base/`
- Instruct model (healthy tokenizer reference): `models/Qwen3-4B-Instruct-2507/`
- LoRA checkpoint: `checkpoints/reach-4b-lora/`
- Merged model (broken tokenizer): `models/reach-4b-lora-merged/`

### Decision pending
User to confirm: rebuild tokenizer with `add_tokens()` + retrain, or convert as-is.
