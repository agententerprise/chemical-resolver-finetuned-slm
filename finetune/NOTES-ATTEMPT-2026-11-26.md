# REACH Fine-Tuning Attempt — 2026-11-26

## Result

**Smoke test: 2/25 correct (8.0%)**

The model produces single-token CAS/EC IDs (tokenizer works), but the IDs are wrong for 23 of 25 substances. It defaults to a small set of frequently-occurring but incorrect IDs across unrelated substances.

## What was done

1. **Base model**: Qwen3-4B-Base (not Instruct) — chosen because base models memorize better for lookup tasks.
2. **Tokenizer fix**: Added 2,676 CAS/EC numbers as single tokens via `add_tokens()` to the base model tokenizer at `/media/avinash/WindowsSSD/llms/Qwen3-4B-Base/`. New tokens start at ID 151,669. Total vocab: 154,345.
3. **Trainable token indices**: `trainable_token_indices` set to the 2,676 new CAS/EC token IDs so their embeddings are trained during LoRA.
4. **Training data**: `data/train_combined.jsonl` — 11,915 examples.
5. **LoRA config**: r=16, alpha=32, 3 epochs, batch size 2, seq-len 512, lr 2e-4, bf16, Unsloth.
6. **Final loss**: ~0.53 (converged by step ~300, flat through epoch 3).
7. **Merge**: LoRA merged into Qwen3-4B-Base, saved to `models/reach-4b-lora-merged/`.
8. **GGUF conversion**: F16 (8.06G) and Q4_K_M (2.4G) exported successfully.
9. **Inference**: Q4_K_M running on port 8082 (GPU 0, 3090), context 8192.

## Why the smoke test failed

### The three-run failure chain

| Run | Date | Model | Tokenizer | Data | Score |
|---|---|---|---|---|---|
| 1 | Nov 24 | Qwen3-4B-Instruct-2507 | `add_tokens()` (correct) | `train.jsonl` (375 examples) | 4/25 (16%) |
| 2 | Nov 26 (first) | Qwen3-4B-Base | Direct file edit (broken) | `train_combined.jsonl` (11,915) | 0/25 (0%) |
| 3 | Nov 26 (this) | Qwen3-4B-Base | `add_tokens()` (fixed) | `train_combined.jsonl` (11,915) | 2/25 (8%) |

Run 1 had the right tokenizer but too little data. Run 2 had the right data but a broken tokenizer. Run 3 fixed both, but the data itself is contradictory.

### Was switching from Instruct to Base futile?

No. The switch was the right call:

1. **Base models memorize better** than instruct models for lookup tasks. Instruct models add an instruction-following layer that works against pure memorization.
2. **The Instruct model had the same data problem.** Run 1 scored 4/25 — the 4 correct answers were likely lucky matches, not reliable memorization. The data contradiction problem existed in both runs.
3. **The loss trajectory confirms the base model learned.** Step 1 loss 15.18 (pretrained, not random) → final ~0.53. The model converged properly.

The switch to Base was one of three necessary fixes. The other two were: (1) fix the tokenizer (done in this run), and (2) clean the data (not yet done).

### Root cause: model underfitting, not data corruption

**Data quality check (Nov 26, 2026):**

| Check | Result |
|---|---|
| Raw PubChem synonyms | 2,116 names, 11 (0.5%) with multiple CAS — clean |
| `train_combined.jsonl` | 4,931 unique names, **zero** exact duplicates |
| Smoke test vs training data | Only **3/25** names have mismatched CAS/EC |
| Name variants (substrings) | 2,697 conflicts (e.g., "lead" vs "lead acetate") — real issue but not the main cause |

**The 3 mismatches:**
1. "Tin alloy" — smoke expects CAS 39412-44-7, training has 14409-72-4
2. "3,6,9,12,15,18,21,24,27-Nonaoxanonacosan-1-ol, 29-(isononylphenoxy)-" — smoke expects CAS 65455-72-3, training has 26571-11-9
3. "Cadmium chloride rubidium" — smoke expects CAS 18532-58-6, training has EC=18532-58-6, CAS= (empty)

**The real problem:** The model is underfitting. With 4,931 unique names and 3 epochs, the final loss is 0.53 (not zero). The model has seen all 25 smoke test names during training, and 22 of them have the correct CAS/EC in the training data. But the model is still getting 23/25 wrong.

This is a capacity/learning problem, not a data problem. The model needs more training, a larger model, or a different approach (e.g., retrieval-augmented generation instead of pure memorization).

### Evidence

- The model outputs **consistent wrong IDs** across unrelated substances. For example:
  - `EC: 200-842-0, CAS: 75-12-7` appears 7 times for different substances (all wrong)
  - `EC: 227-200-2, CAS: 5711-19-3` appears 7 times for different substances (all wrong)
  - These are not random hallucinations — the model memorized a few wrong pairs and defaults to them.
- The 2 passing smoke cases:
  - `4-(1-Ethyl-1,4-dimethylpentyl)phenol`: appears once in training with correct CAS → memorized
  - `2-[4-(3,6-dimethylheptan-3-yl)phenol]`: appears **zero times** in training → lucky guess or pattern match

### What worked

- **Single-token CAS/EC encoding**: CAS/EC numbers are now encoded as single tokens (verified: `encode('79-94-7')` returns `[153516]`, not 7 digit tokens). The model outputs full IDs, not digit-by-digit.
- **Trainable token indices**: The new token embeddings were trained. The model can generate CAS/EC tokens.
- **Loss trajectory**: Step 1 loss 15.18 → step 100 ~1.55 → final ~0.53. The model learned something.

### What did not work

- **LoRA r=16 with 3 epochs** was not enough capacity to memorize 4,931 unique substance→ID mappings. The model converged at loss 0.53 and plateaued — it learned the format and common patterns but not the full lookup table.
- **The 90% contradiction figure was a bug in the analysis script.** It counted name variants (substrings like "lead" vs "lead acetate") as contradictions. The actual data has zero exact duplicates and only 3/25 smoke test mismatches. The data is not contradictory — the model is underfitting.

## Data investigation findings (Nov 26, 2026)

### Raw source data — clean

| Source | File | Records | Multi-CAS names |
|---|---|---|---|
| PubChem standardization | `data/raw/pubchem_standardization.csv` | 209,000+ | 0.5% |
| PubChem synonyms | `data/raw/pubchem_synonyms.jsonl` | 2,116 | 11 (0.5%) |
| CAS list | `data/raw/cas_list.txt` | 2,141 | N/A |

### Training data — clean

| File | Rows | Unique names | Exact duplicates |
|---|---|---|---|
| `train_combined.jsonl` | 11,915 | 4,931 | 0 |
| `train_full.jsonl` | 5,557 | — | 0 |
| `train_variants.jsonl` | 5,182 | — | 0 |
| `train_negatives.jsonl` | 1,032 | — | 0 |
| `train_ambiguous.jsonl` | 144 | — | 0 |

### Smoke test vs training data

- All 25 smoke test names exist in `train_combined.jsonl`
- Only 3/25 have mismatched CAS/EC between smoke test and training data
- 22/25 have correct CAS/EC in training data — model still gets them wrong

### Name variant conflicts (real but not the main cause)

- 2,697 substring conflicts (e.g., "lead" → elemental CAS, "lead acetate" → compound CAS)
- This is a disambiguation challenge, not a data corruption issue
- The model needs to learn that "lead" ≠ "lead acetate" ≠ "lead methane sulfonate"

### CSV exports for manual review

All training and test data exported to CSV and XLSX in `data/`:

| File | Rows |
|---|---|
| `train_combined.csv` / `.xlsx` | 11,915 |
| `train_full.csv` / `.xlsx` | 5,557 |
| `train_variants.csv` | 5,182 |
| `train_negatives.csv` | 1,032 |
| `train.csv` | 375 |
| `train_ambiguous.csv` | 144 |
| `smoke_verified.csv` | 25 |

### Conclusion

The data is not corrupted. The model is underfitting. With LoRA r=16 and 3 epochs, the model does not have enough capacity to memorize 4,931 unique substance→ID mappings. The fix is to increase training capacity (higher LoRA rank, more epochs) or use full fine-tuning.

## Lessons learned

1. **Deduplicate before training**: Resolve conflicting IDs per substance before generating training examples. Use a canonical source (PubChem, CAS Registry) to pick the correct ID for each substance name.
2. **Standardize substance names**: Strip parenthetical annotations, normalize spelling, and canonicalize names so that "Ammonium selenite (NH4H3(SeO3)2)" and "Ammonium selenite" map to the same entry.
3. **Validate against a trusted source**: Before training, cross-check each CAS/EC pair against a trusted database (PubChem, ECHA) to catch errors.
4. **Track the relationship between data quality and model accuracy**: The model is a faithful learner. If the data has contradictions, the model will learn contradictions.
5. **Smoke test before full deployment**: The smoke test (25 examples) caught this early. Without it, the model would have been deployed with 8% accuracy.
6. **Single-token encoding is necessary but not sufficient**: Making CAS/EC single tokens fixes the digit-level error, but does not fix wrong memorization. The data must be clean for the model to learn the right associations.
7. **Base model vs instruct model**: Base models are better for memorization tasks. The switch from Qwen3-4B-Instruct-2507 to Qwen3-4B-Base was the right call.

## Files and artifacts

| Path | Description |
|---|---|
| `models/reach-4b-lora-merged/` | Merged model (safetensors + tokenizer) |
| `models/reach-4b-lora-merged-f16.gguf` | F16 GGUF (8.06G) |
| `models/reach-4b-lora-merged-Q4_K_M.gguf` | Q4_K_M GGUF (2.4G) |
| `checkpoints/reach-4b-lora/` | LoRA adapter |
| `data/train_combined.jsonl` | Training data (11,915 examples) |
| `data/smoke_verified.jsonl` | Smoke test (25 examples) |
| `smoke_test.py` | Smoke test script |
| `merge_lora.py` | LoRA merge script |
| `fix_tokenizer.py` | Tokenizer fix script |
| `train.py` | Training script |
| `train.log` | Training log |

## Next steps (superseded by Approach 4 below)

1. ~~Retrain with higher capacity: LoRA r=64, 10 epochs.~~
2. ~~Re-run smoke test.~~
3. ~~If still underfitting: Try full fine-tuning.~~
4. ~~Consider a lookup approach.~~

## Approach 4: r=128, 10 epochs, train_on_responses_only (Nov 26, 2026)

### Why r=128

The paper "How LoRA Remembers? A Parametric Memory Law for LLM Finetuning" (Zhejiang University + Alibaba, May 2026, arxiv 2605.30260) is directly about this task — exact parametric memory via LoRA. Their PhoneBook benchmark (name → number, identical to our substance → CAS/EC task) shows:

| LoRA rank | Qwen3-8B exact match |
|---|---|
| r=16 | 37.5% |
| r=64 | 84.8% |
| r=128 | 99.5% |

Going from r=16 to r=128 takes accuracy from 37% to 99.5%. This is the single biggest lever.

### Key findings from the paper

1. **Loss-Accuracy Misalignment**: Low average loss does NOT guarantee memorization. Models can have near-zero loss but near-zero accuracy. This is exactly what we saw — loss 0.53 but 2/25 correct.

2. **The p=0.5 threshold**: For a token to be reliably recalled under greedy decoding, its prediction probability must exceed 0.5. This corresponds to a loss of ln(2) ≈ 0.693. Our final loss of 0.53 is below 0.693 on average, but individual "stubborn tokens" can stay below 0.5 even when average loss is low. Those stubborn tokens cause cascading failures in autoregressive generation.

3. **Standard SFT wastes gradient budget**: It allocates equal gradient to all tokens, including easy ones that are already memorized. This starves the hard tokens that need the most attention. The paper proposes MemFT (Memorization-oriented Fine-Tuning) which weights the loss to focus on sub-threshold tokens. We are not implementing MemFT yet, but the insight informs our approach: more epochs + higher rank gives the model more chances to push stubborn tokens above the 0.5 threshold.

### What changed in train.py

| Parameter | Before (Approach 3) | After (Approach 4) | Why |
|---|---|---|---|
| LoRA rank (r) | 16 | **128** | PhoneBook: 37% → 99.5% |
| LoRA alpha | 32 | **128** | alpha = rank (Unsloth recommendation) |
| Epochs | 3 | **10** | Memorization needs more passes than format learning |
| Batch size | 2 | **1** | More vigorous weight updates (Unsloth underfitting fix) |
| Gradient accumulation | 4 | **16** | Effective batch size stays at 16 |
| Warmup steps | 50 | **100** | Longer warmup for 10 epochs |
| train_on_responses_only | No | **Yes** | Mask user input, train only on assistant output (~1% accuracy gain per QLoRA paper) |
| Target modules | All 7 | All 7 | No change (q, k, v, o, gate, up, down) |
| Learning rate | 2e-4 | 2e-4 | No change (Unsloth default for LoRA) |
| Optimizer | adamw_8bit | adamw_8bit | No change |
| Scheduler | cosine | cosine | No change |
| Weight decay | 0.01 | 0.01 | No change |
| dtype | bf16 | bf16 | No change |
| Base model | Qwen3-4B-Base | Qwen3-4B-Base | No change |
| Tokenizer | add_tokens() (fixed) | add_tokens() (fixed) | No change |
| trainable_token_indices | Yes (2,676 CAS/EC) | Yes (2,676 CAS/EC) | No change |

### VRAM estimate

- Base model (bf16): ~8 GB
- LoRA r=128 adapter: ~1.5 GB
- Optimizer states (adamw_8bit): ~2 GB
- Activations (batch 1, seq 512): ~1 GB
- **Total: ~12.5 GB**
- Available on 3090: ~14.7 GB (after Bonsai 2.5 MTP at ~9.7 GB)
- **Fits with ~2 GB headroom**

### Evidence files

| File | What it shows |
|---|---|
| `train.py` | Updated training script with r=128, 10 epochs, train_on_responses_only |
| `train.log` | Training log from Approach 3 (loss 0.53, 3 epochs) |
| `data/train_combined.jsonl` | Training data (11,915 examples, 4,931 unique names) |
| `data/smoke_verified.jsonl` | Smoke test (25 examples) |
| `data/train_combined.csv` | CSV export of training data for manual review |
| `data/smoke_verified.csv` | CSV export of smoke test |
| `checkpoints/reach-4b-lora/` | LoRA adapter from Approach 3 (r=16) |
| `models/reach-4b-lora-merged-Q4_K_M.gguf` | Merged model from Approach 3 (2.4G) |
| `smoke_test.py` | Smoke test script |
| `merge_lora.py` | LoRA merge script |
| `fix_tokenizer.py` | Tokenizer fix script |
| `NOTES-ATTEMPT-2026-11-26.md` | This file |

### Rebuttal of earlier mistakes

1. **"90% of data is contradictory"** — Wrong. The analysis script counted name variants (substrings) as contradictions. Actual data: zero exact duplicates, only 3/25 smoke test mismatches. The data is clean.

2. **"The model is underfitting because of insufficient epochs"** — Partially right, but incomplete. The real issue is LoRA rank. r=16 does not have enough capacity to memorize 4,931 key-value pairs. The paper shows r=128 is needed for >99% accuracy on PhoneBook.

3. **"Switching to Base model was the fix"** — The switch was necessary but not sufficient. Base models memorize better than Instruct models, but the tokenizer bug (Approach 2) and low LoRA rank (Approach 3) were the actual blockers.

4. **"Single-token CAS/EC encoding was the fix"** — Necessary but not sufficient. Without single-token encoding, the model generates digit-by-digit and makes digit-level errors. But with single-token encoding and r=16, the model still gets 23/25 wrong. The encoding fixes the format; the rank fixes the memorization.

5. **"Loss 0.53 means the model learned"** — Misleading. The paper shows that average loss and accuracy are not monotonically aligned. Loss 0.53 is below the 0.693 threshold on average, but individual stubborn tokens can still be below 0.5 probability, causing cascading failures. The model learned the format and common patterns, but not the full lookup table.

### What we expect

- **Best case**: 20-25/25 correct on smoke test (80-100% accuracy)
- **Worst case**: 10-15/25 correct (40-60% accuracy) — still a major improvement over 2/25
- **Training time**: ~100 min (10 epochs × 11,915 examples × batch 1)
- **If still underfitting**: Implement MemFT (token-weighted loss focusing on sub-threshold tokens) or try full fine-tuning with 8-bit optimizer states
