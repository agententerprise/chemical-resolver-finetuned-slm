"""LoRA fine-tune of Qwen3-4B-Base for REACH name->ID resolution.

Config: LoRA r=128, alpha=128, bf16 base, train_on_responses_only.
Based on "How LoRA Remembers" paper (2026): r=128 gets 99.5% on PhoneBook.

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
        python train.py --data data/train_combined.jsonl --epochs 10
"""

from __future__ import annotations

import argparse
import json

import torch
import unsloth  # must be imported first
from unsloth import FastLanguageModel
from trl import SFTConfig, SFTTrainer
from datasets import Dataset

MODEL = "/media/avinash/WindowsSSD/llms/Qwen3-4B-Base"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/train.jsonl")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--save", default="checkpoints/reach-4b-lora")
    args = ap.parse_args()

    print("loading model (bf16)...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL,
        max_seq_length=args.seq_len,
        dtype=torch.bfloat16,
        load_in_4bit=False,  # bf16 LoRA - better precision for memorization
        ignore_mismatched_sizes=True,
    )
    # Resize embeddings to match the expanded tokenizer (adds CAS/EC tokens)
    new_vocab_size = len(tokenizer)
    if model.config.vocab_size != new_vocab_size:
        print(f"resizing embeddings: {model.config.vocab_size} -> {new_vocab_size}")
        model.resize_token_embeddings(new_vocab_size)

    # Get IDs of new CAS/EC tokens (added to tokenizer via fix_tokenizer.py)
    # Original Qwen3-4B-Base: 151,643 BPE + 26 special = 151,669
    # CAS/EC tokens start at ID 151,669 after add_tokens()
    cas_ec_start_id = 151669
    new_token_ids = list(range(cas_ec_start_id, len(tokenizer)))
    print(f"training {len(new_token_ids)} new token embeddings (CAS/EC numbers)")

    print("adding LoRA adapters (r=128, alpha=128)...")
    model = FastLanguageModel.get_peft_model(
        model,
        r=128,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=128,
        lora_dropout=0,
        bias="none",
        use_rslora=False,
        random_state=42,
        trainable_token_indices={"embed_tokens": new_token_ids},
    )

    ds = Dataset.from_list([json.loads(l) for l in open(args.data) if l.strip()])

    # Train on responses only - mask out user input, train only on assistant output
    from unsloth.chat_templates import train_on_responses_only
    ds = train_on_responses_only(
        ds,
        instruction_part="<|start_header_id|>user<|end_header_id|>\n\n",
        response_part="<|start_header_id|>assistant<|end_header_id|>\n\n",
        tokenizer=tokenizer,
    )

    print(f"training: {len(ds)} examples, {args.epochs} epochs...")
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds,
        max_seq_length=args.seq_len,
        dataset_num_proc=2,
        args=SFTConfig(
            per_device_train_batch_size=args.batch,
            gradient_accumulation_steps=16,
            warmup_steps=100,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
            weight_decay=0.01,
            logging_steps=10,
            save_steps=200,
            save_total_limit=2,
            optim="adamw_8bit",
            lr_scheduler_type="cosine",
            seed=42,
            report_to="none",
            output_dir=args.save,
        ),
    )
    trainer.train()

    print(f"saving adapters -> {args.save}")
    model.save_pretrained(args.save)
    tokenizer.save_pretrained(args.save)
    print("done. Next: export.py to merge + GGUF Q8_0")


if __name__ == "__main__":
    main()
