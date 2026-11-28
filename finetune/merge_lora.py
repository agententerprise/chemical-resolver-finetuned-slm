#!/usr/bin/env python3
"""Merge LoRA adapter into base model for REACH-Compliance-AI-Assistant."""

from __future__ import annotations

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    """Merge LoRA weights with base model and save."""
    print("Loading base model (fp16)...")
    # Load the base model from local path (use absolute path to avoid HF Hub lookup)
    # Use fp16 to fit in GPU memory (base model is ~2.7GB in fp32, ~1.3GB in fp16)
    base_model = AutoModelForCausalLM.from_pretrained(
        "/media/avinash/WindowsSSD/llms/Qwen3-4B-Base",
        torch_dtype=torch.float16,
        device_map="auto",
        ignore_mismatched_sizes=True,
    )
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        "/media/avinash/WindowsSSD/llms/Qwen3-4B-Base"
    )

    # Resize embedding layer to match expanded tokenizer (CAS/EC tokens added)
    new_vocab_size = len(tokenizer)
    old_vocab_size = base_model.get_input_embeddings().weight.size(0)
    if new_vocab_size != old_vocab_size:
        print(f"Resizing embeddings: {old_vocab_size} -> {new_vocab_size}")
        base_model.resize_token_embeddings(new_vocab_size)

    print("Loading LoRA adapter from checkpoints/approach4...")
    # Load the LoRA adapter (use absolute path)
    model = PeftModel.from_pretrained(
        base_model,
        "/home/avinash/Documents/Avi-Work/Enterprise-Use-Cases/REACH-Compliance-AI-Assistant/finetune/checkpoints/approach4",
        device_map="auto",
        torch_dtype=torch.float16,
    )

    print("Merging LoRA weights into base model...")
    # Merge the LoRA adapter with the base model
    merged_model = model.merge_and_unload()

    print(f"Saving merged model to models/reach-4b-lora-merged...")
    merged_model.save_pretrained("models/reach-4b-lora-merged")
    tokenizer.save_pretrained("models/reach-4b-lora-merged")

    print("Done! Merged model saved.")
    print("\nNext steps:")
    print("  1. Test inference with the merged model")
    print("  2. Optionally convert to GGUF format")
    print("  3. Restart LLM servers: sudo systemctl start llm-servers")


if __name__ == "__main__":
    main()
