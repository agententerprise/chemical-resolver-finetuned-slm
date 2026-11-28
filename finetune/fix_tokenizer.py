#!/usr/bin/env python3
"""Rebuild the Qwen3-4B-Base tokenizer with CAS/EC tokens added via add_tokens().

The current tokenizer on disk has CAS/EC tokens in the vocab dict but NOT in the
BPE encoder (they were added by direct file edit). This script:
1. Loads the current (broken) tokenizer to extract the CAS/EC token strings.
2. Loads a fresh Qwen3-4B-Base tokenizer from HuggingFace.
3. Adds the CAS/EC tokens via add_tokens() so the encoder is rewired.
4. Saves the fixed tokenizer back to the base model directory.

Run once before training:
    python fix_tokenizer.py
"""

from __future__ import annotations

import json
from transformers import AutoTokenizer

BASE_MODEL_DIR = "/media/avinash/WindowsSSD/llms/Qwen3-4B-Base"
HF_MODEL_ID = "Qwen/Qwen3-4B-Base"


def main() -> None:
    # Step 1: Extract CAS/EC tokens from the current (broken) tokenizer
    print("Loading current tokenizer to extract CAS/EC tokens...")
    broken_tok = AutoTokenizer.from_pretrained(BASE_MODEL_DIR)
    vocab = broken_tok.get_vocab()

    cas_ec_tokens = []
    for tok, tid in vocab.items():
        if tid >= 151643 and "-" in tok and len(tok) <= 12 and tok.replace("-", "").isdigit():
            cas_ec_tokens.append(tok)

    print(f"Found {len(cas_ec_tokens)} CAS/EC tokens in current vocab")
    if not cas_ec_tokens:
        print("ERROR: No CAS/EC tokens found. Aborting.")
        return

    # Step 2: Load a fresh tokenizer from HuggingFace
    print(f"Loading fresh tokenizer from {HF_MODEL_ID}...")
    fresh_tok = AutoTokenizer.from_pretrained(HF_MODEL_ID)
    print(f"Fresh tokenizer vocab size: {len(fresh_tok)}")

    # Step 3: Add CAS/EC tokens via add_tokens()
    print(f"Adding {len(cas_ec_tokens)} CAS/EC tokens via add_tokens()...")
    num_added = fresh_tok.add_tokens(cas_ec_tokens)
    print(f"Added {num_added} new tokens")
    print(f"New tokenizer vocab size: {len(fresh_tok)}")

    # Verify the fix
    test_token = cas_ec_tokens[0]
    encoded = fresh_tok.encode(test_token)
    print(f"Verification: encode('{test_token}') = {encoded}")
    print(f"Verification: convert_tokens_to_ids('{test_token}') = {fresh_tok.convert_tokens_to_ids(test_token)}")
    assert len(encoded) == 1, f"FAIL: '{test_token}' encoded to {len(encoded)} tokens, expected 1"
    print("PASS: CAS/EC tokens now encode as single tokens")

    # Step 4: Save the fixed tokenizer to the base model directory
    print(f"Saving fixed tokenizer to {BASE_MODEL_DIR}...")
    fresh_tok.save_pretrained(BASE_MODEL_DIR)
    print("Done. Tokenizer fixed.")

    # Print the new start ID for train.py
    new_start_id = len(fresh_tok) - num_added
    print(f"\nNew CAS/EC tokens start at ID: {new_start_id}")
    print(f"Update train.py: cas_ec_start_id = {new_start_id}")


if __name__ == "__main__":
    main()
