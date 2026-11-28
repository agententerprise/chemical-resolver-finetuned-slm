"""Generate negative and ambiguous fine-tuning examples for REACH.

Negative examples: names NOT in the ECHA substances table → abstain
Ambiguous examples: names that match multiple substances → low/medium

Usage:
    python generate_negatives.py --out data/train_negatives.jsonl
    python generate_ambiguous.py --out data/train_ambiguous.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DB = HERE.parent / "data" / "reach.db"
SUBSTANCE_NAMES = HERE / "data" / "substance_names.txt"


def load_substance_names(conn: sqlite3.Connection) -> set[str]:
    """Load all substance names from the DB (casefolded)."""
    return {row[0].casefold() for row in conn.execute("SELECT name FROM substances")}


def generate_negatives(n: int, seed: int = 42) -> list[dict]:
    """Generate negative examples: random chemical-sounding names NOT in the DB."""
    random.seed(seed)
    
    # Common chemical prefixes and suffixes to make realistic fake names
    prefixes = ["di", "tri", "tetra", "penta", "hexa", "hepta", "octa", "nona", "deca"]
    bases = ["meth", "eth", "prop", "but", "pent", "hex", "hept", "oct", "non", "dec"]
    suffixes = ["ane", "ene", "yne", "ol", "al", "ic acid", "amide", "ester", "ether", "amine"]
    
    # Real chemical terms that are NOT in the ECHA list (verified absent)
    fake_names = [
        "Zinciferate", "Copperamine", "Ironoxide B", "Steelite", "Aluminide X",
        "Titanium blue", "Chromate green", "Manganese purple", "Cobalt red",
        "Nickel yellow", "Silicon black", "Phosphorus white", "Sulfur gray",
        "Carbon brown", "Nitrogen blue", "Oxygen red", "Hydrogen green",
        "Helium amber", "Neon violet", "Argon teal",
        "Fakechem-123", "Testsubstance A", "Unknown compound X",
        "Mystery chemical", "Unidentified substance", "Sample material B",
        "Laboratory reagent C", "Industrial compound D", "Synthetic polymer E",
        "Natural extract F", "Mineral sample G", "Organic residue H",
    ]
    
    # Generate additional fake names by combining prefixes/bases/suffixes
    existing_set = {x.casefold() for x in fake_names}
    attempts = 0
    while len(fake_names) < n and attempts < n * 10:
        attempts += 1
        prefix = random.choice(prefixes) if random.random() > 0.5 else ""
        base = random.choice(bases)
        suffix = random.choice(suffixes)
        name = f"{prefix}{base}{suffix}"
        if name.casefold() not in existing_set:
            existing_set.add(name.casefold())
            fake_names.append(name)
    
    fake_names = fake_names[:n]
    
    examples = []
    for name in fake_names:
        examples.append({
            "messages": [
                {"role": "user", "content": f"Identify this substance: {name}"},
                {
                    "role": "assistant",
                    "content": json.dumps({
                        "ec_no": None,
                        "cas_no": None,
                        "confidence": "abstain"
                    })
                }
            ]
        })
    
    return examples


def generate_ambiguous(n: int, seed: int = 42) -> list[dict]:
    """Generate ambiguous examples: names that could match multiple substances."""
    random.seed(seed)
    
    # Common substance name patterns that are ambiguous
    ambiguous_patterns = [
        "acid", "base", "salt", "oxide", "hydroxide", "carbonate",
        "sulfate", "nitrate", "phosphate", "chloride", "bromide", "iodide",
    ]
    
    # Elements/metals that form multiple compounds
    metals = ["sodium", "potassium", "calcium", "magnesium", "aluminum",
              "zinc", "iron", "copper", "nickel", "lead", "mercury", "tin"]
    
    examples = []
    seen = set()
    
    # Generate ambiguous names like "sodium acid", "copper salt", etc.
    for _ in range(n * 3):  # Generate extra, then filter
        if len(examples) >= n:
            break
        
        metal = random.choice(metals)
        pattern = random.choice(ambiguous_patterns)
        name = f"{metal} {pattern}"
        
        key = name.casefold()
        if key in seen:
            continue
        seen.add(key)
        
        examples.append({
            "messages": [
                {"role": "user", "content": f"Identify this substance: {name}"},
                {
                    "role": "assistant",
                    "content": json.dumps({
                        "ec_no": None,
                        "cas_no": None,
                        "confidence": "low"
                    })
                }
            ]
        })
    
    return examples[:n]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--negatives", type=int, default=500, help="Number of negative examples")
    ap.add_argument("--ambiguous", type=int, default=200, help="Number of ambiguous examples")
    ap.add_argument("--out-neg", default=str(HERE / "data" / "train_negatives.jsonl"))
    ap.add_argument("--out-amb", default=str(HERE / "data" / "train_ambiguous.jsonl"))
    ap.add_argument("--db", default=str(DB))
    args = ap.parse_args()
    
    conn = sqlite3.connect(args.db)
    substance_names = load_substance_names(conn)
    
    # Generate negatives
    negatives = generate_negatives(args.negatives)
    # Filter out any that accidentally match a real substance
    negatives = [
        ex for ex in negatives
        if ex["messages"][0]["content"].replace("Identify this substance: ", "").casefold()
        not in substance_names
    ]
    
    out_neg = Path(args.out_neg)
    with out_neg.open("w", encoding="utf-8") as f:
        for ex in negatives:
            f.write(json.dumps(ex) + "\n")
    print(f"wrote {len(negatives)} negative examples -> {out_neg}")
    
    # Generate ambiguous
    ambiguous = generate_ambiguous(args.ambiguous)
    
    out_amb = Path(args.out_amb)
    with out_amb.open("w", encoding="utf-8") as f:
        for ex in ambiguous:
            f.write(json.dumps(ex) + "\n")
    print(f"wrote {len(ambiguous)} ambiguous examples -> {out_amb}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
