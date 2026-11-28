"""Generate messy-name fine-tuning examples from PubChem synonyms.

For each substance in reach.db, PubChem lists many real-world name variants
(trade names, old names, IUPAC names, informal names). This script filters
those variants down to realistic user-facing names and pairs each with the
substance's official EC/CAS number from reach.db.

The label comes from reach.db, not from the model — so no teacher call is
needed. A variant is only emitted if it maps to exactly ONE substance; names
that appear under two or more substances are ambiguous and dropped.

Usage:
    python generate_variants.py --cap 5
    python generate_variants.py --cap 5 --out data/train_variants.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DB = HERE.parent / "data" / "reach.db"
PUBCHEM = HERE / "data" / "raw" / "pubchem_synonyms.jsonl"
EXISTING = HERE / "data" / "train.jsonl"

# --- noise filters: if ANY matches, the synonym is not a user-facing name ---
NOISE_PATTERNS = [
    r"^DTXSID", r"^DTXCID", r"^RefChem:", r"^SCHEMBL", r"^UNII-", r"^CHEBI:",
    r"^MFCD", r"^HSDB ", r"^CCRIS ", r"^AI3-", r"^NSC[\s-]?\d",
    r"^\d{2,7}-\d{2}-\d$",            # raw CAS number
    r"^EINECS ", r"^\d{3}-\d{3}-\d$",  # EINECS / raw EC number
    r"^InChI=", r"^InChIKey",
    r"\[[A-Za-z]+\]$",                # language tags, e.g. "Esani [Italian]"
    r"(\d{1,3}\s?%|p\.a\.|anhydrous|HPLC|GC grade|spectroscop)",  # product grades
]
NOISE_RE = [re.compile(p, re.I) for p in NOISE_PATTERNS]


def is_noise(s: str) -> bool:
    return any(r.search(s) for r in NOISE_RE)


def looks_like_smiles(s: str) -> bool:
    # long, no spaces, SMILES charset, contains an element letter and a digit
    return (
        len(s) >= 10
        and " " not in s
        and re.fullmatch(r"[A-Za-z0-9@+\-\[\]()=/.:\\#$&%_]+", s)
        and re.search(r"[BOCNH]", s)
        and re.search(r"\d", s)
    )


def clean_variants(synonyms: list[str]) -> list[str]:
    """Filter a PubChem synonym list down to realistic user-facing names."""
    out: list[str] = []
    seen: set[str] = set()
    for s in synonyms:
        s = s.strip()
        if len(s) < 3 or len(s) > 60:
            continue
        if not any(c.isalpha() for c in s):
            continue
        if s.endswith("-") or s.endswith(" "):  # truncated by PubChem
            continue
        if is_noise(s) or looks_like_smiles(s):
            continue
        k = s.casefold()
        if k in seen:
            continue
        seen.add(k)
        out.append(s)
    return out


def load_labels(conn: sqlite3.Connection) -> dict[str, tuple[str, str]]:
    return {
        n.casefold(): (ec, cas)
        for ec, cas, n in conn.execute("SELECT ec_no, cas_no, name FROM substances")
    }


def load_existing_inputs(path: Path) -> set[str]:
    if not path.exists():
        return set()
    out = set()
    for ln in path.read_text().splitlines():
        if not ln.strip():
            continue
        ex = json.loads(ln)
        out.add(ex["messages"][0]["content"].casefold())
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=5, help="max variants per substance")
    ap.add_argument("--out", default=str(HERE / "data" / "train_variants.jsonl"))
    ap.add_argument("--db", default=str(DB))
    ap.add_argument("--pubchem", default=str(PUBCHEM))
    ap.add_argument("--existing", default=str(EXISTING))
    args = ap.parse_args()

    conn = sqlite3.connect(args.db)
    labels = load_labels(conn)
    existing = load_existing_inputs(Path(args.existing))

    records = [json.loads(l) for l in open(args.pubchem) if l.strip()]

    # Pass 1: collect clean variants per substance, and map each variant
    # string to the set of substances it appears under (for ambiguity).
    per_substance: dict[str, list[str]] = {}
    variant_to_subs: dict[str, set[str]] = defaultdict(set)
    for r in records:
        official = r["name"]
        key = official.casefold()
        if key not in labels:
            continue
        variants = clean_variants(r["synonyms"])
        per_substance[key] = variants
        for v in variants:
            variant_to_subs[v.casefold()].add(key)

    # Pass 2: emit examples. Skip variants that are ambiguous (map to >1
    # substance) or already in the existing training set. Cap per substance.
    out_path = Path(args.out)
    written = 0
    dropped_ambiguous = 0
    dropped_existing = 0
    with out_path.open("w", encoding="utf-8") as f:
        for key, variants in per_substance.items():
            ec, cas = labels[key]
            kept = 0
            for v in variants:
                if kept >= args.cap:
                    break
                vk = v.casefold()
                if len(variant_to_subs[vk]) > 1:
                    dropped_ambiguous += 1
                    continue
                if f"identify this substance: {v}".casefold() in existing:
                    dropped_existing += 1
                    continue
                example = {
                    "messages": [
                        {"role": "user", "content": f"Identify this substance: {v}"},
                        {
                            "role": "assistant",
                            "content": json.dumps(
                                {"ec_no": ec, "cas_no": cas, "confidence": "high"}
                            ),
                        },
                    ]
                }
                f.write(json.dumps(example) + "\n")
                written += 1
                kept += 1

    print(f"wrote {written} variant examples -> {out_path}")
    print(f"  dropped ambiguous:   {dropped_ambiguous}")
    print(f"  dropped (in existing): {dropped_existing}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
