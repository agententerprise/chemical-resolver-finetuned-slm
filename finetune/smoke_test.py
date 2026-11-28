#!/usr/bin/env python3
"""Smoke test: send smoke_verified.jsonl prompts to the REACH server, compare CAS/EC."""
import json
import urllib.request
import sys

URL = "http://localhost:8082/v1/chat/completions"
DATA_FILE = "data/smoke_verified.jsonl"

def extract_ids(text):
    """Extract all EC/CAS-like numbers from text."""
    import re
    # EC: 3-digit-3-digit-3-digit e.g. 273-729-7
    # CAS: digits-digits-digits e.g. 69012-29-9
    ec = re.findall(r"\b\d{3}-\d{3}-\d\b", text)
    cas = re.findall(r"\b\d{5,8}-\d{2}-\d\b", text)
    return ec, cas

def main():
    correct = 0
    total = 0
    results = []
    
    with open(DATA_FILE) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            messages = entry["messages"]
            prompt = messages[0]["content"]
            expected = messages[1]["content"]
            
            # Parse expected IDs
            exp_ec, exp_cas = extract_ids(expected)
            
            # Send to server
            req = urllib.request.Request(
                URL,
                data=json.dumps({
                    "model": "reach-4b",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                    "max_tokens": 128,
                }).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read())
                    response_text = data["choices"][0]["message"]["content"]
            except Exception as e:
                response_text = f"ERROR: {e}"
            
            # Parse actual IDs
            act_ec, act_cas = extract_ids(response_text)
            
            total += 1
            
            # Check: if there's at least one EC in expected, check if any actual EC matches
            ec_ok = bool(exp_ec) and any(e in exp_ec for e in act_ec)
            cas_ok = bool(exp_cas) and any(c in exp_cas for c in act_cas)
            
            # Consider it correct if BOTH EC and CAS match (or if only one is present)
            if exp_ec and exp_cas:
                ok = ec_ok and cas_ok
            elif exp_ec:
                ok = ec_ok
            elif exp_cas:
                ok = cas_ok
            else:
                ok = False
            
            correct += 1 if ok else 0
            results.append({
                "prompt": prompt,
                "expected": expected,
                "actual": response_text,
                "ec": {"exp": exp_ec, "act": act_ec, "ok": ec_ok},
                "cas": {"exp": exp_cas, "act": act_cas, "ok": cas_ok},
                "correct": ok,
            })
            status = "PASS" if ok else "FAIL"
            print(f"[{status}] {prompt[:60]}")
            print(f"       expected: {expected}")
            print(f"       actual:   {response_text}")
            print(f"       EC: exp={exp_ec} act={act_ec} {'OK' if ec_ok else 'MISS'}")
            print(f"       CAS: exp={exp_cas} act={act_cas} {'OK' if cas_ok else 'MISS'}")
            print()
    
    print(f"===== RESULTS: {correct}/{total} correct ({correct/total*100:.1f}%) =====")

if __name__ == "__main__":
    main()
