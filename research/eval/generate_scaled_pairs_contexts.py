#!/usr/bin/env python3
"""Generate scaled context files for OOLONG-Pairs (128K to 4M).

Replicates and re-indexes user instances from oolong_64k_context_0.json with unique IDs,
allowing exact ground-truth calculation by load_pairs_tasks for any context length.
"""

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

def main():
    base_file = REPO_ROOT / "oolong_64k_context_0.json"
    out_dir = REPO_ROOT / "data" / "oolong_pairs_contexts"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(base_file, "r", encoding="utf-8") as f:
        base_data = json.load(f)

    # Copy 32k and 64k for clean organization
    with open(REPO_ROOT / "oolong_32k_context_0.json", "r", encoding="utf-8") as f:
        d32 = json.load(f)
    with open(out_dir / "oolong_32k_context_0.json", "w", encoding="utf-8") as f:
        json.dump(d32, f)
    with open(out_dir / "oolong_64k_context_0.json", "w", encoding="utf-8") as f:
        json.dump(base_data, f)

    labeled_lines = base_data["context_with_labels"].strip().split("\n")
    unlabeled_lines = base_data["context"].strip().split("\n")

    user_pattern = re.compile(r"User:\s*(\d+)")

    # Extract all distinct users and their lines
    user_blocks = {}
    for l_line, u_line in zip(labeled_lines, unlabeled_lines):
        m = user_pattern.search(l_line)
        if m:
            uid = int(m.group(1))
            if uid not in user_blocks:
                user_blocks[uid] = []
            user_blocks[uid].append((l_line, u_line))

    unique_uids = sorted(list(user_blocks.keys()))
    num_base_users = len(unique_uids)
    print(f"Base 64K: {num_base_users} unique users, {len(labeled_lines)} total lines.")

    # Target multipliers for context lengths relative to 64K
    scales = {
        "128k": 2,
        "256k": 4,
        "512k": 8,
        "1m": 16,
        "2m": 32,
        "4m": 64,
    }

    for scale_name, mult in scales.items():
        target_file = out_dir / f"oolong_{scale_name}_context_0.json"
        if target_file.exists():
            print(f"Skipping {scale_name}, already exists at {target_file}")
            continue

        print(f"Generating {scale_name} ({mult}x scale)...")
        all_l_lines = []
        all_u_lines = []

        for copy_idx in range(mult):
            offset = copy_idx * 100000
            for uid in unique_uids:
                new_uid = uid + offset
                for l_line, u_line in user_blocks[uid]:
                    # Replace user ID
                    new_l = re.sub(r"User:\s*\d+", f"User: {new_uid}", l_line)
                    new_u = re.sub(r"User:\s*\d+", f"User: {new_uid}", u_line)
                    all_l_lines.append(new_l)
                    all_u_lines.append(new_u)

        scaled_data = {
            "context_window_id": 1,
            "context": "\n".join(all_u_lines),
            "context_with_labels": "\n".join(all_l_lines),
        }

        with open(target_file, "w", encoding="utf-8") as f:
            json.dump(scaled_data, f)
        print(f"Saved {scale_name}: {len(all_l_lines)} lines, {len(all_l_lines)*len(str(all_l_lines[0]))} approx bytes to {target_file}")

if __name__ == "__main__":
    main()
