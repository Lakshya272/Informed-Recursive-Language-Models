"""Prepare the OOLONG-Pairs 64K input from the public OOLONG-synth dataset."""

import argparse
import json
from pathlib import Path

from datasets import load_dataset

REVISION = "81d2f8d9349f6ff329d695f9be494051e9f05cb9"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="oolong_64k_context_0.json")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    rows = load_dataset(
        "oolongbench/oolong-synth", revision=REVISION,
        split="validation", streaming=True,
    )
    for row in rows:
        if str(row.get("id")) != "16000203":
            continue
        if row.get("dataset") != "trec_coarse" or int(row.get("context_len")) != 65536:
            raise ValueError("The selected row does not match the 64K trec_coarse configuration")
        payload = {
            "context_window_id": row["context_window_id"],
            "context": row["context_window_text"],
            "context_with_labels": row["context_window_text_with_labels"],
        }
        output.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote {output}")
        return
    raise LookupError("Required OOLONG-synth validation row was not found")


if __name__ == "__main__":
    main()
