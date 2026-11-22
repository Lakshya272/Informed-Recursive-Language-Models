import json
from pathlib import Path

log_path = Path(r"C:\path\to\project\.gemini\antigravity-cli\brain\47517954-c08d-45c2-a270-ac163de0661f\.system_generated\logs\transcript_full.jsonl")

with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
    for line in f:
        if '"step_index": 6626' in line or '"step_index":6626' in line:
            obj = json.loads(line)
            content = obj.get("content", "")
            with open("scratch/step_6626.md", "w", encoding="utf-8") as out:
                out.write(content)
            print(f"Saved step 6626 to scratch/step_6626.md, chars: {len(content)}")
            break
