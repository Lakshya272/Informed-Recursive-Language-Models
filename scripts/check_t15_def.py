import json
import re
from pathlib import Path
from collections import defaultdict
import dateutil.parser

REPO_ROOT = Path(r"C:\path\to\project\Downloads\Recursive language models\rlm-main-openai-vertex")


with open(REPO_ROOT / "research/eval/oolong_pairs.py", "r", encoding="utf-8") as f:
    text = f.read()

idx = text.find('"id": 15')
print("=== TASK 15 DEFINITION IN oolong_pairs.py ===")
print(text[idx:idx+700])
