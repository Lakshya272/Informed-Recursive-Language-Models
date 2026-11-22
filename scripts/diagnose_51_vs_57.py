import json
import sys
from pathlib import Path

REPO_ROOT = Path(r"C:\path\to\project\Downloads\Recursive language models\rlm-main-openai-vertex")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.exact_codeqa_d2_subcalls import matched_records

print(f"Total matched clean tasks: {len(matched_records)}")

# Method A: count code.count("llm_query") in code_blocks across all iterations
# Method B: count only if cell output doesn't start with SyntaxError / NameError
# Method C: count regex r'llm_query\s*\(' (actual function calls, not comments or mentions)

method_A = 0
method_B = 0 # regex function calls
task_call_counts = []

for rec, chosen, _ in matched_records:
    tf = chosen["file"]
    c_raw = 0
    c_regex = 0
    with open(tf, "r", encoding="utf-8", errors="ignore") as fp:
        for line in fp:
            if not line.strip(): continue
            try:
                data = json.loads(line)
                if data.get("type") == "iteration":
                    for cb in data.get("code_blocks", []):
                        code = cb.get("code", "") if isinstance(cb, dict) else str(cb)
                        c_raw += code.count("llm_query")
                        # count regex calls
                        import re
                        calls = re.findall(r"\bllm_query\s*\(", code)
                        c_regex += len(calls)
            except Exception:
                pass
    method_A += c_raw
    method_B += c_regex
    task_call_counts.append((rec["task_id"], c_raw, c_regex))

print(f"Method A (string count 'llm_query'): {method_A}")
print(f"Method B (regex function call 'llm_query('): {method_B}")

zero_tasks_raw = sum(1 for _, c_raw, _ in task_call_counts if c_raw == 0)
zero_tasks_regex = sum(1 for _, _, c_reg in task_call_counts if c_reg == 0)

print(f"Zero-call tasks under Method A: {zero_tasks_raw} / 50")
print(f"Zero-call tasks under Method B: {zero_tasks_regex} / 50")

# Distribution of calls per task
print("\nCall counts per task (non-zero):")
for tid, c_raw, c_reg in task_call_counts:
    if c_raw > 0 or c_reg > 0:
        print(f"  Task {tid}: raw={c_raw}, regex={c_reg}")
