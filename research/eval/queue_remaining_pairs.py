import subprocess
import time
import sys
from pathlib import Path

REPO_ROOT = Path(r"C:\path\to\project\Downloads\Recursive language models\rlm-main-openai-vertex")
PYTHON_EXE = str(REPO_ROOT.parent / "rlm-main" / ".venv" / "Scripts" / "python.exe")
LOG_FILE = REPO_ROOT / "queue_pairs_remaining.log"

def log(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")

tasks = [
    ("pairs", "512k", "vanilla_d1"),
    ("pairs", "1m", "informed_recursion"),
]

def run_task(b, c, m):
    log(f"STARTING QUEUED TASK: {b} {c} {m}")
    cmd = [PYTHON_EXE, "-u", "research/eval/run_scaling_sweep.py", "--benchmark", b, "--context-len", c, "--method", m]
    proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    for line in proc.stdout:
        print(line, end="", flush=True)
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line)
    proc.wait()
    log(f"FINISHED QUEUED TASK: {b} {c} {m} (Code {proc.returncode})")

if __name__ == "__main__":
    log("QUEUED WORKER STARTED")
    for b, c, m in tasks:
        run_task(b, c, m)
    log("ALL QUEUED PAIRS TASKS FINISHED")
