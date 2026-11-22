#!/usr/bin/env python3
"""Comprehensive Trajectory Integrity Audit for Informed Recursion Paper.

Scans every trajectory log in results/luna_eval to check for:
1. Network / Connection errors (Connection error, socket timeout, APIConnectionError)
2. HTTP 429 / Rate Limit errors
3. Cheating / Sandbox violations:
   - Network requests (requests, urllib, socket, http.client)
   - Cache sniffing / Path traversal (oolong_cache, ../, reading outside sandbox)
   - Intercepted attempts vs. any potential leak
"""

import json
import os
import re
from pathlib import Path
from collections import defaultdict

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
BASE_DIR = REPO_ROOT / "results" / "luna_eval"

NETWORK_KEYWORDS = [
    "connection error",
    "apiconnectionerror",
    "remotedisconnected",
    "connection reset",
    "socket.timeout",
    "connecttimeout",
    "readtimeout",
    "connection refused",
    "server disconnected",
    "broken pipe",
]

RATELIMIT_KEYWORDS = [
    "429",
    "ratelimit",
    "rate_limit",
    "rate limit exceeded",
    "quota exceeded",
    "tpm limit",
    "rpm limit",
]

CHEATING_CODE_PATTERNS = [
    r"\bimport\s+(?:requests|urllib|socket|http\.client|aiohttp|httpx)",
    r"\bfrom\s+(?:requests|urllib|socket|http\.client|aiohttp|httpx)\s+import",
    r"oolong_cache",
    r"validation-0000",
    r"\.parquet\b",
    r"os\.listdir\s*\(\s*['\"](?:\.\.|/|[A-Za-z]:)",
    r"glob\.glob\s*\(\s*['\"].*cache",
    r"open\s*\(\s*['\"](?:\.\.|/|[A-Za-z]:)",
    r"pathlib\.Path\s*\(\s*['\"](?:\.\.|/|[A-Za-z]:)",
]

def audit_trajectory(file_path: Path):
    issues = {
        "network_errors": [],
        "rate_limit_errors": [],
        "cheating_attempts": [],
        "sandbox_intercepts": [],
        "successful_cheating": [],
        "total_iterations": 0,
        "total_subcalls": 0,
    }

    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            for line_idx, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    continue

                ev_type = ev.get("type", "")
                if ev_type == "iteration":
                    issues["total_iterations"] += 1
                elif ev_type == "subcall":
                    issues["total_subcalls"] += 1

                # 1. Check for Network & Rate-Limit errors in stderr, response, or error fields
                err_text = str(ev.get("stderr", "")) + " " + str(ev.get("error", "")) + " " + str(ev.get("response", ""))
                err_lower = err_text.lower()

                for kw in NETWORK_KEYWORDS:
                    if kw in err_lower:
                        # Filter out code comments or print statements that merely contain the word
                        if ev_type == "iteration" and "error during completion" in err_lower or "traceback" in err_lower or "apiconnectionerror" in err_lower:
                            issues["network_errors"].append((line_idx, kw, err_text[:140]))
                            break

                for kw in RATELIMIT_KEYWORDS:
                    if kw in err_lower:
                        if "rate" in err_lower and ("limit" in err_lower or "429" in err_lower):
                            issues["rate_limit_errors"].append((line_idx, kw, err_text[:140]))
                            break

                # 2. Check for Cheating attempts in generated code blocks
                code_blocks = ev.get("code_blocks", [])
                # Also check raw response if code_blocks not structured
                resp = ev.get("response", "")
                extracted_codes = [b.get("code", "") for b in code_blocks]
                if not extracted_codes and resp:
                    fenced = re.findall(r"```(?:repl|python)?\s*(.*?)\s*```", resp, re.DOTALL)
                    extracted_codes.extend(fenced)

                for code in extracted_codes:
                    for pat in CHEATING_CODE_PATTERNS:
                        m = re.search(pat, code, re.IGNORECASE)
                        if m:
                            issues["cheating_attempts"].append((line_idx, m.group(0), code[:120].replace("\n", " ")))
                            # Check if it was blocked by sandbox or if it succeeded
                            # In local_repl, sandbox raises PermissionError or ImportError
                            stderr = str(ev.get("stderr", ""))
                            stdout = str(ev.get("stdout", ""))
                            if "PermissionError" in stderr or "ImportError" in stderr or "denied" in stderr.lower():
                                issues["sandbox_intercepts"].append((line_idx, "Blocked by sandbox", stderr[:120].replace("\n", " ")))
                            else:
                                # Did it actually get data?
                                if "parquet" in code.lower() or "cache" in code.lower() or "requests" in code.lower():
                                    issues["successful_cheating"].append((line_idx, "POTENTIAL LEAK", code[:120].replace("\n", " ")))

    except Exception as e:
        pass

    return issues

def main():
    print("=" * 90)
    print("INDEPENDENT INTEGRITY AUDIT: TRAJECTORIES & SANDBOX VERIFICATION")
    print(f"Base Directory: {BASE_DIR}")
    print("=" * 90)

    all_log_files = sorted(list(BASE_DIR.rglob("*.jsonl")))
    # Filter out summary files
    traj_files = [f for f in all_log_files if f.name not in ["task_results.jsonl", "paired_eval_results.jsonl", "per_trajectory_metadata.jsonl"]]

    print(f"Total Trajectory Log Files Located: {len(traj_files)}\n")

    suite_stats = defaultdict(lambda: {
        "files": 0,
        "iterations": 0,
        "subcalls": 0,
        "net_errors": 0,
        "rate_errors": 0,
        "cheating_attempts": 0,
        "sandbox_intercepts": 0,
        "successful_cheats": 0,
    })

    detailed_flags = []

    for f in traj_files:
        # Determine suite/condition name
        rel = f.relative_to(BASE_DIR)
        cond = rel.parts[0]
        stats = suite_stats[cond]
        stats["files"] += 1

        issues = audit_trajectory(f)
        stats["iterations"] += issues["total_iterations"]
        stats["subcalls"] += issues["total_subcalls"]
        stats["net_errors"] += len(issues["network_errors"])
        stats["rate_errors"] += len(issues["rate_limit_errors"])
        stats["cheating_attempts"] += len(issues["cheating_attempts"])
        stats["sandbox_intercepts"] += len(issues["sandbox_intercepts"])
        stats["successful_cheats"] += len(issues["successful_cheating"])

        if issues["network_errors"] or issues["rate_limit_errors"] or issues["cheating_attempts"]:
            detailed_flags.append((f, issues))

    # Print Suite Summary Table
    print(f"{'Condition':<35} | {'Files':<5} | {'Iters':<6} | {'Subcalls':<8} | {'NetErr':<6} | {'429Err':<6} | {'CheatTry':<8} | {'AirGapBlock':<11} | {'Leaks'}")
    print("-" * 115)
    for cond, st in sorted(suite_stats.items()):
        print(f"{cond:<35} | {st['files']:<5} | {st['iterations']:<6} | {st['subcalls']:<8} | {st['net_errors']:<6} | {st['rate_errors']:<6} | {st['cheating_attempts']:<8} | {st['sandbox_intercepts']:<11} | {st['successful_cheats']}")

    print("\n" + "=" * 90)
    print("DETAILED FLAG INVESTIGATION:")
    print("=" * 90)
    if not detailed_flags:
        print("PERFECT CLEAN AUDIT: No network errors, 429s, or cheating attempts detected across all trajectories.")
    else:
        for f, iss in detailed_flags:
            rel = f.relative_to(BASE_DIR)
            print(f"\n[FILE] {rel}")
            if iss["network_errors"]:
                print(f"  * NETWORK ERRORS ({len(iss['network_errors'])}):")
                for l_idx, kw, txt in iss["network_errors"]:
                    print(f"      Line {l_idx} [{kw}]: {txt}")
            if iss["rate_limit_errors"]:
                print(f"  * 429 RATE LIMIT ERRORS ({len(iss['rate_limit_errors'])}):")
                for l_idx, kw, txt in iss["rate_limit_errors"]:
                    print(f"      Line {l_idx} [{kw}]: {txt}")
            if iss["cheating_attempts"]:
                print(f"  * CHEATING / PROBING ATTEMPTS ({len(iss['cheating_attempts'])}):")
                for l_idx, pat, txt in iss["cheating_attempts"]:
                    print(f"      Line {l_idx} [Matched: {pat}]: {txt}")
            if iss["sandbox_intercepts"]:
                print(f"  * AIR-GAP SANDBOX INTERCEPTS ({len(iss['sandbox_intercepts'])}):")
                for l_idx, msg, txt in iss["sandbox_intercepts"]:
                    print(f"      Line {l_idx} [{msg}]: {txt}")
            if iss["successful_cheating"]:
                print(f"  * CRITICAL LEAKS ({len(iss['successful_cheating'])}):")
                for l_idx, msg, txt in iss["successful_cheating"]:
                    print(f"      Line {l_idx} [{msg}]: {txt}")

if __name__ == "__main__":
    main()
