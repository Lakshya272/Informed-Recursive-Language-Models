#!/usr/bin/env python3
"""Run direct Base Model evaluation on LongCoT-mini (Zero-Shot CoT without RLM/REPL).

Reproduces the paper's Base Model row in Table 2.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from openai import OpenAI
import google.auth
import google.auth.transport.requests

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

LONGCOT_SRC = Path(os.environ.get("LONGCOT_ROOT", str(REPO_ROOT / "third_party" / "longcot")))

sys.path.insert(0, str(LONGCOT_SRC))
from src._types import Question
from src._verifier import verify
from src._parsing import extract_solution

DEFAULT_VERTEX_MODEL = "google/gemini-3.8-flash"
DEFAULT_VERTEX_PROJECT_ID = "YOUR_GCP_PROJECT_ID"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate direct Base Model on LongCoT-mini.")
    parser.add_argument("--domains", nargs="+", default=["all"], help="Domains to run.")
    parser.add_argument("--num-per-domain", type=int, default=10, help="Questions per domain.")
    parser.add_argument("--model", default=DEFAULT_VERTEX_MODEL, help="Model name.")
    parser.add_argument("--project-id", default=DEFAULT_VERTEX_PROJECT_ID, help="GCP project ID.")
    parser.add_argument("--thinking-level", default="medium", choices=("low", "medium", "high"), help="Thinking level.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def load_longcot_questions(domains: list[str], num_per_domain: int) -> list[Question]:
    all_domains = ["logic", "math", "cs", "chemistry", "chess"]
    target_domains = all_domains if "all" in domains else [d for d in domains if d in all_domains]
    
    questions: list[Question] = []
    data_root = LONGCOT_SRC / "src" / "data"
    
    for dom in target_domains:
        json_path = data_root / dom / "easy.json"
        if not json_path.exists():
            continue
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        dom_qs = data.get("questions", [])
        if num_per_domain > 0:
            dom_qs = dom_qs[:num_per_domain]
            
        for q in dom_qs:
            questions.append(
                Question(
                    question_id=str(q["question_id"]),
                    domain=dom,
                    difficulty="easy",
                    prompt=q["prompt"],
                    problem=q.get("problem"),
                    answer=q.get("answer"),
                )
            )
    return questions


def main() -> None:
    args = parse_args()
    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    total_q_label = f"npd{args.num_per_domain}" if args.num_per_domain > 0 else "all"
    run_dir = REPO_ROOT / "results" / "longcot" / "baseline"
    run_dir.mkdir(parents=True, exist_ok=True)
    
    questions = load_longcot_questions(args.domains, args.num_per_domain)
    print("=" * 90)
    print("STARTING DIRECT BASE MODEL RUN ON LONGCOT-MINI (No REPL / Zero-Shot CoT)")
    print(f"Run ID: {run_id}")
    print(f"Questions: {len(questions)} | Model: {args.model}")
    print("=" * 90)
    
    credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    req = google.auth.transport.requests.Request()
    credentials.refresh(req)
    
    client = OpenAI(
        base_url=f"https://aiplatform.googleapis.com/v1/projects/{args.project_id}/locations/global/endpoints/openapi",
        api_key=credentials.token,
    )
    
    results_path = run_dir / "task_results.jsonl"
    domain_correct = {d: 0 for d in ["logic", "math", "cs", "chemistry", "chess"]}
    domain_total = {d: 0 for d in ["logic", "math", "cs", "chemistry", "chess"]}
    
    start_all = time.time()
    for idx, q in enumerate(questions, 1):
        print(f"\n[{idx}/{len(questions)}] Domain: {q.domain} | ID: {q.question_id}")
        t0 = time.time()
        
        # Refresh token if needed
        if credentials.expired or (credentials.expiry and credentials.expiry.timestamp() - time.time() < 300):
            credentials.refresh(req)
            client.api_key = credentials.token
            
        is_correct = False
        pred_text = ""
        cost = 0.0
        try:
            # Paper instruction for LongCoT base model
            resp = client.chat.completions.create(
                model=args.model,
                messages=[
                    {"role": "system", "content": "You are an expert reasoning system. Solve the problem carefully and provide the final answer at the end in the exact format: solution = ..."},
                    {"role": "user", "content": q.prompt},
                ],
                temperature=0.0,
                extra_body={"thinking": {"type": "enabled" if args.thinking_level != "low" else "disabled"}},
            )
            pred_text = resp.choices[0].message.content or ""
            
            # Pricing
            usage = resp.usage
            inp = usage.prompt_tokens if usage else 0
            out = usage.completion_tokens if usage else 0
            cost = (inp * (0.15 / 1e6 if inp > 128000 else 0.075 / 1e6)) + (out * 0.60 / 1e6)
            
            try:
                is_correct = verify(q, pred_text)
            except Exception:
                is_correct = False
                
            if not is_correct:
                clean = extract_solution(pred_text)
                if clean:
                    try:
                        is_correct = verify(q, clean)
                    except Exception:
                        pass
                if not is_correct and not pred_text.startswith("solution ="):
                    try:
                        is_correct = verify(q, f"solution = {pred_text}")
                    except Exception:
                        pass
        except Exception as exc:
            print(f"  Error: {exc}")
            
        elapsed = time.time() - t0
        domain_total[q.domain] = domain_total.get(q.domain, 0) + 1
        if is_correct:
            domain_correct[q.domain] = domain_correct.get(q.domain, 0) + 1
            
        print(f"   -> Result: {'CORRECT [PASS]' if is_correct else 'INCORRECT [FAIL]'} | Time: {elapsed:.1f}s | Cost: ${cost:.4f}")
        
        rec = {
            "question_id": q.question_id,
            "domain": q.domain,
            "difficulty": q.difficulty,
            "is_correct": is_correct,
            "prediction": pred_text[:1000],
            "total_cost_usd": cost,
            "execution_time_s": elapsed,
        }
        with open(results_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            
    total_time = time.time() - start_all
    total_correct = sum(domain_correct.values())
    total_eval = sum(domain_total.values())
    acc = total_correct / total_eval if total_eval > 0 else 0.0
    
    summary = {
        "run_id": run_id,
        "type": "base_model",
        "total_questions": total_eval,
        "overall_accuracy": acc,
        "domain_accuracies": {d: (domain_correct[d] / domain_total[d] if domain_total[d] > 0 else 0.0) for d in domain_total},
        "total_time_seconds": total_time,
    }
    with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        
    print("\n" + "=" * 90)
    print(f"BASE MODEL RUN COMPLETED | Overall Accuracy: {acc:.2%} ({total_correct}/{total_eval})")
    print("=" * 90)


if __name__ == "__main__":
    main()
