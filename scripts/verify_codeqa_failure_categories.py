import json
from pathlib import Path
from collections import defaultdict

# The 13 unique failure tasks across D1 and D2:
# 7 failed in both:
#   66f40c5e: PETSc unsupported Krylov solver -> Cat 2 (Absence / Negative Verification)
#   66f57379: ggplot application scenario -> Cat 6 (Test Fixture / Code Scoping)
#   66fa788a: Collaborative perception problems -> Cat 4 (Component Boundary Misattribution)
#   66ebdd1c: LLaMA-Factory training template -> Cat 3 (Distractor Salience: dpo_en_demo.json)
#   66ec3644: DynamiCrafter temporal dynamics -> Cat 4 (Component Boundary Misattribution: MotionRegulator vs TemporalSync)
#   66ebd3ba: Instant3D vs OpenLRM -> Cat 3 (Distractor Salience: hybrid datasets tradeoff)
#   66fa6702: Collaborative sensing contributions -> Cat 5 (README vs Reality: benchmark vs dataset)

# 2 failed in D1 ONLY (succeeded in D2):
#   66fa7c81: Collaborative sensing delay/STAR -> Cat 2 (Absence / Negative Verification)
#   6708ae87: Alpa pipeline DP optimization -> Cat 6 (Test Fixture / Matrix Scoping)

# 4 failed in D2 ONLY (succeeded in D1):
#   66f39ac5: AMReX external solvers -> Cat 1 (Parametric Prior Hallucination via Sub-LLM)
#   66ecf139: Website structure (email not implemented) -> Cat 2 (Absence / Negative Verification)
#   66fa700b: V2V4Real codebase advantages -> Cat 5 (README vs Reality)
#   670cb73f: Pandas TestEval eval() -> Cat 6 (Test Fixture & Matrix Scoping)

TASK_CATEGORIES = {
    # Cat 1: Parametric Prior Hallucination
    '66f39ac5': (1, "Parametric Prior Hallucination", "AMReX external solvers"),
    
    # Cat 2: Absence / Negative Verification
    '66f40c5e': (2, "Absence / Negative Verification", "PETSc unsupported Krylov solver"),
    '66ecf139': (2, "Absence / Negative Verification", "Website structure (email NOT implemented)"),
    '66fa7c81': (2, "Absence / Negative Verification", "Collaborative sensing delay/STAR"),
    
    # Cat 3: Distractor Salience / Keyword Trap
    '66ebdd1c': (3, "Distractor Salience", "LLaMA-Factory (dpo_en_demo.json)"),
    '66ebd3ba': (3, "Distractor Salience", "Instant3D vs OpenLRM hybrid datasets"),
    
    # Cat 4: Component Boundary Misattribution
    '66ec3644': (4, "Component Boundary Misattribution", "DynamiCrafter (MotionRegulator vs TemporalSync)"),
    '66fa788a': (4, "Component Boundary Misattribution", "Collaborative perception (communication vs spatial alignment)"),
    
    # Cat 5: High-Level README vs. Repo Reality
    '66fa6702': (5, "README vs. Reality", "Collaborative sensing contributions (benchmark vs dataset)"),
    '66fa700b': (5, "README vs. Reality", "V2V4Real advantages (README benchmark claims)"),
    
    # Cat 6: Test Fixture & Matrix Scoping
    '66f57379': (6, "Test Fixture Scoping", "ggplot facet / threshold application scenario"),
    '6708ae87': (6, "Test Fixture Scoping", "Alpa pipeline parallel layer construction DP"),
    '670cb73f': (6, "Test Fixture Scoping", "Pandas TestEval eval() xfail matrix"),
}

# Verify with task_results.jsonl from depth-1 and depth-2
p_d1 = Path('results/codeqa/depth-1/task_results.jsonl')
p_d2 = Path('results/codeqa/depth-2/task_results.jsonl')

with open(p_d1, encoding='utf-8') as f:
    d1_records = [json.loads(l) for l in f if l.strip()]
with open(p_d2, encoding='utf-8') as f:
    d2_records = [json.loads(l) for l in f if l.strip()]

d1_fails = [r['task_id'] for r in d1_records if not r.get('is_correct') and r.get('score', 0) != 1.0]
d2_fails = [r['task_id'] for r in d2_records if not r.get('is_correct') and r.get('score', 0) != 1.0]

print(f"Verified D1 failures from disk: {len(d1_fails)}")
print(f"Verified D2 failures from disk: {len(d2_fails)}")

# Group by category
cat_names = [
    "1. Parametric Prior Hallucination",
    "2. Absence / Negative Verification",
    "3. Distractor Salience / Keyword Trap",
    "4. Component Boundary Misattribution",
    "5. High-Level README vs. Repo Reality",
    "6. Test Fixture & Matrix Scoping",
]

cat_d1_tasks = defaultdict(list)
cat_d2_tasks = defaultdict(list)

for tid in d1_fails:
    prefix = tid[:8]
    cat_id, _, _ = TASK_CATEGORIES[prefix]
    cat_d1_tasks[cat_id].append(prefix)

for tid in d2_fails:
    prefix = tid[:8]
    cat_id, _, _ = TASK_CATEGORIES[prefix]
    cat_d2_tasks[cat_id].append(prefix)

print("\n" + "=" * 95)
print(f"{'Category':<42} | {'D1 Count':<8} | {'D2 Count':<8} | {'Delta':<6} | {'Tasks in D1':<15} | {'Tasks in D2'}")
print("=" * 95)

total_d1 = 0
total_d2 = 0

for c_idx in range(1, 7):
    t_d1 = cat_d1_tasks[c_idx]
    t_d2 = cat_d2_tasks[c_idx]
    c_d1 = len(t_d1)
    c_d2 = len(t_d2)
    delta = c_d2 - c_d1
    total_d1 += c_d1
    total_d2 += c_d2
    delta_str = f"+{delta}" if delta > 0 else str(delta)
    cname = cat_names[c_idx - 1]
    t_d1_short = ", ".join(t[:8] for t in t_d1) if t_d1 else "(none)"
    t_d2_short = ", ".join(t[:8] for t in t_d2) if t_d2 else "(none)"
    print(f"{cname:<42} | {c_d1:<8} | {c_d2:<8} | {delta_str:<6} | {t_d1_short:<15} | {t_d2_short}")

print("-" * 95)
delta_total = total_d2 - total_d1
delta_total_str = f"+{delta_total}" if delta_total > 0 else str(delta_total)
print(f"{'Total':<42} | {total_d1:<8} | {total_d2:<8} | {delta_total_str:<6} | {total_d1} tasks        | {total_d2} tasks")
print("=" * 95)
