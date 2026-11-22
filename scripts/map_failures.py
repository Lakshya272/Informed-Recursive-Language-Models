import json
from pathlib import Path

# Load all 13 tasks details
with open('data/longbench_v2/codeqa_tasks_cache.json', encoding='utf-8') as f:
    task_cache = {t['_id']: t for t in json.load(f)}

all_13 = [
    ('66ebd3ba5a08c7b9b35e0446', 'Instant3D vs OpenLRM', 'BOTH'),
    ('66ebdd1c5a08c7b9b35e113b', 'LLaMA-Factory template/DPO', 'BOTH'),
    ('66ec3644821e116aacb1c312', 'DynamiCrafter temporal classes', 'BOTH'),
    ('66f40c5e821e116aacb30ad2', 'PETSc unsupported Krylov solver', 'BOTH'),
    ('66f57379821e116aacb33b7a', 'ggplot plotting scenario', 'BOTH'),
    ('66fa6702bb02136c067c6abb', 'Collaborative sensing contributions', 'BOTH'),
    ('66fa788abb02136c067c6d75', 'Collaborative perception problems', 'BOTH'),
    ('66fa7c81bb02136c067c6e09', 'Collaborative sensing delay/STAR', 'D1_ONLY'),
    ('6708ae87bb02136c067d1847', 'Alpa pipeline parallel layer construction', 'D1_ONLY'),
    ('66ecf139821e116aacb1e0e1', 'Website structure - not implemented email', 'D2_ONLY'),
    ('66f39ac5821e116aacb2da81', 'AMReX external solvers', 'D2_ONLY'),
    ('66fa700bbb02136c067c6c06', 'V2V4Real codebase advantages', 'D2_ONLY'),
    ('670cb73fbb02136c067d2502', 'Pandas TestEval eval() comparison', 'D2_ONLY'),
]

# Let's check how the previous audit categorized them in Step 6626:
# Step 6626 had:
# Cat 1 (Parametric Prior): D1=0, D2=2
# Cat 2 (Absence Verification): D1=2, D2=3
# Cat 3 (Distractor Salience): D1=2, D2=2
# Cat 4 (Component Boundary): D1=2, D2=2
# Cat 5 (README vs Reality): D1=1, D2=2
# Cat 6 (Test Fixture): D1=2, D2=2

# Notice the tasks cited in Step 6626 text:
# Archetype Cat 1: 66f39ac5 (AMReX)
# Archetype Cat 2: 66ecf139 (Web Full-Stack)
# Archetype Cat 3: 66ebdd1c (LLaMA-Factory)
# Archetype Cat 4: 66ec3644 (DynamiCrafter)
# Archetype Cat 5: 66fa700b (V2V4Real)
# Archetype Cat 6: 670cb73f (Pandas)

print("Let's map all 13 tasks to the 6 categories carefully.")
