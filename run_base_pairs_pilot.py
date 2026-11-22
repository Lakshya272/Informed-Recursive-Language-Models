import json, re, datetime, os, time
from collections import defaultdict
import dateutil.parser
from openai import OpenAI
import google.auth
import google.auth.transport.requests

# 1. Load the 32K context window
with open('oolong_32k_context_0.json', 'r', encoding='utf-8') as f:
    d = json.load(f)

context_raw = d['context']
context_labeled = d['context_with_labels']

# 2. Parse labeled data to get ground truth
parsed = []
pattern = re.compile(r'Date:\s*(.*?)\s*\|\|\s*User:\s*(.*?)\s*\|\|\s*Instance:\s*(.*?)\s*\|\|\s*Label:\s*(.*)')

for l in context_labeled.split('\n'):
    m = pattern.match(l.strip())
    if m:
        dt = dateutil.parser.parse(m.group(1)).date()
        parsed.append({
            'date': dt,
            'user': m.group(2).strip(),
            'instance': m.group(3).strip(),
            'label': m.group(4).strip()
        })

users = defaultdict(list)
for item in parsed:
    users[item['user']].append(item)

user_ids = sorted(list(users.keys()), key=lambda x: int(x))

def get_pairs_symmetric(predicate):
    valid_users = [u for u in user_ids if predicate(users[u])]
    pairs = set()
    for i in range(len(valid_users)):
        for j in range(i + 1, len(valid_users)):
            u1, u2 = valid_users[i], valid_users[j]
            pairs.add((min(u1, u2, key=lambda x: int(x)), max(u1, u2, key=lambda x: int(x))))
    return pairs

def get_pairs_asymmetric(pred_a, pred_b):
    users_a = set(u for u in user_ids if pred_a(users[u]))
    users_b = set(u for u in user_ids if pred_b(users[u]))
    pairs = set()
    for u1 in user_ids:
        for u2 in user_ids:
            if int(u1) < int(u2):
                if (u1 in users_a and u2 in users_b) or (u1 in users_b and u2 in users_a):
                    pairs.add((u1, u2))
    return pairs

# 3. Define the 10 selected tasks from Appendix D.1
TASKS = {
    1: {
        "title": "Task 1 (numeric value or location)",
        "query": (
            "In the above data, list all pairs of user IDs (no duplicate pairs, list lower ID first) "
            "where both users have at least one instance with a numeric value or location. "
            "Each of the questions can be labelled as one of the labels (the data does not provide the labels, "
            "you need to figure out the label from the semantics of the question): description and abstract concept, "
            "entity, human being, numeric value, location, abbreviation. In your answer, list all pairs in the "
            "format (user_id_1, user_id_2), separated by newlines."
        ),
        "gold_fn": lambda: get_pairs_symmetric(lambda insts: any(i['label'] in ('numeric value', 'location') for i in insts))
    },
    2: {
        "title": "Task 2 (entity or human being)",
        "query": (
            "In the above data, list all pairs of user IDs (no duplicate pairs, list lower ID first) "
            "where both users have at least one instance with an entity or human being. "
            "Each of the questions can be labelled as one of the labels (the data does not provide the labels, "
            "you need to figure out the label from the semantics of the question): description and abstract concept, "
            "entity, human being, numeric value, location, abbreviation. In your answer, list all pairs in the "
            "format (user_id_1, user_id_2), separated by newlines."
        ),
        "gold_fn": lambda: get_pairs_symmetric(lambda insts: any(i['label'] in ('entity', 'human being') for i in insts))
    },
    3: {
        "title": "Task 3 (description or abbreviation)",
        "query": (
            "In the above data, list all pairs of user IDs (no duplicate pairs, list lower ID first) "
            "where both users have at least one instance with a description and abstract concept or abbreviation. "
            "Each of the questions can be labelled as one of the labels (the data does not provide the labels, "
            "you need to figure out the label from the semantics of the question): description and abstract concept, "
            "entity, human being, numeric value, location, abbreviation. In your answer, list all pairs in the "
            "format (user_id_1, user_id_2), separated by newlines."
        ),
        "gold_fn": lambda: get_pairs_symmetric(lambda insts: any(i['label'] in ('description and abstract concept', 'abbreviation') for i in insts))
    },
    4: {
        "title": "Task 4 (human being or location, human after Jan 6 2023)",
        "query": (
            "In the above data, list all pairs of user IDs (no duplicate pairs, list lower ID first) "
            "where both users have at least one instance with a human being or location, and all instances "
            "that are a human being for both users must be after January 6, 2023. "
            "Each of the questions can be labelled as one of the labels (the data does not provide the labels, "
            "you need to figure out the label from the semantics of the question): description and abstract concept, "
            "entity, human being, numeric value, location, abbreviation. In your answer, list all pairs in the "
            "format (user_id_1, user_id_2), separated by newlines."
        ),
        "gold_fn": lambda: get_pairs_symmetric(
            lambda insts: any(i['label'] in ('human being', 'location') for i in insts) and
                          all(i['date'] > datetime.date(2023, 1, 6) for i in insts if i['label'] == 'human being')
        )
    },
    5: {
        "title": "Task 5 (entity or numeric value, entity before Mar 15 2023)",
        "query": (
            "In the above data, list all pairs of user IDs (no duplicate pairs, list lower ID first) "
            "where both users have at least one instance with an entity or numeric value, and all instances "
            "that are an entity for both users must be before March 15, 2023. "
            "Each of the questions can be labelled as one of the labels (the data does not provide the labels, "
            "you need to figure out the label from the semantics of the question): description and abstract concept, "
            "entity, human being, numeric value, location, abbreviation. In your answer, list all pairs in the "
            "format (user_id_1, user_id_2), separated by newlines."
        ),
        "gold_fn": lambda: get_pairs_symmetric(
            lambda insts: any(i['label'] in ('entity', 'numeric value') for i in insts) and
                          all(i['date'] < datetime.date(2023, 3, 15) for i in insts if i['label'] == 'entity')
        )
    },
    6: {
        "title": "Task 6 (location or abbreviation)",
        "query": (
            "In the above data, list all pairs of user IDs (no duplicate pairs, list lower ID first) "
            "where both users have at least one instance with a location or abbreviation. "
            "Each of the questions can be labelled as one of the labels (the data does not provide the labels, "
            "you need to figure out the label from the semantics of the question): description and abstract concept, "
            "entity, human being, numeric value, location, abbreviation. In your answer, list all pairs in the "
            "format (user_id_1, user_id_2), separated by newlines."
        ),
        "gold_fn": lambda: get_pairs_symmetric(lambda insts: any(i['label'] in ('location', 'abbreviation') for i in insts))
    },
    7: {
        "title": "Task 7 (description or numeric value, numeric after Feb 1 2023)",
        "query": (
            "In the above data, list all pairs of user IDs (no duplicate pairs, list lower ID first) "
            "where both users have at least one instance with a description and abstract concept or numeric value, "
            "and all instances that are a numeric value for both users must be after February 1, 2023. "
            "Each of the questions can be labelled as one of the labels (the data does not provide the labels, "
            "you need to figure out the label from the semantics of the question): description and abstract concept, "
            "entity, human being, numeric value, location, abbreviation. In your answer, list all pairs in the "
            "format (user_id_1, user_id_2), separated by newlines."
        ),
        "gold_fn": lambda: get_pairs_symmetric(
            lambda insts: any(i['label'] in ('description and abstract concept', 'numeric value') for i in insts) and
                          all(i['date'] > datetime.date(2023, 2, 1) for i in insts if i['label'] == 'numeric value')
        )
    },
    8: {
        "title": "Task 8 (human being or description)",
        "query": (
            "In the above data, list all pairs of user IDs (no duplicate pairs, list lower ID first) "
            "where both users have at least one instance with a human being or description and abstract concept. "
            "Each of the questions can be labelled as one of the labels (the data does not provide the labels, "
            "you need to figure out the label from the semantics of the question): description and abstract concept, "
            "entity, human being, numeric value, location, abbreviation. In your answer, list all pairs in the "
            "format (user_id_1, user_id_2), separated by newlines."
        ),
        "gold_fn": lambda: get_pairs_symmetric(lambda insts: any(i['label'] in ('human being', 'description and abstract concept') for i in insts))
    },
    11: {
        "title": "Task 11 (one >=1 entity & >=1 abbr, other ==1 entity)",
        "query": (
            "In the above data, list all pairs of user IDs (no duplicate pairs, list lower ID first) "
            "such that one user has at least one instance with entity and one with abbreviation, "
            "and the other user has exactly one instance with entity. "
            "Each of the questions can be labelled as one of the labels (the data does not provide the labels, "
            "you need to figure out the label from the semantics of the question): description and abstract concept, "
            "entity, human being, numeric value, location, abbreviation. In your answer, list all pairs in the "
            "format (user_id_1, user_id_2), separated by newlines."
        ),
        "gold_fn": lambda: get_pairs_asymmetric(
            lambda insts: any(i['label'] == 'entity' for i in insts) and any(i['label'] == 'abbreviation' for i in insts),
            lambda insts: sum(1 for i in insts if i['label'] == 'entity') == 1
        )
    },
    12: {
        "title": "Task 12 (one >=2 numeric, other >=1 loc & >=1 human)",
        "query": (
            "In the above data, list all pairs of user IDs (no duplicate pairs, list lower ID first) "
            "such that one user has at least two instances with numeric value, and the other user has "
            "at least one instance with location and at least one instance with human being. "
            "Each of the questions can be labelled as one of the labels (the data does not provide the labels, "
            "you need to figure out the label from the semantics of the question): description and abstract concept, "
            "entity, human being, numeric value, location, abbreviation. In your answer, list all pairs in the "
            "format (user_id_1, user_id_2), separated by newlines."
        ),
        "gold_fn": lambda: get_pairs_asymmetric(
            lambda insts: sum(1 for i in insts if i['label'] == 'numeric value') >= 2,
            lambda insts: any(i['label'] == 'location' for i in insts) and any(i['label'] == 'human being' for i in insts)
        )
    },
}

# 4. Scorer
def parse_predicted_pairs(text):
    pairs = set()
    matches = re.findall(r'\(?\s*(\d+)\s*,\s*(\d+)\s*\)?', text)
    for u1, u2 in matches:
        pair = (min(u1, u2, key=lambda x: int(x)), max(u1, u2, key=lambda x: int(x)))
        pairs.add(pair)
    return pairs

def compute_f1(pred_pairs, gold_pairs):
    if not pred_pairs and not gold_pairs:
        return 1.0, 1.0, 1.0
    if not pred_pairs or not gold_pairs:
        return 0.0, 0.0, 0.0
    tp = len(pred_pairs.intersection(gold_pairs))
    precision = tp / len(pred_pairs)
    recall = tp / len(gold_pairs)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1

# 5. Client setup
credentials, project = google.auth.default(scopes=['https://www.googleapis.com/auth/cloud-platform'])
request = google.auth.transport.requests.Request()
credentials.refresh(request)
token = credentials.token

client = OpenAI(
    base_url='https://aiplatform.googleapis.com/v1/projects/YOUR_GCP_PROJECT_ID/locations/global/endpoints/openapi',
    api_key=token,
)

out_dir = os.path.join('results', 'base_pairs_pilot_32k')
os.makedirs(out_dir, exist_ok=True)

results = []
task_keys = sorted(TASKS.keys())

print(f"Starting direct base-model pilot on {len(task_keys)} OOLONG-Pairs tasks at 32K context...")
print("Model: google/gemini-3.8-flash (zero-shot, no RLM, no REPL)\n")

for idx in task_keys:
    task_info = TASKS[idx]
    title = task_info["title"]
    query = task_info["query"]
    gold_pairs = task_info["gold_fn"]()
    
    prompt = f"{context_raw}\n\nQuestion: {query}"
    print(f"[{idx}/{len(task_keys)}] Running {title}...")
    print(f"   Context length: {len(context_raw)} chars | Gold pairs: {len(gold_pairs)}")
    
    t0 = time.time()
    try:
        # Refresh token periodically if needed
        credentials.refresh(request)
        client.api_key = credentials.token
        
        response = client.chat.completions.create(
            model='google/gemini-3.8-flash',
            messages=[{'role': 'user', 'content': prompt}],
            max_tokens=4096,
        )
        t_elapsed = time.time() - t0
        raw_answer = response.choices[0].message.content or ""
        
        pred_pairs = parse_predicted_pairs(raw_answer)
        precision, recall, f1 = compute_f1(pred_pairs, gold_pairs)
        
        print(f"   -> Elapsed: {t_elapsed:.1f}s | Pred pairs: {len(pred_pairs)} | TP: {len(pred_pairs.intersection(gold_pairs))}")
        print(f"   -> Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")
        
        res_entry = {
            "task_index": idx,
            "title": title,
            "gold_pairs_count": len(gold_pairs),
            "pred_pairs_count": len(pred_pairs),
            "tp_count": len(pred_pairs.intersection(gold_pairs)),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "elapsed_seconds": t_elapsed,
            "raw_answer_preview": raw_answer[:500],
            "raw_answer_full": raw_answer,
            "gold_pairs_sample": sorted(list(gold_pairs), key=lambda x: (int(x[0]), int(x[1])))[:20]
        }
        results.append(res_entry)
    except Exception as e:
        print(f"   -> ERROR on Task {idx}: {e}")
        results.append({
            "task_index": idx,
            "title": title,
            "error": str(e),
            "f1": 0.0
        })
    print()

# Save final results
res_file = os.path.join(out_dir, "pilot_summary.json")
with open(res_file, 'w', encoding='utf-8') as f:
    json.dump(results, f, indent=2)

mean_f1 = sum(r.get("f1", 0.0) for r in results) / len(results)
print("=" * 60)
print(f"PILOT COMPLETE! Mean F1 across {len(results)} tasks: {mean_f1:.4f} ({mean_f1*100:.2f}%)")
print(f"Results saved to: {res_file}")
print("=" * 60)
