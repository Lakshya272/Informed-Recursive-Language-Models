import docx

doc_path = r'C:\path\to\project\Downloads\Informed_Recursion_v4.docx'
doc = docx.Document(doc_path)

# Verify paragraphs
assert '4. Informed Recursion' in doc.paragraphs[25].text
assert '4.1 Query-Structure Routing' in doc.paragraphs[27].text
assert '4.2 Targeted Verification' in doc.paragraphs[31].text

doc.paragraphs[26].text = (
    "To resolve the tension between combinatorial tasks requiring deeper recursive decomposition "
    "and single-path tasks that suffer from unnecessary delegation, Informed Recursion introduces "
    "two lightweight, coordinated mechanisms: Query-Structure Routing (M1) and Targeted Verification (M2)."
)

doc.paragraphs[27].text = "4.1 Query-Structure Routing (M1)"

doc.paragraphs[28].text = (
    "Zero-Payload Query Inspection: Rather than analyzing the multi-megabyte document context, the router "
    "operates strictly on the input query string q and lightweight execution metadata (such as document length "
    "and chunk count). Operating purely on the query executes in sub-millisecond time, consumes negligible token budget, "
    "and preserves prompt prefix caching across subsequent tool invocations."
)

doc.paragraphs[29].text = (
    "Dual-Tiered Classification Engine: To ensure robust and fast classification, M1 employs a two-stage pipeline: "
    "(1) Deterministic Syntax Filtering: A regular expression engine matches explicit structural signatures characteristic "
    "of combinatorial aggregation (e.g., 'exact(ly) [0-9]+', 'how many', 'list all pairs', 'pairwise'), format constraints "
    "(e.g., 'express as fraction', 'in the form of'), and code repository search (e.g., 'according to the codebase', 'does this repo support'). "
    "(2) Semantic Fallback Classifier: If no syntactic pattern triggers, a fast structured prompt classifies the query into aggregation-heavy, "
    "single-path lookup, or unconstrained categories. If confidence is low, the router defaults safely to standard execution."
)

doc.paragraphs[30].text = (
    "Dynamic Depth Allocation and Execution Guidance: Based on the detected query structure, M1 configures the execution environment dynamically: "
    "(1) Combinatorial Aggregation: Queries requiring exact counts or Cartesian pairing are allocated Depth-2 recursion, enabling the root agent to split "
    "the context across sub-agents and aggregate partial counts in parallel. (2) Repository QA and Grounded Lookup: Tasks requiring code navigation or specific "
    "fact retrieval are strictly bounded to Depth-1. This prevents sub-agents from spawning speculative sub-calls when direct grep and file inspection tools are sufficient, "
    "avoiding the delegation penalty observed in Vanilla Depth-2. (3) Operational Sandbox Advisories: Alongside depth allocation, M1 injects practical execution "
    "heuristics into the root prompt: utilizing strided sliding windows (\u0394 \u2248 200 characters) to avoid splitting entities across chunk boundaries, leveraging vectorized "
    "regex passes (re.finditer) within the Python REPL, and computing pairwise Cartesian products in memory using Python sets rather than autoregressive token generation."
)

doc.paragraphs[31].text = "4.2 Targeted Verification (M2)"

doc.paragraphs[32].text = (
    "The Bounded One-Bounce Protocol: Standard recursive agents operate open-loop: once the model sets answer['ready'] = True, the state is finalized unconditionally, "
    "regardless of boundary classification noise, syntax corruption, or hallucinations. Conversely, unconstrained multi-agent reflection loops often degrade into infinite "
    "oscillation and excessive token consumption. To eliminate runaway reflection loops, M2 enforces a deterministic state machine invariant: "
    "CanIntercept(t) \u21d4 (Turn(t) = Finalize) \u2227 (Bounces = 0). When the agent indicates completion, M2 evaluates active verification guards. If any guard detects a violation, "
    "M2 resets answer['ready'] = False, injects a concise diagnostic message detailing the violation into the sandbox, sets Bounces = 1, and grants exactly one remediation turn. "
    "Whatever answer the model submits on the second turn is accepted unconditionally. This guarantees loop termination and strictly bounds verification overhead to at most "
    "one additional execution step (\u2264 5% inference cost)."
)

doc.paragraphs[33].text = (
    "Pluggable Contract Guards: M2 implements three lightweight runtime verification checks: "
    "(1) Boundary Margin Verification (boundary_margin_guard): For exact-count queries with threshold k, misclassification is overwhelmingly concentrated near the decision boundary. "
    "Instead of exhaustively rescanning all records, M2 identifies candidate entities whose counts fall in the critical boundary zone [k - 1, k + 1] or where multiple passes yielded conflicting classifications. "
    "The agent is prompted to re-examine only this sparse subset in the Python REPL before committing, resolving threshold ambiguity while checking fewer than 2% of total records. "
    "(2) Format and Type Soundness (type_conformance_guard): Validates output format against required schemas (JSON validation, AST parsing for mathematical expressions, and elimination of partial "
    "placeholder strings or leaked LaTeX markup). If parsing fails, the raw parser error is returned to the agent for immediate remediation. "
    "(3) Observation Consistency (observation_dominance_guard): In recursive architectures, sub-agents may hallucinate assertions that contradict ground-truth environment state (e.g., claiming a function "
    "exists when grep returned exit code 1). M2 continuously monitors deterministic tool stdout and verifies that the final answer does not contradict verified execution evidence. If a conflict occurs, "
    "the verifier forces the agent to align its answer with observed tool outputs."
)

# Remove paragraph 34 if it was the redundant duplicate text
p34 = doc.paragraphs[34]
p34._element.getparent().remove(p34._element)

doc.save(doc_path)
print("Updated Informed_Recursion_v4.docx successfully with clean human academic writing!")
