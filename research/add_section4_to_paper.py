import docx
from pathlib import Path

doc_path = Path(r"C:\path\to\project\OneDrive\Desktop\RLM paper.docx")
doc = docx.Document(str(doc_path))

# Helper to add bold heading matching the existing style
def add_section_heading(text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = True

def add_body_paragraph(text):
    p = doc.add_paragraph()
    p.add_run(text)

# Add blank spacing if needed
doc.add_paragraph()

# Section 4 Title
add_section_heading("4. Task-Conditioned Metareasoning: The Contract Architecture")

add_body_paragraph(
    "The negative results and error characterizations of Section 3 rule out a uniform, task-agnostic "
    "supervisory layer. Rather than a monolithic state tracker or a rigid recursion hierarchy, the empirical "
    "behavior across our benchmarks demands a modular, two-stage architecture: an upfront task-structure "
    "classifier (M1) that extracts a behavioral contract and seeds an advisory plan prior, coupled with "
    "targeted, domain-native intercept guards (M2) that verify contract compliance before the root model "
    "commits its final answer."
)

# Subsection 4.1
add_section_heading("4.1 The Rejection of Task-Agnostic State Tracking")

add_body_paragraph(
    "We initially explored a uniform state object—maintaining explicit fields for objective, open questions, "
    "confidence, a closed list of visited chunks, and a coverage-gated stopping criterion—instantiated in the "
    "REPL namespace across all tasks. This design was premised on two widely cited failure hypotheses: that "
    "long-context agents terminate prematurely before reading the full context, and that agents waste "
    "substantial computation re-querying previously inspected chunks."
)

add_body_paragraph(
    "Both premises were falsified by our trajectory instrumentation:"
)

add_body_paragraph(
    "1. Premature termination is not the source of count failures. On the lowest-performing exact-count "
    "tasks in OOLONG and OOLONG-Pairs, the model achieved 93% to 100% context coverage prior to emitting a "
    "final answer. The catastrophic performance drop on exact-count tasks was driven not by unread text, but "
    "by the Cartesian error propagation law established in Section 3.2: a marginal classification error on "
    "just one or two borderline users near the count threshold (Err_C = 1) is multiplied across the entire "
    "complementary set (|U_E|), inflating into hundreds or thousands of pair-level false positives and false "
    "negatives (E_gross = |U_E| * Err_C + |U_C| * Err_E - Delta_overlap)."
)

add_body_paragraph(
    "2. Local subcall redundancy does not cause reasoning failures. In an interactive Python REPL, models "
    "naturally assign intermediate outputs to local data structures (dictionaries, lists, sets). Subcall "
    "repetition across single-task trajectories remained minimal (1.7% to 3.1% micro-redundancy on TREC-coarse), "
    "indicating that the REPL namespace itself functions as an effective implicit closed list for localized search."
)

add_body_paragraph(
    "Imposing a mandatory, universal State schema across all turns added substantial prompt overhead without "
    "addressing the actual mechanism of failure. We therefore abandoned task-agnostic state tracking in favor "
    "of targeted interventions conditioned on the structural topology of the task."
)

# Subsection 4.2
add_section_heading("4.2 M1: Epistemic Topology Routing via Progressive Sampling")

add_body_paragraph(
    "The primary function of M1 is to classify the computational topology of the incoming task into one of "
    "three operational regimes: (1) non-monotonic exact-count or combinatorial predicates (OOLONG-Pairs, exact "
    "enumeration); (2) format- and completeness-sensitive symbolic derivations (LongCoT-mini, exact algebra, "
    "chemical SMILES); and (3) grounded codebase and repository verification (CodeQA, document-grounded fact checking)."
)

add_body_paragraph(
    "Avoiding Arbitrary Sampling Windows. A common failure mode in router design is conditioning on an "
    "arbitrary character prefix (such as the first 2,000 characters). This introduces an indefensible "
    "hyperparameter that either truncates critical context in documents with large preamble headers or incurs "
    "unnecessary latency on short, self-contained queries. Instead, M1 operates via hierarchical progressive probing:"
)

add_body_paragraph(
    "• Stage 0 (Zero-Cost Metadata): The classifier inspects only the query string and lightweight runtime "
    "metadata (total byte length, line count, detected MIME/file format). For approximately 80% of benchmark "
    "queries, syntactic indicators alone (\"list all pairs where exactly one...\", \"prove that\", \"express as a fraction\") "
    "decisively determine the computational archetype without reading any context payload.\n"
    "• Stage 1 (Structural Boundary Sampling): When query semantics are ambiguous (such as general software repository "
    "questions), M1 inspects structural anchors—specifically module docstrings, table schemas, and table-of-contents "
    "indices—rather than arbitrary contiguous token slices.\n"
    "• Stage 2 (Query-Guided Probe): If classification confidence remains low, M1 executes a single targeted grep or "
    "schema probe before committing to a task classification."
)

add_body_paragraph(
    "The Depth-2 Dilemma and Advisory Nudging. Our findings in Sections 3.3 and 3.4 revealed that forcing "
    "multi-tier recursion (Depth-2) uniformly degrades performance on single-path and verification tasks. On "
    "LongCoT-mini, models called rlm_query zero times across 50 trajectories; the mere presence of recursive "
    "delegation scaffolding diluted model attention and degraded accuracy from 84.0% to 72.0%. On CodeQA, "
    "spawning ungrounded recursive sub-calls induced parametric prior override."
)

add_body_paragraph(
    "When a problem can be decomposed into an embarrassingly parallel reduction (such as scanning independent lines "
    "in a 64K text), an iterative Python loop within a single REPL session strictly dominates recursive delegation: "
    "it incurs zero context-switching latency, shares variable memory natively, and avoids prompt mass tax. "
    "Spawning an rlm_query sub-agent is only rational when a sub-problem itself requires multi-turn exploratory "
    "search over an isolated sub-context (as in graph-traversal web search)."
)

add_body_paragraph(
    "Consequently, M1 does not enforce recursion with an iron fist. Instead, M1 emits an advisory plan prior into "
    "the root scratchpad on Turn 1:\n"
    "• For reductive tasks: \"[STRATEGY ADVISORY: Flat Record Aggregation] Query requires exact count/combinatorial "
    "matching. Recommended strategy: Use local REPL loops and batching. Do not spawn sub-RLM processes.\"\n"
    "• For deep search tasks: \"[STRATEGY ADVISORY: Exploratory Search] Sub-investigations may exceed scratchpad "
    "memory. Consider rlm_query for isolated sub-trees.\"\n\n"
    "The root model retains complete autonomy to accept or deviate from this advice as execution unfolds."
)

# Subsection 4.3
add_section_heading("4.3 M2: Deterministic Contract Guards via Domain Parsers")

add_body_paragraph(
    "M2 acts as an intercept guard at the finalization boundary (when the model attempts to flip answer[\"ready\"] = True). "
    "Crucially, M2 does not rely on fuzzy string heuristics or conversational back-and-forth, which we found prone "
    "to false alarms and output truncation. Instead, M2 enforces deterministic domain contracts:"
)

add_body_paragraph(
    "1. Programmatic Boundary Re-verification (for Non-Monotonic Predicates). Rather than asking the model in "
    "natural language to re-evaluate its entire output—which in our initial pilot caused the model to attempt printing "
    "thousands of pairs into conversational text, truncating output and collapsing recall from 93.1% to 2.9%—M2 isolates "
    "items strictly adjacent to the predicate boundary (users with count k in {target - 1, target, target + 1}). It "
    "instructs the model to re-verify only these borderline items in code and re-execute the pair generation programmatically "
    "within the REPL, preserving full recall while eliminating Cartesian error amplification."
)

add_body_paragraph(
    "2. AST-Level Format Normalization (for Symbolic & Chemical Tasks). String-level pattern matching fails to "
    "distinguish between trivial formatting divergences and substantive mathematical errors. M2 integrates domain-specific "
    "symbolic parsers:\n"
    "• Mathematical Derivations: Draft answers are parsed using SymPy. When plain-text mathematical solutions are required, "
    "M2 detects un-normalized LaTeX macros (\\frac{a}{b}, \\sqrt{x}, \\pi) and prompts the model to simplify expressions into "
    "canonical algebraic text without altering mathematical equivalence.\n"
    "• Chemical Structures: Chemical identifiers are validated directly against the RDKit chemistry engine (Chem.MolFromSmiles). "
    "If a proposed SMILES string violates valence rules or chemical syntax, M2 intercepts finalization and returns the exact "
    "RDKit parser error, enabling immediate programmatic correction."
)

add_body_paragraph(
    "3. Grounded Evidence Preference (for Code and Document Verification). To prevent parametric prior override, M2 "
    "monitors the REPL stdout stream. If the root model selects an option or asserts a repository capability that conflicts "
    "with its own directly printed file inspections (e.g., choosing a solver whose absence was confirmed via grep), M2 intercepts "
    "finalization and enforces evidence preference: the model must trust directly verified file evidence over speculative, "
    "ungrounded sub-call assertions."
)

# Subsection 4.4
add_section_heading("4.4 Subcall Deduplication as a Cost-Reduction Invariant")

add_body_paragraph(
    "While our findings demonstrated that subcall redundancy is not the root cause of reasoning failures in local code "
    "sandboxes, redundant queries nonetheless represent a significant financial cost in long-context workloads. To address "
    "this without perturbing model reasoning, we implement a transparent closed-list hash cache (completed_hashes) at the REPL "
    "harness level. When the agent issues an llm_query or batched query identical to an earlier prompt in the same trajectory, "
    "the harness intercepts the call and serves the cached result with zero API latency and zero token expenditure. This cleanly "
    "separates accuracy optimization (handled by M1/M2 contract enforcement) from cost efficiency (handled by transparent "
    "subcall deduplication)."
)

# Save back to docx
doc.save(str(doc_path))
print(f"Successfully saved updated document with {len(doc.paragraphs)} paragraphs to {doc_path}")
