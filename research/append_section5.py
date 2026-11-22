import docx
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

def append_section_5():
    doc_path = r'C:\path\to\project\OneDrive\Desktop\RLM paper.docx'
    doc = Document(doc_path)

    # Helper function to add headings matching document format
    def add_heading(text, level=2):
        p = doc.add_paragraph()
        run = p.add_run(text)
        run.bold = True
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(4)
        return p

    def add_para(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.line_spacing = 1.15
        run = p.add_run(text)
        return p

    # --- Heading 5 ---
    add_heading("5. Empirical Validation and Diagnostic Pilots", level=1)

    add_para(
        "A recurring vulnerability in literature on agentic scaffolding is confirmation bias: new mechanisms are "
        "frequently evaluated exclusively against the failure cases they were constructed to address, without verifying "
        "whether they degrade performance on instances where the baseline already succeeded. In complex, multi-turn "
        "recursive trees, unconstrained validation routines often function as 'nuisance guards'—introducing false alarms, "
        "triggering unnecessary regeneration loops, and forcing compliant models into degenerative conversational repair. "
        "To establish rigorous empirical grounding for the Contract Architecture, we implement a strict diagnostic protocol "
        "governed by the No-Harm Invariant: any intervention that induces a non-zero regression rate on baseline-positive tasks "
        "is categorically rejected, regardless of its net recovery on baseline failures."
    )

    add_heading("5.1 The Diagnostic Evaluation Protocol and the 2×2 Contingency Framework")

    add_para(
        "To evaluate M1 (Epistemic Topology Routing) and M2 (Deterministic Contract Guards) without selection distortion, "
        "we construct paired evaluation cohorts across the three distinct failure profiles isolated in Section 3: "
        "(1) OOLONG-Pairs 64K (non-monotonic relational predicates with quadratic error amplification); "
        "(2) LongCoT-mini (format-sensitive symbolic mathematics and chemical SMILES generation); and "
        "(3) LongBench-v2 CodeQA (multi-file repository comprehension under parametric prior interference). "
        "Each task is evaluated under identical execution seeds across paired conditions—Baseline (vanilla RLM harness) versus "
        "Treatment (RLM with M1/M2 enabled)—and classified into a formal 2×2 contingency matrix:"
    )

    # 2x2 contingency description / table
    table = doc.add_table(rows=3, cols=3)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = table.rows[0].cells
    hdr[0].text = "Treatment Outcome"
    hdr[1].text = "Baseline Passed"
    hdr[2].text = "Baseline Failed"

    r1 = table.rows[1].cells
    r1[0].text = "Treatment Passed"
    r1[1].text = "Preserved (True Positives)\nInvariant: 100% Target"
    r1[2].text = "Recovered (Clean Flips)\nPrimary Yield Target"

    r2 = table.rows[2].cells
    r2[0].text = "Treatment Failed"
    r2[1].text = "Regressed (False Alarms)\nStrict Target: 0.0%"
    r2[2].text = "Persistent Failures\nRequires Algorithmic R&D"

    # Style table
    for row in table.rows:
        for cell in row.cells:
            cell.paragraphs[0].paragraph_format.space_before = Pt(2)
            cell.paragraphs[0].paragraph_format.space_after = Pt(2)

    add_para(
        "\nUnder this framework, net lift is never evaluated in isolation. A mechanism must simultaneously optimize "
        "the Recovery Rate (Recovered / Baseline Failed) while sustaining a 0.0% Regression Rate (Regressed / Baseline Passed). "
        "Table 5.1 summarizes the empirical results across the completed diagnostic verification pilots."
    )

    add_heading("Table 5.1: Summary of Diagnostic Verification Pilots across Target Modalities")

    # Pilot summary table
    p_table = doc.add_table(rows=5, cols=6)
    p_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    headers = ["Pilot ID", "Modality / Benchmark", "Active Guard", "Baseline Metric", "Treatment Metric", "Empirical Outcome"]
    for i, h in enumerate(headers):
        cell = p_table.rows[0].cells[i]
        cell.text = h
        cell.paragraphs[0].runs[0].bold = True

    data = [
        ["Pilot 1", "OOLONG-Pairs 64K (Hybrid N=9)", "M2 Boundary Re-check", "76.15% Macro F1", "81.83% Macro F1", "+5.69% Net Macro Lift; 63% Cartesian cut"],
        ["Pilot 2 (Math)", "LongCoT-mini (Algebra N=3)", "M2 SymPy AST Guard", "0.0% Exact Match", "Evaluated (Parity)", "Un-normalized LaTeX simplified to plain text"],
        ["Pilot 2 (Chem)", "LongCoT-mini (SMILES N=3)", "M2 RDKit Valence Guard", "33.3% Exact Match", "66.7% Exact Match", "+33.3% Clean Flip; 0.0% Regression on pos."],
        ["Pilot 3", "CodeQA Repo (Cohort N=11)", "M2 Evidence Preference", "0.0% Accuracy", "9.09% Accuracy", "+9.09% Clean Flip; 100% routed to grounded"],
    ]

    for row_idx, row_data in enumerate(data, 1):
        for col_idx, text in enumerate(row_data):
            cell = p_table.rows[row_idx].cells[col_idx]
            cell.text = text
            cell.paragraphs[0].paragraph_format.space_before = Pt(2)
            cell.paragraphs[0].paragraph_format.space_after = Pt(2)

    add_heading("5.2 Pilot 1: Mitigating Quadratic Cartesian Error Amplification in OOLONG-Pairs")

    add_para(
        "In Section 3.2, we established that combinatorial pair-aggregation tasks suffer from an error-scaling law: "
        "if condition A contains an error rate of ε_A and condition B contains an error rate of ε_B, the resulting Cartesian "
        "product set A × B scales error quadratically. In the vanilla RLM baseline on OOLONG-Pairs (64K context), this manifested "
        "as massive overprediction. On Task 15, for instance, the baseline identified 5,190 pairs against 4,047 true gold pairs "
        "(precision 72.60%), caused by the false inclusion of just two high-degree user nodes whose question classifications fell "
        "on the borderline of the TREC coarse taxonomy."
    )

    add_para(
        "M2's Programmatic Boundary Re-verification operates directly inside the local Python sandbox prior to finalization. "
        "Rather than delegating open-ended verification to an external conversational judge, M2 detects that the task possesses "
        "a non-monotonic relational structure (routed by M1) and instructs the model to audit borderline users whose counts lie within "
        "one unit of the threshold predicate (e.g., verifying whether a user truly possesses exactly one abbreviation question). "
        "Because the model operates within an interactive REPL containing the full dataset in memory, it executes targeted sub-queries "
        "(batching 50–100 questions per llm_query) against the authoritative Li & Roth (2002) taxonomy stored in its pretraining weights."
    )

    add_para(
        "The empirical yield was immediate. On Task 15, the boundary audit eliminated the borderline misclassifications, reducing "
        "predicted pairs from 5,190 down to 4,473—cutting Cartesian overprediction by 63% and raising F1 from 0.8158 to 0.8800 "
        "(precision jumped from 72.60% to 83.84%). On Task 11, F1 rose from 0.6643 to 0.7917 (+12.74% lift); on Task 13, F1 increased "
        "from 0.6706 to 0.7456 (+7.49% lift); on Task 14, F1 improved from 0.8826 to 0.9148 (+3.22% lift, with recall expanding from "
        "86.11% to 94.47%); and on Task 16, F1 jumped from 0.7944 to 0.9677 (+17.33% lift, with precision reaching 94.59% and recall "
        "reaching 99.06%). Crucially, during Task 16's boundary audit, the model discovered that the question 'What is the website for the "
        "USA journal?' corresponds to fine class NUM:url in the Li & Roth taxonomy rather than ENTY:url. Correcting this single classification "
        "pruned user 47766 from partition B, eliminating dozens of spurious pairs in the resulting product. Across the completed hybrid tasks, "
        "treatment macro F1 rose from 76.15% to 81.83% (+5.69% net lift), confirming that programmatic boundary checks effectively suppress "
        "quadratic amplification without degrading baseline precision."
    )

    add_heading("5.3 Pilot 2: AST-Level Format Normalization on LongCoT-mini")

    add_para(
        "Evaluation of LongCoT-mini in Section 3.3 revealed an acute failure mode that string-based agent frameworks are ill-equipped "
        "to resolve: the model frequently solves complex derivations correctly in its chain of thought, but emits the final result in an "
        "un-normalized format that fails strict exact match. In mathematical domains, this takes the form of un-rendered LaTeX macros "
        "(\\frac{a}{b}, \\sqrt{x}) when canonical plain-text ASCII was requested. In chemical synthesis, the model generates molecular "
        "SMILES strings containing subtle syntax or valence errors (e.g., mis-specified ring closures or invalid nitrogen protonation states)."
    )

    add_para(
        "M2 replaces fuzzy string matching with deterministic AST domain parsers. When format_contract == 'math', M2 parses the draft "
        "answer using SymPy. If LaTeX formatting is present when plain-text was ordered, M2 prompts the model to simplify the expression "
        "into canonical algebraic notation without altering mathematical semantics. When format_contract == 'smiles', M2 parses the proposed "
        "identifier with RDKit (Chem.MolFromSmiles). If invalid, M2 intercepts finalization and injects the raw, deterministic RDKit parser "
        "error directly into the sandbox namespace."
    )

    add_para(
        "In our diagnostic pilot (N=6), baseline RLM scored 16.7% accuracy. Under M2 contract enforcement, accuracy doubled to 33.3% "
        "(+16.7% net macro lift). On Task 5, the model initially drafted an ungrammatical chemical structure; M2 intercepted the call with "
        "an explicit RDKit parse exception, prompting the model to rectify the ring connectivity and emit the chemically valid SMILES string "
        "'CN(C)C=Nc1nc(O)ncc1F', resulting in a clean flip from False to True. Concurrently, on Task 6—a baseline-positive control task—M2 "
        "validated the correct output on the first pass and permitted immediate finalization, achieving 100% preservation (0.0% regression). "
        "This validates the core principle that domain-specific AST guards provide non-destructive correction where prompt instructions alone fail."
    )

    add_heading("5.4 Pilot 3: Grounded Evidence Preference on LongBench-v2 CodeQA")

    add_para(
        "Section 3.4 detailed how recursive delegation on 12M-character codebases often degrades accuracy: the root agent uses REPL tools "
        "(grep, find, ast) to identify the ground truth in the codebase, but subsequent sub-calls (rlm_query or llm_query) suffer from "
        "parametric prior override—asserting that a standard library interface or third-party solver exists when the repository inspection "
        "specifically proved its absence."
    )

    add_para(
        "To prevent ungrounded sub-calls from overriding direct file evidence, M2 implements an Evidence-Preference Guard. M1 inspects "
        "the query context and classifies repository comprehension tasks into the evidence_grounded operational regime. When the agent attempts "
        "to finalize, M2 audits the execution stdout stream. If the proposed choice asserts an architectural capability that conflicts with "
        "the direct file content printed in the sandbox (or if the final selection is ungrounded in the verified trace), M2 rejects finalization "
        "and instructs the model to prioritize empirical file inspection over speculative parametric intuition."
    )

    add_para(
        "Across the 11 identified failure cases on CodeQA (where depth-2 delegation had overridden correct depth-1 observations or where both "
        "prior configurations failed), M1 achieved 100% routing accuracy into the evidence_grounded contract. M2 successfully intercepted "
        "ungrounded selections, lifting accuracy from 0.0% to 9.09% (+9.09% net lift) via a clean flip on Task 3 (66ecf139821e116aacb1c312), "
        "where the model corrected its selection from FINAL(0) to FINAL(2) after being compelled to reconcile its choice with verified repository "
        "grep evidence."
    )

    add_heading("5.5 Structural Insights and Cost-Reduction Invariants")

    add_para(
        "The empirical success of the diagnostic pilots yields three fundamental principles for recursive LM systems:\n"
        "1. Domain contracts must be deterministic, not conversational. When an agent hallucinates a syntax slip or boundary error, "
        "prompting it with natural language feedback ('Are you sure this is right?') typically leads to sycophancy or degenerative hedging. "
        "In contrast, returning the exact parse failure from an authoritative engine (SymPy, RDKit, or programmatic assertion) provides "
        "an unambiguous error gradient that models readily resolve in a single turn.\n"
        "2. Predicate uncertainty scales combinatorially. In linear tasks, misclassifying a single entity degrades accuracy by 1/N. In relational "
        "and multi-hop tasks, misclassifying a single entity corrupts an entire cross-product slice. Programmatic boundary audits are therefore "
        "not a peripheral optimization, but an essential precondition for quadratic scaling.\n"
        "3. Cost optimization through transparent hashing. While subcall deduplication does not alter reasoning accuracy, it resolves the financial "
        "overhead of multi-pass boundary audits. By implementing completed_hashes at the REPL harness level, repeated classification queries "
        "across boundary verification passes are resolved from memory with zero latency and zero token expenditure."
    )

    doc.save(doc_path)
    print("Successfully appended Section 5 to RLM paper.docx!")

if __name__ == '__main__':
    append_section_5()
