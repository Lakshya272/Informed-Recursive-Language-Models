import docx

doc_path = 'C:/path/to/project/Downloads/Informed_Recursion_v4_SLRM.docx'
doc = docx.Document(doc_path)
t = doc.tables[3]

# Data mappings for Table 3
# Row 1: OOLONG-Pairs 64K
# Row 2: Existential (T01-T10)
# Row 3: Hybrid (T11-T20)
# Row 4: CodeQA (LongBench-v2)

# Columns:
# 3: Depth-0 (REPL Only)
# 4: A1: Vanilla D1 (REPL+Subcalls)
# 5: A0: Vanilla D2 (REPL+Recursive)
# 6: A2: Routing Only (Dynamic Route)
# 7: A3: Verification Only (Targeted Verification)
# 8: A4: Full System (Routing + Verification)

updates = {
    # Row 1: OOLONG-Pairs 64K
    (1, 3): "52.55% ($0.1093 \u00b1 $0.0622)",
    (1, 4): "67.76% ($0.0854 \u00b1 $0.0759)",
    (1, 5): "70.53% ($0.0724 \u00b1 $0.0530)",
    (1, 6): "72.32% ($0.1038 \u00b1 $0.1266)",
    (1, 7): "67.40% ($0.0702 \u00b1 $0.0463)",
    (1, 8): "78.31% ($0.0869 \u00b1 $0.0723)",

    # Row 2: • Existential (T01-T10)
    (2, 3): "64.60% ($0.1018 \u00b1 $0.0677)",
    (2, 4): "70.94% ($0.1018 \u00b1 $0.0948)",
    (2, 5): "77.68% ($0.0953 \u00b1 $0.0652)",
    (2, 6): "75.90% ($0.1442 \u00b1 $0.1657)",
    (2, 7): "79.05% ($0.0964 \u00b1 $0.0501)",
    (2, 8): "85.46% ($0.1095 \u00b1 $0.0919)",

    # Row 3: • Hybrid (T11-T20)
    (3, 3): "40.50% ($0.1168 \u00b1 $0.0552)",
    (3, 4): "64.57% ($0.0691 \u00b1 $0.0449)",
    (3, 5): "63.38% ($0.0495 \u00b1 $0.0177)",
    (3, 6): "68.73% ($0.0634 \u00b1 $0.0366)",
    (3, 7): "55.76% ($0.0440 \u00b1 $0.0198)",
    (3, 8): "71.15% ($0.0642 \u00b1 $0.0311)",

    # Row 4: CodeQA (LongBench-v2)
    (4, 3): "56.00% ($0.0181 \u00b1 $0.0376)",
    (4, 4): "64.00% ($0.0344 \u00b1 $0.0523)",
    (4, 5): "62.00% ($0.0237 \u00b1 $0.0426)",
    (4, 6): "58.00% ($0.0241 \u00b1 $0.0319)",
    (4, 7): "64.00% ($0.0401 \u00b1 $0.0660)",
    (4, 8): "66.00% ($0.0220 \u00b1 $0.0254)",
}

for (r, c), text in updates.items():
    cell = t.rows[r].cells[c]
    if len(cell.paragraphs[0].runs) > 0:
        cell.paragraphs[0].runs[0].text = text
    else:
        cell.text = text

doc.save(doc_path)
print("Table 3 successfully updated with exact mean +/- std costs per task!")
