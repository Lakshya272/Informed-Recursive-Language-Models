import glob
import os
import time

t0 = time.time()
files = glob.glob("results/codeqa/depth-2/trajectories/*.jsonl")

rlm_files = 0
llm_files = 0
total_rlm = 0
total_llm = 0

for f in files:
    rlm_c = 0
    llm_c = 0
    with open(f, "rb") as fp:
        while chunk := fp.read(2 * 1024 * 1024):
            # We look for invocations like "rlm_query(" or 'rlm_query('
            rlm_c += chunk.count(b"rlm_query(")
            llm_c += chunk.count(b"llm_query(")
    if rlm_c > 0:
        rlm_files += 1
        total_rlm += rlm_c
    if llm_c > 0:
        llm_files += 1
        total_llm += llm_c

print(f"Scanned {len(files)} Depth-2 files in {time.time() - t0:.2f}s")
print(f"Total rlm_query( invocations: {total_rlm} across {rlm_files} files")
print(f"Total llm_query( invocations: {total_llm} across {llm_files} files")
