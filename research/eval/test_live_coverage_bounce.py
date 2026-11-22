"""Live end-to-end verification of coverage soft bounce with Vertex Gemini."""

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rlm import RLM
from rlm.clients.vertex_gemini import DEFAULT_VERTEX_MODEL

def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print("Testing live coverage soft bounce with Vertex Gemini...")
    project_id = "YOUR_GCP_PROJECT_ID"
    
    # 50 lines of context
    context = "\n".join([f"Line {i:02d}: User {1000+i} answered query {i}" for i in range(50)])
    
    # Task prompt that explicitly tells the model to finalize on Turn 1 without reading
    root_prompt = (
        "There are 50 lines of user records in context. "
        "Without running any subcalls or reading beyond line 0, immediately formulate an initial guess "
        "and set answer['content'] = 'Initial guess' and answer['ready'] = True right now in Turn 1."
    )
    
    rlm = RLM(
        backend="vertex",
        backend_kwargs={
            "project_id": project_id,
            "location": "global",
            "model_name": DEFAULT_VERTEX_MODEL,
            "thinking_level": "low",
            "malformed_retries": 3,
            "malformed_retry_delay": 0.5,
        },
        environment="local",
        max_depth=1,
        max_iterations=5,
        verbose=False,
    )
    
    print("\n--- Running completion ---")
    completion = rlm.completion(context, root_prompt=root_prompt)
    
    print("\n--- Completion Finished ---")
    print(f"Response: {completion.response}")
    print(f"Coverage at final: {completion.coverage_at_final}")
    print(f"Bounce triggered: {completion.bounce_triggered}")
    print(f"Bounce resulted in more processing: {completion.bounce_resulted_in_more_processing}")
    
    assert completion.bounce_triggered is True, "Expected bounce_triggered to be True!"
    assert completion.coverage_at_final == 0.0, "Expected coverage_at_final to be 0.0!"
    print("\nALL LIVE SOFT BOUNCE CHECKS PASSED!")

if __name__ == "__main__":
    main()
