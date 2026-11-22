from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from research.eval.readable import write_run_index, write_task_readable


class ReadableTrajectoryTests(unittest.TestCase):
    def test_writes_markdown_html_and_index(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            task_dir = run_dir / "trajectories" / "001_17000206"
            task_dir.mkdir(parents=True)
            raw = task_dir / "task_001.jsonl"
            raw.write_text(
                json.dumps(
                    {
                        "type": "iteration",
                        "iteration": 1,
                        "prompt": "inspect context",
                        "response": "I will write code",
                        "code_blocks": [
                            {
                                "code": "print(len(context))",
                                "result": {
                                    "stdout": "3182",
                                    "stderr": "",
                                    "rlm_calls": [
                                        {
                                            "call_type": "llm_query",
                                            "prompt": "child prompt",
                                            "response": "child output",
                                            "root_model": "sub-model",
                                            "metadata": {
                                                "iterations": [
                                                    {
                                                        "code_blocks": [
                                                            {
                                                                "result": {
                                                                    "rlm_calls": [
                                                                        {
                                                                            "prompt": "nested prompt",
                                                                            "response": "nested output",
                                                                        }
                                                                    ]
                                                                }
                                                            }
                                                        ]
                                                    }
                                                ]
                                            },
                                        }
                                    ],
                                },
                            }
                        ],
                        "final_answer": "Label: numeric value",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            record = {
                "task_id": "17000206",
                "status": "completed",
                "score": 1.0,
                "answer": "Label: numeric value",
                "gold": ["numeric value"],
                "execution_time_s": 12.5,
                "total_input_tokens": 100,
                "total_output_tokens": 40,
                "total_thought_tokens": 0,
                "total_cost_usd": 0.000225,
                "trajectory": {"total_subcalls": 2, "repeated_subcalls": 0, "redundancy_rate": 0.0},
            }
            html_path = write_task_readable(task_dir, record=record, raw_log_path=str(raw))
            self.assertTrue(html_path.exists())
            self.assertTrue((task_dir / "trajectory.md").exists())
            html_doc = html_path.read_text(encoding="utf-8")
            self.assertIn('id="trajectory-viewer"', html_doc)
            self.assertIn('id="trajectory-data"', html_doc)
            self.assertIn('id="sidebar-resizer"', html_doc)
            self.assertIn("ROOT MODEL RESPONSE", html_doc)
            self.assertIn("SUB-LM CALLS", html_doc)
            self.assertIn('data-node="sub"', html_doc)
            self.assertIn("function renderSubLm", html_doc)
            self.assertIn("Children of ${esc(callPath)}", html_doc)
            self.assertIn('data-depth="${depth}"', html_doc)
            md = (task_dir / "trajectory.md").read_text(encoding="utf-8")
            self.assertIn("17000206", md)
            self.assertIn("print(len(context))", md)
            self.assertIn("$0.000225", md)
            index = write_run_index(run_dir, [record])
            self.assertTrue(index.exists())
            self.assertIn("17000206", index.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
