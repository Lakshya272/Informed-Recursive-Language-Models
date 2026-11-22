from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from research.eval.trajectory import build_event_log, summarize_trajectory, write_event_log


class TrajectorySummaryTests(unittest.TestCase):
    def test_counts_repeated_prompts_and_preserves_nested_calls(self) -> None:
        metadata = {
            "iterations": [
                {
                    "final_answer": "done",
                    "code_blocks": [
                        {
                            "result": {
                                "rlm_calls": [
                                    {"prompt": "same", "call_type": "llm_query", "response": "a"},
                                    {
                                        "prompt": "same",
                                        "call_type": "rlm_query",
                                        "response": "b",
                                        "metadata": {
                                            "iterations": [
                                                {
                                                    "code_blocks": [
                                                        {
                                                            "result": {
                                                                "rlm_calls": [
                                                                    {
                                                                        "prompt": "child",
                                                                        "call_type": "llm_query",
                                                                        "response": "c",
                                                                    }
                                                                ]
                                                            }
                                                        }
                                                    ]
                                                }
                                            ]
                                        },
                                    },
                                ]
                            }
                        }
                    ],
                }
            ]
        }

        events, summary = summarize_trajectory(metadata)

        self.assertEqual(len(events), 3)
        self.assertEqual(summary["total_subcalls"], 3)
        self.assertEqual(summary["repeated_subcalls"], 1)
        self.assertAlmostEqual(summary["redundancy_rate"], 1 / 3)
        self.assertEqual(summary["finalization_turn"], 1)
        self.assertEqual(events[2]["parent_event_id"], events[1]["event_id"])

    def test_event_log_has_explicit_root_and_nested_parentage(self) -> None:
        metadata = {
            "run_metadata": {"root_model": "root-model"},
            "iterations": [
                {
                    "iteration": 1,
                    "prompt": [
                        {"role": "system", "content": "setup"},
                        {"role": "user", "content": "new turn"},
                    ],
                    "response": "```repl\nprint('root')\n```",
                    "code_blocks": [
                        {
                            "code": "print('root')",
                            "result": {
                                "stdout": "root output",
                                "stderr": "",
                                "rlm_calls": [
                                    {
                                        "root_model": "sub-model",
                                        "call_type": "llm_query",
                                        "prompt": "sub prompt",
                                        "response": "sub output",
                                    }
                                ],
                            },
                        }
                    ],
                }
            ],
        }

        event_log = build_event_log(metadata, task_id="task-1", result={"status": "completed"})
        by_type = {event["event_type"]: event for event in event_log if event["event_type"] in {"run_start", "code_generated", "execution_result", "run_end"}}
        sub_start = next(event for event in event_log if event["role"] == "sub_lm" and event["event_type"] == "agent_start")

        self.assertEqual(by_type["run_start"]["depth"], 0)
        self.assertEqual(by_type["code_generated"]["parent_run_id"], "root.step.1")
        self.assertEqual(by_type["execution_result"]["parent_run_id"], by_type["code_generated"]["event_id"])
        self.assertEqual(sub_start["parent_run_id"], by_type["execution_result"]["event_id"])
        self.assertEqual(sub_start["depth"], 1)
        self.assertEqual(sub_start["input"], "sub prompt")
        self.assertEqual(by_type["run_end"]["status"], "completed")

        with tempfile.TemporaryDirectory() as tmp:
            path = write_event_log(Path(tmp) / "events.jsonl", metadata, task_id="task-1")
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), len(event_log))
            self.assertEqual(rows[0]["event_type"], "run_start")


if __name__ == "__main__":
    unittest.main()
