"""Offline tests for the ablation runner and its analysis (scripted LM, no API calls)."""

import json
import sys
from pathlib import Path

import pytest

import rlm.clients
import rlm.core.rlm
from research.eval import analyze_ablation, run_ablation
from research.eval.analyze_ablation import bootstrap_ci, sign_test
from research.eval.conditions import PRESETS, Condition, resolve_condition


@pytest.fixture(autouse=True)
def _restore_clients(monkeypatch):
    # --dry-run swaps get_client process-wide; monkeypatch restores it afterwards.
    monkeypatch.setattr(rlm.core.rlm, "get_client", rlm.core.rlm.get_client)
    monkeypatch.setattr(rlm.clients, "get_client", rlm.clients.get_client)


def _run(tmp_path: Path, *extra: str) -> int:
    return run_ablation.main(
        [
            "--benchmark",
            "synthetic",
            "--dry-run",
            "--output-dir",
            str(tmp_path),
            "--num-examples",
            "4",
            *extra,
        ]
    )


def _records(tmp_path: Path, condition: str) -> list[dict]:
    path = tmp_path / "synthetic" / "dry-run" / condition / "rep0" / "results.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_every_preset_runs_offline(tmp_path):
    for name in PRESETS:
        assert _run(tmp_path, "--condition", name, "--no-trajectories") == 0
        records = _records(tmp_path, name)
        assert len(records) == 4 and all(r["status"] == "ok" for r in records), name
        if name == "router_eval":
            assert all(r["routing"]["source"] == "llm" for r in records)
        elif name != "base_llm":
            assert all(r["depth_used"] is not None for r in records)


def test_full_condition_records_routing_and_draft_scores(tmp_path):
    _run(tmp_path, "--condition", "full")
    records = _records(tmp_path, "full")
    assert all(r["routing"]["effective_category"] == "nonmonotonic_predicate" for r in records)
    assert all(r["depth_used"] == 2 for r in records)
    bounced = [r for r in records if r["verification"]["bounced"]]
    assert bounced, "the scripted verifier sends back about half of the answers"
    for r in bounced:
        assert r["draft_answer"] == r["verification"]["draft_answer"]
        assert isinstance(r["draft_score"], float)
    config = json.loads(
        (tmp_path / "synthetic" / "dry-run" / "full" / "rep0" / "config.json").read_text()
    )
    assert config["condition"]["verifier"] == "targeted" and config["fingerprint"]
    assert set(config["rlm"]["prompt_sha256"]) == {"0", "1", "2"}


def test_resume_skips_finished_tasks_regardless_of_score(tmp_path):
    _run(tmp_path, "--condition", "rlm_d1")
    first = _records(tmp_path, "rlm_d1")
    _run(tmp_path, "--condition", "rlm_d1")
    assert _records(tmp_path, "rlm_d1") == first  # nothing re-run, nothing appended


def test_changed_configuration_is_refused(tmp_path):
    _run(tmp_path, "--condition", "rlm_d1")
    with pytest.raises(SystemExit, match="different configuration"):
        _run(tmp_path, "--condition", "rlm_d1", "--max-iterations", "5")


def test_custom_condition_and_validation():
    c = resolve_condition("custom", depth="routed", router="rules", advisory=False, verifier="all")
    assert c.depth == "routed" and c.router == "rules" and c.verifier == "all"
    with pytest.raises(ValueError):
        Condition("bad", depth="routed")  # routed depth needs a router
    with pytest.raises(ValueError):
        resolve_condition("rlm_d1", depth="2")  # factor flags need --condition custom


@pytest.mark.skipif(sys.platform == "win32", reason="fork-based pool")
def test_parallel_workers(tmp_path):
    assert _run(tmp_path, "--condition", "verify_d1", "--workers", "2") == 0
    assert len(_records(tmp_path, "verify_d1")) == 4


def test_pairs_adapter_scores_by_membership(tmp_path):
    from tests.test_benchmark_scoring import _synthetic_pairs_file

    data_path, _ = _synthetic_pairs_file(tmp_path)
    out = tmp_path / "out"
    code = run_ablation.main(
        [
            "--benchmark",
            "oolong_pairs",
            "--condition",
            "rlm_d1",
            "--dry-run",
            "--pairs-data",
            str(data_path),
            "--task-ids",
            "pairs_01,pairs_15",
            "--output-dir",
            str(out),
            "--no-trajectories",
        ]
    )
    assert code == 0
    path = out / "oolong_pairs" / "dry-run" / "rlm_d1" / "rep0" / "results.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["task_id"] for r in records] == ["pairs_01", "pairs_15"]
    assert all(r["score_details"]["gold_count"] > 0 for r in records)


def test_analysis_report(tmp_path):
    for name in ("rlm_d1", "verify_d1", "router", "router_eval"):
        _run(tmp_path, "--condition", name, "--no-trajectories")
    report, payload = analyze_ablation.build_report(
        tmp_path, reference="rlm_d1", expected={"synthetic": "nonmonotonic_predicate"}, n_boot=500
    )
    assert "| verify_d1 |" in report and "Verification (draft vs final" in report
    assert "**Routing**" in report
    bench = payload["synthetic|dry-run:gpt-5-mini"]
    assert bench["verify_d1"]["paired"]["n"] == 4
    assert bench["router_eval"]["routing"]["accuracy"] == 1.0
    v = bench["verify_d1"]["verification"]
    assert v["bounced"] == sum(v["contingency"].values())


def test_statistics_helpers():
    assert sign_test(0, 0) == 1.0
    assert sign_test(8, 0) == pytest.approx(2 / 256)
    lo, hi = bootstrap_ci([1.0, 1.0, 1.0])
    assert lo == hi == 1.0
    lo, hi = bootstrap_ci([0.0, 1.0] * 20, n_boot=2000)
    assert lo < 0.5 < hi
