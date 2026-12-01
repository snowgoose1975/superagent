"""Portable entry policy and automatic B routing, without real API requests."""
import csv
from types import SimpleNamespace
from unittest import mock

import main
import run_task


def test_unified_command_keeps_common_defaults_and_passes_extra_options(tmp_path):
    args = SimpleNamespace(task=tmp_path, planner="school", b_analysis="auto", performance=True,
                           require_complete=True, refit_on_validation=True)
    command = run_task.build_command("python", args, ["--max-trials", "2"])
    for option in ("--performance", "--require-complete", "--refit-on-validation"):
        assert option in command
    assert command[command.index("--b-analysis") + 1] == "auto"
    assert command[-2:] == ["--max-trials", "2"]


def test_auto_reuses_validated_rules_without_b_api_requests(tmp_path):
    task = tmp_path / "task"
    task.mkdir()
    for split, count in (("train", 24), ("val", 8), ("test", 6)):
        with (task / f"{split}.csv").open("x", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["feature", "target"])
            writer.writerows([[index % 2, index % 2] for index in range(count)])
    (task / "README.md").write_text("The target column is `target`. Report test accuracy.")
    with mock.patch("data_b.llm_analysis.resolve_layout", side_effect=AssertionError("B must not call LLM")):
        summary_path = main.run_project(task_directory=task, output_root=tmp_path / "output",
                                        b_analysis="auto", max_trials=1)
    summary = main.read_json(summary_path)
    assert summary["status"] == "success", summary
    assert summary["b_analysis_effective"] == "rules"
    assert summary["real_llm_calls"] == 0


def test_environment_check_does_not_require_task_or_load_school_key(monkeypatch):
    monkeypatch.setattr(run_task.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0))
    with mock.patch("evaluation_d.env_config.load_api_key", side_effect=AssertionError("No API key needed")):
        assert run_task.main(["--check", "--no-bootstrap"]) == 0


def test_launcher_ignores_external_python_paths(monkeypatch):
    for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE"):
        monkeypatch.setenv(key, "/foreign")
    monkeypatch.delenv("SUPERAGENT_ENABLE_CPU_CNN", raising=False)
    env = run_task.environment()
    assert not {"PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE"} & env.keys()
    assert env["PYTHONNOUSERSITE"] == "1"
    assert env["PYTHONHASHSEED"] == "0"
