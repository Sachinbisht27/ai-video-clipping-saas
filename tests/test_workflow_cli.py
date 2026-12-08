"""Exercise orchestration, failure handling, and explicit review boundaries."""

import importlib
import json
import wave
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from pydantic import SecretStr

from clipforge import ranking_cli, semantic_candidates_cli, workflow_cli
from clipforge.services.groq_ranking import GroqRankingResult
from clipforge.services.openai_boundaries import BoundaryResult, ModelUsage
from clipforge.services.ranking import RankingAssessment
from clipforge.services.semantic_candidates import BoundaryProposal

GROQ_NOTICE = "Transcript text will be sent to Groq; requests may incur charges."


def _args(monkeypatch, *args: str) -> None:
    monkeypatch.setattr("sys.argv", ["workflow", *args])


def _keys(monkeypatch) -> None:
    monkeypatch.setattr(
        workflow_cli, "TranscriptionSettings", lambda: Mock(deepgram_api_key=SecretStr("test"))
    )
    monkeypatch.setattr(
        workflow_cli, "BoundarySettings", lambda: Mock(groq_api_key=SecretStr("test"))
    )


def test_prepare_orders_steps_and_defaults_to_one_window(tmp_path: Path, monkeypatch) -> None:
    video = tmp_path / "source.mp4"
    video.touch()
    job = tmp_path / "job"
    _keys(monkeypatch)
    run = Mock(return_value=0)
    monkeypatch.setattr(workflow_cli, "_run", run)
    _args(monkeypatch, "prepare", str(video), str(job))
    assert workflow_cli.main() == 0
    assert job.is_dir()
    assert [call.args[0] for call in run.call_args_list] == [
        "clipforge.cli",
        "clipforge.transcribe_cli",
        "clipforge.semantic_candidates_cli",
    ]
    assert run.call_args.args[-2:] == ("--max-windows", "1")


def test_failed_or_partial_step_stops_and_keeps_job(tmp_path: Path, monkeypatch) -> None:
    video = tmp_path / "source.mp4"
    video.touch()
    _keys(monkeypatch)
    run = Mock(side_effect=[0, 0, 2])
    monkeypatch.setattr(workflow_cli, "_run", run)
    _args(monkeypatch, "prepare", str(video), str(tmp_path / "job"))
    assert workflow_cli.main() == 2
    assert (tmp_path / "job").is_dir()
    assert run.call_count == 3


def test_existing_job_is_never_overwritten(tmp_path: Path, monkeypatch) -> None:
    video = tmp_path / "source.mp4"
    video.touch()
    job = tmp_path / "job"
    job.mkdir()
    marker = job / "audio.wav"
    marker.write_bytes(b"original")
    _keys(monkeypatch)
    run = Mock()
    monkeypatch.setattr(workflow_cli, "_run", run)
    _args(monkeypatch, "prepare", str(video), str(job))
    assert workflow_cli.main() == 1
    assert marker.read_bytes() == b"original"
    run.assert_not_called()


def test_missing_key_stops_before_creating_job(tmp_path: Path, monkeypatch) -> None:
    video = tmp_path / "source.mp4"
    video.touch()
    monkeypatch.setattr(
        workflow_cli, "TranscriptionSettings", lambda: Mock(deepgram_api_key=SecretStr(""))
    )
    run = Mock()
    monkeypatch.setattr(workflow_cli, "_run", run)
    _args(monkeypatch, "prepare", str(video), str(tmp_path / "job"))
    assert workflow_cli.main() == 1
    assert not (tmp_path / "job").exists()
    run.assert_not_called()


def test_export_requires_explicit_range_and_forwards_tail_option(
    tmp_path: Path, monkeypatch
) -> None:
    job = tmp_path / "job"
    job.mkdir()
    run = Mock(return_value=0)
    monkeypatch.setattr(workflow_cli, "_run", run)
    _args(
        monkeypatch,
        "export",
        "source.mp4",
        str(job),
        "clip.mp4",
        "100",
        "200",
        "--allow-video-tail-hold",
    )
    assert workflow_cli.main() == 0
    assert run.call_args.args == (
        "clipforge.video_export_cli",
        "source.mp4",
        str(job / "audio.wav"),
        "clip.mp4",
        "100",
        "200",
        "--source-check",
        str(job / "checks" / "source.json"),
        "--allow-video-tail-hold",
    )
    assert (job / "checks").stat().st_mode & 0o777 == 0o700
    assert list((job / "checks").iterdir()) == []


def test_resume_does_not_retranscribe(tmp_path: Path, monkeypatch) -> None:
    job = tmp_path / "job"
    job.mkdir()
    run = Mock(return_value=2)
    monkeypatch.setattr(workflow_cli, "_run", run)
    _args(monkeypatch, "resume", str(job), str(job / "more.json"), "--start-window", "3")
    assert workflow_cli.main() == 2
    assert run.call_count == 1
    assert run.call_args.args[0] == "clipforge.semantic_candidates_cli"
    assert run.call_args.args[-4:] == ("--start-window", "3", "--max-windows", "1")


def test_resume_rejects_invalid_windows(tmp_path: Path, monkeypatch) -> None:
    run = Mock()
    monkeypatch.setattr(workflow_cli, "_run", run)
    _args(monkeypatch, "resume", str(tmp_path), str(tmp_path / "more.json"), "--start-window", "-1")
    assert workflow_cli.main() == 1
    run.assert_not_called()


def test_extraction_failure_never_calls_providers(tmp_path: Path, monkeypatch) -> None:
    video = tmp_path / "source.mp4"
    video.touch()
    _keys(monkeypatch)
    run = Mock(return_value=1)
    monkeypatch.setattr(workflow_cli, "_run", run)
    _args(monkeypatch, "prepare", str(video), str(tmp_path / "job"))
    assert workflow_cli.main() == 1
    assert run.call_count == 1
    assert run.call_args.args[0] == "clipforge.cli"


def test_transcription_failure_never_calls_boundary_provider(tmp_path: Path, monkeypatch) -> None:
    video = tmp_path / "source.mp4"
    video.touch()
    _keys(monkeypatch)
    run = Mock(side_effect=[0, 1])
    monkeypatch.setattr(workflow_cli, "_run", run)
    _args(monkeypatch, "prepare", str(video), str(tmp_path / "job"))
    assert workflow_cli.main() == 1
    assert run.call_count == 2


def test_prepare_all_windows_removes_the_window_limit(tmp_path: Path, monkeypatch) -> None:
    video = tmp_path / "source.mp4"
    video.touch()
    _keys(monkeypatch)
    run = Mock(return_value=0)
    monkeypatch.setattr(workflow_cli, "_run", run)
    _args(monkeypatch, "prepare", str(video), str(tmp_path / "job"), "--all-windows")
    assert workflow_cli.main() == 0
    assert run.call_args.args[0] == "clipforge.semantic_candidates_cli"
    assert "--max-windows" not in run.call_args.args
    assert run.call_args.args[-1] == "--windowed"


def test_window_limit_and_all_windows_cannot_be_combined(tmp_path: Path, monkeypatch) -> None:
    video = tmp_path / "source.mp4"
    video.touch()
    run = Mock()
    monkeypatch.setattr(workflow_cli, "_run", run)
    _args(
        monkeypatch,
        "prepare",
        str(video),
        str(tmp_path / "job"),
        "--all-windows",
        "--max-windows",
        "2",
    )
    with pytest.raises(SystemExit):
        workflow_cli.main()
    run.assert_not_called()
    assert not (tmp_path / "job").exists()


def test_resume_forwards_all_windows_and_retry_setting(tmp_path: Path, monkeypatch) -> None:
    job = tmp_path / "job"
    job.mkdir()
    run = Mock(return_value=0)
    monkeypatch.setattr(workflow_cli, "_run", run)
    _args(
        monkeypatch,
        "resume",
        str(job),
        str(job / "more.json"),
        "--start-window",
        "3",
        "--all-windows",
        "--rate-limit-retries",
        "0",
    )
    assert workflow_cli.main() == 0
    assert run.call_args.args[-4:] == ("--start-window", "3", "--rate-limit-retries", "0")
    assert "--max-windows" not in run.call_args.args


@pytest.mark.parametrize("option", [("--max-windows", "0"), ("--rate-limit-retries", "-1")])
def test_invalid_window_options_stop_before_any_step(
    tmp_path: Path, monkeypatch, option: tuple[str, str]
) -> None:
    video = tmp_path / "source.mp4"
    video.touch()
    job = tmp_path / "job"
    _keys(monkeypatch)
    run = Mock()
    monkeypatch.setattr(workflow_cli, "_run", run)
    _args(monkeypatch, "prepare", str(video), str(job), *option)
    assert workflow_cli.main() == 1
    assert not job.exists()
    job.mkdir()
    _args(monkeypatch, "resume", str(job), str(job / "more.json"), "--start-window", "1", *option)
    assert workflow_cli.main() == 1
    run.assert_not_called()


def test_remaining_windows_are_described_as_partial_not_as_a_failed_step(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    video = tmp_path / "source.mp4"
    video.touch()
    _keys(monkeypatch)
    monkeypatch.setattr(workflow_cli, "_run", Mock(side_effect=[0, 0, 2]))
    _args(monkeypatch, "prepare", str(video), str(tmp_path / "job"))
    assert workflow_cli.main() == 2
    error = capsys.readouterr().err
    assert "Suggestions cover part of the recording" in error
    assert "Workflow stopped" not in error


def test_failed_candidate_step_is_still_reported_as_stopped(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    video = tmp_path / "source.mp4"
    video.touch()
    _keys(monkeypatch)
    monkeypatch.setattr(workflow_cli, "_run", Mock(side_effect=[0, 0, 1]))
    _args(monkeypatch, "prepare", str(video), str(tmp_path / "job"))
    assert workflow_cli.main() == 1
    assert "Workflow stopped at clipforge.semantic_candidates_cli" in capsys.readouterr().err


def test_merge_combines_every_candidate_file_in_the_job(tmp_path: Path, monkeypatch) -> None:
    job = tmp_path / "job"
    job.mkdir()
    for name in ("transcript.json", "resume-2.json", "candidates.json", "audio.wav"):
        (job / name).touch()
    run = Mock(return_value=0)
    monkeypatch.setattr(workflow_cli, "_run", run)
    _args(monkeypatch, "merge", str(job), str(tmp_path / "merged.json"))
    assert workflow_cli.main() == 0
    assert run.call_args.args == (
        "clipforge.merge_candidates_cli",
        str(job / "transcript.json"),
        str(tmp_path / "merged.json"),
        str(job / "candidates.json"),
        str(job / "resume-2.json"),
    )


def test_merge_uses_only_the_listed_files_and_returns_the_merge_status(
    tmp_path: Path, monkeypatch
) -> None:
    job = tmp_path / "job"
    job.mkdir()
    for name in ("candidates.json", "ranking.json"):
        (job / name).touch()
    run = Mock(return_value=2)
    monkeypatch.setattr(workflow_cli, "_run", run)
    _args(
        monkeypatch, "merge", str(job), str(tmp_path / "merged.json"), str(job / "candidates.json")
    )
    assert workflow_cli.main() == 2
    assert run.call_args.args[3:] == (str(job / "candidates.json"),)


def test_merge_needs_a_job_directory_with_candidate_files(tmp_path: Path, monkeypatch) -> None:
    run = Mock()
    monkeypatch.setattr(workflow_cli, "_run", run)
    _args(monkeypatch, "merge", str(tmp_path / "missing"), str(tmp_path / "merged.json"))
    assert workflow_cli.main() == 1
    job = tmp_path / "job"
    job.mkdir()
    (job / "transcript.json").touch()
    _args(monkeypatch, "merge", str(job), str(tmp_path / "merged.json"))
    assert workflow_cli.main() == 1
    run.assert_not_called()


def test_rank_saves_a_run_file_apart_from_the_candidate_files(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    job = tmp_path / "job"
    job.mkdir()
    said_before_the_step: list[str] = []

    def step(*_: str) -> int:
        said_before_the_step.append(capsys.readouterr().out)
        return 0

    run = Mock(side_effect=step)
    monkeypatch.setattr(workflow_cli, "_run", run)
    _args(monkeypatch, "rank", str(job))
    assert workflow_cli.main() == 0
    assert run.call_args.args == (
        "clipforge.ranking_cli",
        str(job / "transcript.json"),
        str(job / "audio.wav"),
        str(job / "candidates.json"),
        str(job / "rankings" / "run-001.json"),
        "--batch-size",
        "4",
        "--start-batch",
        "0",
        "--max-batches",
        "1",
        "--rate-limit-retries",
        "5",
    )
    assert (job / "rankings").stat().st_mode & 0o777 == 0o700
    assert GROQ_NOTICE in said_before_the_step[0]
    assert capsys.readouterr().err == ""


def test_rank_forwards_the_candidate_file_and_batch_options(tmp_path: Path, monkeypatch) -> None:
    job = tmp_path / "job"
    job.mkdir()
    run = Mock(return_value=0)
    monkeypatch.setattr(workflow_cli, "_run", run)
    options = (
        "--batch-size",
        "8",
        "--start-batch",
        "3",
        "--max-batches",
        "20",
        "--rate-limit-retries",
        "0",
    )
    _args(monkeypatch, "rank", str(job), "--candidates", str(job / "merged.json"), *options)
    assert workflow_cli.main() == 0
    assert run.call_args.args[3] == str(job / "merged.json")
    assert run.call_args.args[5:] == options


def test_each_rank_run_gets_the_number_after_the_last_saved_run(
    tmp_path: Path, monkeypatch
) -> None:
    job = tmp_path / "job"
    rankings = job / "rankings"
    rankings.mkdir(parents=True)
    others = ("run-002.json", "run-10.json", "merged.json", "run-x.json", "run-99.txt")
    for name in others:
        (rankings / name).write_text("kept")
    run = Mock(return_value=0)
    monkeypatch.setattr(workflow_cli, "_run", run)
    _args(monkeypatch, "rank", str(job))
    assert workflow_cli.main() == 0
    assert run.call_args.args[4] == str(rankings / "run-011.json")
    assert all((rankings / name).read_text() == "kept" for name in others)


@pytest.mark.parametrize("status", [0, 1, 2])
def test_rank_returns_the_ranking_status_and_explains_only_a_partial_run(
    tmp_path: Path, monkeypatch, capsys, status: int
) -> None:
    job = tmp_path / "job"
    job.mkdir()
    monkeypatch.setattr(workflow_cli, "_run", Mock(return_value=status))
    _args(monkeypatch, "rank", str(job))
    assert workflow_cli.main() == status
    error = capsys.readouterr().err
    assert ("Ranking is incomplete" in error) == (status == 2)
    assert ("merge-rankings" in error and "--start-batch" in error) == (status == 2)


@pytest.mark.parametrize(
    "option",
    [
        ("--batch-size", "0"),
        ("--batch-size", "9"),
        ("--start-batch", "-1"),
        ("--max-batches", "0"),
        ("--rate-limit-retries", "-1"),
    ],
)
def test_invalid_batch_settings_stop_before_any_step(
    tmp_path: Path, monkeypatch, capsys, option: tuple[str, str]
) -> None:
    job = tmp_path / "job"
    job.mkdir()
    run = Mock()
    monkeypatch.setattr(workflow_cli, "_run", run)
    _args(monkeypatch, "rank", str(job), *option)
    assert workflow_cli.main() == 1
    run.assert_not_called()
    assert not (job / "rankings").exists()
    captured = capsys.readouterr()
    assert GROQ_NOTICE not in captured.out
    assert "invalid batch settings" in captured.err


def test_rank_needs_a_job_directory_and_a_real_rankings_folder(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    run = Mock()
    monkeypatch.setattr(workflow_cli, "_run", run)
    job = tmp_path / "job"
    _args(monkeypatch, "rank", str(job))
    assert workflow_cli.main() == 1
    job.mkdir()
    (tmp_path / "link").symlink_to(job, target_is_directory=True)
    _args(monkeypatch, "rank", str(tmp_path / "link"))
    assert workflow_cli.main() == 1
    assert not (job / "rankings").exists()
    (job / "rankings").write_text("not a folder")
    _args(monkeypatch, "rank", str(job))
    assert workflow_cli.main() == 1
    assert (job / "rankings").read_text() == "not a folder"
    (job / "rankings").unlink()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (job / "rankings").symlink_to(elsewhere, target_is_directory=True)
    assert workflow_cli.main() == 1
    assert list(elsewhere.iterdir()) == []
    run.assert_not_called()
    captured = capsys.readouterr()
    assert GROQ_NOTICE not in captured.out
    assert captured.err.count("Error: ") == 4


def test_merge_rankings_combines_the_saved_runs_oldest_first(tmp_path: Path, monkeypatch) -> None:
    job = tmp_path / "job"
    rankings = job / "rankings"
    rankings.mkdir(parents=True)
    for name in ("run-010.json", "run-002.json", "run-1.json", "merged.json", "notes.json"):
        (rankings / name).touch()
    run = Mock(return_value=0)
    monkeypatch.setattr(workflow_cli, "_run", run)
    _args(monkeypatch, "merge-rankings", str(job), str(rankings / "all.json"))
    assert workflow_cli.main() == 0
    assert run.call_args.args == (
        "clipforge.merge_rankings_cli",
        str(job / "transcript.json"),
        str(job / "candidates.json"),
        str(rankings / "all.json"),
        str(rankings / "run-1.json"),
        str(rankings / "run-002.json"),
        str(rankings / "run-010.json"),
    )


def test_merge_rankings_uses_the_listed_files_and_returns_the_merge_status(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    job = tmp_path / "job"
    (job / "rankings").mkdir(parents=True)
    (job / "rankings" / "run-001.json").touch()
    run = Mock(return_value=2)
    monkeypatch.setattr(workflow_cli, "_run", run)
    _args(
        monkeypatch,
        "merge-rankings",
        str(job),
        str(tmp_path / "merged.json"),
        "first.json",
        "second.json",
        "--candidates",
        str(job / "merged.json"),
    )
    assert workflow_cli.main() == 2
    assert run.call_args.args == (
        "clipforge.merge_rankings_cli",
        str(job / "transcript.json"),
        str(job / "merged.json"),
        str(tmp_path / "merged.json"),
        "first.json",
        "second.json",
    )
    assert GROQ_NOTICE not in capsys.readouterr().out


def test_merged_ranking_cannot_be_saved_beside_the_candidate_files(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    job = tmp_path / "job"
    (job / "rankings").mkdir(parents=True)
    (job / "rankings" / "run-001.json").touch()
    (tmp_path / "link").symlink_to(job, target_is_directory=True)
    run = Mock(return_value=0)
    monkeypatch.setattr(workflow_cli, "_run", run)
    beside = (
        job / "ranking.json",
        job / "rankings" / ".." / "ranking.json",
        tmp_path / "link" / "ranking.json",
    )
    for output in beside:
        _args(monkeypatch, "merge-rankings", str(job), str(output))
        assert workflow_cli.main() == 1
    monkeypatch.chdir(job)
    _args(monkeypatch, "merge-rankings", ".", "ranking.json")
    assert workflow_cli.main() == 1
    run.assert_not_called()
    assert capsys.readouterr().err.count(f"save the merged ranking in {job / 'rankings'}") == 3
    for output in (job / "rankings" / "merged.json", tmp_path / "merged.json"):
        _args(monkeypatch, "merge-rankings", str(job), str(output))
        assert workflow_cli.main() == 0
        assert run.call_args.args[3] == str(output)


def test_merge_rankings_needs_a_job_directory_with_ranking_files(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    run = Mock()
    monkeypatch.setattr(workflow_cli, "_run", run)
    job = tmp_path / "job"
    output = str(tmp_path / "merged.json")
    _args(monkeypatch, "merge-rankings", str(job), output)
    assert workflow_cli.main() == 1
    job.mkdir()
    assert workflow_cli.main() == 1
    (job / "rankings").mkdir()
    (job / "rankings" / "merged.json").touch()
    assert workflow_cli.main() == 1
    (job / "rankings").rename(tmp_path / "moved")
    (tmp_path / "moved" / "run-001.json").touch()
    (job / "rankings").symlink_to(tmp_path / "moved", target_is_directory=True)
    assert workflow_cli.main() == 1
    run.assert_not_called()
    error = capsys.readouterr().err
    assert error.count("choose an existing workflow directory") == 1
    assert error.count("no ranking files found") == 3


def test_ranking_steps_run_the_real_commands_and_leave_the_candidate_merge_working(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Every step runs its own command in this process; only the providers are simulated."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    (tmp_path / ".env").write_text("GROQ_API_KEY=fixture-groq\n")
    job = tmp_path / "job"
    job.mkdir()
    with wave.open(str(job / "audio.wav"), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(100)
        wav.writeframes(b"\x00\x00" * 160_000)
    (job / "transcript.json").write_text(
        json.dumps(
            {
                "words": [
                    {"text": f"word-{i}", "start_ms": t, "end_ms": t + 1000}
                    for i, t in enumerate(range(0, 1_500_001, 100_000))
                ]
            }
        )
    )

    class FakeProposer:
        def __init__(self, api_key: str) -> None:
            pass

        def propose(self, words: Any, *, first_word_index: int = 0, **_: object) -> BoundaryResult:
            return BoundaryResult(
                (BoundaryProposal(first_word_index, first_word_index),), ModelUsage(10, 5)
            )

    class FakeRanker:
        def __init__(self, api_key: str) -> None:
            pass

        def rank(self, words: Any, candidates: Any) -> GroqRankingResult:
            return GroqRankingResult(
                tuple(
                    RankingAssessment(
                        candidate_id=candidate.candidate_id,
                        decision="suitable",
                        score=70,
                        reason="reason",
                        evidence_start_word_index=candidate.candidate.start_word_index,
                        evidence_end_word_index=candidate.candidate.start_word_index,
                    )
                    for candidate in candidates
                ),
                ModelUsage(100, 30, 12),
            )

    monkeypatch.setattr(semantic_candidates_cli, "GroqBoundaryProposer", FakeProposer)
    monkeypatch.setattr(ranking_cli, "GroqRanker", FakeRanker)

    def step(module: str, *arguments: str) -> int:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr("sys.argv", [module, *arguments])
            return int(importlib.import_module(module).main())

    monkeypatch.setattr(workflow_cli, "_run", step)

    def workflow(*arguments: str) -> int:
        _args(monkeypatch, *arguments)
        return workflow_cli.main()

    merged_candidates = str(job / "merged.json")
    assert workflow("resume", str(job), str(job / "candidates.json"), "--start-window", "0") == 2
    assert (
        workflow("resume", str(job), str(job / "more.json"), "--start-window", "1", "--all-windows")
        == 0
    )
    assert workflow("merge", str(job), merged_candidates) == 0
    capsys.readouterr()

    ranked = ("rank", str(job), "--candidates", merged_candidates, "--batch-size", "2")
    assert workflow(*ranked) == 2
    assert workflow(*ranked, "--start-batch", "1", "--max-batches", "50") == 2
    assert capsys.readouterr().err.count("Ranking is incomplete") == 2
    rankings = job / "rankings"
    assert sorted(path.name for path in rankings.iterdir()) == ["run-001.json", "run-002.json"]
    first = json.loads((rankings / "run-001.json").read_text())
    assert first["total_batches"] > 2
    assert [batch["index"] for batch in first["batches"]] == [0]
    assert (rankings / "run-001.json").stat().st_mode & 0o777 == 0o600

    for name in ("merged.json", "merged-again.json"):
        assert (
            workflow(
                "merge-rankings", str(job), str(rankings / name), "--candidates", merged_candidates
            )
            == 0
        )
        merged = json.loads((rankings / name).read_text())
        assert merged["merged_from"] == ["run-001.json", "run-002.json"]
        assert merged["remaining_batches"] == []
        assert merged["ranking"]["responses_complete"] is True
        assert len(merged["batches"]) == first["total_batches"]

    assert workflow("merge", str(job), str(job / "after-ranking.json")) == 0


def test_export_needs_a_real_checks_folder_for_its_saved_source_check(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    job = tmp_path / "job"
    job.mkdir()
    run = Mock()
    monkeypatch.setattr(workflow_cli, "_run", run)
    _args(monkeypatch, "export", "source.mp4", str(job), "clip.mp4", "100", "200")
    (job / "checks").write_text("not a folder")
    assert workflow_cli.main() == 1
    assert (job / "checks").read_text() == "not a folder"
    (job / "checks").unlink()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (job / "checks").symlink_to(elsewhere, target_is_directory=True)
    assert workflow_cli.main() == 1
    run.assert_not_called()
    assert capsys.readouterr().err.count(f"Error: {job / 'checks'} must be a directory") == 2


def test_saved_source_check_is_not_read_by_the_candidate_merge(tmp_path: Path, monkeypatch) -> None:
    job = tmp_path / "job"
    job.mkdir()
    for name in ("transcript.json", "candidates.json"):
        (job / name).touch()

    def step(module: str, *arguments: str) -> int:
        if module == "clipforge.video_export_cli":
            Path(arguments[arguments.index("--source-check") + 1]).write_text("{}")
        return 0

    run = Mock(side_effect=step)
    monkeypatch.setattr(workflow_cli, "_run", run)
    _args(monkeypatch, "export", "source.mp4", str(job), "clip.mp4", "100", "200")
    assert workflow_cli.main() == 0
    assert (job / "checks" / "source.json").is_file()
    _args(monkeypatch, "merge", str(job), str(tmp_path / "merged.json"))
    assert workflow_cli.main() == 0
    assert run.call_args.args[3:] == (str(job / "candidates.json"),)
