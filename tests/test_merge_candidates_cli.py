"""Merge files written by the candidate command; no provider is contacted."""

import json
import sys
import wave
from pathlib import Path
from typing import Any

import pytest

from clipforge import merge_candidates_cli as merge_cli
from clipforge import semantic_candidates_cli as candidates_cli
from clipforge.ranking_cli import _CandidatesData
from clipforge.services.openai_boundaries import BoundaryResult, ModelUsage
from clipforge.services.semantic_candidates import BoundaryProposal

PRIVATE_WORD = "private-transcript-word"


@pytest.fixture
def job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A job directory whose 26-minute recording spans several windows."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    (tmp_path / ".env").write_text("GROQ_API_KEY=fixture-groq\n")
    with wave.open(str(tmp_path / "audio.wav"), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(100)
        wav.writeframes(b"\x00\x00" * 160_000)
    (tmp_path / "transcript.json").write_text(
        json.dumps(
            {
                "words": [
                    {"text": f"{PRIVATE_WORD}-{i}", "start_ms": t, "end_ms": t + 1000}
                    for i, t in enumerate(range(0, 1_500_001, 100_000))
                ]
            }
        )
    )

    class FakeGroq:
        def __init__(self, api_key: str) -> None:
            pass

        def propose(self, words: Any, *, first_word_index: int = 0, **_: object) -> BoundaryResult:
            return BoundaryResult(
                (BoundaryProposal(first_word_index, first_word_index),), ModelUsage(10, 5)
            )

    monkeypatch.setattr(candidates_cli, "GroqBoundaryProposer", FakeGroq)
    return tmp_path


def _candidates(job: Path, monkeypatch: pytest.MonkeyPatch, name: str, *extra: str) -> int:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "semantic",
            str(job / "transcript.json"),
            str(job / "audio.wav"),
            str(job / name),
            "--provider",
            "groq",
            "--windowed",
            *extra,
        ],
    )
    return candidates_cli.main()


def _merge(job: Path, monkeypatch: pytest.MonkeyPatch, output: str, *runs: str) -> int:
    monkeypatch.setattr(
        sys,
        "argv",
        ["merge", str(job / "transcript.json"), str(job / output), *(str(job / r) for r in runs)],
    )
    return merge_cli.main()


def test_runs_from_the_candidate_command_merge_into_one_private_file(
    job: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _candidates(job, monkeypatch, "first.json", "--max-windows", "1") == 2
    assert _candidates(job, monkeypatch, "rest.json", "--start-window", "1") == 0
    capsys.readouterr()
    assert _merge(job, monkeypatch, "merged.json", "first.json", "rest.json") == 0
    merged = json.loads((job / "merged.json").read_text())
    total = merged["windowing"]["total_windows"]
    assert total > 2
    assert [w["index"] for w in merged["windowing"]["windows"]] == list(range(total))
    assert merged["windowing"]["remaining_windows"] == []
    assert merged["windowing"]["next_window_index"] is None
    assert merged["windowing"]["processing_complete"] is True
    assert merged["merged_from"] == ["first.json", "rest.json"]
    starts = [c["start_ms"] for c in merged["candidates"]]
    assert starts == sorted(starts)
    first = json.loads((job / "first.json").read_text())
    rest = json.loads((job / "rest.json").read_text())
    unique = {
        (c["start_word_index"], c["end_word_index"])
        for c in first["candidates"] + rest["candidates"]
    }
    assert len(merged["candidates"]) == len(unique)
    assert merged["merged_duplicate_candidates"] == (
        len(first["candidates"]) + len(rest["candidates"]) - len(unique)
    )
    assert (merged["provider"], merged["duration_mode"]) == ("groq", "both")
    assert merged["audio_duration_ms"] == first["audio_duration_ms"]
    assert (job / "merged.json").stat().st_mode & 0o777 == 0o600
    captured = capsys.readouterr()
    assert f"windows processed: {total} of {total}" in captured.out
    assert PRIVATE_WORD not in captured.out + captured.err


def test_merged_file_is_accepted_by_ranking_and_by_a_later_merge(
    job: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _candidates(job, monkeypatch, "first.json", "--max-windows", "2") == 2
    assert (
        _candidates(job, monkeypatch, "middle.json", "--start-window", "1", "--max-windows", "2")
        == 2
    )
    assert _merge(job, monkeypatch, "partial.json", "first.json", "middle.json") == 2
    partial = json.loads((job / "partial.json").read_text())
    next_index = partial["windowing"]["next_window_index"]
    assert next_index == 3
    _CandidatesData.model_validate_json((job / "partial.json").read_text())
    assert _candidates(job, monkeypatch, "last.json", "--start-window", str(next_index)) == 0
    assert _merge(job, monkeypatch, "all.json", "partial.json", "last.json") == 0
    merged = json.loads((job / "all.json").read_text())
    assert merged["windowing"]["processing_complete"] is True
    assert merged["merged_duplicate_candidates"] == 0
    assert len(merged["candidates"]) == merged["windowing"]["total_windows"]


def test_unprocessed_windows_are_reported_with_status_two(
    job: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _candidates(job, monkeypatch, "first.json", "--max-windows", "1") == 2
    capsys.readouterr()
    assert _merge(job, monkeypatch, "merged.json", "first.json") == 2
    merged = json.loads((job / "merged.json").read_text())
    remaining = merged["windowing"]["remaining_windows"]
    assert remaining == list(range(1, merged["windowing"]["total_windows"]))
    assert merged["windowing"]["next_window_index"] == 1
    assert not merged["windowing"]["processing_complete"]
    assert "Windows not yet processed: 1," in capsys.readouterr().err


def test_files_written_before_retry_fields_existed_still_merge(
    job: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _candidates(job, monkeypatch, "new.json") == 0
    data = json.loads((job / "new.json").read_text())
    for report in data["windowing"]["windows"]:
        del report["rate_limit_waits"], report["retry_after_seconds"]
    (job / "old.json").write_text(json.dumps(data))
    assert _merge(job, monkeypatch, "merged.json", "old.json") == 0
    merged = json.loads((job / "merged.json").read_text())
    assert merged["windowing"]["windows"][0]["rate_limit_waits"] == 0


def test_existing_output_is_never_replaced(job: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert _candidates(job, monkeypatch, "run.json") == 0
    (job / "merged.json").write_text("keep me")
    assert _merge(job, monkeypatch, "merged.json", "run.json") == 1
    assert (job / "merged.json").read_text() == "keep me"


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        json.dumps({"words": []}),
        json.dumps(
            {
                "audio_duration_ms": 500_000,
                "target_min_ms": 20_000,
                "target_max_ms": 180_000,
                "windowing": None,
                "candidates": [],
            }
        ),
    ],
)
def test_file_that_is_not_a_windowed_run_is_named_and_nothing_is_written(
    job: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], content: str
) -> None:
    assert _candidates(job, monkeypatch, "run.json") == 0
    (job / "other.json").write_text(content)
    capsys.readouterr()
    assert _merge(job, monkeypatch, "merged.json", "run.json", "other.json") == 1
    assert not (job / "merged.json").exists()
    assert "other.json is not a readable windowed candidate file" in capsys.readouterr().err


def test_missing_run_or_transcript_fails_without_output(
    job: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _merge(job, monkeypatch, "merged.json", "missing.json") == 1
    assert _candidates(job, monkeypatch, "run.json") == 0
    (job / "transcript.json").unlink()
    assert _merge(job, monkeypatch, "merged.json", "run.json") == 1
    assert not (job / "merged.json").exists()


@pytest.mark.parametrize("field", ["audio_duration_ms", "target_min_ms", "target_max_ms"])
def test_runs_with_different_settings_are_rejected(
    job: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], field: str
) -> None:
    assert _candidates(job, monkeypatch, "run.json") == 0
    data = json.loads((job / "run.json").read_text())
    data[field] += 1
    (job / "changed.json").write_text(json.dumps(data))
    capsys.readouterr()
    assert _merge(job, monkeypatch, "merged.json", "run.json", "changed.json") == 1
    assert not (job / "merged.json").exists()
    assert "different audio or clip length settings" in capsys.readouterr().err


def test_run_from_another_transcript_is_rejected_without_revealing_text(
    job: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _candidates(job, monkeypatch, "run.json") == 0
    transcript = json.loads((job / "transcript.json").read_text())
    transcript["words"][0]["text"] = "changed"
    (job / "transcript.json").write_text(json.dumps(transcript))
    capsys.readouterr()
    assert _merge(job, monkeypatch, "merged.json", "run.json") == 1
    assert not (job / "merged.json").exists()
    captured = capsys.readouterr()
    assert "Candidates do not match the source transcript" in captured.err
    assert PRIVATE_WORD not in captured.out + captured.err
