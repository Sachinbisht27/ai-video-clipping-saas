"""Merge files written by the ranking command; the provider is simulated."""

import json
import sys
import wave
from collections.abc import Collection, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

from clipforge import merge_rankings_cli as merge_cli
from clipforge import ranking_cli
from clipforge.services.groq_ranking import GroqRankingRateLimitError, GroqRankingResult
from clipforge.services.openai_boundaries import ModelUsage
from clipforge.services.ranking import RankingAssessment, build_ranking_candidates
from clipforge.services.semantic_candidates import BoundaryProposal
from clipforge.services.transcription import TranscriptWord

PRIVATE_WORD = "private-transcript-word"
PRIVATE_REASON = "private-model-reason"
# With two candidates per batch: four short clips in batches 0 and 1, one long clip in batch 2.
SPANS = ((0, 0), (1, 1), (2, 2), (3, 3), (0, 7))


@pytest.fixture
def job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A directory with an 80-second recording, its transcript and five candidates."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    (tmp_path / ".env").write_text("GROQ_API_KEY=fixture-secret\n")
    with wave.open(str(tmp_path / "audio.wav"), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(100)
        wav.writeframes(b"\x00\x00" * 8000)
    words = tuple(
        TranscriptWord(f"{PRIVATE_WORD}-{i}", i * 10_000, (i + 1) * 10_000, speaker=i % 2)
        for i in range(8)
    )
    (tmp_path / "transcript.json").write_text(json.dumps({"words": [asdict(w) for w in words]}))
    clips = build_ranking_candidates(words, 80_000, tuple(BoundaryProposal(*s) for s in SPANS))
    (tmp_path / "candidates.json").write_text(
        json.dumps({"candidates": [asdict(clip.candidate) for clip in clips]})
    )
    _ranker(monkeypatch)
    return tmp_path


def _ranker(
    monkeypatch: pytest.MonkeyPatch,
    *,
    scores: Mapping[str, int] | None = None,
    skip: Collection[str] = (),
    rate_limited: Collection[str] = (),
    no_evidence: Collection[str] = (),
) -> None:
    """Rank every candidate, except those skipped or in a rate-limited batch.

    A candidate in ``no_evidence`` gets a decision that cites nothing, which is invalid.
    """

    class FakeRanker:
        def __init__(self, api_key: str) -> None:
            assert api_key == "fixture-secret"

        def rank(self, words: Any, candidates: Any) -> GroqRankingResult:
            if any(candidate.candidate_id in rate_limited for candidate in candidates):
                raise GroqRankingRateLimitError(30.0)
            return GroqRankingResult(
                tuple(
                    RankingAssessment(
                        candidate_id=candidate.candidate_id,
                        decision="suitable",
                        score=(scores or {}).get(candidate.candidate_id, 70),
                        reason=PRIVATE_REASON,
                        evidence_start_word_index=(
                            None
                            if candidate.candidate_id in no_evidence
                            else candidate.candidate.start_word_index
                        ),
                        evidence_end_word_index=(
                            None
                            if candidate.candidate_id in no_evidence
                            else candidate.candidate.start_word_index
                        ),
                    )
                    for candidate in candidates
                    if candidate.candidate_id not in skip
                ),
                ModelUsage(100, 30, 12),
            )

    monkeypatch.setattr(ranking_cli, "GroqRanker", FakeRanker)


def _rank(job: Path, monkeypatch: pytest.MonkeyPatch, name: str, *extra: str) -> int:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rank",
            str(job / "transcript.json"),
            str(job / "audio.wav"),
            str(job / "candidates.json"),
            str(job / name),
            "--batch-size",
            "2",
            *extra,
        ],
    )
    return ranking_cli.main()


def _merge(job: Path, monkeypatch: pytest.MonkeyPatch, output: str, *rankings: str) -> int:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "merge",
            str(job / "transcript.json"),
            str(job / "candidates.json"),
            str(job / output),
            *(str(job / name) for name in rankings),
        ],
    )
    return merge_cli.main()


def _ids(items: list[dict[str, Any]]) -> list[str]:
    return [item["candidate"]["candidate_id"] for item in items]


def test_files_from_the_ranking_command_merge_into_one_private_file(
    job: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Each file leaves the other's candidates unassessed, so both runs exit with 2.
    assert _rank(job, monkeypatch, "first.json") == 2
    assert _rank(job, monkeypatch, "rest.json", "--start-batch", "1", "--max-batches", "2") == 2
    capsys.readouterr()
    assert _merge(job, monkeypatch, "merged.json", "first.json", "rest.json") == 0
    merged = json.loads((job / "merged.json").read_text())
    first = json.loads((job / "first.json").read_text())
    assert (merged["provider"], merged["model"]) == (first["provider"], first["model"])
    assert (merged["total_batches"], merged["batch_size"]) == (3, 2)
    assert merged["audio_duration_ms"] == 80_000
    assert merged["score_scope"] == "uncalibrated_batches"
    assert merged["merged_from"] == ["first.json", "rest.json"]
    assert (merged["remaining_batches"], merged["repeated_batches"]) == ([], [])
    assert [(b["index"], b["status"]) for b in merged["batches"]] == [
        (0, "processed"),
        (1, "processed"),
        (2, "processed"),
    ]
    assert merged["batches"][0] == first["batches"][0]
    assert merged["boundary_variants"] == first["boundary_variants"]
    ranking = merged["ranking"]
    assert ranking["responses_complete"] is True
    assert ranking["missing"] == []
    assert _ids(ranking["short"]) == ["w0_0", "w1_1", "w2_2", "w3_3"]
    assert _ids(ranking["long"]) == ["w0_7"]
    assert ranking["short"][0]["evidence_words"][0]["text"] == f"{PRIVATE_WORD}-0"
    assert (job / "merged.json").stat().st_mode & 0o777 == 0o600
    assert "fixture-secret" not in (job / "merged.json").read_text()
    captured = capsys.readouterr()
    assert "assessed candidates: 5 of 5; batches ranked: 3 of 3" in captured.out
    assert captured.err == ""
    assert PRIVATE_WORD not in captured.out and PRIVATE_REASON not in captured.out


def test_merged_file_is_accepted_by_a_later_merge(
    job: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _rank(job, monkeypatch, "first.json") == 2
    assert _rank(job, monkeypatch, "middle.json", "--start-batch", "1") == 2
    assert _merge(job, monkeypatch, "partial.json", "first.json", "middle.json") == 2
    partial = json.loads((job / "partial.json").read_text())
    assert partial["remaining_batches"] == [2]
    assert _rank(job, monkeypatch, "last.json", "--start-batch", "2") == 2
    assert _merge(job, monkeypatch, "all.json", "partial.json", "last.json") == 0
    merged = json.loads((job / "all.json").read_text())
    assert merged["merged_from"] == ["partial.json", "last.json"]
    assert [batch["index"] for batch in merged["batches"]] == [0, 1, 2]
    assert merged["ranking"]["responses_complete"] is True
    assert merged["repeated_batches"] == []


def test_unranked_batches_are_reported_with_status_two(
    job: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _rank(job, monkeypatch, "first.json") == 2
    capsys.readouterr()
    assert _merge(job, monkeypatch, "merged.json", "first.json") == 2
    merged = json.loads((job / "merged.json").read_text())
    assert merged["remaining_batches"] == [1, 2]
    assert [c["candidate_id"] for c in merged["ranking"]["missing"]] == ["w2_2", "w3_3", "w0_7"]
    captured = capsys.readouterr()
    assert "Batches not yet ranked: 1, 2" in captured.err
    assert "missing assessments" not in captured.err
    assert "batches ranked: 1 of 3" in captured.out


def test_single_ranked_batch_keeps_its_score_order(
    job: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ranker(monkeypatch, scores={"w0_0": 20, "w1_1": 80})
    assert _rank(job, monkeypatch, "first.json") == 2
    assert _merge(job, monkeypatch, "merged.json", "first.json") == 2
    merged = json.loads((job / "merged.json").read_text())
    assert merged["score_scope"] == "single_batch"
    assert _ids(merged["ranking"]["short"]) == ["w1_1", "w0_0"]


def test_scores_from_separate_files_are_not_combined_into_one_order(
    job: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ranker(monkeypatch, scores={"w0_0": 20, "w1_1": 80, "w2_2": 95, "w3_3": 5})
    assert _rank(job, monkeypatch, "first.json") == 2
    assert _rank(job, monkeypatch, "rest.json", "--start-batch", "1", "--max-batches", "2") == 2
    assert _merge(job, monkeypatch, "merged.json", "rest.json", "first.json") == 0
    merged = json.loads((job / "merged.json").read_text())
    assert merged["score_scope"] == "uncalibrated_batches"
    assert _ids(merged["ranking"]["short"]) == ["w0_0", "w1_1", "w2_2", "w3_3"]
    assert [batch["short_order"] for batch in merged["batches"]] == [
        ["w1_1", "w0_0"],
        ["w2_2", "w3_3"],
        [],
    ]
    assert merged["batches"][2]["long_order"] == ["w0_7"]


def test_rate_limited_batch_is_replaced_by_a_later_run(
    job: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _ranker(monkeypatch, rate_limited={"w2_2"})
    assert (
        _rank(job, monkeypatch, "first.json", "--max-batches", "3", "--rate-limit-retries", "0")
        == 2
    )
    capsys.readouterr()
    assert _merge(job, monkeypatch, "stopped.json", "first.json") == 2
    stopped = json.loads((job / "stopped.json").read_text())
    failed = stopped["batches"][1]
    assert (failed["status"], failed["error"]) == ("failed", "provider rate limit reached")
    assert failed["retry_after_seconds"] == 30.0
    assert stopped["remaining_batches"] == [1, 2]
    assert stopped["score_scope"] == "single_batch"
    assert "Batches not yet ranked: 1, 2" in capsys.readouterr().err

    _ranker(monkeypatch)
    assert _rank(job, monkeypatch, "rest.json", "--start-batch", "1", "--max-batches", "2") == 2
    assert _merge(job, monkeypatch, "merged.json", "first.json", "rest.json") == 0
    merged = json.loads((job / "merged.json").read_text())
    assert [batch["status"] for batch in merged["batches"]] == ["processed"] * 3
    assert (merged["remaining_batches"], merged["repeated_batches"]) == ([], [])


def test_partial_batch_is_reported_then_replaced_by_a_complete_one(
    job: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _ranker(monkeypatch, skip={"w1_1"})
    assert _rank(job, monkeypatch, "first.json", "--max-batches", "3") == 2
    capsys.readouterr()
    assert _merge(job, monkeypatch, "gap.json", "first.json") == 2
    gap = json.loads((job / "gap.json").read_text())
    assert (gap["batches"][0]["status"], gap["batches"][0]["missing_ids"]) == ("partial", ["w1_1"])
    assert gap["remaining_batches"] == []
    captured = capsys.readouterr()
    assert "Batches with missing assessments: 0" in captured.err
    assert "not yet ranked" not in captured.err

    _ranker(monkeypatch, scores={"w0_0": 33, "w1_1": 44})
    assert _rank(job, monkeypatch, "again.json") == 2
    capsys.readouterr()
    assert _merge(job, monkeypatch, "merged.json", "first.json", "again.json") == 0
    merged = json.loads((job / "merged.json").read_text())
    assert merged["repeated_batches"] == [0]
    assert (merged["batches"][0]["status"], merged["batches"][0]["missing_ids"]) == (
        "processed",
        [],
    )
    scores = {
        item["candidate"]["candidate_id"]: item["assessment"]["score"]
        for item in merged["ranking"]["short"]
    }
    # Both of batch 0's scores come from the complete call; the partial one is dropped.
    assert (scores["w0_0"], scores["w1_1"]) == (33, 44)
    assert "batches ranked more than once: 1" in capsys.readouterr().out


def test_discarded_assessment_is_carried_into_the_merge_then_replaced_by_a_retry(
    job: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _ranker(monkeypatch, no_evidence={"w1_1"})
    assert _rank(job, monkeypatch, "first.json", "--max-batches", "3") == 2
    first = json.loads((job / "first.json").read_text())
    assert [batch["status"] for batch in first["batches"]] == ["partial", "processed", "processed"]
    capsys.readouterr()
    assert _merge(job, monkeypatch, "gap.json", "first.json") == 2
    gap = json.loads((job / "gap.json").read_text())
    report = gap["batches"][0]
    assert (report["status"], report["missing_ids"]) == ("partial", ["w1_1"])
    assert (report["discarded_assessments"], report["discard_reasons"]) == (
        1,
        ["Model evidence is required for this decision"],
    )
    assert [batch["discarded_assessments"] for batch in gap["batches"][1:]] == [0, 0]
    assert gap["remaining_batches"] == []
    assert "Batches with missing assessments: 0" in capsys.readouterr().err

    _ranker(monkeypatch)
    assert _rank(job, monkeypatch, "again.json") == 2
    assert _merge(job, monkeypatch, "merged.json", "first.json", "again.json") == 0
    merged = json.loads((job / "merged.json").read_text())
    report = merged["batches"][0]
    assert (report["status"], report["missing_ids"]) == ("processed", [])
    assert (report["discarded_assessments"], report["discard_reasons"]) == (0, [])
    assert merged["ranking"]["responses_complete"] is True


def test_file_written_before_discards_were_recorded_still_merges(
    job: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _rank(job, monkeypatch, "new.json", "--max-batches", "3") == 0
    data = json.loads((job / "new.json").read_text())
    for report in data["batches"]:
        del report["discarded_assessments"]
        del report["discard_reasons"]
    (job / "old.json").write_text(json.dumps(data))
    assert _merge(job, monkeypatch, "merged.json", "old.json") == 0
    merged = json.loads((job / "merged.json").read_text())
    assert [batch["discarded_assessments"] for batch in merged["batches"]] == [0, 0, 0]
    assert [batch["discard_reasons"] for batch in merged["batches"]] == [[], [], []]


def test_discard_reason_edited_in_a_file_is_not_repeated(
    job: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _ranker(monkeypatch, no_evidence={"w1_1"})
    assert _rank(job, monkeypatch, "first.json") == 2
    data = json.loads((job / "first.json").read_text())
    data["batches"][0]["discard_reasons"] = [PRIVATE_REASON]
    (job / "edited.json").write_text(json.dumps(data))
    capsys.readouterr()
    assert _merge(job, monkeypatch, "merged.json", "edited.json") == 2
    merged = json.loads((job / "merged.json").read_text())
    assert merged["batches"][0]["discard_reasons"] == ["Assessment validation failed"]
    # The reason of the one accepted assessment is kept; the edited text is not.
    assert (job / "merged.json").read_text().count(PRIVATE_REASON) == 1
    captured = capsys.readouterr()
    assert PRIVATE_REASON not in captured.out + captured.err


def test_negative_discard_count_is_not_a_ranking_file(
    job: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _rank(job, monkeypatch, "first.json") == 2
    data = json.loads((job / "first.json").read_text())
    data["batches"][0]["discarded_assessments"] = -1
    (job / "edited.json").write_text(json.dumps(data))
    capsys.readouterr()
    assert _merge(job, monkeypatch, "merged.json", "edited.json") == 1
    assert not (job / "merged.json").exists()
    assert "Error: edited.json is not a readable ranking file" in capsys.readouterr().err


def test_file_written_before_retry_fields_existed_still_merges(
    job: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _rank(job, monkeypatch, "new.json", "--max-batches", "3") == 0
    data = json.loads((job / "new.json").read_text())
    for report in data["batches"]:
        del report["rate_limit_waits"]
    (job / "old.json").write_text(json.dumps(data))
    assert _merge(job, monkeypatch, "merged.json", "old.json") == 0
    merged = json.loads((job / "merged.json").read_text())
    assert [batch["rate_limit_waits"] for batch in merged["batches"]] == [0, 0, 0]


def test_no_candidates_merge_to_an_empty_complete_file(
    job: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (job / "candidates.json").write_text(json.dumps({"candidates": []}))
    assert _rank(job, monkeypatch, "empty.json") == 0
    assert _merge(job, monkeypatch, "merged.json", "empty.json") == 0
    merged = json.loads((job / "merged.json").read_text())
    assert (merged["provider"], merged["score_scope"], merged["batches"]) == (None, None, [])
    assert merged["ranking"]["responses_complete"] is True


def test_existing_output_and_dangling_symlink_are_never_replaced(
    job: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _rank(job, monkeypatch, "first.json") == 2
    (job / "merged.json").write_text("keep me")
    (job / "link.json").symlink_to(job / "absent.json")
    capsys.readouterr()
    assert _merge(job, monkeypatch, "merged.json", "first.json") == 1
    assert _merge(job, monkeypatch, "link.json", "first.json") == 1
    assert (job / "merged.json").read_text() == "keep me"
    assert not (job / "absent.json").exists()
    assert capsys.readouterr().err.count("output must be a new file") == 2


@pytest.mark.parametrize("content", ["not json", json.dumps({"words": []}), "candidates"])
def test_file_that_is_not_a_ranking_is_named_and_nothing_is_written(
    job: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], content: str
) -> None:
    assert _rank(job, monkeypatch, "first.json") == 2
    if content == "candidates":
        content = (job / "candidates.json").read_text()
    (job / "other.json").write_text(content)
    capsys.readouterr()
    assert _merge(job, monkeypatch, "merged.json", "first.json", "other.json") == 1
    assert not (job / "merged.json").exists()
    captured = capsys.readouterr()
    assert "other.json is not a readable ranking file" in captured.err
    assert PRIVATE_WORD not in captured.out + captured.err


@pytest.mark.parametrize("missing", ["ranking", "transcript.json", "candidates.json"])
def test_missing_input_fails_without_output(
    job: Path, monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    assert _rank(job, monkeypatch, "first.json") == 2
    if missing == "ranking":
        assert _merge(job, monkeypatch, "merged.json", "first.json", "absent.json") == 1
    else:
        (job / missing).unlink()
        assert _merge(job, monkeypatch, "merged.json", "first.json") == 1
    assert not (job / "merged.json").exists()


def test_rankings_from_different_audio_are_rejected(
    job: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _rank(job, monkeypatch, "first.json") == 2
    data = json.loads((job / "first.json").read_text())
    data["audio_duration_ms"] += 1
    (job / "changed.json").write_text(json.dumps(data))
    capsys.readouterr()
    assert _merge(job, monkeypatch, "merged.json", "first.json", "changed.json") == 1
    assert not (job / "merged.json").exists()
    assert "rankings were made from different audio" in capsys.readouterr().err


def test_ranking_made_with_another_batch_size_is_named(
    job: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _rank(job, monkeypatch, "first.json") == 2
    assert _rank(job, monkeypatch, "other.json", "--batch-size", "1") == 2
    capsys.readouterr()
    assert _merge(job, monkeypatch, "merged.json", "first.json", "other.json") == 1
    assert not (job / "merged.json").exists()
    assert "other.json: Rankings do not describe the same batches" in capsys.readouterr().err


def test_ranking_for_other_candidates_is_named(
    job: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _rank(job, monkeypatch, "first.json") == 2
    data = json.loads((job / "candidates.json").read_text())
    data["candidates"].reverse()
    (job / "candidates.json").write_text(json.dumps(data))
    capsys.readouterr()
    assert _merge(job, monkeypatch, "merged.json", "first.json") == 1
    assert not (job / "merged.json").exists()
    assert "first.json: Rankings do not describe the same batches" in capsys.readouterr().err


def test_changed_transcript_is_rejected_without_revealing_text(
    job: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _rank(job, monkeypatch, "first.json") == 2
    transcript = json.loads((job / "transcript.json").read_text())
    transcript["words"][0]["text"] = "changed"
    (job / "transcript.json").write_text(json.dumps(transcript))
    capsys.readouterr()
    assert _merge(job, monkeypatch, "merged.json", "first.json") == 1
    assert not (job / "merged.json").exists()
    captured = capsys.readouterr()
    assert "Candidates do not match the source transcript" in captured.err
    assert PRIVATE_WORD not in captured.out + captured.err


@pytest.mark.parametrize(
    "change",
    [
        {"score": 500},
        {"evidence_start_word_index": 6, "evidence_end_word_index": 6},
        {"candidate_id": "w0_7"},
    ],
)
def test_edited_assessment_names_the_file_without_repeating_model_text(
    job: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    change: dict[str, object],
) -> None:
    assert _rank(job, monkeypatch, "first.json") == 2
    data = json.loads((job / "first.json").read_text())
    data["ranking"]["short"][0]["assessment"].update(change)
    (job / "edited.json").write_text(json.dumps(data))
    capsys.readouterr()
    assert _merge(job, monkeypatch, "merged.json", "edited.json") == 1
    assert not (job / "merged.json").exists()
    captured = capsys.readouterr()
    assert "Error: edited.json: Ranking " in captured.err
    assert PRIVATE_REASON not in captured.out + captured.err
    assert PRIVATE_WORD not in captured.out + captured.err
