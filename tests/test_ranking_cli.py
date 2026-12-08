"""Ranking CLI tests use local files and simulated providers only."""

import json
import sys
import time
import wave
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
import pytest

from clipforge import ranking_cli as cli
from clipforge.services.groq_ranking import (
    GroqRanker,
    GroqRankingError,
    GroqRankingRateLimitError,
    GroqRankingResult,
)
from clipforge.services.openai_boundaries import ModelUsage
from clipforge.services.ranking import (
    RankingAssessment,
    RankingError,
    ScreenedAssessments,
    build_ranking_candidates,
)
from clipforge.services.semantic_candidates import BoundaryProposal
from clipforge.services.transcription import TranscriptWord


@pytest.fixture
def inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path, Path]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    (tmp_path / ".env").write_text("GROQ_API_KEY=fixture-secret\n")
    audio = tmp_path / "source.wav"
    with wave.open(str(audio), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(100)
        output.writeframes(b"\x00\x00" * 12000)
    words = (
        TranscriptWord("First", 0, 10_000, speaker=0),
        TranscriptWord("thought.", 10_000, 25_000, speaker=1),
        TranscriptWord("Longer", 30_000, 60_000, speaker=0),
        TranscriptWord("answer.", 60_000, 105_000, speaker=1),
    )
    transcript = tmp_path / "transcript.json"
    transcript.write_text(json.dumps({"words": [asdict(word) for word in words]}))
    candidates = tmp_path / "candidates.json"
    clips = build_ranking_candidates(
        words, 120_000, (BoundaryProposal(0, 1), BoundaryProposal(2, 3))
    )
    candidates.write_text(json.dumps({"candidates": [asdict(clip.candidate) for clip in clips]}))
    result = tmp_path / "rankings.json"
    monkeypatch.setattr(
        sys, "argv", ["rank", str(transcript), str(audio), str(candidates), str(result)]
    )
    return transcript, audio, candidates, result


def score(candidate: Any, value: int = 75) -> RankingAssessment:
    start = candidate.candidate.start_word_index
    return RankingAssessment(
        candidate_id=candidate.candidate_id,
        decision="suitable",
        score=value,
        reason="A complete, clear point",
        evidence_start_word_index=start,
        evidence_end_word_index=start,
    )


def fake_ranker(monkeypatch: pytest.MonkeyPatch, *, assessments: Any = None) -> list[list[str]]:
    calls: list[list[str]] = []

    class FakeRanker:
        def __init__(self, api_key: str) -> None:
            assert api_key == "fixture-secret"

        def rank(self, words: Any, candidates: Any) -> GroqRankingResult:
            calls.append([candidate.candidate_id for candidate in candidates])
            response = tuple(score(candidate) for candidate in candidates)
            if assessments is not None:
                response = assessments(candidates)
            return GroqRankingResult(response, ModelUsage(100, 30, 12))

    monkeypatch.setattr(cli, "GroqRanker", FakeRanker)
    return calls


def test_full_batch_writes_private_short_and_long_ranking(
    inputs: tuple[Path, Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, _, output = inputs
    calls = fake_ranker(monkeypatch)
    assert cli.main() == 0
    assert calls == [["w0_1", "w2_3"]]
    result = json.loads(output.read_text())
    assert result["provider"] == "groq"
    assert result["score_scope"] == "single_batch"
    assert result["batches"][0]["candidate_ids"] == ["w0_1", "w2_3"]
    assert result["ranking"]["responses_complete"] is True
    assert result["ranking"]["short"][0]["candidate"]["candidate_id"] == "w0_1"
    assert result["ranking"]["long"][0]["candidate"]["candidate_id"] == "w2_3"
    assert result["batches"][0]["usage"]["input_tokens"] == 100
    assert result["ranking"]["short"][0]["evidence_words"][0]["text"] == "First"
    assert output.stat().st_mode & 0o777 == 0o600
    assert "fixture-secret" not in output.read_text()


def test_corrected_transcript_speakers_override_old_candidate_labels(
    inputs: tuple[Path, Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    transcript, _, _, output = inputs
    data = json.loads(transcript.read_text())
    data["words"][1]["original_speaker"] = data["words"][1]["speaker"]
    data["words"][1]["speaker"] = 0
    transcript.write_text(json.dumps(data))
    calls = fake_ranker(monkeypatch)
    assert cli.main() == 0
    assert calls == [["w0_1", "w2_3"]]
    result = json.loads(output.read_text())
    first = result["ranking"]["short"][0]["candidate"]["candidate"]["words"]
    assert [word["speaker"] for word in first] == [0, 0]


def test_partial_batch_retains_missing_candidates_and_returns_partial_status(
    inputs: tuple[Path, Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    transcript, audio, candidates, output = inputs
    monkeypatch.setattr(
        sys,
        "argv",
        ["rank", str(transcript), str(audio), str(candidates), str(output), "--batch-size", "1"],
    )
    calls = fake_ranker(monkeypatch)
    assert cli.main() == 2
    assert calls == [["w0_1"]]
    result = json.loads(output.read_text())
    assert result["ranking"]["responses_complete"] is False
    assert result["score_scope"] == "single_batch"
    assert result["batches"][0]["candidate_ids"] == ["w0_1"]
    assert [c["candidate_id"] for c in result["ranking"]["missing"]] == ["w2_3"]
    assert len(result["ranking"]["short"]) == 1
    assert not result["ranking"]["long"]


def test_partial_provider_response_is_reported_without_inventing_scores(
    inputs: tuple[Path, Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, _, output = inputs
    fake_ranker(monkeypatch, assessments=lambda candidates: (score(candidates[0]),))
    assert cli.main() == 2
    result = json.loads(output.read_text())
    assert result["batches"][0]["status"] == "partial"
    assert result["batches"][0]["candidate_ids"] == ["w0_1", "w2_3"]
    assert result["batches"][0]["missing_ids"] == ["w2_3"]
    assert [c["candidate_id"] for c in result["ranking"]["missing"]] == ["w2_3"]


def test_empty_candidates_do_not_need_credentials_or_provider(
    inputs: tuple[Path, Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    transcript, _, candidates, output = inputs
    (transcript.parent / ".env").unlink()
    candidates.write_text('{"candidates": []}')

    def no_provider(*args: object, **kwargs: object) -> None:
        pytest.fail("Empty input must not call a provider")

    monkeypatch.setattr(cli, "GroqRanker", no_provider)
    assert cli.main() == 0
    result = json.loads(output.read_text())
    assert result["provider"] is None
    assert result["score_scope"] is None
    assert result["ranking"]["responses_complete"] is True
    assert result["ranking"]["short"] == []


def test_missing_groq_key_fails_without_call_or_output(
    inputs: tuple[Path, Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    transcript, _, _, output = inputs
    (transcript.parent / ".env").write_text("OPENAI_API_KEY=other-service-secret\n")

    def no_provider(*args: object, **kwargs: object) -> None:
        pytest.fail("A different provider's key must not trigger a request")

    monkeypatch.setattr(cli, "GroqRanker", no_provider)
    assert cli.main() == 1
    assert not output.exists()


def test_existing_output_and_dangling_symlink_are_never_overwritten(
    inputs: tuple[Path, Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, _, output = inputs

    def no_provider(*args: object, **kwargs: object) -> None:
        pytest.fail("Existing output must fail before a provider request")

    monkeypatch.setattr(cli, "GroqRanker", no_provider)
    output.write_text("keep me")
    assert cli.main() == 1
    assert output.read_text() == "keep me"
    output.unlink()
    output.symlink_to(output.parent / "missing")
    assert cli.main() == 1
    assert output.is_symlink()


@pytest.mark.parametrize(
    "mutation",
    [
        "transcript_text",
        "transcript_time",
        "candidate_text",
        "candidate_time",
        "range",
        "duplicate",
        "malformed",
    ],
)
def test_stale_or_invalid_input_never_reaches_provider(
    inputs: tuple[Path, Path, Path, Path], monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    transcript, _, candidates, output = inputs
    t = json.loads(transcript.read_text())
    c = json.loads(candidates.read_text())
    if mutation == "transcript_text":
        t["words"][0]["text"] = "different recording"
    elif mutation == "transcript_time":
        t["words"][0]["end_ms"] = 9999
    elif mutation == "candidate_text":
        c["candidates"][0]["words"][0]["text"] = "different recording"
    elif mutation == "candidate_time":
        c["candidates"][0]["end_ms"] = 24999
    elif mutation == "range":
        c["candidates"][0]["end_word_index"] = 999
    elif mutation == "duplicate":
        c["candidates"].append(c["candidates"][0])
    else:
        candidates.write_text("not-json")
    transcript.write_text(json.dumps(t))
    if mutation != "malformed":
        candidates.write_text(json.dumps(c))

    def no_provider(*args: object, **kwargs: object) -> None:
        pytest.fail("Invalid input must fail before a provider request")

    monkeypatch.setattr(cli, "GroqRanker", no_provider)
    assert cli.main() == 1
    assert not output.exists()


@pytest.mark.parametrize(
    "setting",
    [
        ["--batch-size", "0"],
        ["--batch-size", "9"],
        ["--start-batch", "-1"],
        ["--max-batches", "0"],
        ["--start-batch", "99"],
        ["--rate-limit-retries", "-1"],
    ],
)
def test_invalid_batch_settings_fail_before_provider(
    inputs: tuple[Path, Path, Path, Path], monkeypatch: pytest.MonkeyPatch, setting: list[str]
) -> None:
    transcript, audio, candidates, output = inputs
    monkeypatch.setattr(
        sys, "argv", ["rank", str(transcript), str(audio), str(candidates), str(output), *setting]
    )

    def no_provider(*args: object, **kwargs: object) -> None:
        pytest.fail("Invalid settings must not call provider")

    monkeypatch.setattr(cli, "GroqRanker", no_provider)
    assert cli.main() == 1
    assert not output.exists()


def test_invalid_audio_does_not_call_provider(
    inputs: tuple[Path, Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, audio, _, output = inputs
    audio.write_bytes(b"not a wav")

    def no_provider(*args: object, **kwargs: object) -> None:
        pytest.fail("Invalid audio must not call provider")

    monkeypatch.setattr(cli, "GroqRanker", no_provider)
    assert cli.main() == 1
    assert not output.exists()


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record the pauses a run asks for instead of waiting."""
    recorded: list[float] = []
    monkeypatch.setattr(time, "sleep", recorded.append)
    return recorded


def rate_limited_ranker(
    monkeypatch: pytest.MonkeyPatch, limited_calls: dict[int, float | None]
) -> list[list[str]]:
    """Rate-limit the numbered calls (from 0) with the given hint; rank the rest."""
    calls: list[list[str]] = []

    class LimitedRanker:
        def __init__(self, api_key: str) -> None:
            assert api_key == "fixture-secret"

        def rank(self, words: Any, candidates: Any) -> GroqRankingResult:
            number = len(calls)
            calls.append([candidate.candidate_id for candidate in candidates])
            if number in limited_calls:
                raise GroqRankingRateLimitError(limited_calls[number])
            return GroqRankingResult(
                tuple(score(candidate) for candidate in candidates), ModelUsage(100, 30, 12)
            )

    monkeypatch.setattr(cli, "GroqRanker", LimitedRanker)
    return calls


def one_candidate_per_batch(
    inputs: tuple[Path, Path, Path, Path], monkeypatch: pytest.MonkeyPatch, *extra: str
) -> None:
    transcript, audio, candidates, output = inputs
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rank",
            str(transcript),
            str(audio),
            str(candidates),
            str(output),
            "--batch-size",
            "1",
            "--max-batches",
            "2",
            *extra,
        ],
    )


def test_rate_limited_batch_is_retried_after_the_provider_hint(
    inputs: tuple[Path, Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    sleeps: list[float],
) -> None:
    _, _, _, output = inputs
    calls = rate_limited_ranker(monkeypatch, {0: 3.0})
    assert cli.main() == 0
    assert calls == [["w0_1", "w2_3"], ["w0_1", "w2_3"]]
    assert sleeps == [3.0]
    result = json.loads(output.read_text())
    assert result["batches"][0]["status"] == "processed"
    assert result["batches"][0]["rate_limit_waits"] == 1
    assert result["ranking"]["responses_complete"] is True
    captured = capsys.readouterr()
    assert "retrying in 3s" in captured.err
    assert "failed" not in captured.err


def test_rate_limit_without_hint_backs_off_then_stops_at_the_default_budget(
    inputs: tuple[Path, Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    sleeps: list[float],
) -> None:
    _, _, _, output = inputs
    calls = rate_limited_ranker(monkeypatch, dict.fromkeys(range(20)))
    assert cli.main() == 2
    assert len(calls) == 6
    assert sleeps == [5.0, 10.0, 20.0, 40.0, 60.0]
    result = json.loads(output.read_text())
    assert result["score_scope"] is None
    assert result["batches"] == [
        {
            "index": 0,
            "candidate_ids": ["w0_1", "w2_3"],
            "status": "failed",
            "error": "provider rate limit reached",
            "retry_after_seconds": None,
            "rate_limit_waits": 5,
        }
    ]
    assert len(result["ranking"]["missing"]) == 2
    assert output.stat().st_mode & 0o777 == 0o600
    assert (
        "Batch 0 failed: provider rate limit reached; "
        "continue with --start-batch 0 and a new output file"
    ) in capsys.readouterr().err


def test_wait_longer_than_the_cap_stops_without_sleeping_and_reports_the_hint(
    inputs: tuple[Path, Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    sleeps: list[float],
) -> None:
    _, _, _, output = inputs
    calls = rate_limited_ranker(monkeypatch, {0: 900.0})
    assert cli.main() == 2
    assert len(calls) == 1
    assert sleeps == []
    report = json.loads(output.read_text())["batches"][0]
    assert report["error"] == "provider rate limit reached"
    assert report["retry_after_seconds"] == 900.0
    assert report["rate_limit_waits"] == 0
    assert (
        "Batch 0 failed: provider rate limit reached (provider asked to wait 900s); "
        "continue with --start-batch 0"
    ) in capsys.readouterr().err


def test_no_retries_stops_at_the_first_rate_limit(
    inputs: tuple[Path, Path, Path, Path], monkeypatch: pytest.MonkeyPatch, sleeps: list[float]
) -> None:
    _, _, _, output = inputs
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--rate-limit-retries", "0"])
    calls = rate_limited_ranker(monkeypatch, {0: 2.0})
    assert cli.main() == 2
    assert len(calls) == 1
    assert sleeps == []
    report = json.loads(output.read_text())["batches"][0]
    assert report["retry_after_seconds"] == 2.0
    assert report["rate_limit_waits"] == 0


def test_retry_in_a_later_batch_keeps_earlier_results_and_finishes(
    inputs: tuple[Path, Path, Path, Path], monkeypatch: pytest.MonkeyPatch, sleeps: list[float]
) -> None:
    _, _, _, output = inputs
    one_candidate_per_batch(inputs, monkeypatch)
    calls = rate_limited_ranker(monkeypatch, {1: 4.0})
    assert cli.main() == 0
    assert calls == [["w0_1"], ["w2_3"], ["w2_3"]]
    assert sleeps == [4.0]
    result = json.loads(output.read_text())
    assert [batch["status"] for batch in result["batches"]] == ["processed", "processed"]
    assert [batch["rate_limit_waits"] for batch in result["batches"]] == [0, 1]
    assert result["score_scope"] == "uncalibrated_batches"
    assert result["ranking"]["responses_complete"] is True


def test_rate_limit_that_outlasts_the_budget_keeps_earlier_batches(
    inputs: tuple[Path, Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    sleeps: list[float],
) -> None:
    _, _, _, output = inputs
    one_candidate_per_batch(inputs, monkeypatch, "--rate-limit-retries", "1")
    calls = rate_limited_ranker(monkeypatch, {1: None, 2: None})
    assert cli.main() == 2
    assert calls == [["w0_1"], ["w2_3"], ["w2_3"]]
    assert sleeps == [5.0]
    result = json.loads(output.read_text())
    assert [batch["status"] for batch in result["batches"]] == ["processed", "failed"]
    assert result["batches"][1]["rate_limit_waits"] == 1
    assert [x["candidate"]["candidate_id"] for x in result["ranking"]["short"]] == ["w0_1"]
    assert [x["candidate_id"] for x in result["ranking"]["missing"]] == ["w2_3"]
    assert "continue with --start-batch 1 and a new output file" in capsys.readouterr().err


def test_failure_after_a_wait_is_not_reported_as_a_rate_limit(
    inputs: tuple[Path, Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    sleeps: list[float],
) -> None:
    _, _, _, output = inputs
    calls: list[int] = []

    class LimitedThenFailed:
        def __init__(self, api_key: str) -> None:
            pass

        def rank(self, words: Any, candidates: Any) -> GroqRankingResult:
            calls.append(1)
            if len(calls) == 1:
                raise GroqRankingRateLimitError(2.0)
            raise GroqRankingError("Model could not return structured rankings")

    monkeypatch.setattr(cli, "GroqRanker", LimitedThenFailed)
    assert cli.main() == 2
    assert calls == [1, 1]
    assert sleeps == [2.0]
    report = json.loads(output.read_text())["batches"][0]
    assert report["error"] == "provider could not return structured rankings"
    assert report["rate_limit_waits"] == 1
    assert "retry_after_seconds" not in report
    err = capsys.readouterr().err
    assert "Batch 0 failed: provider could not return structured rankings" in err
    assert "asked to wait" not in err
    assert "--start-batch" not in err


def test_rate_limit_text_without_the_typed_error_is_recorded_and_not_retried(
    inputs: tuple[Path, Path, Path, Path], monkeypatch: pytest.MonkeyPatch, sleeps: list[float]
) -> None:
    _, _, _, output = inputs
    calls: list[int] = []

    class Limited:
        def __init__(self, api_key: str) -> None:
            pass

        def rank(self, words: Any, candidates: Any) -> GroqRankingResult:
            calls.append(1)
            raise GroqRankingError("Model provider rejected the request (HTTP 429)")

    monkeypatch.setattr(cli, "GroqRanker", Limited)
    assert cli.main() == 2
    result = json.loads(output.read_text())
    assert calls == [1]
    assert sleeps == []
    assert result["score_scope"] is None
    assert result["batches"][0]["error"] == "provider rate limit reached"
    assert result["batches"][0]["retry_after_seconds"] is None
    assert result["batches"][0]["candidate_ids"] == ["w0_1", "w2_3"]
    assert len(result["ranking"]["missing"]) == 2


def test_real_groq_client_rate_limit_reaches_the_retry_loop(
    inputs: tuple[Path, Path, Path, Path], monkeypatch: pytest.MonkeyPatch, sleeps: list[float]
) -> None:
    _, _, _, output = inputs
    requests: list[httpx.Request] = []
    assessments = [
        {
            "candidate_id": candidate_id,
            "decision": "suitable",
            "score": 70,
            "reason": "A complete, clear point",
            "evidence_start_word_index": start,
            "evidence_end_word_index": start,
        }
        for candidate_id, start in (("w0_1", 0), ("w2_3", 2))
    ]
    body = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": json.dumps({"assessments": assessments}),
                },
            }
        ],
        "usage": {"prompt_tokens": 120, "completion_tokens": 45},
    }

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(429, headers={"retry-after": "2"}, text="fixture-secret")
        return httpx.Response(200, json=body)

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(cli, "GroqRanker", lambda key: GroqRanker(key, client=client))
        assert cli.main() == 0
    assert len(requests) == 2
    assert requests[0].content == requests[1].content
    assert sleeps == [2.0]
    result = json.loads(output.read_text())
    assert result["batches"][0]["rate_limit_waits"] == 1
    assert result["ranking"]["responses_complete"] is True
    assert "fixture-secret" not in output.read_text()


NO_EVIDENCE = "Model evidence is required for this decision"
UNUSABLE = "Invalid, duplicate, or unknown model assessment"


def without_evidence(candidate: Any) -> RankingAssessment:
    """A decision that needs evidence and cites none, as the provider has returned."""
    return RankingAssessment(candidate.candidate_id, "suitable", 80, "A clear point", None, None)


def test_invalid_assessment_costs_its_own_candidate_and_the_run_continues(
    inputs: tuple[Path, Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    transcript, audio, candidates, output = inputs
    argv = ["rank", str(transcript), str(audio), str(candidates), str(output)]
    monkeypatch.setattr(sys, "argv", [*argv, "--batch-size", "1", "--max-batches", "2"])

    def answer(batch: Any) -> tuple[RankingAssessment, ...]:
        if batch[0].candidate_id == "w0_1":
            return (without_evidence(batch[0]),)
        return (score(batch[0]),)

    calls = fake_ranker(monkeypatch, assessments=answer)
    assert cli.main() == 2
    assert calls == [["w0_1"], ["w2_3"]]
    result = json.loads(output.read_text())
    first, second = result["batches"]
    assert (first["status"], first["missing_ids"]) == ("partial", ["w0_1"])
    assert (first["discarded_assessments"], first["discard_reasons"]) == (1, [NO_EVIDENCE])
    assert first["usage"]["input_tokens"] == 100
    assert "error" not in first
    assert (second["status"], second["missing_ids"]) == ("processed", [])
    assert (second["discarded_assessments"], second["discard_reasons"]) == (0, [])
    assert not result["ranking"]["short"]
    assert [x["candidate"]["candidate_id"] for x in result["ranking"]["long"]] == ["w2_3"]
    assert [x["candidate_id"] for x in result["ranking"]["missing"]] == ["w0_1"]
    captured = capsys.readouterr()
    assert "Ranked 1 of 2 candidates" in captured.out
    assert "Invalid assessments discarded: 1; valid ones were kept" in captured.err
    assert "Some candidates have not been assessed" in captured.err
    assert "failed" not in captured.err


def test_valid_assessments_in_the_same_batch_are_kept(
    inputs: tuple[Path, Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, _, output = inputs
    fake_ranker(
        monkeypatch,
        assessments=lambda batch: (without_evidence(batch[0]), score(batch[1], 60)),
    )
    assert cli.main() == 2
    result = json.loads(output.read_text())
    report = result["batches"][0]
    assert (report["status"], report["missing_ids"]) == ("partial", ["w0_1"])
    assert (report["short_order"], report["long_order"]) == ([], ["w2_3"])
    assert (report["discarded_assessments"], report["discard_reasons"]) == (1, [NO_EVIDENCE])
    assert result["score_scope"] == "single_batch"
    assert result["ranking"]["long"][0]["assessment"]["score"] == 60
    assert result["ranking"]["responses_complete"] is False


def test_extra_assessment_is_discarded_and_a_fully_assessed_batch_still_succeeds(
    inputs: tuple[Path, Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, _, _, output = inputs
    secret = "fixture-secret private-transcript"
    invented = RankingAssessment(secret, "suitable", 95, secret, 0, 0)
    fake_ranker(
        monkeypatch,
        assessments=lambda batch: (score(batch[0]), invented, score(batch[1])),
    )
    assert cli.main() == 0
    result = json.loads(output.read_text())
    report = result["batches"][0]
    assert (report["status"], report["missing_ids"]) == ("processed", [])
    assert (report["discarded_assessments"], report["discard_reasons"]) == (1, [UNUSABLE])
    assert result["ranking"]["responses_complete"] is True
    captured = capsys.readouterr()
    assert "Invalid assessments discarded: 1; valid ones were kept" in captured.err
    assert "have not been assessed" not in captured.err
    assert secret not in captured.out + captured.err
    assert secret not in output.read_text()


@pytest.mark.parametrize("kind", ["unknown", "duplicate", "evidence"])
def test_untrusted_assessments_are_discarded_without_promoting_or_leaking(
    inputs: tuple[Path, Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    kind: str,
) -> None:
    _, _, _, output = inputs
    secret = "fixture-secret private-transcript"

    def invalid(candidates: Any) -> tuple[RankingAssessment, ...]:
        first = score(candidates[0])
        if kind == "unknown":
            return (RankingAssessment(secret, "suitable", 95, secret, 0, 0),)
        if kind == "duplicate":
            return (first, first)
        return (RankingAssessment(candidates[0].candidate_id, "suitable", 95, secret, 0, 3),)

    fake_ranker(monkeypatch, assessments=invalid)
    assert cli.main() == 2
    result = json.loads(output.read_text())
    report = result["batches"][0]
    assert (report["status"], report["missing_ids"]) == ("partial", ["w0_1", "w2_3"])
    assert report["discarded_assessments"] == (2 if kind == "duplicate" else 1)
    assert report["discard_reasons"] == [
        "Model evidence is outside the candidate" if kind == "evidence" else UNUSABLE
    ]
    assert result["score_scope"] is None
    assert not result["ranking"]["short"]
    assert not result["ranking"]["long"]
    assert len(result["ranking"]["missing"]) == 2
    captured = capsys.readouterr()
    assert "Ranked 0 of 2 candidates" in captured.out
    assert secret not in captured.out + captured.err
    assert secret not in output.read_text()


def test_discard_reason_outside_the_fixed_list_is_never_written(
    inputs: tuple[Path, Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, _, _, output = inputs
    fake_ranker(monkeypatch)
    sensitive = "fixture-secret private-transcript"
    monkeypatch.setattr(
        cli,
        "screen_assessments",
        lambda words, duration, candidates, assessments: ScreenedAssessments(
            tuple(assessments[1:]), (sensitive,)
        ),
    )
    assert cli.main() == 2
    report = json.loads(output.read_text())["batches"][0]
    assert report["discard_reasons"] == ["Assessment validation failed"]
    captured = capsys.readouterr()
    assert sensitive not in captured.out + captured.err
    assert sensitive not in output.read_text()


def test_unknown_ranking_validation_error_never_leaks_its_message(
    inputs: tuple[Path, Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, _, _, output = inputs
    fake_ranker(monkeypatch)
    original_validate = cli.validate_rankings
    sensitive = "fixture-secret private-transcript"

    def fail_model_assessments(words: Any, duration: int, candidates: Any, assessments: Any) -> Any:
        if assessments:
            raise RankingError(sensitive)
        return original_validate(words, duration, candidates, assessments)

    monkeypatch.setattr(cli, "validate_rankings", fail_model_assessments)
    assert cli.main() == 2
    result = json.loads(output.read_text())
    assert result["batches"][0]["error"] == "invalid assessment"
    assert result["batches"][0]["detail"] == "Assessment validation failed"
    captured = capsys.readouterr()
    assert sensitive not in captured.out + captured.err
    assert sensitive not in output.read_text()


def test_multiple_provider_batches_are_marked_uncalibrated_and_identified(
    inputs: tuple[Path, Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    transcript, audio, candidates, output = inputs
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rank",
            str(transcript),
            str(audio),
            str(candidates),
            str(output),
            "--batch-size",
            "1",
            "--max-batches",
            "2",
        ],
    )
    calls = fake_ranker(monkeypatch)
    assert cli.main() == 0
    result = json.loads(output.read_text())
    assert calls == [["w0_1"], ["w2_3"]]
    assert result["score_scope"] == "uncalibrated_batches"
    assert [batch["candidate_ids"] for batch in result["batches"]] == [["w0_1"], ["w2_3"]]
    assert result["batches"][0]["short_order"] == ["w0_1"]
    assert result["batches"][1]["long_order"] == ["w2_3"]
    assert result["ranking"]["responses_complete"] is True


def test_batch_local_order_does_not_claim_global_score_order(
    inputs: tuple[Path, Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    transcript, audio, candidates, output = inputs
    data = json.loads(transcript.read_text())
    words = tuple(TranscriptWord(**word) for word in data["words"])
    clips = build_ranking_candidates(
        words,
        120_000,
        (BoundaryProposal(0, 1), BoundaryProposal(0, 0), BoundaryProposal(1, 1)),
    )
    candidates.write_text(json.dumps({"candidates": [asdict(clip.candidate) for clip in clips]}))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rank",
            str(transcript),
            str(audio),
            str(candidates),
            str(output),
            "--batch-size",
            "2",
            "--max-batches",
            "2",
        ],
    )

    class FakeRanker:
        def __init__(self, api_key: str) -> None:
            pass

        def rank(self, words: Any, batch: Any) -> GroqRankingResult:
            scores = {"w0_1": 20, "w0_0": 80, "w1_1": 95}
            return GroqRankingResult(tuple(score(c, scores[c.candidate_id]) for c in batch), None)

    monkeypatch.setattr(cli, "GroqRanker", FakeRanker)
    assert cli.main() == 0
    result = json.loads(output.read_text())
    assert result["score_scope"] == "uncalibrated_batches"
    assert result["batches"][0]["short_order"] == ["w0_0", "w0_1"]
    assert result["batches"][1]["short_order"] == ["w1_1"]
    assert [x["candidate"]["candidate_id"] for x in result["ranking"]["short"]] == [
        "w0_1",
        "w0_0",
        "w1_1",
    ]


@pytest.mark.parametrize(
    ("provider_message", "safe_reason"),
    [
        (
            "Model could not return structured rankings",
            "provider could not return structured rankings",
        ),
        (
            "Candidates are too large for one ranking request",
            "candidates exceed the request size limit",
        ),
        ("Model provider rejected the request (HTTP 401)", "provider rejected the API key"),
        (
            "Model provider rejected the request (HTTP 403)",
            "provider denied access for this API key",
        ),
        ("Model provider rejected the request (HTTP 500)", "provider request or response failed"),
        ("fixture-secret private-transcript", "provider request or response failed"),
    ],
)
def test_provider_batch_errors_are_specific_static_and_safe(
    inputs: tuple[Path, Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    provider_message: str,
    safe_reason: str,
) -> None:
    _, _, _, output = inputs
    calls: list[int] = []

    class FakeRanker:
        def __init__(self, api_key: str) -> None:
            assert api_key == "fixture-secret"

        def rank(self, words: Any, candidates: Any) -> GroqRankingResult:
            calls.append(1)
            raise GroqRankingError(provider_message)

    monkeypatch.setattr(cli, "GroqRanker", FakeRanker)
    assert cli.main() == 2
    assert calls == [1]
    result = json.loads(output.read_text())
    report = result["batches"][0]
    assert report["status"] == "failed"
    assert report["error"] == safe_reason
    assert report["candidate_ids"] == ["w0_1", "w2_3"]
    assert len(result["ranking"]["missing"]) == 2
    assert result["ranking"]["responses_complete"] is False
    assert output.stat().st_mode & 0o777 == 0o600
    assert "retry_after_seconds" not in report
    assert report["rate_limit_waits"] == 0
    captured = capsys.readouterr()
    assert f"Batch 0 failed: {safe_reason}" in captured.err
    # Only a rejected or denied key points at the setting that holds it.
    assert ("; check GROQ_API_KEY" in captured.err) is safe_reason.endswith("API key")
    assert "--start-batch" not in captured.err
    assert "fixture-secret" not in captured.out + captured.err
    assert "private-transcript" not in captured.out + captured.err
    assert "fixture-secret" not in json.dumps(report)
    assert "private-transcript" not in json.dumps(report)
    assert "fixture-secret" not in output.read_text()


@pytest.mark.parametrize("mode", ["full", "partial", "invalid"])
def test_boundary_variants_include_all_input_candidates_without_changing_ranking(
    inputs: tuple[Path, Path, Path, Path], monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    transcript, audio, candidates_path, output = inputs
    words = (
        TranscriptWord("Opening", 0, 10_000, speaker=0),
        TranscriptWord("point.", 10_000, 59_000, speaker=1),
        TranscriptWord("Extension.", 59_000, 61_000, speaker=1),
    )
    transcript.write_text(json.dumps({"words": [asdict(word) for word in words]}))
    clips = build_ranking_candidates(
        words, 120_000, (BoundaryProposal(0, 1), BoundaryProposal(0, 2))
    )
    candidates_path.write_text(
        json.dumps({"candidates": [asdict(clip.candidate) for clip in clips]})
    )
    argv = ["rank", str(transcript), str(audio), str(candidates_path), str(output)]
    if mode == "partial":
        argv.extend(["--batch-size", "1"])
    monkeypatch.setattr(sys, "argv", argv)

    class FakeRanker:
        def __init__(self, api_key: str) -> None:
            pass

        def rank(self, source: Any, batch: Any) -> GroqRankingResult:
            if mode == "invalid":
                return GroqRankingResult(
                    (RankingAssessment("invented", "suitable", 99, "bad", 0, 0),), None
                )
            return GroqRankingResult(
                tuple(score(c, 25 if c.candidate_id == "w0_1" else 90) for c in batch), None
            )

    monkeypatch.setattr(cli, "GroqRanker", FakeRanker)
    assert cli.main() == (0 if mode == "full" else 2)
    result = json.loads(output.read_text())
    assert result["boundary_variants"] == [["w0_1", "w0_2"]]
    if mode == "full":
        assert result["ranking"]["short"][0]["assessment"]["score"] == 25
        assert result["ranking"]["long"][0]["assessment"]["score"] == 90
        assert result["ranking"]["responses_complete"] is True
    elif mode == "partial":
        assert result["ranking"]["short"][0]["candidate"]["candidate_id"] == "w0_1"
        assert [item["candidate_id"] for item in result["ranking"]["missing"]] == ["w0_2"]
    else:
        assert result["batches"][0]["discard_reasons"] == [UNUSABLE]
        assert [item["candidate_id"] for item in result["ranking"]["missing"]] == ["w0_1", "w0_2"]


@pytest.mark.parametrize("partial", [False, True])
def test_short_boundary_variants_preserve_each_candidate_and_score(
    inputs: tuple[Path, Path, Path, Path], monkeypatch: pytest.MonkeyPatch, partial: bool
) -> None:
    transcript, audio, candidates_path, output = inputs
    words = (
        TranscriptWord("First", 0, 10_000, speaker=0),
        TranscriptWord("ending.", 10_000, 13_555, speaker=0),
        TranscriptWord("More.", 13_555, 16_195, speaker=0),
    )
    transcript.write_text(json.dumps({"words": [asdict(word) for word in words]}))
    clips = build_ranking_candidates(
        words, 120_000, (BoundaryProposal(0, 1), BoundaryProposal(0, 2))
    )
    candidates_path.write_text(
        json.dumps({"candidates": [asdict(clip.candidate) for clip in clips]})
    )
    argv = ["rank", str(transcript), str(audio), str(candidates_path), str(output)]
    if partial:
        argv.extend(["--batch-size", "1"])
    monkeypatch.setattr(sys, "argv", argv)

    class FakeRanker:
        def __init__(self, api_key: str) -> None:
            pass

        def rank(self, source: Any, batch: Any) -> GroqRankingResult:
            return GroqRankingResult(
                tuple(score(c, 40 if c.candidate_id == "w0_1" else 90) for c in batch), None
            )

    monkeypatch.setattr(cli, "GroqRanker", FakeRanker)
    assert cli.main() == (2 if partial else 0)
    result = json.loads(output.read_text())
    assert result["boundary_variants"] == [["w0_1", "w0_2"]]
    if partial:
        assert result["ranking"]["short"][0]["assessment"]["score"] == 40
        assert [item["candidate_id"] for item in result["ranking"]["missing"]] == ["w0_2"]
    else:
        assert [item["candidate"]["candidate_id"] for item in result["ranking"]["short"]] == [
            "w0_2",
            "w0_1",
        ]
        assert [item["assessment"]["score"] for item in result["ranking"]["short"]] == [90, 40]
