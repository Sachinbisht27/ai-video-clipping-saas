"""Rank saved transcript candidates using an explicitly requested Groq call."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError
from pydantic_settings import SettingsError

from clipforge.candidates_cli import _TranscriptData, _WordData
from clipforge.semantic_candidates_cli import _DEFAULT_RATE_LIMIT_RETRIES, Settings, _wait
from clipforge.services.groq_ranking import (
    GroqRanker,
    GroqRankingError,
    GroqRankingRateLimitError,
)
from clipforge.services.openai_boundaries import ModelUsage
from clipforge.services.provider_errors import KEY_FAILURES, key_hint
from clipforge.services.ranking import (
    RankingAssessment,
    RankingCandidate,
    RankingError,
    RankingResult,
    build_ranking_candidates,
    screen_assessments,
    validate_rankings,
)
from clipforge.services.ranking_variants import group_boundary_variants
from clipforge.services.rate_limits import rate_limit_delay
from clipforge.services.semantic_candidates import BoundaryProposal
from clipforge.services.transcription import InvalidAudioError, TranscriptWord, _wav_duration

# The only reasons written for a discarded assessment; none repeats model output.
_ASSESSMENT_ERROR_DETAILS = frozenset(
    {
        "Invalid, duplicate, or unknown model assessment",
        "Invalid model score",
        "Only suitable candidates may have a score",
        "Model evidence is required for this decision",
        "Model evidence is outside the candidate",
    }
)
_RATE_LIMIT_REASON = "provider rate limit reached"
_PROVIDER_FAILURES = {
    "Model provider rejected the request (HTTP 429)": _RATE_LIMIT_REASON,
    "Model provider rejected the request (HTTP 413)": "provider rejected request size",
    "Candidates are too large for one ranking request": "candidates exceed the request size limit",
    "Model could not return structured rankings": "provider could not return structured rankings",
    **KEY_FAILURES,
}


class _CandidateData(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore")

    start_word_index: int
    end_word_index: int
    start_ms: int
    end_ms: int
    words: list[_WordData]


class _CandidatesData(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore")

    candidates: list[_CandidateData]


def _matched_candidates(
    words: Sequence[TranscriptWord], duration_ms: int, supplied: _CandidatesData
) -> tuple[RankingCandidate, ...]:
    """Rebuild the candidates from the transcript and reject a file that differs."""
    proposals = tuple(
        BoundaryProposal(item.start_word_index, item.end_word_index) for item in supplied.candidates
    )
    candidates = build_ranking_candidates(words, duration_ms, proposals)
    for item, canonical in zip(supplied.candidates, candidates, strict=True):
        clip = canonical.candidate
        supplied_words = tuple((word.text, word.start_ms, word.end_ms) for word in item.words)
        expected_words = tuple((word.text, word.start_ms, word.end_ms) for word in clip.words)
        if (item.start_ms, item.end_ms) != (clip.start_ms, clip.end_ms) or (
            supplied_words != expected_words
        ):
            raise RankingError("Candidates do not match the source transcript")
    return candidates


def _failed_report(
    index: int,
    candidate_ids: list[str],
    reason: str,
    detail: str | None,
    hint: float | None,
    waits: int,
) -> dict[str, object]:
    report: dict[str, object] = {
        "index": index,
        "candidate_ids": candidate_ids,
        "status": "failed",
        "error": reason,
    }
    if detail is not None:
        report["detail"] = detail
    if reason == _RATE_LIMIT_REASON:
        report["retry_after_seconds"] = hint
    report["rate_limit_waits"] = waits
    return report


def _assessed_report(
    index: int,
    candidate_ids: list[str],
    check: RankingResult,
    usage: ModelUsage | None,
    waits: int,
    discarded: int = 0,
    discard_reasons: Sequence[str] = (),
) -> dict[str, object]:
    """Describe an answered batch, with how many assessments were dropped and why."""
    reasons = {
        reason if reason in _ASSESSMENT_ERROR_DETAILS else "Assessment validation failed"
        for reason in discard_reasons
    }
    return {
        "index": index,
        "candidate_ids": candidate_ids,
        "status": "processed" if check.responses_complete else "partial",
        "short_order": [item.candidate.candidate_id for item in check.short],
        "long_order": [item.candidate.candidate_id for item in check.long],
        "missing_ids": [candidate.candidate_id for candidate in check.missing],
        "discarded_assessments": discarded,
        "discard_reasons": sorted(reasons),
        "usage": None if usage is None else asdict(usage),
        "rate_limit_waits": waits,
    }


def _ranking_data(
    ranking: RankingResult, candidates: Sequence[RankingCandidate], multiple_batches: bool
) -> dict[str, Any]:
    data = asdict(ranking)
    if multiple_batches:
        # Independent model calls do not provide calibrated scores. Keep aggregate
        # entries in source input order; each report retains its own ranked order.
        source_order = {candidate.candidate_id: i for i, candidate in enumerate(candidates)}
        for group in ("short", "long"):
            data[group] = sorted(
                data[group],
                key=lambda item: source_order[item["candidate"]["candidate_id"]],
            )
    return data


def _score_scope(assessed: bool, multiple_batches: bool) -> str | None:
    if not assessed:
        return None
    return "uncalibrated_batches" if multiple_batches else "single_batch"


def _batch_options(parser: argparse.ArgumentParser) -> None:
    """Add the batch and rate-limit options; the workflow command offers the same ones."""
    parser.add_argument("--batch-size", type=int, default=4, help="Candidates per request (1–8)")
    parser.add_argument("--start-batch", type=int, default=0, help="First batch index")
    parser.add_argument("--max-batches", type=int, default=1, help="Maximum batches in this run")
    parser.add_argument(
        "--rate-limit-retries",
        type=int,
        default=_DEFAULT_RATE_LIMIT_RETRIES,
        help=(
            "Times to wait and retry a rate-limited batch "
            f"(default: {_DEFAULT_RATE_LIMIT_RETRIES}; 0 stops at once)"
        ),
    )


def _valid_batch_options(args: argparse.Namespace) -> bool:
    return bool(
        1 <= args.batch_size <= 8
        and args.start_batch >= 0
        and args.max_batches > 0
        and args.rate_limit_retries >= 0
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Experimentally rank candidate transcripts using Groq. "
            "Transcript text is sent to Groq and may use API credits."
        )
    )
    parser.add_argument("transcript", type=Path, help="Source transcript JSON")
    parser.add_argument("audio", type=Path, help="WAV used to produce the transcript")
    parser.add_argument("candidates", type=Path, help="Candidate JSON for this transcript")
    parser.add_argument("output", type=Path, help="Path for a new private ranking JSON file")
    _batch_options(parser)
    args = parser.parse_args()
    if not _valid_batch_options(args):
        print("Error: invalid batch settings", file=sys.stderr)
        return 1
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        print("Error: output must be a new file in an existing directory", file=sys.stderr)
        return 1
    try:
        if args.audio.suffix.lower() != ".wav" or not args.audio.is_file():
            raise InvalidAudioError("Choose the WAV used for transcription")
        frames, rate = _wav_duration(args.audio)
        duration_ms = frames * 1000 // rate
        transcript = _TranscriptData.model_validate_json(
            args.transcript.read_text(encoding="utf-8")
        )
        words = tuple(TranscriptWord(**word.model_dump()) for word in transcript.words)
        supplied = _CandidatesData.model_validate_json(args.candidates.read_text(encoding="utf-8"))
        candidates = _matched_candidates(words, duration_ms, supplied)
        boundary_variants = group_boundary_variants(candidates)
        total_batches = (len(candidates) + args.batch_size - 1) // args.batch_size
        if args.start_batch > total_batches or (candidates and args.start_batch == total_batches):
            raise RankingError("Starting batch is beyond the candidates")
    except InvalidAudioError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except RankingError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except OSError, UnicodeError, ValidationError, ValueError:
        print("Error: could not read valid transcript and candidate files", file=sys.stderr)
        return 1

    assessments: list[RankingAssessment] = []
    reports: list[dict[str, object]] = []
    discarded_total = 0
    failed_batch: tuple[int, str, float | None] | None = None
    if candidates:
        try:
            key = Settings().groq_api_key.get_secret_value()
        except ValidationError, SettingsError, OSError, UnicodeError:
            print("Error: could not load ranking settings", file=sys.stderr)
            return 1
        if not key.strip():
            print("Error: set GROQ_API_KEY before ranking", file=sys.stderr)
            return 1
        ranker = GroqRanker(key)
        stop = min(total_batches, args.start_batch + args.max_batches)
        for index in range(args.start_batch, stop):
            batch = candidates[index * args.batch_size : (index + 1) * args.batch_size]
            candidate_ids = [candidate.candidate_id for candidate in batch]
            # A rate-limited batch is tried again after a pause; nothing else is.
            waits = 0
            while True:
                reason: str | None = None
                detail: str | None = None
                hint: float | None = None
                try:
                    response = ranker.rank(words, batch)
                    # One unusable assessment costs its own candidate, not the batch.
                    screened = screen_assessments(words, duration_ms, batch, response.assessments)
                    check = validate_rankings(words, duration_ms, batch, screened.accepted)
                except GroqRankingRateLimitError as exc:
                    hint = exc.retry_after_seconds
                    delay = rate_limit_delay(hint, waits)
                    if waits < args.rate_limit_retries and delay is not None:
                        _wait(delay)
                        waits += 1
                        continue
                    reason = _RATE_LIMIT_REASON
                except GroqRankingError as exc:
                    reason = _PROVIDER_FAILURES.get(str(exc), "provider request or response failed")
                except RankingError:
                    # Screening leaves nothing for this check to reject, so this is unexpected.
                    reason = "invalid assessment"
                    detail = "Assessment validation failed"
                break
            if reason is not None:
                reports.append(_failed_report(index, candidate_ids, reason, detail, hint, waits))
                failed_batch = (index, reason, hint)
                break
            assessments.extend(screened.accepted)
            discarded_total += len(screened.discarded)
            reports.append(
                _assessed_report(
                    index,
                    candidate_ids,
                    check,
                    response.usage,
                    waits,
                    len(screened.discarded),
                    screened.discarded,
                )
            )
    ranking = validate_rankings(words, duration_ms, candidates, assessments)
    multiple_batches = sum(report["status"] != "failed" for report in reports) > 1
    ranking_data = _ranking_data(ranking, candidates, multiple_batches)
    try:
        descriptor = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as output:
                json.dump(
                    {
                        "provider": "groq" if candidates else None,
                        "model": "openai/gpt-oss-120b" if candidates else None,
                        "audio_duration_ms": duration_ms,
                        "total_batches": total_batches,
                        "batch_size": args.batch_size,
                        "score_scope": _score_scope(bool(assessments), multiple_batches),
                        "batches": reports,
                        "boundary_variants": boundary_variants,
                        "ranking": ranking_data,
                    },
                    output,
                    ensure_ascii=False,
                    indent=2,
                )
                output.write("\n")
        except BaseException:
            args.output.unlink(missing_ok=True)
            raise
    except OSError:
        print("Error: could not create the ranking file", file=sys.stderr)
        return 1
    print(f"Ranked {len(assessments)} of {len(candidates)} candidates in {args.output}")
    if discarded_total:
        print(
            f"Invalid assessments discarded: {discarded_total}; valid ones were kept",
            file=sys.stderr,
        )
    if failed_batch is not None:
        failed_index, failed_reason, wait_hint = failed_batch
        message = f"Batch {failed_index} failed: {failed_reason}"
        message += key_hint(failed_reason, "GROQ_API_KEY")
        if wait_hint is not None:
            message += f" (provider asked to wait {wait_hint:.0f}s)"
        if failed_reason == _RATE_LIMIT_REASON:
            message += f"; continue with --start-batch {failed_index} and a new output file"
        print(message, file=sys.stderr)
    if not ranking.responses_complete:
        print("Some candidates have not been assessed; inspect output", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
