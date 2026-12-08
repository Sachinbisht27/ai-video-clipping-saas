"""Combine saved ranking files for one candidate list into a new file, without a provider."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from clipforge.candidates_cli import _TranscriptData
from clipforge.merge_candidates_cli import _shared, _UsageData
from clipforge.ranking_cli import (
    _assessed_report,
    _CandidatesData,
    _failed_report,
    _matched_candidates,
    _ranking_data,
    _score_scope,
)
from clipforge.services.openai_boundaries import ModelUsage
from clipforge.services.ranking import RankingAssessment, RankingError
from clipforge.services.ranking_merge import (
    RankingMergeError,
    SavedBatch,
    SavedRanking,
    merge_rankings,
)
from clipforge.services.ranking_variants import group_boundary_variants
from clipforge.services.transcription import TranscriptWord


class _AssessmentData(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore")

    candidate_id: str
    decision: Literal["suitable", "unsuitable", "uncertain"]
    score: int | None
    reason: str
    evidence_start_word_index: int | None
    evidence_end_word_index: int | None


class _AssessedData(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore")

    assessment: _AssessmentData


class _GroupsData(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore")

    short: list[_AssessedData]
    long: list[_AssessedData]
    unsuitable: list[_AssessedData]
    uncertain: list[_AssessedData]


class _BatchData(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore")

    index: int
    candidate_ids: list[str]
    status: Literal["processed", "partial", "failed"]
    usage: _UsageData | None = None
    # Files written before retries existed do not have this field.
    rate_limit_waits: int = 0
    error: str | None = None
    detail: str | None = None
    retry_after_seconds: float | None = None
    # Files written before invalid assessments were discarded do not have these fields.
    discarded_assessments: int = Field(default=0, ge=0)
    discard_reasons: list[str] = []


class _RankingFileData(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore")

    provider: str | None = None
    model: str | None = None
    audio_duration_ms: int
    total_batches: int
    batch_size: int
    batches: list[_BatchData]
    ranking: _GroupsData


def _saved_ranking(data: _RankingFileData) -> SavedRanking:
    groups = data.ranking
    return SavedRanking(
        total_batches=data.total_batches,
        batch_size=data.batch_size,
        batches=tuple(
            SavedBatch(
                index=batch.index,
                candidate_ids=tuple(batch.candidate_ids),
                status=batch.status,
                usage=None if batch.usage is None else ModelUsage(**batch.usage.model_dump()),
                rate_limit_waits=batch.rate_limit_waits,
                error=batch.error,
                detail=batch.detail,
                retry_after_seconds=batch.retry_after_seconds,
                discarded_assessments=batch.discarded_assessments,
                discard_reasons=tuple(batch.discard_reasons),
            )
            for batch in data.batches
        ),
        assessments=tuple(
            RankingAssessment(**item.assessment.model_dump())
            for group in (groups.short, groups.long, groups.unsuitable, groups.uncertain)
            for item in group
        ),
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Combine ranking files made from one candidate file into a new file. "
            "Runs locally; nothing is sent to a provider."
        )
    )
    parser.add_argument("transcript", type=Path, help="Source transcript JSON")
    parser.add_argument("candidates", type=Path, help="Candidate JSON the rankings were made from")
    parser.add_argument("output", type=Path, help="Path for a new merged ranking JSON file")
    parser.add_argument("rankings", type=Path, nargs="+", help="Ranking JSON files to combine")
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        print("Error: output must be a new file in an existing directory", file=sys.stderr)
        return 1
    try:
        transcript = _TranscriptData.model_validate_json(
            args.transcript.read_text(encoding="utf-8")
        )
        supplied = _CandidatesData.model_validate_json(args.candidates.read_text(encoding="utf-8"))
    except OSError, UnicodeError, ValidationError, ValueError:
        print("Error: could not read valid transcript and candidate files", file=sys.stderr)
        return 1
    words = tuple(TranscriptWord(**word.model_dump()) for word in transcript.words)
    loaded: list[_RankingFileData] = []
    for path in args.rankings:
        try:
            loaded.append(_RankingFileData.model_validate_json(path.read_text(encoding="utf-8")))
        except OSError, UnicodeError, ValidationError, ValueError:
            print(f"Error: {path.name} is not a readable ranking file", file=sys.stderr)
            return 1
    duration_ms = loaded[0].audio_duration_ms
    if any(run.audio_duration_ms != duration_ms for run in loaded):
        print("Error: rankings were made from different audio", file=sys.stderr)
        return 1
    try:
        candidates = _matched_candidates(words, duration_ms, supplied)
        merged = merge_rankings(
            words, duration_ms, candidates, [_saved_ranking(run) for run in loaded]
        )
    except RankingMergeError as exc:
        source = "" if exc.run is None else f"{args.rankings[exc.run].name}: "
        print(f"Error: {source}{exc}", file=sys.stderr)
        return 1
    except RankingError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    reports: list[dict[str, object]] = []
    for kept in merged.batches:
        report, result = kept.report, kept.result
        ids = list(report.candidate_ids)
        if result is None:
            reports.append(
                _failed_report(
                    report.index,
                    ids,
                    report.error or "not recorded",
                    report.detail,
                    report.retry_after_seconds,
                    report.rate_limit_waits,
                )
            )
        else:
            reports.append(
                _assessed_report(
                    report.index,
                    ids,
                    result,
                    report.usage,
                    report.rate_limit_waits,
                    report.discarded_assessments,
                    report.discard_reasons,
                )
            )
    ranking = merged.ranking
    ranked_batches = sum(kept.result is not None for kept in merged.batches)
    multiple_batches = ranked_batches > 1
    assessed = len(candidates) - len(ranking.missing)
    total_batches = loaded[0].total_batches
    try:
        descriptor = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as output:
                json.dump(
                    {
                        "provider": _shared([run.provider for run in loaded]),
                        "model": _shared([run.model for run in loaded]),
                        "audio_duration_ms": duration_ms,
                        "total_batches": total_batches,
                        "batch_size": loaded[0].batch_size,
                        "score_scope": _score_scope(assessed > 0, multiple_batches),
                        "merged_from": [path.name for path in args.rankings],
                        "remaining_batches": list(merged.remaining_batches),
                        "repeated_batches": list(merged.repeated_batches),
                        "batches": reports,
                        "boundary_variants": group_boundary_variants(candidates),
                        "ranking": _ranking_data(ranking, candidates, multiple_batches),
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
        print("Error: could not create the merged ranking file", file=sys.stderr)
        return 1
    print(
        f"Merged into {args.output} (files: {len(loaded)}; assessed candidates: "
        f"{assessed} of {len(candidates)}; batches ranked: {ranked_batches} of {total_batches}; "
        f"batches ranked more than once: {len(merged.repeated_batches)})"
    )
    if merged.remaining_batches:
        listed = ", ".join(str(index) for index in merged.remaining_batches)
        print(f"Batches not yet ranked: {listed}", file=sys.stderr)
    incomplete = [
        kept.report.index
        for kept in merged.batches
        if kept.result is not None and kept.result.missing
    ]
    if incomplete:
        listed = ", ".join(str(index) for index in incomplete)
        print(f"Batches with missing assessments: {listed}", file=sys.stderr)
    return 0 if ranking.responses_complete else 2


if __name__ == "__main__":
    raise SystemExit(main())
