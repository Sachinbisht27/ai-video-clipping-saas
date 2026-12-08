"""Combine saved ranking runs for one candidate list into one result.

No provider is contacted. Each batch was assessed in a single model call, so a
merge keeps one saved report per batch and never mixes assessments from two
calls for the same batch. Every assessment is checked against the source
transcript again. Scores from different batches stay uncalibrated.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from clipforge.services.openai_boundaries import ModelUsage
from clipforge.services.ranking import (
    RankingAssessment,
    RankingCandidate,
    RankingError,
    RankingResult,
    validate_rankings,
)
from clipforge.services.transcription import TranscriptWord


class RankingMergeError(ValueError):
    """Saved rankings cannot be combined safely.

    ``run`` is the position of the saved ranking at fault, when one is.
    """

    def __init__(self, message: str, run: int | None = None) -> None:
        super().__init__(message)
        self.run = run


@dataclass(frozen=True, slots=True)
class SavedBatch:
    """One batch report from a saved ranking."""

    index: int
    candidate_ids: tuple[str, ...]
    status: Literal["processed", "partial", "failed"]
    usage: ModelUsage | None = None
    rate_limit_waits: int = 0
    error: str | None = None
    detail: str | None = None
    retry_after_seconds: float | None = None
    discarded_assessments: int = 0
    discard_reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SavedRanking:
    """The parts of one saved ranking that a merge needs."""

    total_batches: int
    batch_size: int
    batches: tuple[SavedBatch, ...]
    assessments: tuple[RankingAssessment, ...]


@dataclass(frozen=True, slots=True)
class MergedBatch:
    """The report kept for one batch.

    ``run`` is the position of the saved ranking it came from. ``result`` holds
    the batch's own validated order and is None when the batch only failed.
    """

    report: SavedBatch
    run: int
    result: RankingResult | None


@dataclass(frozen=True, slots=True)
class MergedRankings:
    """A combined result.

    ``batches`` holds one report for each batch that any run tried.
    ``remaining_batches`` lists the batches with no assessed report, and
    ``repeated_batches`` those that more than one run assessed.
    """

    ranking: RankingResult
    batches: tuple[MergedBatch, ...]
    remaining_batches: tuple[int, ...]
    repeated_batches: tuple[int, ...]


def merge_rankings(
    words: Sequence[TranscriptWord],
    duration_ms: int,
    candidates: Sequence[RankingCandidate],
    runs: Sequence[SavedRanking],
) -> MergedRankings:
    """Merge rankings made from the same candidates with the same batch size.

    Every run must describe the same batches, and its assessments must belong
    to the batches it reports. When more than one run assessed a batch, the
    report with the most assessments is kept; a tie goes to the run given
    first. A batch that only failed keeps its first failed report.
    """
    saved = tuple(runs)
    if not saved:
        raise RankingMergeError("Provide at least one saved ranking")
    items = tuple(candidates)
    try:
        validate_rankings(words, duration_ms, items, ())
    except RankingError:
        raise RankingMergeError("Candidates do not match the source transcript") from None

    size = saved[0].batch_size
    if type(size) is not int or size < 1:
        raise RankingMergeError("Rankings do not describe the same batches", 0)
    expected = tuple(
        tuple(item.candidate_id for item in items[start : start + size])
        for start in range(0, len(items), size)
    )
    total = len(expected)

    # For each batch, the reports that produced assessments and those that failed.
    assessed: dict[int, list[MergedBatch]] = {}
    failed: dict[int, MergedBatch] = {}
    for position, run in enumerate(saved):
        if run.batch_size != size or run.total_batches != total:
            raise RankingMergeError("Rankings do not describe the same batches", position)
        by_id: dict[str, RankingAssessment] = {}
        for assessment in run.assessments:
            if assessment.candidate_id in by_id:
                raise RankingMergeError("Ranking does not match its batch reports", position)
            by_id[assessment.candidate_id] = assessment
        seen: set[int] = set()
        for report in run.batches:
            if (
                type(report.index) is not int
                or not 0 <= report.index < total
                or report.index in seen
                or tuple(report.candidate_ids) != expected[report.index]
            ):
                raise RankingMergeError("Rankings do not describe the same batches", position)
            seen.add(report.index)
            start = report.index * size
            batch = items[start : start + size]
            found = tuple(
                by_id.pop(item.candidate_id) for item in batch if item.candidate_id in by_id
            )
            if report.status == "failed":
                if found:
                    raise RankingMergeError("Ranking does not match its batch reports", position)
                failed.setdefault(report.index, MergedBatch(report, position, None))
                continue
            try:
                result = validate_rankings(words, duration_ms, batch, found)
            except RankingError:
                raise RankingMergeError("Ranking holds an invalid assessment", position) from None
            if report.status != ("processed" if result.responses_complete else "partial"):
                raise RankingMergeError("Ranking does not match its batch reports", position)
            assessed.setdefault(report.index, []).append(MergedBatch(report, position, result))
        if by_id:
            # An assessment that no reported batch of this run accounts for.
            raise RankingMergeError("Ranking does not match its batch reports", position)

    kept: list[MergedBatch] = []
    merged: list[RankingAssessment] = []
    for index in range(total):
        options = assessed.get(index)
        if options is None:
            if index in failed:
                kept.append(failed[index])
            continue
        # Fewest missing is most assessed. max() returns the first of equal
        # items, so a tie goes to the earlier run.
        best = max(options, key=lambda option: -len(_missing(option)))
        kept.append(best)
        merged.extend(_assessments(best))
    try:
        ranking = validate_rankings(words, duration_ms, items, merged)
    except RankingError:
        raise RankingMergeError("Rankings could not be combined") from None
    return MergedRankings(
        ranking=ranking,
        batches=tuple(kept),
        remaining_batches=tuple(index for index in range(total) if index not in assessed),
        repeated_batches=tuple(index for index in sorted(assessed) if len(assessed[index]) > 1),
    )


def _missing(batch: MergedBatch) -> tuple[RankingCandidate, ...]:
    return () if batch.result is None else batch.result.missing


def _assessments(batch: MergedBatch) -> tuple[RankingAssessment, ...]:
    result = batch.result
    if result is None:
        return ()
    groups = (result.short, result.long, result.unsuitable, result.uncertain)
    return tuple(item.assessment for group in groups for item in group)
