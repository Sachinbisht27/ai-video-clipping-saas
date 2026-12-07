"""Combine saved windowed runs into one deduplicated set of candidates.

No provider is contacted. Every candidate is rebuilt from its word indices and
checked against the source transcript before it is kept. A merge does not judge
the candidates; it only removes exact repeats and reports window coverage.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from clipforge.services.semantic_candidates import (
    BoundaryProposal,
    SemanticCandidate,
    SemanticCandidateError,
    validate_proposals,
)
from clipforge.services.semantic_windowed import WindowedResult, WindowReport
from clipforge.services.transcription import TranscriptWord


class CandidateMergeError(ValueError):
    """Saved runs cannot be combined safely."""


@dataclass(frozen=True, slots=True)
class SavedRun:
    """The parts of one saved windowed run that a merge needs."""

    total_windows: int
    windows: tuple[WindowReport, ...]
    candidates: tuple[SemanticCandidate, ...]


@dataclass(frozen=True, slots=True)
class MergedRuns:
    """A combined result.

    ``result.windows`` holds one report for each window that any run processed.
    ``remaining_windows`` lists the windows that no run processed, and
    ``duplicate_candidates`` counts the repeated word ranges that were dropped.
    """

    result: WindowedResult
    duplicate_candidates: int
    remaining_windows: tuple[int, ...]


def merge_runs(
    words: Sequence[TranscriptWord],
    duration_ms: int,
    runs: Sequence[SavedRun],
    *,
    target_min_ms: int = 20_000,
    target_max_ms: int = 180_000,
) -> MergedRuns:
    """Merge runs made from the same transcript with the same window settings.

    Runs must agree on the number of windows and on the word range of every
    window they report. A window counts as processed when any run processed
    it; its first processed report, in the order the runs are given, is kept.
    Candidates with the same word range are kept once. Near-identical ranges
    are different candidates and all remain.
    """
    saved = tuple(runs)
    if not saved:
        raise CandidateMergeError("Provide at least one saved run")
    items = tuple(words)
    try:
        validate_proposals(
            items, duration_ms, (), target_min_ms=target_min_ms, target_max_ms=target_max_ms
        )
    except SemanticCandidateError:
        raise CandidateMergeError("Invalid source transcript or length settings") from None

    total = saved[0].total_windows
    processed: dict[int, WindowReport] = {}
    spans: dict[int, tuple[int, int]] = {}
    supplied: list[SemanticCandidate] = []
    for run in saved:
        if run.total_windows != total or total < 0:
            raise CandidateMergeError("Runs do not describe the same windows")
        for report in run.windows:
            span = (report.window.start_word_index, report.window.end_word_index)
            if (
                not 0 <= report.index < total
                or not 0 <= span[0] < span[1] <= len(items)
                or spans.setdefault(report.index, span) != span
            ):
                raise CandidateMergeError("Runs do not describe the same windows")
            if report.status == "processed":
                processed.setdefault(report.index, report)
        supplied.extend(run.candidates)

    identities = tuple(
        dict.fromkeys((item.start_word_index, item.end_word_index) for item in supplied)
    )
    try:
        canonical = validate_proposals(
            items,
            duration_ms,
            tuple(BoundaryProposal(start, end) for start, end in identities),
            target_min_ms=target_min_ms,
            target_max_ms=target_max_ms,
        )
    except SemanticCandidateError:
        raise CandidateMergeError("Candidates do not match the source transcript") from None
    by_identity = dict(zip(identities, canonical, strict=True))
    for item in supplied:
        source = by_identity[(item.start_word_index, item.end_word_index)]
        # Speaker labels may have been corrected since the run; timing may not change.
        if (item.start_ms, item.end_ms) != (source.start_ms, source.end_ms) or [
            (word.text, word.start_ms, word.end_ms) for word in item.words
        ] != [(word.text, word.start_ms, word.end_ms) for word in source.words]:
            raise CandidateMergeError("Candidates do not match the source transcript")

    remaining = tuple(index for index in range(total) if index not in processed)
    return MergedRuns(
        result=WindowedResult(
            candidates=tuple(sorted(canonical, key=lambda c: (c.start_ms, c.end_ms))),
            windows=tuple(processed[index] for index in sorted(processed)),
            total_windows=total,
            next_window_index=remaining[0] if remaining else None,
            processing_complete=not remaining,
        ),
        duplicate_candidates=len(supplied) - len(identities),
        remaining_windows=remaining,
    )
