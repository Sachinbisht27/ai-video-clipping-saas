"""Process transcript windows without hiding incomplete work or invalid proposals."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from clipforge.services.groq_boundaries import GroqBoundaryError, GroqRateLimitError
from clipforge.services.openai_boundaries import BoundaryResult, ModelUsage
from clipforge.services.semantic_candidates import (
    SemanticCandidate,
    SemanticCandidateError,
    validate_proposals,
)
from clipforge.services.transcript_windows import TranscriptWindow, make_windows
from clipforge.services.transcription import TranscriptWord


class WindowedProposer(Protocol):
    def propose(
        self,
        words: Sequence[TranscriptWord],
        *,
        first_word_index: int = 0,
        duration_mode: Literal["both", "short", "long"] = "both",
        input_format: Literal["words", "segments"] = "segments",
    ) -> BoundaryResult: ...


@dataclass(frozen=True, slots=True)
class WindowReport:
    """One attempted window.

    ``rate_limit_waits`` counts the pauses taken before the final attempt.
    ``retry_after_seconds`` is the provider's last hint for a window that
    still failed on a rate limit, when it sent one.
    """

    index: int
    window: TranscriptWindow
    status: Literal["processed", "failed"]
    accepted: int
    duplicates: int
    rejected: int
    usage: ModelUsage | None
    error: str | None
    rate_limit_waits: int = 0
    retry_after_seconds: float | None = None


@dataclass(frozen=True, slots=True)
class WindowedResult:
    """Candidates and reports for the windows one run attempted.

    ``next_window_index`` is the first window this run did not process, or
    ``None`` when it reached the last one. ``processing_complete`` means the
    run processed every window from its starting window through the last; it
    says nothing about windows before the starting window.
    """

    candidates: tuple[SemanticCandidate, ...]
    windows: tuple[WindowReport, ...]
    total_windows: int
    next_window_index: int | None
    processing_complete: bool


_FAILURE_REASONS = {
    "Model provider rejected the request (HTTP 429)": "provider rate limit reached",
    "Model provider rejected the request (HTTP 413)": "provider rejected request size",
    "Transcript is too large for one model request": "window exceeds request size limit",
    "The model returned invalid boundary data": "provider returned invalid word indices",
    "The model response was incomplete or invalid": "provider returned an incomplete response",
    "The model refused the request": "provider refused this section",
    "Model could not return structured boundaries": (
        "provider could not return structured boundaries"
    ),
}
# Used when the provider gives no hint. A hint longer than the cap usually
# means a daily quota, so the run stops and reports it instead of waiting.
_BACKOFF_SECONDS = (5.0, 10.0, 20.0, 40.0, 60.0)
_MAX_RATE_LIMIT_WAIT_SECONDS = 120.0


def _rate_limit_delay(hint: float | None, waits: int) -> float | None:
    """Return the pause before the next attempt, or None when it is too long."""
    if hint is None:
        return _BACKOFF_SECONDS[min(waits, len(_BACKOFF_SECONDS) - 1)]
    if hint > _MAX_RATE_LIMIT_WAIT_SECONDS:
        return None
    return max(hint, 1.0)


def analyze_windows(
    words: Sequence[TranscriptWord],
    duration_ms: int,
    proposer: WindowedProposer,
    *,
    duration_mode: Literal["both", "short", "long"] = "both",
    start_window: int = 0,
    max_windows: int | None = None,
    window_ms: int = 360_000,
    overlap_ms: int = 180_000,
    max_words: int = 900,
    rate_limit_retries: int = 0,
    sleep: Callable[[float], None] = time.sleep,
) -> WindowedResult:
    """Process selected windows and stop at the first window that fails.

    A rate-limited window is retried up to ``rate_limit_retries`` times after
    pausing with ``sleep``; no other failure is retried. Every proposal is
    validated against the complete source transcript. Rejected proposals are
    counted in the window's report and do not stop the run or mark the window
    for another attempt. Exact word-index pairs are deduplicated, while other
    boundary variants remain available. Completion refers to request
    processing, not quality or a guarantee that every possible long thought
    fit in a single window. Results from separate runs are combined with
    ``merge_runs``.
    """
    if (
        type(start_window) is not int
        or start_window < 0
        or (max_windows is not None and (type(max_windows) is not int or max_windows <= 0))
        or duration_mode not in {"both", "short", "long"}
        or type(rate_limit_retries) is not int
        or rate_limit_retries < 0
    ):
        raise ValueError("Invalid window selection settings")
    items = tuple(words)
    validate_proposals(items, duration_ms, ())
    windows = make_windows(items, window_ms=window_ms, overlap_ms=overlap_ms, max_words=max_words)
    if start_window > len(windows) or (windows and start_window == len(windows)):
        raise ValueError("Starting window is beyond the transcript")
    stop = len(windows) if max_windows is None else min(len(windows), start_window + max_windows)
    selected: list[SemanticCandidate] = []
    seen: set[tuple[int, int]] = set()
    reports: list[WindowReport] = []
    next_window = stop
    for index in range(start_window, stop):
        window = windows[index]
        waits = 0
        result: BoundaryResult | None = None
        while result is None:
            try:
                result = proposer.propose(
                    items[window.start_word_index : window.end_word_index],
                    first_word_index=window.start_word_index,
                    duration_mode=duration_mode,
                    input_format="segments",
                )
            except GroqRateLimitError as exc:
                hint = exc.retry_after_seconds
                delay = _rate_limit_delay(hint, waits)
                if waits >= rate_limit_retries or delay is None:
                    reports.append(
                        WindowReport(
                            index,
                            window,
                            "failed",
                            0,
                            0,
                            0,
                            None,
                            _FAILURE_REASONS[str(exc)],
                            rate_limit_waits=waits,
                            retry_after_seconds=hint,
                        )
                    )
                    break
                sleep(delay)
                waits += 1
            except GroqBoundaryError as exc:
                reason = _FAILURE_REASONS.get(str(exc), "provider request or response failed")
                reports.append(WindowReport(index, window, "failed", 0, 0, 0, None, reason))
                break
        if result is None:
            next_window = index
            break
        accepted = 0
        duplicates = result.duplicate_proposals
        rejected = result.rejected_proposals
        for proposal in result.proposals:
            if not (
                type(proposal.start_word_index) is int
                and type(proposal.end_word_index) is int
                and window.start_word_index <= proposal.start_word_index
                and proposal.start_word_index <= proposal.end_word_index < window.end_word_index
            ):
                rejected += 1
                continue
            try:
                candidate = validate_proposals(
                    items,
                    duration_ms,
                    (proposal,),
                    target_min_ms=60_000 if duration_mode == "long" else 20_000,
                    target_max_ms=60_000 if duration_mode == "short" else 180_000,
                )[0]
            except SemanticCandidateError:
                rejected += 1
                continue
            identity = (candidate.start_word_index, candidate.end_word_index)
            if identity in seen:
                duplicates += 1
            else:
                selected.append(candidate)
                seen.add(identity)
                accepted += 1
        reports.append(
            WindowReport(
                index,
                window,
                "processed",
                accepted,
                duplicates,
                rejected,
                result.usage,
                None,
                rate_limit_waits=waits,
            )
        )
    next_index = next_window if next_window < len(windows) else None
    return WindowedResult(
        candidates=tuple(sorted(selected, key=lambda c: (c.start_ms, c.end_ms))),
        windows=tuple(reports),
        total_windows=len(windows),
        next_window_index=next_index,
        processing_complete=next_index is None,
    )
