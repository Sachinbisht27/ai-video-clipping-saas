"""Merging uses synthetic transcripts and runs produced by the window orchestrator."""

from collections.abc import Sequence
from dataclasses import replace

import pytest

from clipforge.services.candidate_merge import CandidateMergeError, SavedRun, merge_runs
from clipforge.services.groq_boundaries import GroqBoundaryError
from clipforge.services.openai_boundaries import BoundaryResult
from clipforge.services.semantic_candidates import BoundaryProposal, SemanticCandidate
from clipforge.services.semantic_windowed import WindowedResult, analyze_windows
from clipforge.services.transcription import TranscriptWord

WORDS = tuple(
    TranscriptWord(f"word-{i}", i * 1000, (i + 1) * 1000, speaker=i % 2) for i in range(10)
)
DURATION_MS = 10_000
# The window settings in _run split the ten words into windows starting at words 0, 3 and 6.


class Proposer:
    """Return the proposals scripted for a window's first word, or fail there."""

    def __init__(self, responses: dict[int, tuple[BoundaryProposal, ...] | str]) -> None:
        self.responses = responses

    def propose(
        self,
        words: Sequence[TranscriptWord],
        *,
        first_word_index: int = 0,
        duration_mode: str = "both",
        input_format: str = "segments",
    ) -> BoundaryResult:
        result = self.responses.get(first_word_index, ())
        if isinstance(result, str):
            raise GroqBoundaryError(result)
        return BoundaryResult(result, None)


def _run(
    responses: dict[int, tuple[BoundaryProposal, ...] | str],
    *,
    start_window: int = 0,
    max_windows: int | None = None,
) -> SavedRun:
    result: WindowedResult = analyze_windows(
        WORDS,
        DURATION_MS,
        Proposer(responses),
        start_window=start_window,
        max_windows=max_windows,
        window_ms=6000,
        overlap_ms=3000,
        max_words=100,
    )
    return SavedRun(result.total_windows, result.windows, result.candidates)


def _ranges(candidates: Sequence[SemanticCandidate]) -> list[tuple[int, int]]:
    return [(c.start_word_index, c.end_word_index) for c in candidates]


def test_separate_runs_merge_into_one_complete_sorted_result() -> None:
    first = _run({0: (BoundaryProposal(0, 2),)}, max_windows=1)
    rest = _run({3: (BoundaryProposal(4, 6),), 6: (BoundaryProposal(7, 9),)}, start_window=1)
    merged = merge_runs(WORDS, DURATION_MS, [rest, first])
    assert _ranges(merged.result.candidates) == [(0, 2), (4, 6), (7, 9)]
    assert [w.index for w in merged.result.windows] == [0, 1, 2]
    assert merged.result.total_windows == 3
    assert merged.result.next_window_index is None
    assert merged.result.processing_complete
    assert merged.remaining_windows == ()
    assert merged.duplicate_candidates == 0


def test_exact_repeats_are_removed_and_near_repeats_are_kept() -> None:
    first = _run({0: (BoundaryProposal(3, 5),)})
    again = _run({3: (BoundaryProposal(3, 5), BoundaryProposal(3, 6))})
    merged = merge_runs(WORDS, DURATION_MS, [first, again])
    assert _ranges(merged.result.candidates) == [(3, 5), (3, 6)]
    assert merged.duplicate_candidates == 1


def test_unprocessed_windows_are_listed_and_resume_starts_at_the_first() -> None:
    first = _run({}, max_windows=1)
    last = _run({}, start_window=2)
    merged = merge_runs(WORDS, DURATION_MS, [first, last])
    assert merged.remaining_windows == (1,)
    assert merged.result.next_window_index == 1
    assert not merged.result.processing_complete
    assert [w.index for w in merged.result.windows] == [0, 2]


def test_window_that_failed_once_counts_as_processed_after_a_later_run() -> None:
    failed = _run({3: "Model provider rejected the request (HTTP 429)"})
    assert [w.status for w in failed.windows] == ["processed", "failed"]
    retry = _run({3: (BoundaryProposal(3, 5),)}, start_window=1)
    merged = merge_runs(WORDS, DURATION_MS, [failed, retry])
    assert merged.remaining_windows == ()
    assert [w.status for w in merged.result.windows] == ["processed"] * 3
    assert _ranges(merged.result.candidates) == [(3, 5)]


def test_window_that_only_failed_stays_remaining() -> None:
    failed = _run({3: "Model provider rejected the request (HTTP 429)"})
    merged = merge_runs(WORDS, DURATION_MS, [failed])
    assert merged.remaining_windows == (1, 2)
    assert merged.result.next_window_index == 1
    assert all(w.status == "processed" for w in merged.result.windows)


def test_first_processed_report_for_a_window_is_kept() -> None:
    one = _run({0: (BoundaryProposal(0, 2),)}, max_windows=1)
    two = _run({0: (BoundaryProposal(0, 1), BoundaryProposal(1, 2))}, max_windows=1)
    merged = merge_runs(WORDS, DURATION_MS, [one, two])
    assert merged.result.windows[0].accepted == 1
    assert len(merged.result.candidates) == 3


def test_candidates_are_rebuilt_from_the_supplied_transcript() -> None:
    run = _run({0: (BoundaryProposal(0, 2),)})
    corrected = tuple(replace(word, speaker=0, original_speaker=word.speaker) for word in WORDS)
    merged = merge_runs(corrected, DURATION_MS, [run])
    assert merged.result.candidates[0].words == corrected[0:3]


def test_duration_status_follows_the_requested_targets() -> None:
    run = _run({0: (BoundaryProposal(0, 2),)})
    merged = merge_runs(WORDS, DURATION_MS, [run], target_min_ms=1000, target_max_ms=5000)
    assert merged.result.candidates[0].duration_status == "within_target"
    default = merge_runs(WORDS, DURATION_MS, [run])
    assert default.result.candidates[0].duration_status == "shorter_than_target"


def test_empty_transcript_merges_to_a_complete_empty_result() -> None:
    empty = analyze_windows((), 1000, Proposer({}))
    merged = merge_runs((), 1000, [SavedRun(empty.total_windows, empty.windows, empty.candidates)])
    assert merged.result.candidates == ()
    assert merged.result.processing_complete


def test_no_runs_is_rejected() -> None:
    with pytest.raises(CandidateMergeError, match="at least one"):
        merge_runs(WORDS, DURATION_MS, [])


def test_runs_with_different_window_counts_are_rejected() -> None:
    run = _run({})
    other = replace(run, total_windows=run.total_windows + 1)
    with pytest.raises(CandidateMergeError, match="same windows"):
        merge_runs(WORDS, DURATION_MS, [run, other])


def test_runs_whose_windows_cover_different_words_are_rejected() -> None:
    run = _run({})
    shifted_window = replace(run.windows[1].window, start_word_index=4)
    other = replace(run, windows=(replace(run.windows[1], window=shifted_window),))
    with pytest.raises(CandidateMergeError, match="same windows"):
        merge_runs(WORDS, DURATION_MS, [run, other])


@pytest.mark.parametrize(
    "change",
    [
        {"index": 3},
        {"index": -1},
    ],
)
def test_window_index_outside_the_run_is_rejected(change: dict[str, int]) -> None:
    run = _run({})
    other = replace(run, windows=(replace(run.windows[0], **change),))  # type: ignore[arg-type]
    with pytest.raises(CandidateMergeError, match="same windows"):
        merge_runs(WORDS, DURATION_MS, [other])


def test_window_beyond_the_transcript_is_rejected() -> None:
    run = _run({})
    with pytest.raises(CandidateMergeError, match="same windows"):
        merge_runs(WORDS[:5], 5000, [run])


@pytest.mark.parametrize("field", ["start_ms", "end_ms"])
def test_candidate_with_different_timing_is_rejected(field: str) -> None:
    run = _run({0: (BoundaryProposal(0, 2),)})
    moved = replace(run.candidates[0], **{field: getattr(run.candidates[0], field) + 1})
    with pytest.raises(CandidateMergeError, match="do not match"):
        merge_runs(WORDS, DURATION_MS, [replace(run, candidates=(moved,))])


def test_candidate_with_different_words_is_rejected_without_revealing_them() -> None:
    run = _run({0: (BoundaryProposal(0, 2),)})
    private = "private-transcript-phrase"
    changed_words = (
        replace(run.candidates[0].words[0], text=private),
        *run.candidates[0].words[1:],
    )
    changed = replace(run.candidates[0], words=changed_words)
    with pytest.raises(CandidateMergeError) as exc:
        merge_runs(WORDS, DURATION_MS, [replace(run, candidates=(changed,))])
    assert str(exc.value) == "Candidates do not match the source transcript"
    assert private not in str(exc.value)


def test_candidate_outside_the_transcript_is_rejected() -> None:
    run = _run({6: (BoundaryProposal(7, 9),)})
    with pytest.raises(CandidateMergeError):
        merge_runs(WORDS[:8], 8000, [replace(run, windows=())])


def test_invalid_transcript_or_targets_are_rejected() -> None:
    run = _run({})
    with pytest.raises(CandidateMergeError, match="Invalid source transcript"):
        merge_runs(WORDS, 5000, [run])
    with pytest.raises(CandidateMergeError, match="Invalid source transcript"):
        merge_runs(WORDS, DURATION_MS, [run], target_min_ms=0)
