"""Merging rankings uses a synthetic transcript and hand-built saved runs."""

from collections.abc import Mapping, Sequence
from dataclasses import replace

import pytest

from clipforge.services.ranking import (
    AssessedCandidate,
    RankingAssessment,
    build_ranking_candidates,
)
from clipforge.services.ranking_merge import (
    MergedRankings,
    RankingMergeError,
    SavedBatch,
    SavedRanking,
    merge_rankings,
)
from clipforge.services.semantic_candidates import BoundaryProposal
from clipforge.services.transcription import TranscriptWord

WORDS = tuple(
    TranscriptWord(f"word-{i}", i * 10_000, (i + 1) * 10_000, speaker=i % 2) for i in range(8)
)
DURATION_MS = 80_000
CANDIDATES = build_ranking_candidates(
    WORDS,
    DURATION_MS,
    tuple(BoundaryProposal(*span) for span in ((0, 0), (1, 1), (2, 2), (3, 3), (0, 7))),
)
# With two candidates per batch: four short clips in batches 0 and 1, one long clip in batch 2.
BATCHES = (("w0_0", "w1_1"), ("w2_2", "w3_3"), ("w0_7",))


def _assess(candidate_id: str, score: int = 70) -> RankingAssessment:
    start = int(candidate_id[1:].split("_")[0])
    return RankingAssessment(candidate_id, "suitable", score, "A clear point", start, start)


def _run(
    outcomes: Mapping[int, str | tuple[str, ...]],
    scores: Mapping[str, int] | None = None,
) -> SavedRanking:
    """A saved run. Each batch is "ok", "failed", or the IDs the model answered for."""
    batches: list[SavedBatch] = []
    assessments: list[RankingAssessment] = []
    for index, outcome in outcomes.items():
        ids = BATCHES[index]
        if outcome == "failed":
            batches.append(SavedBatch(index, ids, "failed", error="provider rate limit reached"))
            continue
        answered = ids if outcome == "ok" else outcome
        assessments.extend(_assess(i, (scores or {}).get(i, 70)) for i in answered)
        batches.append(SavedBatch(index, ids, "processed" if answered == ids else "partial"))
    return SavedRanking(len(BATCHES), 2, tuple(batches), tuple(assessments))


def _merge(*runs: SavedRanking) -> MergedRankings:
    return merge_rankings(WORDS, DURATION_MS, CANDIDATES, runs)


def _ids(items: Sequence[AssessedCandidate]) -> list[str]:
    return [item.candidate.candidate_id for item in items]


def test_separate_runs_merge_into_one_complete_ranking() -> None:
    merged = _merge(_run({0: "ok"}), _run({1: "ok", 2: "ok"}))
    assert merged.ranking.responses_complete
    assert sorted(_ids(merged.ranking.short)) == ["w0_0", "w1_1", "w2_2", "w3_3"]
    assert _ids(merged.ranking.long) == ["w0_7"]
    assert [(kept.report.index, kept.run) for kept in merged.batches] == [(0, 0), (1, 1), (2, 1)]
    assert merged.remaining_batches == ()
    assert merged.repeated_batches == ()


def test_order_of_the_runs_does_not_change_which_batches_are_covered() -> None:
    merged = _merge(_run({2: "ok"}), _run({0: "ok", 1: "ok"}))
    assert merged.ranking.responses_complete
    assert [(kept.report.index, kept.run) for kept in merged.batches] == [(0, 1), (1, 1), (2, 0)]


def test_unranked_batches_are_listed_and_their_candidates_stay_missing() -> None:
    merged = _merge(_run({0: "ok"}))
    assert merged.remaining_batches == (1, 2)
    assert not merged.ranking.responses_complete
    assert [item.candidate_id for item in merged.ranking.missing] == ["w2_2", "w3_3", "w0_7"]


def test_batch_that_failed_once_counts_after_a_later_run_ranks_it() -> None:
    merged = _merge(_run({0: "ok", 1: "failed"}), _run({1: "ok", 2: "ok"}))
    assert merged.ranking.responses_complete
    assert merged.remaining_batches == ()
    assert merged.repeated_batches == ()
    assert [(kept.report.status, kept.run) for kept in merged.batches] == [
        ("processed", 0),
        ("processed", 1),
        ("processed", 1),
    ]


def test_batch_that_only_failed_stays_remaining_and_keeps_its_first_report() -> None:
    first = _run({0: "ok", 1: "failed"})
    second = replace(
        _run({1: "failed"}),
        batches=(SavedBatch(1, BATCHES[1], "failed", error="provider rejected request size"),),
    )
    merged = _merge(first, second)
    assert merged.remaining_batches == (1, 2)
    failed = merged.batches[1]
    assert (failed.report.index, failed.run, failed.result) == (1, 0, None)
    assert failed.report.error == "provider rate limit reached"


def test_most_complete_report_for_a_batch_is_kept() -> None:
    partial = _run({0: ("w0_0",)}, {"w0_0": 10})
    complete = _run({0: "ok"}, {"w0_0": 90, "w1_1": 80})
    merged = _merge(partial, complete, _run({1: "ok", 2: "ok"}))
    assert merged.batches[0].run == 1
    assert merged.repeated_batches == (0,)
    scores = {item.candidate.candidate_id: item.assessment.score for item in merged.ranking.short}
    assert (scores["w0_0"], scores["w1_1"]) == (90, 80)


def test_equally_complete_reports_keep_the_run_given_first() -> None:
    first = _run({0: "ok"}, {"w0_0": 11, "w1_1": 12})
    second = _run({0: "ok"}, {"w0_0": 91, "w1_1": 92})
    merged = _merge(first, second)
    assert merged.batches[0].run == 0
    assert sorted(item.assessment.score or 0 for item in merged.ranking.short) == [11, 12]
    assert merged.repeated_batches == (0,)


def test_assessments_from_two_calls_for_one_batch_are_never_mixed() -> None:
    merged = _merge(_run({0: ("w0_0",)}), _run({0: ("w1_1",)}))
    assert merged.batches[0].run == 0
    assert _ids(merged.ranking.short) == ["w0_0"]
    assert "w1_1" in [item.candidate_id for item in merged.ranking.missing]
    assert merged.remaining_batches == (1, 2)


def test_each_kept_batch_has_its_own_order_by_score() -> None:
    merged = _merge(_run({0: "ok", 1: "ok"}, {"w0_0": 20, "w1_1": 80, "w2_2": 95, "w3_3": 5}))
    orders = [_ids(kept.result.short) for kept in merged.batches if kept.result is not None]
    assert orders == [["w1_1", "w0_0"], ["w2_2", "w3_3"]]


def test_no_candidates_merge_to_a_complete_empty_ranking() -> None:
    merged = merge_rankings(WORDS, DURATION_MS, (), [SavedRanking(0, 4, (), ())])
    assert merged.ranking.responses_complete
    assert (merged.batches, merged.remaining_batches, merged.repeated_batches) == ((), (), ())


def test_no_runs_is_rejected() -> None:
    with pytest.raises(RankingMergeError, match="at least one saved ranking"):
        merge_rankings(WORDS, DURATION_MS, CANDIDATES, [])


def test_candidates_that_do_not_match_the_transcript_are_rejected() -> None:
    changed = (replace(WORDS[0], text="changed"), *WORDS[1:])
    with pytest.raises(RankingMergeError, match="do not match the source transcript") as error:
        merge_rankings(changed, DURATION_MS, CANDIDATES, [_run({0: "ok"})])
    assert error.value.run is None


@pytest.mark.parametrize("change", [{"batch_size": 1}, {"batch_size": 0}, {"total_batches": 4}])
def test_run_with_different_batches_is_rejected_and_identified(change: dict[str, int]) -> None:
    with pytest.raises(RankingMergeError, match="same batches") as error:
        _merge(_run({0: "ok"}), replace(_run({1: "ok"}), **change))
    assert error.value.run == 1


@pytest.mark.parametrize(
    "batch",
    [
        SavedBatch(0, ("w0_0", "w2_2"), "failed"),
        SavedBatch(0, ("w0_0",), "failed"),
        SavedBatch(3, ("w0_7",), "failed"),
        SavedBatch(-1, ("w0_7",), "failed"),
    ],
)
def test_report_for_other_candidates_or_another_batch_is_rejected(batch: SavedBatch) -> None:
    with pytest.raises(RankingMergeError, match="same batches") as error:
        _merge(SavedRanking(3, 2, (batch,), ()))
    assert error.value.run == 0


def test_batch_reported_twice_in_one_run_is_rejected() -> None:
    run = _run({1: "failed"})
    with pytest.raises(RankingMergeError, match="same batches"):
        _merge(replace(run, batches=run.batches * 2))


def test_assessment_outside_the_reported_batches_is_rejected() -> None:
    run = _run({0: "ok"})
    extra = replace(run, assessments=(*run.assessments, _assess("w0_7")))
    with pytest.raises(RankingMergeError, match="does not match its batch reports") as error:
        _merge(_run({1: "ok"}), extra)
    assert error.value.run == 1


def test_assessment_inside_a_failed_batch_is_rejected() -> None:
    run = replace(_run({0: "failed"}), assessments=(_assess("w0_0"),))
    with pytest.raises(RankingMergeError, match="does not match its batch reports"):
        _merge(run)


def test_assessment_given_twice_is_rejected() -> None:
    run = _run({0: "ok"})
    with pytest.raises(RankingMergeError, match="does not match its batch reports"):
        _merge(replace(run, assessments=run.assessments * 2))


@pytest.mark.parametrize(("answered", "status"), [(("w0_0",), "processed"), ("ok", "partial")])
def test_status_that_disagrees_with_the_assessments_is_rejected(
    answered: str | tuple[str, ...], status: str
) -> None:
    run = _run({0: answered})
    wrong = replace(run, batches=(replace(run.batches[0], status=status),))
    with pytest.raises(RankingMergeError, match="does not match its batch reports"):
        _merge(wrong)


@pytest.mark.parametrize(
    "change",
    [
        {"score": 101},
        {"score": None},
        {"decision": "excellent"},
        {"reason": " "},
        {"evidence_start_word_index": 5, "evidence_end_word_index": 5},
    ],
)
def test_invalid_assessment_is_rejected_without_repeating_it(change: dict[str, object]) -> None:
    run = _run({0: "ok"})
    bad = replace(run.assessments[0], **{"reason": "private-model-text", **change})
    with pytest.raises(RankingMergeError) as error:
        _merge(_run({1: "ok"}), replace(run, assessments=(bad, run.assessments[1])))
    assert str(error.value) == "Ranking holds an invalid assessment"
    assert error.value.run == 1
