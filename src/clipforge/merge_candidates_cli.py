"""Combine saved windowed candidate files into one new file, without a provider."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from clipforge.candidates_cli import _TranscriptData, _WordData
from clipforge.services.candidate_merge import CandidateMergeError, SavedRun, merge_runs
from clipforge.services.openai_boundaries import ModelUsage
from clipforge.services.semantic_candidates import SemanticCandidate
from clipforge.services.semantic_windowed import WindowReport
from clipforge.services.transcript_windows import TranscriptWindow
from clipforge.services.transcription import TranscriptWord


class _UsageData(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore")

    input_tokens: int
    output_tokens: int
    reasoning_tokens: int | None = None


class _WindowData(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore")

    start_word_index: int
    end_word_index: int
    start_ms: int
    end_ms: int
    word_limit_reached: bool


class _ReportData(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore")

    index: int
    window: _WindowData
    status: Literal["processed", "failed"]
    accepted: int
    duplicates: int
    rejected: int
    usage: _UsageData | None = None
    error: str | None = None
    # Files written before retries existed do not have these two fields.
    rate_limit_waits: int = 0
    retry_after_seconds: float | None = None


class _WindowingData(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore")

    total_windows: int
    windows: list[_ReportData]


class _CandidateData(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore")

    start_word_index: int
    end_word_index: int
    start_ms: int
    end_ms: int
    words: list[_WordData]
    duration_status: Literal["shorter_than_target", "within_target", "longer_than_target"]


class _RunData(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore")

    provider: str | None = None
    model: str | None = None
    audio_duration_ms: int
    target_min_ms: int
    target_max_ms: int
    duration_mode: str | None = None
    windowing: _WindowingData
    candidates: list[_CandidateData]


def _saved_run(data: _RunData) -> SavedRun:
    return SavedRun(
        total_windows=data.windowing.total_windows,
        windows=tuple(
            WindowReport(
                index=report.index,
                window=TranscriptWindow(**report.window.model_dump()),
                status=report.status,
                accepted=report.accepted,
                duplicates=report.duplicates,
                rejected=report.rejected,
                usage=None if report.usage is None else ModelUsage(**report.usage.model_dump()),
                error=report.error,
                rate_limit_waits=report.rate_limit_waits,
                retry_after_seconds=report.retry_after_seconds,
            )
            for report in data.windowing.windows
        ),
        candidates=tuple(
            SemanticCandidate(
                start_word_index=item.start_word_index,
                end_word_index=item.end_word_index,
                start_ms=item.start_ms,
                end_ms=item.end_ms,
                words=tuple(TranscriptWord(**word.model_dump()) for word in item.words),
                duration_status=item.duration_status,
            )
            for item in data.candidates
        ),
    )


def _shared[T](values: list[T]) -> T | None:
    """Return the value every run agrees on, or None when they differ."""
    return values[0] if all(value == values[0] for value in values) else None


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Combine windowed candidate files made from one transcript into a new file. "
            "Runs locally; nothing is sent to a provider."
        )
    )
    parser.add_argument("transcript", type=Path, help="Transcript JSON the runs were made from")
    parser.add_argument("output", type=Path, help="Path for a new merged candidate JSON file")
    parser.add_argument("runs", type=Path, nargs="+", help="Windowed candidate JSON files")
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        print("Error: output must be a new file in an existing directory", file=sys.stderr)
        return 1
    try:
        transcript = _TranscriptData.model_validate_json(
            args.transcript.read_text(encoding="utf-8")
        )
    except OSError, UnicodeError, ValidationError, ValueError:
        print("Error: could not read a valid transcript JSON file", file=sys.stderr)
        return 1
    words = tuple(TranscriptWord(**word.model_dump()) for word in transcript.words)
    loaded: list[_RunData] = []
    for path in args.runs:
        try:
            loaded.append(_RunData.model_validate_json(path.read_text(encoding="utf-8")))
        except OSError, UnicodeError, ValidationError, ValueError:
            print(f"Error: {path.name} is not a readable windowed candidate file", file=sys.stderr)
            return 1
    first = loaded[0]
    if any(
        (run.audio_duration_ms, run.target_min_ms, run.target_max_ms)
        != (first.audio_duration_ms, first.target_min_ms, first.target_max_ms)
        for run in loaded
    ):
        print("Error: runs use different audio or clip length settings", file=sys.stderr)
        return 1
    try:
        merged = merge_runs(
            words,
            first.audio_duration_ms,
            [_saved_run(run) for run in loaded],
            target_min_ms=first.target_min_ms,
            target_max_ms=first.target_max_ms,
        )
    except CandidateMergeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    result = merged.result
    try:
        descriptor = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as output:
                json.dump(
                    {
                        "provider": _shared([run.provider for run in loaded]),
                        "model": _shared([run.model for run in loaded]),
                        "audio_duration_ms": first.audio_duration_ms,
                        "target_min_ms": first.target_min_ms,
                        "target_max_ms": first.target_max_ms,
                        "usage": None,
                        "rejected_proposals": sum(w.rejected for w in result.windows),
                        "duplicate_proposals": sum(w.duplicates for w in result.windows),
                        "duration_mode": _shared([run.duration_mode for run in loaded]),
                        "merged_from": [path.name for path in args.runs],
                        "merged_duplicate_candidates": merged.duplicate_candidates,
                        "windowing": {
                            "total_windows": result.total_windows,
                            "next_window_index": result.next_window_index,
                            "processing_complete": result.processing_complete,
                            "remaining_windows": list(merged.remaining_windows),
                            "windows": [asdict(window) for window in result.windows],
                        },
                        "candidates": [asdict(candidate) for candidate in result.candidates],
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
        print("Error: could not create the merged candidate file", file=sys.stderr)
        return 1
    print(
        f"Merged into {args.output} (files: {len(loaded)}; unranked candidates: "
        f"{len(result.candidates)}; repeats removed: {merged.duplicate_candidates}; "
        f"windows processed: {len(result.windows)} of {result.total_windows})"
    )
    if merged.remaining_windows:
        listed = ", ".join(str(index) for index in merged.remaining_windows)
        print(f"Windows not yet processed: {listed}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
