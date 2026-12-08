"""Run the experimental local clipping workflow with an explicit review step."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

from pydantic import ValidationError
from pydantic_settings import SettingsError

from clipforge.ranking_cli import _batch_options, _valid_batch_options
from clipforge.semantic_candidates_cli import Settings as BoundarySettings
from clipforge.transcribe_cli import Settings as TranscriptionSettings

# Ranking files stay in their own folder: the candidate merge reads every JSON file
# directly in the job directory and stops on one that is not a candidate file.
_RANKINGS = "rankings"
# The saved source check stays out of the top level for the same reason.
_CHECKS = "checks"
_RANKING_RUN = re.compile(r"run-(\d+)\.json")


def _run(module: str, *arguments: str) -> int:
    """Run existing commands without a shell and preserve their exit status."""
    try:
        return subprocess.run([sys.executable, "-m", module, *arguments], check=False).returncode
    except OSError:
        print("Error: could not start a workflow step", file=sys.stderr)
        return 1


def _ranking_runs(job: Path) -> list[tuple[int, Path]]:
    """Ranking files the rank step saved for this job, oldest first."""
    folder = job / _RANKINGS
    if folder.is_symlink() or not folder.is_dir():
        return []
    runs = []
    for path in folder.iterdir():
        match = _RANKING_RUN.fullmatch(path.name)
        if match:
            runs.append((int(match.group(1)), path))
    return sorted(runs)


def _window_options(parser: argparse.ArgumentParser) -> None:
    limit = parser.add_mutually_exclusive_group()
    limit.add_argument("--max-windows", type=int, help="Groq windows to process (default: 1)")
    limit.add_argument(
        "--all-windows", action="store_true", help="Process every remaining Groq window"
    )
    parser.add_argument(
        "--rate-limit-retries",
        type=int,
        help="Times to wait and retry a rate-limited window (default: 5; 0 stops at once)",
    )


def _window_arguments(args: argparse.Namespace) -> tuple[str, ...] | None:
    """Translate window options for the candidate command; None means invalid."""
    if (args.max_windows is not None and args.max_windows < 1) or (
        args.rate_limit_retries is not None and args.rate_limit_retries < 0
    ):
        return None
    arguments: tuple[str, ...] = ()
    if not args.all_windows:
        arguments += ("--max-windows", str(args.max_windows or 1))
    if args.rate_limit_retries is not None:
        arguments += ("--rate-limit-retries", str(args.rate_limit_retries))
    return arguments


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Experimental local workflow. Review suggestions before exporting."
    )
    actions = parser.add_subparsers(dest="action", required=True)
    prepare = actions.add_parser("prepare", help="Extract, transcribe, and propose clip boundaries")
    prepare.add_argument("video", type=Path, help="Source MP4; audio is sent to Deepgram")
    prepare.add_argument("job", type=Path, help="New private output directory")
    prepare.add_argument("--language", choices=("en", "multi"), default="en")
    prepare.add_argument("--diarizer", choices=("v1", "v2"), default="v2")
    _window_options(prepare)
    resume = actions.add_parser(
        "resume", help="Continue windowed suggestions without retranscribing"
    )
    resume.add_argument("job", type=Path, help="Prepared output directory")
    resume.add_argument("output", type=Path, help="New candidate JSON file")
    resume.add_argument("--start-window", type=int, required=True)
    _window_options(resume)
    merge = actions.add_parser(
        "merge", help="Combine candidate files from separate runs, without a provider"
    )
    merge.add_argument("job", type=Path, help="Prepared output directory")
    merge.add_argument("output", type=Path, help="New merged candidate JSON file")
    merge.add_argument(
        "runs",
        type=Path,
        nargs="*",
        help="Candidate files to combine (default: every other JSON file in the job directory)",
    )
    rank = actions.add_parser("rank", help="Rank the job's candidates in a new ranking file")
    rank.add_argument("job", type=Path, help="Prepared output directory")
    rank.add_argument(
        "--candidates", type=Path, help="Candidate JSON to rank (default: JOB/candidates.json)"
    )
    _batch_options(rank)
    merge_rankings = actions.add_parser(
        "merge-rankings", help="Combine ranking files from separate runs, without a provider"
    )
    merge_rankings.add_argument("job", type=Path, help="Prepared output directory")
    merge_rankings.add_argument("output", type=Path, help="New merged ranking JSON file")
    merge_rankings.add_argument(
        "rankings",
        type=Path,
        nargs="*",
        help="Ranking files to combine (default: every file the rank step saved for the job)",
    )
    merge_rankings.add_argument(
        "--candidates",
        type=Path,
        help="Candidate JSON the rankings were made from (default: JOB/candidates.json)",
    )
    export = actions.add_parser("export", help="Export a manually reviewed time range")
    export.add_argument("video", type=Path, help="Original MP4 used in preparation")
    export.add_argument("job", type=Path, help="Prepared output directory")
    export.add_argument("output", type=Path, help="New output MP4")
    export.add_argument("start_ms", type=int, help="Reviewed start in WAV-relative milliseconds")
    export.add_argument("end_ms", type=int, help="Reviewed end in WAV-relative milliseconds")
    export.add_argument("--allow-video-tail-hold", action="store_true")
    args = parser.parse_args()
    if args.action == "resume":
        if not args.job.is_dir() or args.job.is_symlink():
            print("Error: choose an existing workflow directory", file=sys.stderr)
            return 1
        window_arguments = _window_arguments(args)
        if args.start_window < 0 or window_arguments is None:
            print("Error: invalid window selection", file=sys.stderr)
            return 1
        print("Transcript text will be sent to Groq; requests may incur charges.", flush=True)
        return _run(
            "clipforge.semantic_candidates_cli",
            str(args.job / "transcript.json"),
            str(args.job / "audio.wav"),
            str(args.output),
            "--provider",
            "groq",
            "--windowed",
            "--start-window",
            str(args.start_window),
            *window_arguments,
        )
    if args.action == "merge":
        if not args.job.is_dir() or args.job.is_symlink():
            print("Error: choose an existing workflow directory", file=sys.stderr)
            return 1
        transcript = args.job / "transcript.json"
        try:
            runs = args.runs or sorted(
                path for path in args.job.glob("*.json") if path.name != transcript.name
            )
        except OSError:
            runs = []
        if not runs:
            print("Error: no candidate files found in the workflow directory", file=sys.stderr)
            return 1
        return _run(
            "clipforge.merge_candidates_cli",
            str(transcript),
            str(args.output),
            *(str(path) for path in runs),
        )
    if args.action == "rank":
        if not args.job.is_dir() or args.job.is_symlink():
            print("Error: choose an existing workflow directory", file=sys.stderr)
            return 1
        if not _valid_batch_options(args):
            print("Error: invalid batch settings", file=sys.stderr)
            return 1
        folder = args.job / _RANKINGS
        try:
            folder.mkdir(mode=0o700, exist_ok=True)
            if folder.is_symlink():
                raise NotADirectoryError
            saved = _ranking_runs(args.job)
        except OSError:
            print(f"Error: {folder} must be a directory", file=sys.stderr)
            return 1
        output = folder / f"run-{saved[-1][0] + 1 if saved else 1:03d}.json"
        print("Transcript text will be sent to Groq; requests may incur charges.", flush=True)
        status = _run(
            "clipforge.ranking_cli",
            str(args.job / "transcript.json"),
            str(args.job / "audio.wav"),
            str(args.candidates or args.job / "candidates.json"),
            str(output),
            "--batch-size",
            str(args.batch_size),
            "--start-batch",
            str(args.start_batch),
            "--max-batches",
            str(args.max_batches),
            "--rate-limit-retries",
            str(args.rate_limit_retries),
        )
        if status == 2:
            print(
                "Ranking is incomplete. Run merge-rankings to list the batches still to rank, "
                "then continue with rank and --start-batch. Existing files were kept.",
                file=sys.stderr,
            )
        return status
    if args.action == "merge-rankings":
        if not args.job.is_dir() or args.job.is_symlink():
            print("Error: choose an existing workflow directory", file=sys.stderr)
            return 1
        try:
            beside_candidates = args.output.parent.resolve() == args.job.resolve()
            rankings = args.rankings or [path for _, path in _ranking_runs(args.job)]
        except OSError, RuntimeError:
            print("Error: could not read the workflow directory", file=sys.stderr)
            return 1
        if beside_candidates:
            print(
                f"Error: save the merged ranking in {args.job / _RANKINGS} or outside the "
                "workflow directory, not beside the candidate files",
                file=sys.stderr,
            )
            return 1
        if not rankings:
            print("Error: no ranking files found for the workflow directory", file=sys.stderr)
            return 1
        return _run(
            "clipforge.merge_rankings_cli",
            str(args.job / "transcript.json"),
            str(args.candidates or args.job / "candidates.json"),
            str(args.output),
            *(str(path) for path in rankings),
        )
    if args.action == "export":
        if not args.job.is_dir() or args.job.is_symlink():
            print("Error: choose an existing workflow directory", file=sys.stderr)
            return 1
        folder = args.job / _CHECKS
        try:
            folder.mkdir(mode=0o700, exist_ok=True)
            if folder.is_symlink():
                raise NotADirectoryError
        except OSError:
            print(f"Error: {folder} must be a directory", file=sys.stderr)
            return 1
        extra = ("--allow-video-tail-hold",) if args.allow_video_tail_hold else ()
        return _run(
            "clipforge.video_export_cli",
            str(args.video),
            str(args.job / "audio.wav"),
            str(args.output),
            str(args.start_ms),
            str(args.end_ms),
            "--source-check",
            str(folder / "source.json"),
            *extra,
        )

    window_arguments = _window_arguments(args)
    if window_arguments is None:
        print(
            "Error: --max-windows must be positive and retries cannot be negative", file=sys.stderr
        )
        return 1
    if not args.video.is_file() or args.video.suffix.lower() != ".mp4":
        print("Error: choose an existing MP4", file=sys.stderr)
        return 1
    try:
        if not TranscriptionSettings().deepgram_api_key.get_secret_value().strip():
            print("Error: set DEEPGRAM_API_KEY before starting", file=sys.stderr)
            return 1
        if not BoundarySettings().groq_api_key.get_secret_value().strip():
            print("Error: set GROQ_API_KEY before starting", file=sys.stderr)
            return 1
    except ValidationError, SettingsError, OSError, UnicodeError:
        print("Error: could not load workflow settings", file=sys.stderr)
        return 1
    try:
        args.job.mkdir(mode=0o700)
    except OSError:
        print("Error: job must be a new directory with an existing parent", file=sys.stderr)
        return 1

    audio, transcript, candidates = (
        args.job / name for name in ("audio.wav", "transcript.json", "candidates.json")
    )
    print(
        "Audio will be sent to Deepgram; transcript text will be sent to Groq. "
        "Requests may incur charges.",
        flush=True,
    )
    steps = (
        ("clipforge.cli", (str(args.video), str(audio))),
        (
            "clipforge.transcribe_cli",
            (str(audio), str(transcript), "--language", args.language, "--diarizer", args.diarizer),
        ),
        (
            "clipforge.semantic_candidates_cli",
            (
                str(transcript),
                str(audio),
                str(candidates),
                "--provider",
                "groq",
                "--windowed",
                *window_arguments,
            ),
        ),
    )
    for module, arguments in steps:
        status = _run(module, *arguments)
        if status == 2 and module == "clipforge.semantic_candidates_cli":
            print(
                f"Suggestions cover part of the recording. Review {candidates}, then continue "
                "with resume and the window reported above. Existing files were kept.",
                file=sys.stderr,
            )
            return status
        if status:
            print(
                f"Workflow stopped at {module}; inspect {args.job}. Existing files were kept.",
                file=sys.stderr,
            )
            return status
    print(f"Inspect {candidates}; it may contain no suggestions. Listen before export.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
