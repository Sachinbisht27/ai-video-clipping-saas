"""Export a manually selected video clip using a matching source WAV."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from clipforge.services.video_export import VideoExportError, export_video_clip


def main() -> int:
    parser = argparse.ArgumentParser(description="Export a selected local MP4 clip")
    parser.add_argument("video", type=Path, help="Original MP4 used for audio extraction")
    parser.add_argument("audio", type=Path, help="WAV used for the selected clip's timestamps")
    parser.add_argument("output", type=Path, help="Path for a new MP4 file")
    parser.add_argument("start_ms", type=int, help="Selected start in WAV milliseconds")
    parser.add_argument("end_ms", type=int, help="Selected end in WAV milliseconds")
    parser.add_argument(
        "--allow-video-tail-hold",
        action="store_true",
        help="Hold the last picture for an audio tail of up to 250 ms",
    )
    parser.add_argument(
        "--source-check",
        type=Path,
        help=(
            "File that keeps the result of the whole-source checks, so later exports "
            "of the same video and WAV skip them"
        ),
    )
    args = parser.parse_args()
    try:
        result = export_video_clip(
            args.video,
            args.audio,
            args.output,
            args.start_ms,
            args.end_ms,
            allow_video_tail_hold=args.allow_video_tail_hold,
            source_check=args.source_check,
        )
    except VideoExportError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Exported {result.duration_ms / 1000:.3f}s clip to {args.output}")
    if args.source_check is not None and result.source_check == "reused":
        print(f"Source checks were reused from {args.source_check}.")
    elif args.source_check is not None and result.source_check == "saved":
        print(f"Source checks ran in full and were saved to {args.source_check}.")
    if result.held_video_frames:
        print(
            f"Held the final video frame for the {result.video_tail_ms:.1f}ms audio tail "
            f"({result.held_video_frames} frame(s); frame length "
            f"{result.video_frame_duration_ms:.1f}ms)."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
