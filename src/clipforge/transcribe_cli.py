"""Explicit local command for producing a timestamped transcript JSON file."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

from pydantic import SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict, SettingsError

from clipforge.services.transcription import DeepgramTranscriber, TranscriptionError


class Settings(BaseSettings):
    """Load the local key without putting it in printable settings."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    deepgram_api_key: SecretStr = SecretStr("")
    deepgram_region: str = "global"


def main() -> int:
    parser = argparse.ArgumentParser(description="Transcribe a local WAV using Deepgram")
    parser.add_argument("audio", type=Path, help="Path to the source WAV (sent to Deepgram)")
    parser.add_argument("output", type=Path, help="Path for a new transcript JSON file")
    parser.add_argument(
        "--language",
        choices=("en", "multi"),
        default="en",
        help="Transcription language: English or multilingual (default: en)",
    )
    parser.add_argument(
        "--diarizer",
        choices=("v1", "v2"),
        default="v1",
        help="Deepgram prerecorded speaker model (default: v1)",
    )
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        print("Error: output must be a new file in an existing directory", file=sys.stderr)
        return 1
    try:
        settings = Settings()
        transcript = DeepgramTranscriber(
            settings.deepgram_api_key.get_secret_value(),
            region=settings.deepgram_region,
            language=args.language,
            diarizer=args.diarizer,
        ).transcribe(args.audio)
    except TranscriptionError as exc:
        # The provider's 401 and 403 are about the key; say which setting holds it.
        rejected_key = str(exc).endswith(("(HTTP 401)", "(HTTP 403)"))
        hint = "; check DEEPGRAM_API_KEY" if rejected_key else ""
        print(f"Error: {exc}{hint}", file=sys.stderr)
        return 1
    except ValidationError, SettingsError, OSError, UnicodeError:
        print("Error: could not load transcription settings", file=sys.stderr)
        return 1

    try:
        # Private creation and exclusive mode prevent accidental replacement.
        descriptor = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as output:
                json.dump(
                    {
                        "provider": transcript.provider,
                        "language": transcript.language,
                        "diarization_model_requested": args.diarizer,
                        "full_text": transcript.full_text,
                        "words": [asdict(word) for word in transcript.words],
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
        print("Error: could not create the transcript file", file=sys.stderr)
        return 1
    print(f"Transcribed {len(transcript.words)} words to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
