# AI Video Clipping SaaS

[![CI](https://github.com/Sachinbisht27/ai-video-clipping-saas/actions/workflows/ci.yml/badge.svg)](https://github.com/Sachinbisht27/ai-video-clipping-saas/actions/workflows/ci.yml)
[![Python 3.15](https://img.shields.io/badge/Python-3.15-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PostgreSQL 16](https://img.shields.io/badge/PostgreSQL-16-4169E1?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)

A work-in-progress tool for finding short clips in longer videos.

## Status

Working today, as experimental command-line tools that run on your machine:

- Extract audio from an MP4 and transcribe it with Deepgram.
- Find candidate sections locally from pauses and punctuation, or ask Groq to suggest clip ranges, including for long recordings.
- Rank the suggestions with Groq. Scores are model opinions based on the transcript.
- Export a range you have reviewed as an MP4.

The API serves a demonstration homepage and a health endpoint.

Not built yet:

- Uploading or clipping a video through the API or the website.
- Sign-in and a creator dashboard.
- Any use of the PostgreSQL database that Docker Compose starts.
- Automatic selection or trimming of clips. A person reviews each suggestion and chooses the range.

## Requirements

- [Git](https://git-scm.com/downloads)
- [Docker and Docker Compose](https://docs.docker.com/get-started/get-docker/) to run the API and database
- A Deepgram API key to transcribe audio and a Groq API key for clip suggestions and ranking. Neither is needed to start the API.

For local development and transcription without Docker, you'll also need [uv](https://docs.astral.sh/uv/getting-started/installation/), [Python 3.15](https://docs.astral.sh/uv/guides/install-python/#installing-a-specific-version), and [FFmpeg and FFprobe](https://ffmpeg.org/download.html).

## First-time setup

1. Clone the repository and enter the project folder:

   ```sh
   git clone https://github.com/Sachinbisht27/ai-video-clipping-saas.git
   cd ai-video-clipping-saas
   ```

2. Create a local configuration file. This command preserves an existing `.env`:

   ```sh
   if [ ! -e .env ] && [ ! -L .env ]; then
     cp .env.example .env
   fi
   ```

   The example database password is for local development. Change it in `.env` before starting a new database if needed. Add your Deepgram API key as `DEEPGRAM_API_KEY` when you are ready to transcribe, and your Groq API key as `GROQ_API_KEY` for clip suggestions.

3. Start your Docker engine, then build and start the API and PostgreSQL:

   ```sh
   docker compose up --build -d
   ```

Open the [homepage](http://127.0.0.1:8000/) to explore the interactive example, the [API documentation](http://127.0.0.1:8000/docs), or [API health](http://127.0.0.1:8000/api/v1/health). The health endpoint checks the API process, not the database. The homepage is a demonstration; sign-in and the video-clipping interface are not implemented yet.

To stop the containers while keeping database data:

```sh
docker compose down
```

## Try the local workflow

The experimental [local workflow](docs/development.md#try-the-local-clipping-workflow) extracts audio, transcribes it, and proposes moments for review. It uses Deepgram and Groq and may incur API charges; the guide shows what two long recordings used on Groq's free plan. You must review a range before exporting it.

## Try transcription

To extract audio and transcribe a local video, follow the [local development guide](docs/development.md#transcribe-a-video). The command sends audio to Deepgram and may use API credits. Use a video you have permission to process.

## Configuration and privacy

Keep `.env`, videos, and transcripts private. The `.env` file and the `data/`, `uploads/`, and `outputs/` folders are excluded from Git.

`DEEPGRAM_REGION` selects `global` (default) or `india`. Transcription requests ask Deepgram to opt out of its model-improvement program. See [configuration](docs/development.md#configuration) for details.

## Development and checks

The [local development guide](docs/development.md) covers running the API without Docker, transcription, candidate selection, configuration, and checks.

## Contributing

For substantive work, open or link an issue before starting. Maintainers track work in the [GitHub Project](https://github.com/users/Sachinbisht27/projects/2), which may require access.

Make changes on a branch and open a pull request against `main`. Reference the issue in the pull request; use `Closes #123` when merging completes it. The required GitHub checks must pass before merging.

See the [changelog](CHANGELOG.md) for unreleased changes and known limitations.

## License

No license has been added yet.
