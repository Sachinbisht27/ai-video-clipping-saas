# Local development

These steps use Python 3.15, [uv](https://docs.astral.sh/uv/getting-started/installation/), [FFmpeg and FFprobe](https://ffmpeg.org/download.html) installed on your machine. See the [README](../README.md#first-time-setup) to clone the repository and create `.env`.

If you don't have Python 3.15, [install it with uv](https://docs.astral.sh/uv/guides/install-python/#installing-a-specific-version):

```sh
uv python install 3.15
```

## Install dependencies

From the project folder, run:

```sh
uv sync --locked
```

## Run the API locally

```sh
uv run uvicorn clipforge.main:app --reload
```

Open the [homepage](http://127.0.0.1:8000/) or [API documentation](http://127.0.0.1:8000/docs). Stop the server with `Ctrl+C`. The health endpoint reports whether the API is responding; it does not check the database.

## Try the local clipping workflow

This experimental workflow prepares candidate suggestions for review. It sends extracted audio to Deepgram and transcript text to Groq; both may use credits. Use only content you have permission to process. Set `DEEPGRAM_API_KEY` and `GROQ_API_KEY` in `.env` and ensure FFmpeg and FFprobe are installed.

```sh
mkdir -p outputs
uv run python -m clipforge.workflow_cli prepare /path/to/video.mp4 outputs/my-job --language multi --diarizer v2
```

`outputs/my-job` must not already exist. The command creates a private directory with the extracted WAV, transcript and `candidates.json`. Without `--language` and `--diarizer` it transcribes in English with speaker model `v2`. It processes one Groq window by default; use `--max-windows N` for more, or `--all-windows` for the whole recording.

A rate-limited window is retried up to five times after a wait; set `--rate-limit-retries N` to change this. If the provider asks for a wait of more than two minutes, which usually means a daily quota, the run stops instead.

Exit code 2 means some windows remain. The message and `next_window_index` in the JSON give the window to continue from. Resume with a new output filename:

```sh
uv run python -m clipforge.workflow_cli resume outputs/my-job outputs/my-job/more.json --start-window 1 --all-windows
```

A run that reaches the last window exits with 0. Invalid proposals are discarded and counted in `rejected_proposals`; they do not stop a run. To combine the files from separate runs into one new file:

```sh
uv run python -m clipforge.workflow_cli merge outputs/my-job outputs/my-job/merged.json
```

This merges every JSON file in the job directory except the transcript. To merge only some, list them after the output; a file that is not a windowed candidate file stops the merge. The command runs locally, checks each candidate against the transcript, removes repeated word ranges and keeps similar ones. It exits with 2 while windows remain unprocessed.

Ranking is optional and experimental. It sends candidate transcript text to Groq again:

```sh
uv run python -m clipforge.workflow_cli rank outputs/my-job --candidates outputs/my-job/merged.json --max-batches 10
```

Each run saves a new file in `outputs/my-job/rankings/`, apart from the candidate files. Without `--candidates` it ranks `candidates.json`. The default is one batch of four candidates; the options, scores and limits are those of the [ranking command](#rank-candidates). Exit code 2 means some candidates are not ranked yet. Continue with `--start-batch N`, keeping the same candidate file and batch size, then combine the runs:

```sh
uv run python -m clipforge.workflow_cli merge-rankings outputs/my-job outputs/my-job/rankings/merged.json --candidates outputs/my-job/merged.json
```

This runs locally and names the batches still to rank and those with missing assessments. Rank such a batch again with `--start-batch N --max-batches 1`, then merge again; for each batch the merge keeps the most complete answer. It merges every run saved for the job; to merge only some, list them after the output. Save the merged file in `rankings/` or outside the job directory, because the candidate merge reads every JSON file directly in the job directory. Scores from different batches are not comparable, so the merged file is not a leaderboard.

As a guide to time and quota, two recordings of 43 and 44 minutes were processed on Groq's free plan in December 2026. Suggestions took about 6 and 8 minutes and used 54,000 and 74,000 tokens. Ranking their 33 and 47 candidates took about 3 and 4.5 minutes and used 28,000 and 42,000 tokens. The plan then allowed 8,000 tokens a minute and 200,000 a day for `openai/gpt-oss-120b`, the model these steps use, so the two recordings used about 40% and 60% of a day's allowance. Both steps waited at the per-minute limit and were never stopped by it. For the 44-minute 1080p video, extraction took 3 seconds and transcription, one Deepgram request, about 12. Usage varies with the transcript and limits change, so check [Groq's rate limits](https://console.groq.com/docs/rate-limits) for your account. Deepgram bills by the minute of audio; see [its pricing](https://deepgram.com/pricing).

Other failures also leave completed files in place; use a new job directory for a fresh run.

Suggestions may be empty, incomplete, or have incorrect speaker labels. Listen to the opening and ending—including any reactions or laughter—before choosing a range. The workflow does not automatically select or trim clips.

To export a range you have reviewed, use the original video and WAV-relative times in milliseconds:

```sh
uv run python -m clipforge.workflow_cli export /path/to/video.mp4 outputs/my-job outputs/reviewed.mp4 10000 45000
```

The output must be new. Export validates the audio against the source and may reject unsupported timelines; see [export details](#export-a-selected-clip). The first export of a job runs these checks over the whole video and saves the result in `outputs/my-job/checks/source.json`; later exports reuse it while the video and WAV are unchanged. Review the resulting video as well. Keep the job directory private.

## Transcribe a video

Add your Deepgram key to `.env` as `DEEPGRAM_API_KEY`. For a local MP4 containing video and audio, run:

```sh
mkdir -p outputs
uv run python -m clipforge.cli /path/to/video.mp4 outputs/audio.wav
uv run python -m clipforge.transcribe_cli outputs/audio.wav outputs/transcript.json
```

The first command extracts mono, 16 kHz PCM WAV audio. The second sends that audio to Deepgram and saves words with timestamps in milliseconds. Both commands require new output filenames; they will not overwrite existing files.

Transcription defaults to English and speaker model `v1`. For mixed-language audio, try multilingual mode and speaker model `v2`:

```sh
uv run python -m clipforge.transcribe_cli outputs/audio.wav outputs/multilingual.json --language multi --diarizer v2
```

Speaker labels are anonymous and may need correction. The output records which model was requested.

Use content you have permission to process. Transcription may use Deepgram credits. Keep the output private; `outputs/` is ignored by Git.

## Find candidate sections

After transcription, use the same WAV and the transcript it produced:

```sh
uv run python -m clipforge.candidates_cli outputs/transcript.json outputs/audio.wav outputs/candidates.json
```

This runs locally and creates a private, new JSON file with chronological, unranked candidates, their word timings, and speaker labels. It uses punctuation and pauses as hints, with word boundaries as a fallback; Deepgram utterance boundaries are not yet used. Candidates span 20–60 seconds and do not cross pauses of five seconds or more. Short sections, including a short remainder, may be omitted. Empty input can produce no candidates.

Check the results by listening: boundaries do not guarantee a complete thought, and speaker labels can be wrong. Times are relative to the WAV, not necessarily the source video. Use the exact WAV used for transcription: the tool checks timing bounds but cannot verify that the files match or that audio and video timelines align.

## Try AI-assisted boundaries

This experiment sends transcript text, word timings, and anonymous speaker labels to the selected provider. Set the matching key in your local `.env`, then run one of:

```sh
# OpenAI; requires OPENAI_API_KEY and may use API credits
uv run python -m clipforge.semantic_candidates_cli outputs/transcript.json outputs/audio.wav outputs/ai-candidates.json --provider openai

# Groq; requires GROQ_API_KEY; check your account's free-tier limits
uv run python -m clipforge.semantic_candidates_cli outputs/transcript.json outputs/audio.wav outputs/ai-candidates.json --provider groq
```

Both commands require a new output file and the WAV used for transcription. They check returned word indices against the audio and write a private JSON file. Groq asks for short (20–60 seconds) and long (60–180 seconds) clips by default; `--length short` or `--length long` requests one type. These lengths are preferences, so results can be shorter or longer. OpenAI currently targets 20–60 seconds.

For longer transcripts, Groq can process overlapping sections. Limit the first run to one section to check your account's quota:

```sh
uv run python -m clipforge.semantic_candidates_cli outputs/transcript.json outputs/audio.wav outputs/first-section.json --provider groq --windowed --max-windows 1
```

The output reports each attempted section, rejected proposals, token usage where available, and the next section to process. A run that leaves sections unprocessed exits with status 2. Resume with `--start-window` and a new output filename. A rate-limited section is retried after a wait (`--rate-limit-retries`, default 5). Exact duplicate word ranges are removed within each run and alternate boundaries are preserved; [merge](#try-the-local-clipping-workflow) combines separate runs. Word limits or provider quotas can shorten sections or leave them unprocessed; overlap does not guarantee that every long thought fits in a section. Groq's windowed mode proposes boundaries at transcript segment edges, which may need refinement.

To combine windowed files outside a workflow job, name the transcript, a new output file and the files to merge:

```sh
uv run python -m clipforge.merge_candidates_cli outputs/transcript.json outputs/ai-merged.json outputs/first-section.json outputs/next-section.json
```

The per-request transcript data limit is 128,000 bytes for OpenAI and 32,000 bytes for Groq; a request below these limits may still exceed provider quotas.

Requests may incur charges, including on failure, depending on the selected provider and account. OpenAI requests set `store=false`; see [OpenAI data controls](https://developers.openai.com/api/docs/guides/your-data). Groq provides separate [data controls](https://console.groq.com/docs/your-data); zero data retention must be configured there, not in this application.

This is an experiment, not a finished clipping feature. Listen to results: valid timestamps do not prove a thought is complete, and transcript or speaker errors can affect suggestions. The application cannot verify that the WAV and transcript match or that the video and WAV timelines align.

## Correct speaker labels

When you know two labels refer to the same person, make a corrected copy:

```sh
uv run python -m clipforge.speaker_cli outputs/transcript.json outputs/corrected.json --map 2=0
```

This changes every occurrence of label 2 in that transcript to label 0 and keeps the original label on changed words. It does not identify speakers or split a label used for multiple people. Review the mapping first; the original file stays unchanged.

## Export a selected clip

For a clip you've reviewed, supply the original MP4, the matching extraction WAV, and the chosen start and end in WAV-relative milliseconds:

```sh
uv run python -m clipforge.video_export_cli /path/to/video.mp4 outputs/audio.wav outputs/clip.mp4 10000 45000
```

This local experiment checks the WAV against the video's decoded audio and accepts only supported, continuous, zero-start audio and video timelines. By default, the requested range must fit within both streams. It creates a new H.264/AAC MP4 and refuses to overwrite existing files. Re-encoding and video frame boundaries can shift the visible cut slightly; review the exported video and its audio. If the source declares a crop, FFmpeg may apply it, so the clip can be smaller than the coded frame size: with FFmpeg 8.1, one 1920×1080 file gave 1888×1062 clips. Matching audio cannot prove that the transcript belongs to the WAV or that the selected visuals are the intended source.

The source checks read the whole video, so their time depends on the length of the source, not the clip. On a one-hour 1080p test video on an Apple M3 they took about 55 seconds; encoding and checking a 30-second clip took about 3 more. To run them once per source instead of once per clip, add `--source-check FILE`. The first export saves the result of the checks in that file, and later exports of the same video and WAV reuse it, which took 4 to 5 seconds in the same test. The result is reused only while the video, the WAV (both compared by SHA-256) and the FFmpeg version are unchanged; otherwise every check runs again and the file is replaced. Delete the file to force a full check. Only this one-hour video and a one-minute one were measured; times vary with resolution, codec and hardware.

If the audio continues briefly after the picture ends, the default is to reject the export. To keep an audio tail of up to 250 ms, add `--allow-video-tail-hold`. This repeats the final video frame and reports the hold; the visible result is rounded to whole frames. Check that the held image and audio ending look and sound natural.

## Rank candidates

The experimental ranking command sends candidate transcript text and nearby context to Groq. It uses `GROQ_API_KEY`, and requests may use account quota or incur charges. For a job made by the local workflow, the [`rank` and `merge-rankings` steps](#try-the-local-clipping-workflow) fill in the file paths. Otherwise, use the same source transcript, WAV and candidate JSON that belong together:

```sh
uv run python -m clipforge.ranking_cli outputs/transcript.json outputs/audio.wav outputs/ai-candidates.json outputs/ranking.json
```

The default is one batch of up to four candidates. Use `--start-batch` and a new output file to continue, or `--max-batches` to request more. A rate-limited batch is retried up to five times after a wait; set `--rate-limit-retries N` to change this. If the provider asks for a wait of more than two minutes, which usually means a daily quota, the run stops and names the batch to continue from. A partial or failed run saves available results and exits with status 2. Assessments may be suitable, unsuitable or uncertain; missing assessments are reported. An assessment that breaks a rule, such as a decision that cites no source words, is discarded. The rest of its batch is kept, the candidate is reported as missing, and the batch records the count and the reason in `discarded_assessments` and `discard_reasons`. If one answer assesses a candidate twice, neither assessment is kept. The score and explanation are model opinions based on transcript text, not predictions of virality or checks of video or audio quality.

Scores from separate batches are not calibrated against each other. Each batch has its own short and long order; when multiple batches are processed, the combined results stay in input order and must not be treated as a global leaderboard. Review the proposed clips and their cited source words before use. The `boundary_variants` groups highlight similar time ranges for review; they do not select a better version, change scores, or remove candidates. When both clips are at most 20 seconds, each must overlap the group’s first clip by at least 80% of their combined span, with starts and ends within three seconds. Other pairs require 95% overlap and a five-second limit.

A run started with `--start-batch` covers only its own batches, so its file reports the rest as missing and the run exits with 2. To combine the files from separate runs into one new file:

```sh
uv run python -m clipforge.merge_rankings_cli outputs/transcript.json outputs/ai-candidates.json outputs/ranking-merged.json outputs/ranking.json outputs/ranking-2.json
```

This runs locally and checks every assessment against the transcript and candidate file again. The ranking files must come from that candidate file and use the same batch size. If more than one file ranked a batch, the most complete report is kept, or the first one listed when they are equally complete; assessments from two requests for the same batch are never mixed. Scores stay uncalibrated across batches, as above. The command exits with 2 while batches are unranked or assessments are missing; it names them, and `remaining_batches` in the JSON lists the batches still to rank. A merged file can be merged again with later runs.

## Inspect clip endings

For an experimental local review of an existing clip's ending, provide its start and end in milliseconds relative to the source WAV:

```sh
uv run python -m clipforge.audio_endings_cli outputs/audio.wav 10000 45000 outputs/endings.json --transcript outputs/transcript.json
```

The command looks for low-energy gaps near the original end and saves up to eight alternatives in a new private JSON file. It supports the mono, 16-bit, 16 kHz WAV produced by the extraction command. It does not change audio or select an ending. Listen to each option: a quiet gap can occur inside a word or thought, and noise, music, or overlapping speech can make the result misleading. An uncertain result may contain no options.

With a transcript, `overlaps_transcript_word` warns if a proposed cut falls inside a reported word. `removed_transcript_words` counts words fully contained between that cut and the original end. Both fields are null without a transcript. These checks cannot detect omitted or incorrectly timed words, or prove that a cut preserves the thought. The WAV and transcript must match; the tool cannot verify that they do.

To hear what follows an existing ending, create a separate preview with up to five seconds of extra audio:

```sh
uv run python -m clipforge.audio_context_cli outputs/audio.wav 10000 45000 outputs/with-context.wav --context-ms 3000
```

The command reports the original and preview end times and whether the source ended before the requested context. It does not detect laughter or select a new ending; extra audio may include a new thought, and the source itself may end mid-reaction. Listen and compare it with the original. Output must be a new file.

## Configuration

| Setting | Purpose |
| --- | --- |
| `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB` | Local PostgreSQL credentials used by Docker Compose. |
| `DEEPGRAM_API_KEY` | Required for transcription, but not for starting the API. |
| `DEEPGRAM_REGION` | `global` (default) or `india`. The client does not silently fall back to another region. |
| `GROQ_API_KEY` | Required for clip suggestions in the local workflow and for ranking. |
| `OPENAI_API_KEY` | Only for the OpenAI option of the boundary experiment. |

The commands read the keys from `.env` in the folder you run them from, or from the environment. When a provider rejects a key, the command says so and names the setting to check.

PostgreSQL uses the configured credentials when it first initializes its volume. Changing `.env` afterward does not update an existing database. The application does not use the database yet.

Every transcription request sets `mip_opt_out=true` to opt out of Deepgram's model-improvement program. This applies to new requests, not earlier submissions. Deepgram may retain usage metadata; its settings do not automatically govern this application's storage or other providers.

## Checks

```sh
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy src
```

GitHub Actions runs these checks, the browser tests and a Docker image build on every pull request and on `main`. It installs the uv version named in the `Dockerfile`, so change the version there. FFmpeg and FFprobe must be available for the media integration tests.

## Testing roadmap

See the [testing and API documentation roadmap](testing-roadmap.md) for planned browser tests, Bruno collections, and UI review practices.

## Browser tests

Install Node.js 26, the version in `.nvmrc` (with nvm, run `nvm use`), then from the project folder run:

```sh
npm ci
npx playwright install chromium
npm run test:e2e
```

The tests start their own local server on port 8766 using the Python environment created by `uv sync --locked`. Keep that port available. They cover desktop and mobile Chromium; Firefox, WebKit, real devices, and visual review remain separate checks. Failure traces are stored locally in `test-results/`; treat them as potentially sensitive.

## API requests in Bruno

Open the `bruno` folder as a collection in Bruno, select the `local` environment, and run **API health** while the API is running. This endpoint checks the API process, not PostgreSQL. The live API schema is at [API documentation](http://127.0.0.1:8000/docs). Never add credentials or private transcripts to the collection.
