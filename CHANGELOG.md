# Changelog

## Unreleased

This project is experimental and is not yet a complete video-clipping service.

### Added

- An interactive public homepage and example clip review experience.
- An experimental local workflow to extract audio, transcribe with Deepgram, request clip suggestions from Groq, resume windowed analysis and export a manually selected range.
- Local tools for transcript-based candidates, speaker-label corrections, ranking experiments and reviewing clip endings.
- Playwright browser tests, a Bruno health request and development guides.
- A merge command that combines candidate files from separate runs and removes repeated ranges.
- A merge command that combines ranking files from separate runs and lists the batches still to rank. Scores from different batches stay separate.
- `rank` and `merge-rankings` steps in the local workflow command. Ranking files are saved in the job's `rankings/` folder, apart from the candidate files.

### Changed

- Windowed suggestions and ranking wait and retry when the provider rate-limits a request.
- A resumed run that reaches the last window exits with status 0. Invalid proposals are still counted but no longer mark a window for another attempt or change the exit status.
- A starting window beyond the last window is an error, and the message names the last window.
- When a provider rejects the API key, the transcription, suggestion and ranking commands say so and name the setting to check. Before, Groq's rejection was reported as a general failure.
- Ranking discards an invalid assessment and keeps the rest of its batch. The candidate is reported as missing, and the batch records how many assessments were discarded and why. Before, one invalid assessment failed the whole batch and stopped the run.
- Browser tests run on Node.js 26, set in `.nvmrc` and read by CI.
- Clip export is faster on long sources. Its timestamp check uses every CPU core, and `--source-check` saves the result of the whole-source checks for later clips from the same video and WAV. The workflow's `export` step does this in the job's `checks/` folder.
- CI builds the Docker image and checks that the API starts. It uses the uv version set in the `Dockerfile`.
- The API tests use `httpx2`, which Starlette's test client now expects instead of `httpx`. The provider clients still use `httpx`.

### Known limitations

- The homepage example uses sample content. Sign-in and a connected creator dashboard are not implemented.
- The API has no upload or clipping endpoints; the clipping steps are local commands. The application does not use PostgreSQL yet.
- Suggestions are unranked unless the experimental ranking step is run. Its scores are not comparable across batches, and it can leave candidates unassessed. Suggestions may be empty or incomplete. Creators must review context, speaker labels and boundaries before exporting.
- Long recordings may need more than one run when a provider quota runs out. Merging removes only identical ranges; similar suggestions remain separate.
- Two long recordings were processed, one of them from video to exported clips. Their suggestions have not all been reviewed, and the exported clips have not been watched. Laughter, overlapping speech and natural endings need further listening validation.
- Video export supports only certain audio and video timelines, and follows a crop declared in the source; check the exported clip and sound.
