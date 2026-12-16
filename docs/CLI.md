# CLI Reference

The project now exposes a single Typer CLI via `cli.py` (and `main.py` for backwards compatibility).

## Commands

- `process` — Add captions to one or more videos.
- `extract` — Extract interesting clips from a long video using an LLM.

## Common usage

### Captioning

```bash
# Caption every video in INPUT_VIDEOS/
python cli.py process

# Caption a specific file
python cli.py process --input video.mp4

# With options
python cli.py process --input video.mp4 \
    --output OUTPUT_VIDEOS \
    --max-words 3 \
    --no-punctuation \
    --single-color \
    --caption-position bottom
```

### Clip extraction

```bash
# Extract clips
python cli.py extract --input long_video.mp4 --max-clips 10

# Extract and caption in one pass (single-pass mode)
python cli.py extract --input long_video.mp4 \
    --max-clips 5 --min-duration 15 --max-duration 60 \
    --add-captions --single-pass --max-words 3 --no-punctuation \
    --orientation vertical --diarize --speaker-colors '{"SPEAKER_00":"#ff0000","SPEAKER_01":"#00ffff"}'

# Use OpenRouter instead of Ollama (key read from OPENROUTER_API_KEY in .env / environment)
python cli.py extract --input long_video.mp4 \
    --use-openrouter \
    --openrouter-model nousresearch/hermes-3-llama-3.1-405b:free
```

## Options

### `process`

| Option | Description | Default |
|--------|-------------|---------|
| `--input`, `-i` | Input video file or directory | `INPUT_VIDEOS` folder |
| `--background`, `-b` | Background video file | None |
| `--caption-position`, `-p` | Caption position: top/center/bottom or percent | config default |
| `--output`, `-o` | Output folder | `OUTPUT_VIDEOS` |
| `--single-color`, `-s` | Use a single color for all captions | False |
| `--max-words`, `-w` | Maximum words per caption | `config.MAX_WORDS_PER_CAPTION` |
| `--no-punctuation` | Remove punctuation from captions | False |
| `--word-highlight/--no-word-highlight` | Highlight the actively spoken word inside each caption | `config.WORD_HIGHLIGHT` (on) |
| `--whisper-model` | WhisperX model (`tiny`, `base`, `small`, `medium`, `large-v2`, `large-v3`, `large-v3-turbo`) | `config.WHISPERX_MODEL` |
| `--diarize/--no-diarize` | Speaker diarization (per-speaker colors) | `config.ENABLE_DIARIZATION` |
| `--min-speakers` / `--max-speakers` | Speaker count hints for diarization | None (auto) |
| `--orientation` | Output orientation: vertical (1080x1920) or horizontal (1920x1080) | vertical |
| `--speaker-colors` | JSON mapping speaker IDs to hex colors | None |
| `--smart-crop/--no-smart-crop` | Keep faces / the active speaker in frame instead of center-cropping (needs `opencv-python-headless`) | `config.SMART_CROP` (off) |
| `--intro-audio` / `--outro-audio` | Audio played at the start / end of the video | None |
| `--bg-audio` | Background audio file (single) | None |
| `--bg-audio-paths` | Background audio files (comma-separated, played sequentially) | None |
| `--bg-volume` | Background audio volume (0.0-1.0) | 0.15 |
| `--bg-loop/--no-bg-loop` | Loop background audio if shorter than the video | enabled |
| `--audio-mode` | overlap (mix-in) or extend (pad with frozen frames + transition) | overlap |
| `--audio-transition` / `--audio-transition-duration` | xfade transition for extend mode | slideleft / 0.5 |
| `--custom-caption-text` | Text shown at the start of the video | None |
| `--custom-caption-duration` / `-position` / `-color` / `-font-size` | Custom caption styling | 3.0 / center / #FFFFFF / 80 |

### `extract`

| Option | Description | Default |
|--------|-------------|---------|
| `--input`, `-i` | Input video file (required) | - |
| `--output`, `-o` | Output folder for clips | `EXTRACTED_CLIPS` |
| `--llm-model` | Ollama model | `config.LLM_MODEL` |
| `--max-clips` | Maximum clips to extract | `config.LLM_MAX_CLIPS` |
| `--min-duration` | Minimum clip duration | `config.LLM_MIN_CLIP_DURATION` |
| `--max-duration` | Maximum clip duration | `config.LLM_MAX_CLIP_DURATION` |
| `--custom-prompt` | Custom instructions for the LLM | None |
| `--sort-by-rating` | Sort clips by LLM rating | False |
| `--add-captions` | Automatically caption extracted clips | False |
| `--whisper-model` | WhisperX model | `large-v3` |
| `--separate-clips` | Save clips as separate files (otherwise they are concatenated into one video) | False |
| `--use-openrouter` | Use OpenRouter API | False |
| `--openrouter-key` | OpenRouter API key (prefer the `OPENROUTER_API_KEY` env var / `.env`; command-line args are visible to other processes) | `OPENROUTER_API_KEY` env |
| `--openrouter-model` | OpenRouter model | `config.OPENROUTER_MODEL` |
| `--caption-position` | Caption position for extracted clips | None |
| `--single-color` | Single caption color | False |
| `--max-words` | Maximum words per caption | `config.MAX_WORDS_PER_CAPTION` |
| `--no-punctuation` | Remove punctuation | False |
| `--word-highlight/--no-word-highlight` | Highlight the actively spoken word inside each caption | `config.WORD_HIGHLIGHT` (on) |
| `--single-pass` | Extract + caption in one ffmpeg pass (faster) | False |
| `--diarize` | Enable speaker diarization | False |
| `--speaker-colors` | JSON mapping speaker IDs to hex colors | None |
| `--orientation` | Output orientation: horizontal/vertical/square | horizontal |
| `--skip-first-seconds` | Skip first N seconds of video | 0 |
| `--avoid-previous-clips` | Tell LLM to avoid previously found clips | False |
| `--eliminate-previous-clips` | Programmatically filter out clips overlapping with history | False |
| `--smart-crop/--no-smart-crop` | Keep faces / the active speaker in frame instead of center-cropping | `config.SMART_CROP` (off) |
| `--intro-audio` | Audio file played at start of each clip | None |
| `--outro-audio` | Audio file played at end of each clip | None |
| `--bg-audio` | Background audio file (single) | None |
| `--bg-audio-paths` | Background audio files (comma-separated, played sequentially) | None |
| `--bg-volume` | Background audio volume (0.0-1.0) | 0.15 |
| `--bg-loop` | Loop background audio if shorter than clip | False |
| `--audio-mode` | Audio mode: overlap (mix-in) or extend (pad clip) | overlap |
| `--audio-transition` | xfade transition for extend mode | slideleft |
| `--min-speakers` | Minimum speakers for diarization | None (auto) |
| `--max-speakers` | Maximum speakers for diarization | 5 |

## Output

- Captions are written to `OUTPUT_VIDEOS/`.
- Extracted clips are written to `EXTRACTED_CLIPS/` or the `--output` folder.
- Transcriptions are cached in `TRANSCRIPTIONS/`.

## Notes

- Resolution is controlled by `FULL_RESOLUTION` in `config.py`.
- `process` uses FFmpeg directly for caption rendering unless a background video is requested.
- `extract` with `--single-pass` uses a single ffmpeg call per clip (seek + extract + burn subtitles + encode).
- `--diarize` requires a HuggingFace token and accepted conditions for [pyannote/speaker-diarization-community-1](https://hf.co/pyannote/speaker-diarization-community-1).
- NVENC GPU encoding is used automatically when CUDA is available.
- Ollama requests use a `num_ctx` of `config.LLM_NUM_CTX` (16384) so long transcript chunks are not silently truncated.
- `process` handles multiple videos in parallel when `MAX_NUMBER_OF_PROCESSES > 1`; a failing video is reported and the rest continue (exit code 1 if any failed).
