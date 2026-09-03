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

# Use OpenRouter instead of Ollama
python cli.py extract --input long_video.mp4 \
    --use-openrouter \
    --openrouter-key $OPENROUTER_API_KEY \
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
| `--whisper-model` | WhisperX model for transcription | `config.WHISPERX_MODEL` |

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
| `--separate-clips` | Save clips as separate files | False |
| `--use-openrouter` | Use OpenRouter API | False |
| `--openrouter-key` | OpenRouter API key | `OPENROUTER_API_KEY` env |
| `--openrouter-model` | OpenRouter model | `config.OPENROUTER_MODEL` |
| `--caption-position` | Caption position for extracted clips | None |
| `--single-color` | Single caption color | False |
| `--max-words` | Maximum words per caption | `config.MAX_WORDS_PER_CAPTION` |
| `--no-punctuation` | Remove punctuation | False |
| `--single-pass` | Extract + caption in one ffmpeg pass (faster) | False |
| `--diarize` | Enable speaker diarization | False |
| `--speaker-colors` | JSON mapping speaker IDs to hex colors | None |
| `--orientation` | Output orientation: horizontal/vertical/square | horizontal |
| `--skip-first-seconds` | Skip first N seconds of video | 0 |
| `--avoid-previous-clips` | Tell LLM to avoid previously found clips | False |
| `--eliminate-previous-clips` | Programmatically filter out clips overlapping with history | False |
| `--intro-audio` | Audio file played at start of each clip | None |
| `--outro-audio` | Audio file played at end of each clip | None |
| `--bg-audio` | Background audio file (single) | None |
| `--bg-audio-paths` | Background audio files (sequential, JSON list) | None |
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
