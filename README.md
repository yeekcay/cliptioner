# Cliptioner

AI-powered video captioning and clip extraction. Burn-in word-level captions with WhisperX, or extract highlights from long videos using LLM analysis. Includes a web UI and CLI.

## Features

- **WhisperX transcription** with word-level timestamps and speaker diarization
- **ffmpeg-based caption rendering** with ASS subtitles, GPU (NVENC) + CPU fallback
- **LLM clip extraction** via Ollama (local) or OpenRouter (cloud)
- **Web UI** with real-time log streaming and all workflow options
- **CLI** for batch processing and scripting

## Quick Start

```bash
# Create virtual environment
python -m venv venv_new
venv_new\Scripts\activate  # Windows
source venv_new/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

Set up `.env`:
```
HUGGINGFACE_TOKEN=your_token
OPENROUTER_API_KEY=your_key  # only needed for OpenRouter
```

## Web UI

```bash
venv_new\Scripts\python ui.py
```

Open http://localhost:5000

## CLI

```bash
# Add captions to a video
python cli.py process --input INPUT_VIDEOS/example.mp4 --output OUTPUT_VIDEOS --max-words 3 --no-punctuation

# Extract clips with a local Ollama model
python cli.py extract --input INPUT_VIDEOS/example.mp4 --llm-model mistral --max-clips 5

# Extract + caption in one pass
python cli.py extract --input INPUT_VIDEOS/example.mp4 --llm-model llama3.1:8b --add-captions --max-clips 5
```

## Project Structure

```
cliptioner/
├── ui.py                          # Flask web UI
├── cli.py                         # CLI entry point (Typer)
├── config.py                      # Configuration
├── main.py                        # Core processing (VideoCreation class)
├── requirements.txt
├── .env.example
│
├── modules/
│   ├── captioner/
│   │   ├── ffmpeg_renderer.py     # ASS caption rendering with ffmpeg
│   │   └── caption_groups.py      # Word grouping logic
│   └── clipper/
│       └── llm_clipper.py         # LLM-driven clip extraction
│
├── FONTS/                         # Caption fonts
├── INPUT_VIDEOS/                  # Place videos here
├── OUTPUT_VIDEOS/                 # Captioned output
├── EXTRACTED_CLIPS/               # Extracted clip output
└── docs/CLI.md                    # CLI reference
```

## Configuration

Edit `config.py` to customize:
- Whisper model (`large-v3` by default)
- Caption font, size, position
- GPU encoding settings
- LLM defaults
- Output paths

## Requirements

- Python 3.10+
- ffmpeg (auto-managed via `imageio-ffmpeg`)
- NVIDIA GPU recommended (for WhisperX + NVENC encoding)
- [Ollama](https://ollama.com) for local LLM clip extraction
- [HuggingFace token](https://huggingface.co/settings/tokens) for WhisperX models

## License

See LICENSE.md
