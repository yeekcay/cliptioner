# Cliptioner

AI-powered video captioning and clip extraction. Burn-in word-level captions with WhisperX, or extract highlights from long videos using LLM analysis. Includes a web UI and CLI.

## Features

- **WhisperX transcription** with word-level timestamps and speaker diarization
- **ffmpeg-based caption rendering** with ASS subtitles, GPU (NVENC) + CPU fallback
- **LLM clip extraction** via Ollama (local) or OpenRouter (cloud)
- **Web UI** with real-time log streaming and all workflow options
- **CLI** for batch processing and scripting

## Quick Start

Requires **Python 3.12** and an **NVIDIA GPU** with CUDA 12.6+.

```bash
# Create virtual environment with Python 3.12
py -3.12 -m venv venv_py312
venv_py312\Scripts\activate  # Windows
source venv_py312/bin/activate  # Linux/Mac

# Install CUDA torch stack first (CUDA 12.6)
pip install torch==2.8.0+cu126 torchvision==0.23.0+cu126 torchaudio==2.8.0+cu126 \
    --index-url https://download.pytorch.org/whl/cu126

# Install WhisperX from git (required for pyannote 4.x compatibility)
pip install git+https://github.com/m-bain/whisperX.git@main

# Install remaining dependencies
pip install -r requirements.txt
```

Set up `.env`:
```
HUGGINGFACE_TOKEN=your_token
OPENROUTER_API_KEY=your_key  # only needed for OpenRouter
```

**HuggingFace token**: Accept the gated model conditions at:
- https://hf.co/pyannote/speaker-diarization-community-1

## Web UI

```bash
venv_py312\Scripts\python ui.py
```

This launches a **desktop app window** (via pywebview) with the UI loaded from the embedded Flask server. The UI is also accessible in any browser at http://localhost:5000

## CLI

```bash
# Add captions to a video
venv_py312\Scripts\python cli.py process --input INPUT_VIDEOS/example.mp4 --output OUTPUT_VIDEOS --max-words 3 --no-punctuation

# Extract clips with a local Ollama model
venv_py312\Scripts\python cli.py extract --input INPUT_VIDEOS/example.mp4 --llm-model llama3.1:8b --max-clips 5

# Extract + caption in one pass (single-pass mode)
venv_py312\Scripts\python cli.py extract --input INPUT_VIDEOS/example.mp4 \
    --llm-model llama3.1:8b --add-captions --single-pass --max-clips 5 \
    --diarize --speaker-colors '{"SPEAKER_00":"#ff0000","SPEAKER_01":"#00ffff"}'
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

## Tech Stack

| Component | Version | Notes |
|-----------|---------|-------|
| Python | 3.12.x | Required by WhisperX ≥3.7.4 |
| PyTorch | 2.8.0+cu126 | CUDA 12.6 GPU build |
| WhisperX | 3.8.7rc1 | From git main branch |
| pyannote.audio | 4.0.7 | Speaker diarization (community-1 model) |
| Transformers | ≥4.48.0 | HuggingFace models |
| moviepy | 2.x | Video processing |
| ffmpeg | 8.0+ | System install recommended (via Chocolatey) |

## Requirements

- Python 3.12+
- NVIDIA GPU with CUDA 12.6+ (for WhisperX + NVENC encoding)
- [ffmpeg](https://ffmpeg.org/) (system install recommended over bundled)
- [Ollama](https://ollama.com) for local LLM clip extraction
- [HuggingFace token](https://huggingface.co/settings/tokens) — accept gated model conditions for [pyannote/speaker-diarization-community-1](https://hf.co/pyannote/speaker-diarization-community-1)

## License

See LICENSE.md
