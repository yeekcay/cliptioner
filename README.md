# Cliptioner

AI-powered video captioning and clip extraction tool. Burn-in word-level captions with WhisperX, or extract highlights from long videos using LLM analysis. Includes a web UI and CLI.

## Features

- **WhisperX transcription** with word-level timestamps and speaker diarization (pyannote)
- **ffmpeg-based caption rendering** with ASS subtitles, GPU (NVENC) + CPU fallback
- **LLM clip extraction** via Ollama (local) or OpenRouter (cloud)
- **Single-pass mode** — extract + caption clips in one ffmpeg call (~40% faster)
- **Speaker diarization** with customizable per-speaker caption colors
- **Audio overlays** — intro swooshes, background music, outro transitions
- **Clip history** — avoid or eliminate previously found clips across runs
- **Boundary snapping** — clip start/end snapped to sentence boundaries to avoid mid-sentence cuts
- **Web UI** with real-time log streaming and all workflow options
- **CLI** for batch processing and scripting

## Prerequisites

### System Requirements

- **Python 3.12+**
- **NVIDIA GPU** with CUDA 12.6+ (for WhisperX transcription + NVENC encoding)
- **ffmpeg 6.0+** (system install recommended)

### External Dependencies

#### 1. ffmpeg

Install ffmpeg system-wide. On Windows, use [Chocolatey](https://chocolatey.org):

```bash
choco install ffmpeg
```

On Linux: `sudo apt install ffmpeg`  
On macOS: `brew install ffmpeg`

Verify: `ffmpeg -version` should show 6.0 or higher.

#### 2. HuggingFace Token (for speaker diarization)

The app uses [pyannote/speaker-diarization-community-1](https://hf.co/pyannote/speaker-diarization-community-1) for speaker diarization. This is a **gated model** — you must:

1. Create a free [HuggingFace account](https://huggingface.co/join)
2. Go to [pyannote/speaker-diarization-community-1](https://hf.co/pyannote/speaker-diarization-community-1) and accept the model conditions
3. Generate an access token at [Settings → Access Tokens](https://huggingface.co/settings/tokens) (use a **Read** token)
4. Put the token in your `.env` file (see setup below)

#### 3. Ollama (for local LLM clip extraction)

[Ollama](https://ollama.com) runs LLMs locally for clip extraction. Install it from [ollama.com](https://ollama.com/download).

After installing, pull a model:

```bash
# Recommended: fast and capable
ollama pull llama3.1:8b

# Alternatives (larger, slower):
ollama pull qwen3:8b
ollama pull deepseek-r1:14b
```

The app automatically starts Ollama if it's not running. Default model is `llama3.1:8b` — change it in `config.py` or via `--llm-model` / the UI dropdown.

#### 4. OpenRouter (optional — cloud LLM alternative)

Instead of running a local LLM, you can use [OpenRouter](https://openrouter.ai) for cloud-based models (some are free):

1. Create an account at [openrouter.ai](https://openrouter.ai)
2. Get an API key from [Keys page](https://openrouter.ai/keys)
3. Put it in your `.env` file

Free models that work well:
- `nousresearch/hermes-3-llama-3.1-405b:free`
- `google/gemini-2.0-flash-exp:free`

## Installation

```bash
# Clone the repo
git clone https://github.com/yeekcay/cliptioner.git
cd cliptioner

# Create virtual environment with Python 3.12
py -3.12 -m venv venv_py312
# Linux/Mac: python3.12 -m venv venv_py312

# Activate it
venv_py312\Scripts\activate        # Windows
source venv_py312/bin/activate     # Linux/Mac

# Install CUDA torch stack first (CUDA 12.6)
pip install torch==2.8.0+cu126 torchvision==0.23.0+cu126 torchaudio==2.8.0+cu126 \
    --index-url https://download.pytorch.org/whl/cu126

# Install WhisperX from git (required for pyannote 4.x compatibility)
pip install git+https://github.com/m-bain/whisperX.git@main

# Install remaining dependencies
pip install -r requirements.txt
```

### Environment Setup

Copy `.env.example` to `.env` and fill in your tokens:

```bash
cp .env.example .env
```

```
HUGGINGFACE_TOKEN=your_huggingface_token_here
OPENROUTER_API_KEY=your_openrouter_api_key_here
```

The HuggingFace token is required for speaker diarization. The OpenRouter key is only needed if you use cloud LLM models instead of local Ollama.

## Usage

### Web UI

```bash
python ui.py
```

This launches a **desktop app window** (via pywebview) with the UI served by an embedded Flask server. Also accessible in any browser at http://localhost:5000

The UI provides:
- File pickers for input video, output folder, background audio
- LLM model selection (Ollama or OpenRouter)
- Caption settings (max words, punctuation, position, orientation)
- Speaker diarization with color pickers per speaker
- Audio overlay settings (intro, background, outro)
- Clip history avoidance and elimination options
- Real-time log streaming

### CLI

```bash
# Add captions to a video
python cli.py process --input video.mp4 --output OUTPUT_VIDEOS --max-words 3 --no-punctuation

# Extract clips with a local Ollama model
python cli.py extract --input long_video.mp4 --llm-model llama3.1:8b --max-clips 10

# Extract + caption in one pass with diarization and audio overlays
python cli.py extract --input long_video.mp4 \
    --llm-model llama3.1:8b --add-captions --single-pass \
    --max-clips 20 --min-duration 15 --max-duration 170 \
    --sort-by-rating --separate-clips \
    --diarize --min-speakers 2 --max-speakers 2 \
    --speaker-colors '{"SPEAKER_00":"#ffffff","SPEAKER_01":"#ffd700"}' \
    --max-words 3 --no-punctuation --caption-position center \
    --orientation vertical --skip-first-seconds 540 \
    --intro-audio swoosh.mp3 \
    --bg-audio background_music.mp3 --bg-volume 0.15 --bg-loop \
    --avoid-previous-clips --eliminate-previous-clips

# Use OpenRouter instead of Ollama
python cli.py extract --input long_video.mp4 \
    --use-openrouter \
    --openrouter-key $OPENROUTER_API_KEY \
    --openrouter-model nousresearch/hermes-3-llama-3.1-405b:free
```

See [docs/CLI.md](docs/CLI.md) for the full CLI reference.

## How It Works

### Captioning Pipeline

1. **Transcription**: WhisperX (large-v3) transcribes the video audio → word-level timestamps
2. **Diarization**: pyannote community-1 assigns speaker labels to each word
3. **Caption grouping**: Words are grouped into captions by speaker changes, natural pauses, and max word count
4. **Rendering**: ffmpeg burns ASS subtitles into the video with per-speaker colors, scaling/cropping to the target orientation

### Clip Extraction Pipeline

1. **Transcription** — same as above (cached for reuse)
2. **LLM analysis**: The transcript is split into ~15-minute chunks. Each chunk is sent to the LLM with instructions to find interesting moments. The LLM returns clip suggestions with start/end times, titles, and ratings.
3. **Post-processing**:
   - Clip boundaries are **snapped to nearest sentence boundaries** in the transcription to avoid mid-sentence cuts
   - Overlapping clips are merged (unless merging would exceed max duration)
   - Clips exceeding max duration are trimmed to the nearest sentence boundary
   - Clips are filtered by min/max duration and sorted by rating
4. **Extraction + captioning**: Each clip is extracted and captioned in a single ffmpeg pass (single-pass mode) or separately (two-step mode)

### Clip History

The app saves a history of extracted clips per video. On subsequent runs:
- **Avoid previously found clips**: Adds instructions to the LLM prompt to not suggest the same clips
- **Eliminate previously found clips**: Programmatically filters out any clips that overlap with history, even if the LLM ignores the avoidance instructions

## Project Structure

```
cliptioner/
├── ui.py                          # Web UI (Flask + pywebview)
├── cli.py                         # CLI entry point (Typer)
├── config.py                      # Configuration (models, paths, settings)
├── main.py                        # Core processing (VideoCreation class, WhisperX)
├── requirements.txt
├── .env.example
│
├── modules/
│   ├── captioner/
│   │   ├── ffmpeg_renderer.py     # ASS caption rendering + clip extraction via ffmpeg
│   │   └── caption_groups.py      # Word grouping into captions
│   └── clipper/
│       └── llm_clipper.py         # LLM-driven clip extraction + boundary snapping
│
├── FONTS/                         # Caption fonts (included)
├── docs/CLI.md                    # CLI reference
└── LICENSE.md                     # CC BY-NC-SA 4.0
```

## Configuration

Edit `config.py` to customize:
- **WhisperX model**: `large-v3` by default (options: tiny, base, small, medium, large-v2, large-v3)
- **Caption font, size, position** (top/center/bottom)
- **GPU encoding**: NVENC preset, codec, quality
- **LLM defaults**: model, max clips, duration range
- **Speaker colors**: hex color per speaker ID
- **Audio overlay**: intro/outro/background audio paths, volume, loop, transitions
- **Output paths**: input/output/transcription directories

## Tech Stack

| Component | Version | Notes |
|-----------|---------|-------|
| Python | 3.12+ | Required by WhisperX |
| PyTorch | 2.8.0+cu126 | CUDA 12.6 GPU build |
| WhisperX | 3.8.7+ | From git main branch |
| pyannote.audio | 4.0+ | Speaker diarization (community-1 model) |
| ffmpeg | 6.0+ | System install recommended |
| Ollama | 0.4+ | Local LLM inference |
| Flask + pywebview | — | Desktop web UI |

## Credits

This project is a heavily modified fork of **[Short-Video-Creator](https://github.com/sw-aka/Short-Video-Creator)** by [sw-aka](https://github.com/sw-aka), which provided the original project structure, background video compositing, and caption rendering foundation. The codebase has been substantially rewritten and extended with:

- WhisperX word-level transcription replacing Parakeet/onnx-asr
- pyannote speaker diarization with per-speaker caption colors
- LLM-driven clip extraction (Ollama/OpenRouter) with boundary snapping and merge logic
- Single-pass extract + caption ffmpeg pipeline
- Audio overlay system (intro/outro/background music)
- Clip history with avoidance and elimination
- Flask + pywebview desktop UI

The LLM-assisted clipping concept was inspired by **[FunClip](https://github.com/modelscope/FunClip)** by [ModelScope](https://github.com/modelscope) (Alibaba Tongyi Speech Lab).

This project also builds on the following open-source projects:

- **[WhisperX](https://github.com/m-bain/whisperX)** by Max Bain — word-level transcription with alignment
- **[pyannote.audio](https://github.com/pyannote/pyannote-audio)** by Hervé Bredin — speaker diarization
- **[faster-whisper](https://github.com/SYSTRAN/faster-whisper)** by SYSTRAN — CTranslate2-based Whisper inference
- **[ffmpeg](https://ffmpeg.org/)** — video processing and encoding
- **[Ollama](https://ollama.com)** — local LLM runtime
- **[OpenRouter](https://openrouter.ai)** — cloud LLM API access

## License

[CC BY-NC-SA 4.0](LICENSE.md) — Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International.
