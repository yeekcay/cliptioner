<p align="center">
  <img src="branding/app-icon-256.png" alt="Cliptioner Logo" width="96" height="96">
</p>

<h1 align="center">Cliptioner</h1>

<p align="center">
  <strong>Turn long videos into captioned, vertical clips — automatically.</strong><br>
  Word-accurate captions with active-word highlighting, speaker colors, face-tracking smart crop, and AI highlight extraction. Runs locally on your PC.
</p>

<p align="center">
  <a href="https://github.com/yeekcay/cliptioner/releases"><img src="https://img.shields.io/github/v/release/yeekcay/cliptioner?style=flat-square&label=release&color=005fb8" alt="Release"></a>
  <img src="https://img.shields.io/badge/platform-Windows%2010%2F11-0078D4?style=flat-square" alt="Platform: Windows 10/11">
  <img src="https://img.shields.io/badge/python-3.12%2B-3776AB?style=flat-square" alt="Python 3.12+">
  <img src="https://img.shields.io/badge/GPU-CUDA%20%2F%20NVENC-76B900?style=flat-square" alt="NVIDIA CUDA / NVENC">
  <a href="LICENSE.md"><img src="https://img.shields.io/badge/license-CC%20BY--NC--SA%204.0-lightgrey?style=flat-square" alt="License"></a>
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#features">Features</a> ·
  <a href="#performance">Performance</a> ·
  <a href="#ai-options">AI Options</a> ·
  <a href="#cli">CLI</a> ·
  <a href="docs/ARCHITECTURE.md">Architecture</a>
</p>

<p align="center">
  <img src="branding/banner.png" alt="Cliptioner" width="760">
</p>

---

## Features

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>Word-Perfect Captions</h3>
      <ul>
        <li><strong>WhisperX</strong> forced alignment (<code>large-v3</code>, <code>large-v3-turbo</code>, and lighter models) with automatic caching</li>
        <li><strong>Active-word highlighting</strong> — Shorts/Reels-style spoken-word pop rendered in pure ASS at zero extra encode cost</li>
        <li><strong>Smart line breaking</strong> on sentence boundaries, pauses, word count, and character width with zero overlapping captions</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>AI Clip Extraction</h3>
      <ul>
        <li><strong>Local &amp; private</strong> with <a href="https://ollama.com">Ollama</a>, or <strong>cloud models</strong> via <a href="https://openrouter.ai">OpenRouter</a> (parallel chunk analysis)</li>
        <li>Snaps cuts to natural phrase/sentence boundaries, merges cross-chunk clips, and ranks highlights</li>
        <li>Tracks clip history per video so re-runs never repeat moments you already extracted</li>
      </ul>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>Speaker Colors &amp; Smart Crop</h3>
      <ul>
        <li>Optional <strong>pyannote</strong> diarization with voice band-pass filtering, embedding cluster merging, and automatic speaker cleanup</li>
        <li>Consistent speaker numbering (Speaker 1 = primary speaker) with customizable colors</li>
        <li><strong>Single-pass Smart Crop</strong> detects faces, camera cuts, and mouth motion to keep the active speaker framed in 9:16</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>Fast FFmpeg Pipeline</h3>
      <ul>
        <li><strong>Single-pass parallel rendering</strong> — seek, crop, burn ASS captions, and mix audio in one FFmpeg call per clip</li>
        <li><strong>NVIDIA NVENC</strong> hardware encoding with automatic CPU (<code>libx264</code>) fallback</li>
        <li>Intro/outro SFX, sequential or looped background music, and <code>xfade</code> extend transitions</li>
      </ul>
    </td>
  </tr>
</table>

---

## Performance

Real-world timings measured on an **NVIDIA RTX 4070** (local WhisperX `large-v3`, pyannote speaker diarization, local Ollama `llama3.1:8b`, NVENC parallel single-pass rendering):

| Workflow | Input | Output | Total Time | Breakdown |
|---|---|---|---|---|
| **AI clip extraction (first run)** | 2 h 15 m VOD | 10 vertical 1080×1920 clips (speaker colors + word highlight + music) | **5.5 min** | Transcribe & diarize: 4.1 min · AI pick: 30 s · Render: 55 s |
| **AI clip extraction (re-run, cached)** | 2 h 15 m VOD | 10 *new* non-overlapping clips (~14 min total footage) | **1.2 min (73 s)** | Cache load: 0.0 s · AI pick: 24 s · Render: 50 s (~17× realtime) |
| **Caption + Smart Crop** | 91 s podcast clip | 1080×1920 active-speaker reframed video | **13 s** | Face/cut tracking: 7 s · NVENC render: 5 s |

> Re-running the same VOD to pull fresh batches of clips skips transcription entirely — and Ollama starts silently on demand, unloads VRAM before NVENC starts, and shuts down automatically when done.

---

## Screenshots

<table>
  <tr>
    <td><img src="docs/screenshots/start-light.png" alt="Start page (Light)"></td>
    <td><img src="docs/screenshots/clips-dark.png" alt="AI clips settings (Dark)"></td>
  </tr>
  <tr>
    <td><img src="docs/screenshots/video-light.png" alt="Video settings (Light)"></td>
    <td><img src="docs/screenshots/settings-dark.png" alt="Settings and system check (Dark)"></td>
  </tr>
</table>

---

## Install

### Windows Installer *(recommended)*

Download **`Cliptioner_Setup_*.exe`** from the [latest release](https://github.com/yeekcay/cliptioner/releases) and run it.

- **Lightweight download** — on first launch, Cliptioner automatically sets up Python 3.12, PyTorch (CUDA on NVIDIA GPUs, CPU otherwise), WhisperX, and FFmpeg in one step.
- **No admin rights needed** — installs to `%LOCALAPPDATA%\Programs\Cliptioner` with Start Menu and optional Desktop shortcuts.
- **Optional Ollama** — offered automatically via `winget` for local AI clip picking.

### Run from Source

Requires **Python 3.12+** and **FFmpeg** on `PATH`.

```bash
git clone https://github.com/yeekcay/cliptioner.git
cd cliptioner

py -3.12 -m venv venv_py312
venv_py312\Scripts\activate

# NVIDIA GPU (CUDA 12.6):
pip install torch==2.8.0+cu126 torchvision==0.23.0+cu126 torchaudio==2.8.0+cu126 --index-url https://download.pytorch.org/whl/cu126
# CPU only:
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

pip install git+https://github.com/m-bain/whisperX.git@main
pip install -r requirements.txt

python ui.py
```

---

## AI Options

Both AI integrations are **completely optional** — you can caption any video without an account or API key.

| Feature | Provider | Free? | Runs Locally? |
|---|---|---|---|
| **Finding clips** | [Ollama](https://ollama.com) (`llama3.1:8b`, `qwen2.5:7b`, etc.) **or** [OpenRouter](https://openrouter.ai) | Ollama: Yes · OpenRouter: Free tier available | Ollama: Yes · OpenRouter: No |
| **Speaker colors** | [Hugging Face](https://huggingface.co) token for `pyannote/speaker-diarization-community-1` | Yes | Yes (downloads once) |

<details>
<summary><strong>Setup: Hugging Face token (optional, ~2 min — for speaker colors)</strong></summary>

1. Create a free account at [huggingface.co/join](https://huggingface.co/join)
2. Accept model terms at [pyannote/speaker-diarization-community-1](https://hf.co/pyannote/speaker-diarization-community-1)
3. Create a **Read** token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
4. Paste it into **Settings → Hugging Face token** in the app (or set `HUGGINGFACE_TOKEN=...` in `.env`)

</details>

<details>
<summary><strong>Setup: Ollama (optional — for free, private local AI clip picking)</strong></summary>

Install from [ollama.com](https://ollama.com), then pull a model:

```bash
ollama pull llama3.1:8b     # recommended starting point
```

Also works well with `qwen2.5:7b`, `deepseek-r1:14b`, and `mistral`. Cliptioner auto-starts Ollama when needed and lets you choose any installed model from the **AI clips** page.

</details>

---

## Quick Start

1. Launch **Cliptioner** → choose **Caption a video** or **Find clips with AI** on the **Start** page
2. Select your input video and speech model (`large-v3-turbo` for fast GPU runs, `large-v3` for maximum accuracy)
3. Customize **AI clips**, **Captions**, **Speakers**, **Video**, or **Audio** (all options persist across launches)
4. Press **Start** and track live progress on the **Activity** page

---

## CLI

Every desktop option is available on the command line for scripting and batch workflows:

```bash
# Caption a video in 9:16 with face-tracking smart crop, speaker colors, and spoken-word highlight
python cli.py process --input video.mp4 --orientation vertical --smart-crop --diarize --word-highlight

# Find clips locally with Ollama and render them in parallel single-pass mode
python cli.py extract --input podcast.mp4 --llm-model llama3.1:8b \
  --whisper-model large-v3-turbo --add-captions --single-pass \
  --max-clips 10 --separate-clips --smart-crop --diarize

# Use OpenRouter cloud models (reads OPENROUTER_API_KEY from .env)
python cli.py extract --input podcast.mp4 --use-openrouter \
  --openrouter-model google/gemini-2.0-flash-exp:free --add-captions --single-pass
```

See **[docs/CLI.md](docs/CLI.md)** for all flags and **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** for a full technical breakdown of the pipeline.

---

## Requirements

| | Minimum | Recommended |
|---|---|---|
| **OS** | Windows 10 (64-bit) | Windows 11 |
| **GPU** | None (CPU mode) | NVIDIA GPU with CUDA + NVENC |
| **RAM** | 8 GB | 16 GB+ |
| **Disk** | ~10 GB free | ~15 GB (models + temp files) |
| **FFmpeg** | Auto-installed by the Windows installer | On `PATH` for source installs |

<details>
<summary><strong>Troubleshooting &amp; Building the Installer</strong></summary>

- **"ffmpeg is missing"** — Reinstall via the Windows installer, or run `winget install Gyan.FFmpeg`.
- **Speaker colors are disabled** — Add a free Hugging Face Read token under **Settings**.
- **First-run setup failed** — Open `%LOCALAPPDATA%\Programs\Cliptioner` and run `setup.bat` to inspect the output.
- **Build the installer yourself** — Install [Inno Setup 6](https://jrsoftware.org/isinfo.php) and run `installer\build_installer.bat`.

</details>

---

## Credits & License

Cliptioner originally started as a heavily modified fork of [Short-Video-Creator](https://github.com/sw-aka/Short-Video-Creator) and has since been substantially rewritten with WhisperX alignment, pyannote speaker diarization, LLM clip extraction, single-pass FFmpeg ASS rendering, active-speaker smart crop, and a native desktop UI.

Built with [WhisperX](https://github.com/m-bain/whisperX) · [pyannote.audio](https://github.com/pyannote/pyannote-audio) · [faster-whisper](https://github.com/SYSTRAN/faster-whisper) · [FFmpeg](https://ffmpeg.org) · [Ollama](https://ollama.com) · [OpenRouter](https://openrouter.ai) · Clip selection inspired by [FunClip](https://github.com/modelscope/FunClip).

Licensed under **[CC BY-NC-SA 4.0](LICENSE.md)** — free for non-commercial use with attribution.
