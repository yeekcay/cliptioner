# Cliptioner — Architecture & Technical Guide

**Cliptioner** is a Windows-first desktop and CLI application for turning long-form videos (podcasts, streams, walkthroughs) into captioned, short-form vertical (9:16) or horizontal (16:9) clips. It combines local speech-to-text alignment (**WhisperX**), optional speaker diarization (**pyannote.audio**), local or cloud LLM highlight selection (**Ollama** / **OpenRouter**), single-pass active-speaker face reframing (**OpenCV Haar cascades**), and hardware-accelerated **FFmpeg** ASS subtitle & audio-overlay rendering.

---

## 1. Repository Layout & Component Map

| Area | Files | Responsibility |
|---|---|---|
| **Configuration** | [`config.py`](../config.py), [`.env.example`](../.env.example) | Global defaults, frozen vs. source path resolution, `.env` loading, speaker color palette, WhisperX/diarization/LLM/caption/smart-crop/audio settings. |
| **Desktop UI** | [`ui.py`](../ui.py), [`web/index.html`](../web/index.html), [`web/app.js`](../web/app.js), [`web/app.css`](../web/app.css) | Local Flask server (`127.0.0.1:5000`) hosted in a `pywebview` native window; Windows 11 Fluent-styled multi-page UI; SSE log streaming; process-tree cancellation; Ollama/key/settings management. |
| **CLI Orchestrator** | [`cli.py`](../cli.py) | Typer CLI exposing `process` (caption whole videos) and `extract` (LLM highlight extraction + parallel single-pass or two-step captioning & concatenation). |
| **Core Transcription & Legacy Pipeline** | [`main.py`](../main.py) | Lazy-loaded WhisperX 3-stage pipeline (transcription, alignment, voice-filtered diarization), partial-hash transcription cache with Stage-3-only backfill/re-diarization, `start_process` dispatcher, and legacy MoviePy split-screen renderer. |
| **AI Clip Extractor** | [`modules/clipper/llm_clipper.py`](../modules/clipper/llm_clipper.py) | Transcript formatting & 15-min chunking, sequential Ollama / parallel OpenRouter calls, resilient JSON parsing, word-level boundary snapping, cross-chunk merging, clip history deduplication, FFmpeg raw clip extraction. |
| **Captioning & Rendering** | [`modules/captioner/ffmpeg_renderer.py`](../modules/captioner/ffmpeg_renderer.py), [`modules/captioner/caption_groups.py`](../modules/captioner/caption_groups.py), [`modules/captioner/speaker_cleanup.py`](../modules/captioner/speaker_cleanup.py), [`modules/captioner/smart_crop.py`](../modules/captioner/smart_crop.py) | Speaker label cleanup (`None`-run fill, boundary-bleed smoothing, embedding merge, deterministic ID normalization), smart sentence/width caption grouping, per-word ASS active highlighting, single-pass smart-crop planning, overlap/extend audio & `xfade` filtergraphs, NVENC/CPU encoding. |
| **Windows Packaging** | [`installer/installer.iss`](../installer/installer.iss), [`installer/Cliptioner.cs`](../installer/Cliptioner.cs), [`installer/setup.ps1`](../installer/setup.ps1), [`installer/setup.bat`](../installer/setup.bat), [`installer/build_installer.bat`](../installer/build_installer.bat) | Lightweight Inno Setup 6 bootstrap installer + C# `winexe` launcher + first-run `uv`-based Python 3.12, CUDA/CPU PyTorch, WhisperX, FFmpeg, and optional Ollama setup. |
| **Docs & Assets** | [`docs/CLI.md`](CLI.md), `branding/`, `fonts/` | CLI reference, app icons/banners, bundled fonts (`Satoshi-Variable.ttf`, `Super Carnival.ttf`), and UI screenshots. |

---

## 2. High-Level System Architecture

```mermaid
flowchart TD
    User["User"] --> Launcher["Cliptioner.exe (C# Launcher)"]
    User --> DirectCLI["Direct CLI (python cli.py)"]

    Launcher --> UI["ui.py (pywebview + Flask 127.0.0.1:5000)"]
    UI <--> Web["web/ (Fluent HTML/CSS/JS + SSE)"]
    UI -->|"Subprocess: python cli.py (env secrets)"| CLI["cli.py (Typer: process | extract)"]
    DirectCLI --> CLI

    CLI -->|"process mode"| StartProc["main.py: start_process()"]
    CLI -->|"extract mode"| ExtractFlow["cli.py: extract()"]

    StartProc --> Transcribe["main.py: VideoCreation.get_transcription()"]
    ExtractFlow --> Transcribe

    Transcribe -->|"Cache hit / Stage-3-only backfill"| Cache["TRANSCRIPTIONS/*.json"]
    Transcribe -->|"Lazy import"| WhisperX["WhisperX (faster-whisper + wav2vec2 align)"]
    Transcribe -->|"Optional 80Hz-7.5kHz bandpass + HF token"| Pyannote["pyannote/speaker-diarization-community-1"]
    Pyannote --> Cleanup["speaker_cleanup.py (embedding merge, None fill, bleed fix, ID norm)"]

    ExtractFlow --> Clipper["llm_clipper.py: LLMClipExtractor"]
    Clipper <--> LLM["Ollama (sequential) or OpenRouter (parallel)"]
    Clipper <--> History["TRANSCRIPTIONS/*_clip_history*.json"]

    StartProc -->|"No background video"| FFmpegRender["ffmpeg_renderer.py (ASS word-highlight + crop + audio)"]
    StartProc -->|"With background video"| MoviePy["main.py: MoviePy + PIL Overlay Pipeline"]

    ExtractFlow -->|"Single-pass (parallel workers)"| FFmpegClip["ffmpeg_renderer.py: render_clip()"]
    ExtractFlow -->|"Two-step"| RawCut["llm_clipper.py: _extract_clip_ffmpeg()"]
    RawCut -->|"Parallel workers"| FFmpegRender

    FFmpegRender --> SmartCrop["smart_crop.py (single-pass OpenCV Haar + MAD cuts)"]
    FFmpegClip --> SmartCrop
    FFmpegRender --> CaptionGroups["caption_groups.py: get_caption_groups()"]
    FFmpegClip --> CaptionGroups

    FFmpegRender --> Output["OUTPUT_VIDEOS / EXTRACTED_CLIPS (.mp4)"]
    FFmpegClip --> Output
    MoviePy --> Output
```

---

## 3. End-to-End Execution Flows

### 3.1 `process` Mode (Caption Full Video(s))
Entry point: `cli.py:process()` → `_process_queue()` → `main.py:start_process()`.

1. **Input resolution**: Accepts a single video file, a directory of videos (`.mp4`, `.mov`, `.avi`, `.mkv`, `.webm`), a filename inside `INPUT_VIDEOS/`, or defaults to all videos in `INPUT_VIDEOS/`.
2. **Runtime config overrides**: `_build_config_overrides()` collects CLI flags (`ENABLE_DIARIZATION`, `FULL_RESOLUTION`, `MIN_SPEAKERS`, `MAX_SPEAKERS`, `SPEAKER_COLORS`, audio settings) and applies them via `apply_config_overrides()`.
3. **Queue execution**: Uses sequential execution when `MAX_NUMBER_OF_PROCESSES <= 1` or a single video is queued, and `ProcessPoolExecutor` with `initializer=apply_config_overrides` for multi-video batches so Windows spawned workers inherit CLI overrides.
4. **Rendering branch**:
   - **Fast FFmpeg path (default)**: Loads or generates transcription without touching MoviePy, then renders directly via `ffmpeg_renderer.render()`.
   - **Legacy MoviePy path (`--background` / `USE_BACKGROUND_VIDEO`)**: Crops the main video to `PERCENT_MAIN_CLIP` (40%) height, stacks a randomly trimmed background clip below it via `clips_array`, renders PIL RGBA text overlays, and exports with NVENC/CPU.

### 3.2 `extract` Mode (AI Clip Extraction + Optional Captioning)
Entry point: `cli.py:extract()`.

1. **Transcribe full video once**: Transcribes and diarizes the entire source video first so speaker IDs stay consistent across every extracted clip and short-clip diarization warm-up drift is avoided.
2. **LLM clip planning**: `LLMClipExtractor` chunks the transcript into 15-minute blocks, queries Ollama or OpenRouter, snaps boundaries to natural phrase/sentence breaks, merges nearby clips, ranks/deduplicates against clip history, and slices to `max_clips`.
3. **Parallel rendering strategies**:
   - **Single-pass (`--single-pass`)**: Runs `extract_clips(..., plan_only=True)` and dispatches `render_clip_ffmpeg()` across up to `config.MAX_RENDER_WORKERS` (default `2`) concurrent FFmpeg workers — each clip is sought, smart-cropped, captioned with active-word ASS subtitles, mixed with audio, and encoded in a single FFmpeg pass.
   - **Two-step (default)**: Cuts raw clips + companion `<clip>_transcription.json` files via `_extract_clip_ffmpeg()`, then captions them in parallel via `render_ffmpeg()`.
4. **Concatenation & continuous music**: When `--separate-clips` is off, per-clip background music is skipped, rendered clips are joined losslessly (`-c:v copy`) via `_concat_and_mix_clips()`, background audio is mixed smoothly across the full combined video using demuxer-level `-stream_loop -1`, and intermediate clips are removed.

---

## 4. Subsystem Deep Dives

### 4.1 Transcription, Alignment, Caching & Diarization (`main.py`)

- **Lazy ML loading**: `whisperx`, `pyannote.audio`, `moviepy`, and `PIL` are imported lazily inside the functions that use them, cutting startup time on cached runs and `--help` from ~35 s down to < 2 s.
- **Stage 1 — Transcription (`faster-whisper`)**:
  - Auto-detects CUDA vs. CPU (auto-falling back to `float32` on CPU).
  - Supports `tiny`, `base`, `small`, `medium`, `large-v2`, `large-v3`, and **`large-v3-turbo`** (near-`large-v3` accuracy at 4–6× faster speed).
  - **Windows symlink workaround**: Pre-downloads via `faster_whisper.download_model()` and hardlinks snapshot blobs into a `materialized/` folder to prevent Windows `WinError 448` / CTranslate2 symlink traversal errors.
- **Stage 2 — Forced Alignment (`whisperx.align`)**:
  - Produces word-level timestamps. Any unaligned words missing `start`/`end` are interpolated cleanly from neighboring aligned words or parent segment bounds instead of falling back to `0.0s`.
- **Stage 3 — Diarization (`pyannote/speaker-diarization-community-1`)**:
  - Applies an optional lightweight **80 Hz–7.5 kHz 4th-order Butterworth band-pass filter** (`config.DIARIZE_BANDPASS`) to suppress low-frequency game/music rumble before speaker embedding extraction.
  - Uses `exclusive_speaker_diarization` when available, merges near-identical speaker clusters via cosine similarity (`SPEAKER_MERGE_SIMILARITY = 0.75`) using Union-Find, and calls `assign_word_speakers(..., fill_nearest=True)` to avoid leaving words unlabeled at VAD boundaries.
- **Smart transcription cache**:
  - Validated with a fast partial MD5 hash (full file ≤ 500 MB, else first/middle/last 1 MB + size).
  - When diarization is enabled later or `min_speakers`/`max_speakers` changes on an already-cached video, Stages 1 & 2 are **reused** and only Stage 3 diarization is re-run and saved back to the cache.
  - Pre-sliced clipper JSON files (`_loaded_from_clipper = True`) skip full-video speaker cleanup so genuine short interjections in a clip are preserved.

### 4.2 Speaker Cleanup (`modules/captioner/speaker_cleanup.py`)

`fixup_speaker_labels()` is strictly idempotent and runs five passes over word timestamps:
1. **Tiny-cluster merging (`_merge_tiny_clusters`)**: Clusters covering `< 2%` of labeled words are treated as spillover and reassigned to the temporally nearest kept speaker.
2. **Unlabeled-run filling (`_fill_missing_speakers`)**: Operates per contiguous `speaker=None` run — runs sandwiched by the same speaker inherit that speaker; transition runs within `2.0s` of a labeled neighbor inherit the nearest qualifying side (eliminating ~95% of mid-sentence white caption flashes in noisy/gaming footage).
3. **Blip smoothing (`_smooth_blips`)**: Smooths ≤ 2-word runs from labels that never hold a sustained turn (`> 2` words), leaving genuine short interjections from real speakers untouched.
4. **Turn-boundary bleed smoothing (`_smooth_boundary_bleed`)**: Fixes single-word bleed across clear sentence boundaries (`< 0.12s` attachment vs. `≥ 0.25s` pause + sentence-ending punctuation).
5. **Deterministic speaker ID normalization (`_normalize_speaker_ids`)**: Remaps speaker labels to `SPEAKER_00`, `SPEAKER_01`, … by descending word count (ties broken by first appearance) so Speaker 1 in the UI consistently maps to the primary speaker.

### 4.3 Caption Grouping & Active-Word ASS Rendering (`caption_groups.py`, `ffmpeg_renderer.py`)

- **Smart grouping (`get_caption_groups`)**:
  - Breaks groups on speaker changes (lookahead), pauses (`> 0.5s`), word limit (`MAX_WORDS_PER_CAPTION = 3`), **sentence-ending punctuation** (`.`, `?`, `!` before stripping punctuation), and a soft **character-width cap** (`MAX_CHARS_PER_CAPTION = 22`) to prevent awkward multi-line wrapping on vertical video.
  - **Stretched final-word trimming**: Trims WhisperX end-timestamps stretched across trailing silence using a speech-rate ceiling (`min(1.8, max(0.85, 0.14 * len(word) + 0.40))`).
  - **Strict non-overlap guard**: Clamps both `caption_end` and the `0.5s` readability floor against `next_caption_start`, guaranteeing zero overlapping/vertically-stacking captions in `libass`.
  - **Majority-speaker coloring**: Uses the majority speaker of the group (`SPEAKER_DOMINANCE_THRESHOLD = 0.5`).
- **ASS subtitle rendering (`_generate_ass`)**:
  - **Active-word highlighting (`WORD_HIGHLIGHT = True`)**: Partitions each multi-word caption into adjacent, non-overlapping per-word ASS slices inside the same single FFmpeg pass — popping the currently spoken word (`\b1\fscx106\fscy106` + gold highlight in single-color mode, or full opacity vs. softened inactive words while preserving exact speaker colors in diarized mode) with **zero extra encode cost**.
  - **Readability polish**: Uses a soft drop shadow (`Shadow=3`, translucent `BackColour=&H80000000`) and Shorts/Reels/TikTok safe side margins (`MarginL=60, MarginR=60`).
- **Audio & video overlays**:
  - **Overlap mode**: Mixes intro, sequential/looped background music, and outro over clip audio via `amix=...:normalize=0` (preserving full speech volume).
  - **Extend mode**: Clones frozen first/last frames via `tpad=stop_mode=clone` at probed source FPS, joins segments with `xfade`, and aligns audio streams with `asetpts=N/SR/TB`.
  - **Zero-RAM background looping**: Uses `-stream_loop -1` at the demuxer level in both per-clip and post-concat (`mix_bg_audio_over_video`) mixing.
  - **NVENC with automatic CPU fallback**: Uses `h264_nvenc` when available and retries with `libx264` automatically on runtime NVENC failure.

### 4.4 Smart Crop (`modules/captioner/smart_crop.py`)

- **Parallel cut detection & face decoding**: Runs frame-accurate FFmpeg `scdet` (`threshold=12`) in parallel with grayscale frame decoding (`width ≤ 640`, up to `4.0 fps` capped at `4000` samples) and OpenCV Haar face detection (frontal + mirrored profile fallback), immune to handheld/close-up motion at ~0 extra wall time.
- **Active-speaker framing & stability**: Within each camera shot, clusters faces horizontally, filters static false positives by mouth-ROI motion, maps diarized speakers to the most active face (or tracks sliding-window mouth motion with `1.2×` hysteresis without diarization), applies an 8% framing deadzone (`MIN_CROP_DELTA = 0.08`) plus brief face-loss hold (`1.0 s`) so close-ups stay rock-steady, enforces `SMART_CROP_MIN_SHOT`, and compiles up to `400` crop positions into a flat FFmpeg step-sum expression (`c0 + sum(dc_k * gte(t, t_k))`) that avoids FFmpeg's nested `if()` recursion limit.

### 4.5 LLM Clip Extraction (`modules/clipper/llm_clipper.py`)

- Formats word timestamps into natural `[MM:SS]` lines, splits into 15-minute chunks (skipping trailing tails `< min_clip_duration`), and runs **parallel chunk analysis** (up to 4 workers) on OpenRouter while keeping local Ollama sequential (passing `num_ctx = 16384` and `keep_alive = 0` on the final chunk to unload VRAM before NVENC).
- Strips `<think>` blocks, JS comments, and markdown fences; parses integer or fractional `MM:SS(.ms)` / `HH:MM:SS(.ms)` / numeric timestamps; snaps start/end to true sentence boundaries (`. ? !` or long silence) with ~100 ms start pre-roll and audio tail; merges nearby clips within 30 s; and persists per-video clip history for prompt avoidance and programmatic overlap elimination.

### 4.6 Desktop UI & Bootstrap Installer (`ui.py`, `web/`, `installer/`)

- **Desktop UI**: `ui.py` runs Flask on `127.0.0.1:5000` inside `pywebview` with hidden `CREATE_NO_WINDOW` subprocess defaults under `pythonw.exe`, discovers installed Ollama models directly from disk manifests without launching a daemon, starts `ollama serve` silently on demand only for local AI jobs and shuts it down when finished, streams unbuffered child logs over SSE (`/events`), kills entire process trees on cancel (`taskkill /T /F /PID`), keeps secrets in `.env` (never returning them to the browser or placing them in `argv`), and persists UI preferences in both `localStorage` and `.ui-settings.json`.
- **Windows installer**: `installer/build_installer.bat` compiles `Cliptioner.cs` into a ~53 KB icon-embedded launcher and packages the app + `uv.exe` into `Cliptioner_Setup_1.1.0.exe` (~16 MB). On first launch, `setup.ps1` installs Python 3.12, WhisperX, `requirements.txt`, CUDA or CPU PyTorch (auto-detected via `Win32_VideoController`), FFmpeg, and optionally Ollama.
