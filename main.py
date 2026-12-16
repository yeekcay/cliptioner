import gc
import math
import multiprocessing
import os
import random
import shutil
import time
import logging
import subprocess
from typing import Any
import numpy as np

from modules.captioner.caption_groups import get_caption_groups
from modules.captioner.ffmpeg_renderer import render as render_ffmpeg
from modules.captioner.speaker_cleanup import fixup_speaker_labels

import config
from config import (
    BACKGROUND_VIDEOS_DIR,
    FONT_BORDER_WEIGHT,
    FONTS_DIR,
    FONT_NAME,
    FONT_SIZE,
    TEXT_PADDING,
    INPUT_VIDEOS_DIR,
    MAX_NUMBER_OF_PROCESSES,
    OUTPUT_VIDEOS_DIR,
    PERCENT_MAIN_CLIP,
    MAX_WORDS_PER_CAPTION,
    REMOVE_PUNCTUATION,
    CAPTION_POSITION_TOP,
    CAPTION_POSITION_CENTER,
    CAPTION_POSITION_BOTTOM,
    LANGUAGE,
    NUM_THREADS,
    USE_BACKGROUND_VIDEO,
    CAPTION_START_OFFSET,
    MIN_CAPTION_DURATION,
    LLM_MODEL,
    LLM_MAX_CLIPS,
    LLM_MIN_CLIP_DURATION,
    LLM_MAX_CLIP_DURATION,
    USE_OPENROUTER,
    OPENROUTER_API_KEY,
    OPENROUTER_MODEL,
    # WhisperX settings
    USE_WHISPERX,
    WHISPERX_MODEL,
    COMPUTE_TYPE,
    BATCH_SIZE,
    HUGGINGFACE_TOKEN,
    SHOW_SPEAKER_LABELS,
    SPEAKER_DOMINANCE_THRESHOLD,
    get_speaker_color,
    DEFAULT_SPEAKER_COLOR,
    USE_GPU_ENCODING,
    VIDEO_CODEC_NVENC,
    VIDEO_CODEC_CPU,
    ENCODING_PRESET,
    TRANSCRIPTIONS_DIR
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def _materialize_hf_snapshot(snapshot_dir: str) -> str:
    """Hardlink (or copy) a Hugging Face snapshot into a symlink-free directory.

    On Windows, huggingface_hub recreates snapshot symlinks on download/check and
    Windows can refuse to traverse fresh symlinks (WinError 448 / Errno 22).
    Reading link strings via os.readlink() avoids traversing the symlink and
    hardlinking the underlying blob takes no extra disk space.
    """
    stable = os.path.join(
        os.path.dirname(os.path.dirname(snapshot_dir)),
        'materialized',
        os.path.basename(snapshot_dir),
    )
    for root, _, files in os.walk(snapshot_dir):
        rel = os.path.relpath(root, snapshot_dir)
        dst_dir = os.path.join(stable, rel) if rel != '.' else stable
        os.makedirs(dst_dir, exist_ok=True)
        for fname in files:
            src = os.path.join(root, fname)
            if os.path.islink(src):
                src = os.path.normpath(os.path.join(root, os.readlink(src)))
            dst = os.path.join(dst_dir, fname)
            if not os.path.exists(dst):
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy2(src, dst)
    return stable


def find_cached_diarization_dir(repo_id: str = "pyannote/speaker-diarization-community-1"):
    """Return a local materialized pyannote model dir if already cached, else None."""
    hub_candidates = []
    if os.environ.get('HUGGINGFACE_HUB_CACHE'):
        hub_candidates.append(os.environ['HUGGINGFACE_HUB_CACHE'])
    if os.environ.get('HF_HOME'):
        hub_candidates.append(os.path.join(os.environ['HF_HOME'], 'hub'))
    hub_candidates.append(os.path.join(os.path.expanduser('~'), '.cache', 'huggingface', 'hub'))

    repo_folder = 'models--' + repo_id.replace('/', '--')
    seen = set()
    for hub in hub_candidates:
        hub = os.path.normpath(hub)
        if hub in seen:
            continue
        seen.add(hub)
        repo_dir = os.path.join(hub, repo_folder)
        if not os.path.isdir(repo_dir):
            continue

        # 1. Prefer an already-materialized snapshot with config.yaml
        mat_root = os.path.join(repo_dir, 'materialized')
        if os.path.isdir(mat_root):
            for entry in sorted(os.listdir(mat_root), reverse=True):
                cand = os.path.join(mat_root, entry)
                if os.path.isfile(os.path.join(cand, 'config.yaml')):
                    return cand

        # 2. Materialize an existing HF snapshot without requiring network/token
        snap_root = os.path.join(repo_dir, 'snapshots')
        if os.path.isdir(snap_root):
            for entry in sorted(os.listdir(snap_root), reverse=True):
                snap = os.path.join(snap_root, entry)
                cfg_entry = os.path.join(snap, 'config.yaml')
                if os.path.isdir(snap) and (os.path.islink(cfg_entry) or os.path.exists(cfg_entry)):
                    try:
                        return _materialize_hf_snapshot(snap)
                    except Exception as err:
                        logging.warning(f'Could not materialize cached pyannote snapshot: {err}')
    return None


def _can_diarize() -> bool:
    """True when diarization is enabled and either a token or local cached model is available."""
    return bool(config.ENABLE_DIARIZATION and (config.HUGGINGFACE_TOKEN or find_cached_diarization_dir()))


# Helper Functions
def detect_device():
    """Detect if CUDA GPU is available, otherwise use CPU."""
    try:
        import torch
        if torch.cuda.is_available():
            logging.info("CUDA GPU detected - using GPU acceleration")
            return "cuda"
        else:
            logging.info("No CUDA GPU detected - using CPU")
            return "cpu"
    except ImportError:
        logging.warning("PyTorch not found - defaulting to CPU")
        return "cpu"

class VideoTools:
    # Initialize the VideoTools class with a VideoFileClip
    clip: Any = None

    def __init__(self, clip: Any) -> None:
        """Constructor to initialize the VideoFileClip."""
        self.clip = clip

    def __del__(self) -> None:
        """Destructor to clean up resources."""
        clip = getattr(self, 'clip', None)
        if clip:
            try:
                clip.close()
            except Exception:
                pass
            self.clip = None

    def crop(self, width: int, height: int) -> Any:
        """Crop the video clip to the specified width and height.

        Args:
            width (int): The desired width of the cropped video.
            height (int): The desired height of the cropped video.

        Returns:
            VideoFileClip: The cropped video clip.
        """
        from moviepy import vfx
        # Get the original dimensions of the video clip
        original_width, original_height = self.clip.size

        # Calculate the change ratios for width and height
        width_change_ratio = width / original_width
        height_change_ratio = height / original_height

        # Determine the maximum ratio to maintain aspect ratio
        max_ratio = max(width_change_ratio, height_change_ratio)

        # Resize the clip based on the maximum ratio
        self.clip = self.clip.resized((
            original_width * max_ratio,
            original_height * max_ratio,
        ))

        # Get the new dimensions after resizing
        new_width, new_height = self.clip.size

        # Crop the video based on the aspect ratio
        if width_change_ratio > height_change_ratio:
            # Calculate the vertical crop
            height_change = new_height - height
            new_y1 = round(height_change / 2)  # Calculate the starting y-coordinate
            new_y2 = min(new_y1 + height, new_height)  # Calculate the ending y-coordinate
            self.clip = self.clip.with_effects([vfx.Crop(y1=new_y1, y2=new_y2)])
        elif height_change_ratio > width_change_ratio:
            # Calculate the horizontal crop
            width_change = new_width - width
            new_x1 = round(width_change / 2)  # Calculate the starting x-coordinate
            new_x2 = min(new_x1 + width, new_width)  # Calculate the ending x-coordinate
            self.clip = self.clip.with_effects([vfx.Crop(x1=new_x1, x2=new_x2)])
            self.clip = self.clip.resized((width, height))

        return self.clip  # Return the cropped video clip


class Tools:
    @staticmethod
    def round_down(num: float, decimals: int = 0) -> float:
        """
        Rounds down a number to a specified number of decimal places.

        :param num: The number to round down.
        :param decimals: The number of decimal places to round to (default is 0).
        :return: The rounded down number.
        """
        return math.floor(num * 10 ** decimals) / 10 ** decimals

class BackgroudVideo:
    @staticmethod
    def get_clip(duration: float, background_path: str = None) -> Any:
        """
        Retrieves a background video clip, trims it to the specified duration,
        and crops it to the target resolution.

        :param duration: The desired duration of the video clip.
        :param background_path: Optional path to a specific background video. If None, selects randomly.
        :return: A cropped and trimmed VideoFileClip object.
        """
        from moviepy import VideoFileClip
        # Select a clip - either specified or random
        if background_path:
            full_clip = VideoFileClip(background_path)
        else:
            full_clip = VideoFileClip(BackgroudVideo.select_clip())
        
        # Trim the selected clip to the specified duration
        trimmed_clip = BackgroudVideo.trim_clip(full_clip, duration)

        # Crop the trimmed clip to 90% of its width
        width, height = trimmed_clip.size
        trimmed_clip = VideoTools(trimmed_clip).crop(round(width * 0.9), height)

        # Get the target resolution for the final clip
        target_resolution = BackgroudVideo.get_target_resolution()
        
        # Crop the trimmed clip to the target resolution
        cropped_clip = VideoTools(trimmed_clip).crop(target_resolution[0], target_resolution[1])

        # Return the cropped clip without audio
        return cropped_clip.without_audio()
    
    @staticmethod
    def select_clip() -> str:
        """
        Selects a random video clip from the background videos directory.

        :return: The file path of the selected video clip.
        """
        clips = os.listdir(BACKGROUND_VIDEOS_DIR)
        clip = random.choice(clips)
        return os.path.join(BACKGROUND_VIDEOS_DIR, clip)
    
    @staticmethod
    def trim_clip(clip: Any, duration: float) -> Any:
        """
        Trims a video clip to a specified duration.

        :param clip: The VideoFileClip to trim.
        :param duration: The desired duration of the trimmed clip.
        :return: A trimmed VideoFileClip object.
        :raises ValueError: If the clip's duration is less than the specified duration.
        """
        if clip.duration < duration:
            raise ValueError(f"Clip duration {clip.duration} is less than duration {duration}")
        
        # Randomly select a start time for the subclip
        clip_start_time = Tools.round_down(random.uniform(0, clip.duration - duration))
        return clip.subclipped(clip_start_time, clip_start_time + duration)

    @staticmethod
    def get_target_resolution():
        """
        Calculates the target resolution for the video clip based on the full resolution
        and the percentage reduction for the main clip.

        :return: A tuple containing the target width and height.
        """
        return (
            config.FULL_RESOLUTION[0], 
            round(config.FULL_RESOLUTION[1] * (1 - (PERCENT_MAIN_CLIP / 100)))
        )
    
    @staticmethod
    def format_all_background_clips():
        """
        Formats all background video clips in the specified directory by cropping them
        to the full resolution and saving them back to the directory.

        :return: None
        """
        from moviepy import VideoFileClip
        clips = os.listdir(BACKGROUND_VIDEOS_DIR)
        for clip_name in clips:
            # Load each clip and crop it to the full resolution
            clip = VideoFileClip(os.path.join(BACKGROUND_VIDEOS_DIR, clip_name))
            clip = VideoTools(clip).crop(config.FULL_RESOLUTION[0], config.FULL_RESOLUTION[1])

            # Save the formatted clip back to the directory
            clip.write_videofile(os.path.join(BACKGROUND_VIDEOS_DIR, clip_name), codec="libx264", audio_codec="aac")
            
class VideoCreation:
    # Class attributes for video and audio clips
    clip = None
    audio = None
    background_clip = None
    background_path = None
    caption_position = None
    single_color = False
    max_words = None
    remove_punctuation = False

    def __init__(self, clip: Any = None, background_path: str = None, caption_position: str = None, single_color: bool = False, max_words: int = None, remove_punctuation: bool = None, video_path: str = None, whisper_model: str = None) -> None:
        # Initialize the VideoCreation object with a video clip
        self.clip = clip
        self.audio = clip.audio if clip is not None else None  # Extract audio from the video clip
        self.background_path = background_path  # Store background path for later use
        self.caption_position = caption_position  # Store caption position for later use
        self.single_color = single_color  # Store single color mode flag
        self.max_words = max_words if max_words is not None else MAX_WORDS_PER_CAPTION  # Store max words per caption
        self.remove_punctuation = remove_punctuation if remove_punctuation is not None else REMOVE_PUNCTUATION  # Store punctuation setting
        self.video_path = video_path  # Store video path for transcription lookup
        self.whisper_model = whisper_model if whisper_model else WHISPERX_MODEL
        self._loaded_from_clipper = False
        self._needs_diarization = False

    def __del__(self) -> None:
        # Clean up resources by closing video and background clips
        clip = getattr(self, 'clip', None)
        if clip:
            try:
                clip.close()
            except Exception:
                pass
            self.clip = None
        bg = getattr(self, 'background_clip', None)
        if bg:
            try:
                bg.close()
            except Exception:
                pass
            self.background_clip = None

    def get_transcription(self):
        """Load or generate the transcription for this video."""
        transcription = self.load_saved_transcription()
        if transcription:
            logging.info("✅ Using saved transcription (cached)")
            # Clip slices from the clipper derive from an already-cleaned parent
            # transcription; re-running fixup on a short slice would mislabel
            # real single-word interjections as ghost clusters.
            if self._loaded_from_clipper:
                return transcription
            # A cache saved without speaker labels (e.g. before HF token or
            # with --no-diarize) or with different speaker-count hints can run
            # just Stage 3 diarization and update the cache instead of
            # re-transcribing Stages 1 & 2.
            needs_diar = (
                _can_diarize()
                and self.video_path
                and (self._needs_diarization or not any(w.get('speaker') for w in transcription))
            )
            if needs_diar:
                try:
                    import whisperx
                    from whisperx.diarize import assign_word_speakers
                    logging.info("Running speaker diarization (Stage 3) on cached transcription...")
                    audio_data = whisperx.load_audio(self.video_path)
                    diarize_df = self._run_diarization(audio_data)
                    if diarize_df is not None:
                        ts_words = [w for w in transcription if w.get('timestamp')]
                        wf = [{'word': w['text'], 'start': w['timestamp'][0], 'end': w['timestamp'][1]}
                              for w in ts_words]
                        assign_word_speakers(diarize_df, {'segments': [{'words': wf}]}, fill_nearest=True)
                        for w, dw in zip(ts_words, wf):
                            w['speaker'] = dw.get('speaker')
                        transcription = fixup_speaker_labels(transcription)
                        self.save_transcription_cache(transcription)
                        return transcription
                except Exception as dia_err:
                    logging.warning(f'Could not add speaker labels to cache: {dia_err}')
            transcription = fixup_speaker_labels(transcription)
            return transcription
        
        logging.info("No saved transcription found, generating new one...")
        # Prefer loading audio directly from the source file to avoid writing a temp audio clip
        if self.video_path:
            transcription = self.create_transcription(audio_path=self.video_path)
        else:
            transcription = self.create_transcription(audio=self.audio)
        self.save_transcription_cache(transcription)
        return transcription

    def process(self) -> Any:
        # Main processing function to create the final video
        self.clip = self.create_final_clip()  # Create the final video clip
        
        transcription = self.get_transcription()  # Load or generate transcription
        self.clip = self.add_captions_to_video(self.clip, transcription)  # Add captions to the video

        return self.clip  # Return the processed video clip

    def create_final_clip(self):
        # Create the final video clip with or without a background
        if self.background_path or USE_BACKGROUND_VIDEO:
            from moviepy import clips_array
            # Background mode: combine with background video
            self.background_clip = BackgroudVideo.get_clip(self.clip.duration, self.background_path)  # Get background video clip

            _, background_height = self.background_clip.size  # Get the height of the background clip
            target_dimensions = (config.FULL_RESOLUTION[0], config.FULL_RESOLUTION[1] - background_height)  # Calculate target dimensions
            self.clip = VideoTools(self.clip).crop(target_dimensions[0], target_dimensions[1])  # Crop the main clip

            # Combine the main clip and background clip
            self.clip = clips_array([[self.clip], [self.background_clip]])
        else:
            # Caption-only mode: just crop the main video to full resolution
            self.clip = VideoTools(self.clip).crop(config.FULL_RESOLUTION[0], config.FULL_RESOLUTION[1])
        
        return self.clip  # Return the final clip

    def _get_cache_path(self):
        """Return the path to the cached transcription file for the current video."""
        video_path = getattr(self, 'video_path', None)
        if not video_path:
            return None
        video_basename = os.path.splitext(os.path.basename(video_path))[0]
        model_name = getattr(self, 'whisper_model', WHISPERX_MODEL).replace('/', '_').replace('\\', '_')
        os.makedirs(TRANSCRIPTIONS_DIR, exist_ok=True)
        return os.path.join(TRANSCRIPTIONS_DIR, f"{video_basename}_{model_name}.json")

    def _get_file_hash(self, file_path, max_size=500*1024*1024):
        """Compute a quick hash of a file using size + first/last/middle chunks.
        Full hash of a 4-hour video would take too long, so we sample."""
        import hashlib
        try:
            file_size = os.path.getsize(file_path)
            if file_size <= max_size:
                # Small enough to hash fully
                h = hashlib.md5()
                with open(file_path, 'rb') as f:
                    for chunk in iter(lambda: f.read(8192), b''):
                        h.update(chunk)
                return f"{file_size}_{h.hexdigest()}"
            else:
                # Large file: hash first 1MB, middle 1MB, last 1MB + size
                h = hashlib.md5()
                chunk_size = 1024 * 1024  # 1MB
                with open(file_path, 'rb') as f:
                    # First 1MB
                    h.update(f.read(chunk_size))
                    # Middle 1MB
                    mid = file_size // 2
                    f.seek(mid)
                    h.update(f.read(chunk_size))
                    # Last 1MB
                    f.seek(file_size - chunk_size)
                    h.update(f.read(chunk_size))
                return f"{file_size}_{h.hexdigest()}"
        except Exception:
            return None

    def load_saved_transcription(self):
        """Load saved transcription file if it exists (from clipper or cache)."""
        import json
        import os
        
        # Get the video filename without extension
        video_path = getattr(self, 'video_path', None)
        if not video_path:
            return None
        
        video_dir = os.path.dirname(video_path)
        video_basename = os.path.splitext(os.path.basename(video_path))[0]
        
        # 1. Try to find clipper transcription file (clip_XX_Title_transcription.json)
        self._loaded_from_clipper = False
        self._needs_diarization = False
        transcription_file = os.path.join(video_dir, f"{video_basename}_transcription.json")
        if os.path.exists(transcription_file):
            try:
                with open(transcription_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                transcription = data.get('transcription', [])
                if transcription:
                    logging.info(f"Loaded transcription from: {transcription_file}")
                    logging.info(f"  Clip range: {data.get('clip_start', 0):.1f}s - {data.get('clip_end', 0):.1f}s")
                    logging.info(f"  Segments: {len(transcription)}")
                    self._loaded_from_clipper = True
                    return transcription
            except Exception as e:
                logging.warning(f"Failed to load clipper transcription file: {e}")
        
        # 2. Try to load from the transcription cache (with file hash verification)
        cache_path = self._get_cache_path()
        if cache_path and os.path.exists(cache_path):
            try:
                with open(cache_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                transcription = data.get('transcription', [])
                if transcription:
                    # Verify file hash if present in cache
                    cached_hash = data.get('file_hash')
                    current_hash = self._get_file_hash(video_path)
                    if cached_hash and current_hash and cached_hash != current_hash:
                        logging.info(f"Cache file hash mismatch (video changed?), re-transcribing...")
                    else:
                        # Reuse Stages 1 & 2 even if diarization settings changed —
                        # mark for Stage 3 re-diarization instead of re-transcribing.
                        cached_min = data.get('min_speakers')
                        cached_max = data.get('max_speakers')
                        current_min = getattr(config, 'MIN_SPEAKERS', None)
                        current_max = getattr(config, 'MAX_SPEAKERS', None)
                        if _can_diarize():
                            if cached_min != current_min or cached_max != current_max:
                                logging.info(
                                    f"Cache speaker count changed (was min={cached_min}/max={cached_max}, "
                                    f"now min={current_min}/max={current_max}) — will re-run diarization only."
                                )
                                self._needs_diarization = True
                            elif data.get('enable_diarization') is False:
                                logging.info("Cached transcription has no speaker data — will run diarization only.")
                                self._needs_diarization = True
                        logging.info(f"Loaded transcription from cache: {cache_path}")
                        logging.info(f"  Segments: {len(transcription)}")
                        return transcription
            except Exception as e:
                logging.warning(f"Failed to load transcription cache: {e}")
        
        return None

    def save_transcription_cache(self, transcription):
        """Save a WhisperX transcription to the cache so it can be reused."""
        import json
        import os
        
        cache_path = self._get_cache_path()
        if not cache_path:
            return
        
        try:
            import config as _cfg
            file_hash = self._get_file_hash(getattr(self, 'video_path', None))
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            with open(cache_path, 'w', encoding='utf-8') as f:
                json.dump({
                    'transcription': transcription,
                    'model': getattr(self, 'whisper_model', WHISPERX_MODEL),
                    'enable_diarization': config.ENABLE_DIARIZATION,
                    'file_hash': file_hash,
                    'min_speakers': getattr(_cfg, 'MIN_SPEAKERS', None),
                    'max_speakers': getattr(_cfg, 'MAX_SPEAKERS', None),
                    'count': len(transcription)
                }, f, indent=2, ensure_ascii=False)
            logging.info(f"Saved transcription cache to: {cache_path}")
        except Exception as e:
            logging.warning(f"Failed to save transcription cache: {e}")

    def _run_diarization(self, audio_data):
        """Run pyannote diarization on a 16 kHz waveform.

        Returns the speaker-segment DataFrame (columns: segment/label/speaker/
        start/end) or None if diarization failed — callers continue without
        labels.
        """
        try:
            import torch
            import pandas as pd
            from pyannote.audio import Pipeline as PyannotePipeline
            logging.info("=== STAGE 3/3: Loading speaker diarization model ===")
            logging.info("Using pyannote/speaker-diarization-community-1 (improved accuracy + exclusive diarization)...")
            logging.info("If the model is not cached, it will be downloaded (one-time)...")

            diarize_device = "cpu"
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    diarize_device = "cuda"
                    logging.info("Loading pyannote pipeline on GPU...")
                else:
                    logging.info("Loading pyannote pipeline on CPU (no CUDA available)...")
            except Exception:
                logging.info("Loading pyannote pipeline on CPU (torch import failed)...")

            # Resolve pyannote model to a symlink-free materialized directory so
            # Windows never fails with Errno 22 / WinError 448 on HF symlinks,
            # and reuse an already-cached local model offline without a token.
            pyannote_repo = "pyannote/speaker-diarization-community-1"
            pipeline_ref = find_cached_diarization_dir(pyannote_repo)
            if pipeline_ref:
                logging.info(f"Using cached pyannote model: {pipeline_ref}")
            else:
                try:
                    from huggingface_hub import snapshot_download
                    snap_dir = snapshot_download(pyannote_repo, token=config.HUGGINGFACE_TOKEN)
                    pipeline_ref = _materialize_hf_snapshot(snap_dir)
                except Exception as dl_err:
                    logging.warning(f"Could not pre-materialize pyannote model ({dl_err}); loading by repo ID")
                    pipeline_ref = pyannote_repo

            load_kwargs = {} if os.path.isdir(pipeline_ref) else {"token": config.HUGGINGFACE_TOKEN}
            try:
                pipeline = PyannotePipeline.from_pretrained(pipeline_ref, **load_kwargs)
                if pipeline is None:
                    raise RuntimeError(
                        "Pipeline.from_pretrained returned None. The model is gated — "
                        "accept conditions at https://hf.co/pyannote/speaker-diarization-community-1 "
                        "and ensure your HUGGINGFACE_TOKEN is valid."
                    )
                if diarize_device == "cuda":
                    pipeline.to(torch.device("cuda"))
            except Exception as gpu_err:
                if diarize_device == "cuda":
                    logging.warning(f"GPU diarization failed ({gpu_err}), falling back to CPU...")
                    torch.cuda.empty_cache()
                    pipeline = PyannotePipeline.from_pretrained(pipeline_ref, **load_kwargs)
                    if pipeline is None:
                        raise RuntimeError(
                            "Pipeline.from_pretrained returned None. The model is gated — "
                            "accept conditions at https://hf.co/pyannote/speaker-diarization-community-1 "
                            "and ensure your HUGGINGFACE_TOKEN is valid."
                        )
                else:
                    raise

            logging.info("Diarization model loaded successfully.")

            # Run diarization with optional speaker count hints
            import config as _cfg
            diarize_kwargs = {}
            if getattr(_cfg, 'MIN_SPEAKERS', None) is not None:
                diarize_kwargs['min_speakers'] = _cfg.MIN_SPEAKERS
            if getattr(_cfg, 'MAX_SPEAKERS', None) is not None:
                diarize_kwargs['max_speakers'] = _cfg.MAX_SPEAKERS

            # Optional lightweight voice band-pass (80Hz-7.5kHz) to reduce
            # low-frequency game/music rumble before speaker embedding extraction
            diar_audio = audio_data
            if getattr(config, 'DIARIZE_BANDPASS', True) and len(audio_data) > 64:
                try:
                    from scipy.signal import butter, sosfiltfilt
                    sos = butter(4, [80.0, 7500.0], btype='bandpass', fs=16000, output='sos')
                    diar_audio = sosfiltfilt(sos, audio_data).astype(np.float32, copy=False)
                except Exception as bp_err:
                    logging.debug(f'Diarization band-pass skipped: {bp_err}')

            audio_input = {
                'waveform': torch.from_numpy(np.ascontiguousarray(diar_audio)[None, :]),
                'sample_rate': 16000
            }

            diarization_output = pipeline(audio_input, **diarize_kwargs)

            # Use exclusive speaker diarization for better word alignment
            try:
                diarization_to_use = diarization_output.exclusive_speaker_diarization
                logging.info("Using exclusive speaker diarization (better word alignment).")
            except AttributeError:
                logging.info("Exclusive diarization not available, using standard diarization.")
                diarization_to_use = diarization_output

            diarize_df = pd.DataFrame(
                diarization_to_use.itertracks(yield_label=True),
                columns=['segment', 'label', 'speaker']
            )
            diarize_df['start'] = diarize_df['segment'].apply(lambda x: x.start)
            diarize_df['end'] = diarize_df['segment'].apply(lambda x: x.end)

            # Merge duplicate clusters: pyannote can split one voice into two
            # labels. Near-identical centroid embeddings get unified.
            try:
                from modules.captioner.speaker_cleanup import merge_duplicate_speakers
                emb = getattr(diarization_output, 'speaker_embeddings', None)
                if emb is not None:
                    labels = list(diarization_output.speaker_diarization.labels())
                    durations = diarize_df.groupby('speaker').apply(
                        lambda g: float((g['end'] - g['start']).sum())).to_dict()
                    merge_map = merge_duplicate_speakers(
                        labels, emb, durations,
                        threshold=getattr(config, 'SPEAKER_MERGE_SIMILARITY', 0.75))
                    if merge_map:
                        logging.info(f'Merged duplicate speaker clusters: {merge_map}')
                        diarize_df['speaker'] = diarize_df['speaker'].map(
                            lambda s: merge_map.get(s, s))
            except Exception as merge_err:
                logging.warning(f'Speaker cluster merge skipped: {merge_err}')

            del pipeline
            gc.collect()
            return diarize_df

        except Exception as e:
            logging.error(f"Speaker diarization failed: {type(e).__name__}: {e}")
            logging.info("Continuing without speaker detection...")
            return None


    def create_transcription(self, audio=None, audio_path=None):
        """Generate transcription using WhisperX 3-stage pipeline.

        Args:
            audio: moviepy AudioFileClip (legacy, slower because it writes a temp file)
            audio_path: path to audio/video file (preferred, avoids an extra write)
        """
        import tempfile
        _temp_dir = tempfile.gettempdir()
        
        temp_file = None
        if audio_path:
            file_dir = audio_path
        else:
            # Create a unique file name for the audio file
            temp_file = os.path.join(_temp_dir, f"cliptioner_{time.time() * 10**20:.0f}.mp3")
            file_dir = temp_file
            audio.write_audiofile(file_dir, codec="mp3", logger=None)
            
            # Wait until the audio file is created
            while not os.path.exists(file_dir):
                time.sleep(0.01)
        
        try:
            import whisperx
            from whisperx.diarize import assign_word_speakers
            # Detect device (GPU or CPU)
            device = detect_device()
            
            # Adjust compute type based on device
            compute_type = COMPUTE_TYPE
            if device == "cpu" and compute_type in ["float16", "int8"]:
                logging.warning(f"Compute type '{compute_type}' not supported on CPU, using 'float32'")
                compute_type = "float32"
            
            whisper_model = getattr(self, 'whisper_model', WHISPERX_MODEL)
            logging.info(f"=== STAGE 1/3: Loading WhisperX model ({whisper_model}) ===")
            logging.info("If the model is not cached, it will be downloaded (one-time, ~3 GB)...")
            
            # STAGE 1: Transcription with faster-whisper
            # Resolve the model ourselves first: huggingface_hub recreates the
            # snapshot symlinks on every snapshot_download call, and Windows can
            # refuse to traverse a fresh symlink (WinError 448 / ctranslate2
            # "unable to open model.bin"). Read the link *string* (no traversal),
            # then hardlink the real blob into a stable dir of real files.
            model_ref = whisper_model
            if not os.path.isdir(whisper_model):
                try:
                    from faster_whisper import download_model
                    model_dir = download_model(whisper_model)
                    model_ref = _materialize_hf_snapshot(model_dir)
                except Exception as dl_err:
                    logging.warning(f'Could not pre-resolve model path ({dl_err}); loading by name')
            model = whisperx.load_model(
                model_ref,
                device=device,
                compute_type=compute_type,
                language=LANGUAGE
            )
            logging.info("WhisperX model loaded successfully.")
            
            # Load audio
            audio_data = whisperx.load_audio(file_dir)
            
            logging.info("Transcribing audio...")
            result = model.transcribe(audio_data, batch_size=BATCH_SIZE)
            
            # Clean up model from memory if needed
            del model
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            
            # STAGE 2: Alignment for precise word-level timestamps
            logging.info("=== STAGE 2/3: Loading alignment model ===")
            logging.info("If the model is not cached, it will be downloaded (one-time, ~100 MB)...")
            model_a, metadata = whisperx.load_align_model(
                language_code=result["language"], 
                device=device
            )
            logging.info("Alignment model loaded successfully.")
            
            result = whisperx.align(
                result["segments"], 
                model_a, 
                metadata, 
                audio_data, 
                device,
                return_char_alignments=False
            )
            
            # Clean up alignment model
            del model_a
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            
            # STAGE 3: Speaker Diarization (optional)
            speaker_segments = None
            diarization_success = False  # Track if diarization completed successfully

            if _can_diarize():
                speaker_segments = self._run_diarization(audio_data)
                if speaker_segments is not None:
                    result = assign_word_speakers(speaker_segments, result, fill_nearest=True)
                    unique_speakers = set()
                    for segment in result.get("segments", []):
                        for word in segment.get("words", []):
                            if "speaker" in word:
                                unique_speakers.add(word["speaker"])
                    if unique_speakers:
                        logging.info(f"Detected {len(unique_speakers)} speaker(s): {', '.join(sorted(unique_speakers))}")
                        diarization_success = True
                    else:
                        logging.warning("Speaker diarization completed but no speakers were assigned to words")
            
            # Extract timestamps and words from the result, interpolating any
            # unaligned words (missing start/end) from neighboring words or segment bounds
            timestamps = []
            
            for segment in result["segments"]:
                words = segment.get("words")
                if not words:
                    continue
                seg_start = float(segment.get("start", 0.0))
                seg_end = float(segment.get("end", seg_start + 0.5))
                n_words = len(words)

                for wi, word_info in enumerate(words):
                    text = word_info.get('word', '').strip()
                    if not text:
                        continue

                    start_time = word_info.get('start')
                    end_time = word_info.get('end')
                    if start_time is None or end_time is None:
                        prev_end = timestamps[-1]['timestamp'][1] if timestamps else seg_start
                        next_start = None
                        for nxt in words[wi + 1:]:
                            if nxt.get('start') is not None:
                                next_start = float(nxt['start'])
                                break
                        if next_start is None:
                            next_start = max(seg_end, prev_end + 0.25)
                        if start_time is None:
                            start_time = prev_end
                        if end_time is None:
                            remaining = max(1, sum(1 for w in words[wi:] if w.get('start') is None))
                            end_time = min(next_start, start_time + max(0.15, (next_start - start_time) / remaining))
                    start_time = float(start_time)
                    end_time = float(end_time)
                    if end_time <= start_time:
                        end_time = start_time + 0.15

                    # Only use speaker data if diarization completed successfully
                    speaker = word_info.get('speaker', None) if diarization_success else None
                    
                    # Optional: Apply caption start offset if still needed
                    if CAPTION_START_OFFSET > 0:
                        new_start = start_time + CAPTION_START_OFFSET
                        if new_start < end_time:
                            start_time = new_start
                    
                    timestamps.append({
                        'timestamp': (start_time, end_time),
                        'text': text,
                        'speaker': speaker
                    })
            
            logging.info(f"Transcription complete: {len(timestamps)} words")

            # Merge tiny spillover clusters and smooth boundary mislabels so
            # captions get consistent colors (replaces the old warm-up fix).
            fixup_speaker_labels(timestamps)
            
        finally:
            # Clean up the temporary audio file (if we created one)
            if temp_file:
                try:
                    os.remove(temp_file)
                except FileNotFoundError:
                    pass
        
        return timestamps

    def add_captions_to_video(self, clip, timestamps):
        # Add captions to the video based on the provided timestamps
        if len(timestamps) == 0:
            return clip  # Return the original clip if no timestamps

        clips = []  # List to hold video clips with captions
        current_time = 0  # Track the current position in the video

        queued_words = []  # List to hold word data for the current caption group
        group_start = None  # Start time for the current caption group
        group_speaker = None  # Speaker for the current group

        # Iterate through the timestamps to create captions
        for pos, timestamp in enumerate(timestamps):
            word_start, word_end = timestamp["timestamp"]
            text = timestamp["text"]
            speaker = timestamp.get("speaker", None)

            # Initialize group if this is the first word
            if group_start is None:
                group_start = word_start
                group_speaker = speaker

            # Check if we should start a new caption group
            # Conditions: speaker changed, large gap, or reached good caption length
            should_break = False
            
            if pos + 1 < len(timestamps):
                next_word_start = timestamps[pos + 1]['timestamp'][0]
                next_speaker = timestamps[pos + 1].get('speaker', None)
                gap_to_next = next_word_start - word_end
                
                # Break if: speaker changes, gap is large, or we have enough words
                if (next_speaker != group_speaker or 
                    gap_to_next > 0.5 or 
                    len(queued_words) + 1 >= self.max_words):  # Max words per caption (configurable)
                    should_break = True
            else:
                # Last word - always break after this
                should_break = True

            # Add current word to queue
            queued_words.append({
                'text': text,
                'start': word_start,
                'end': word_end,
                'speaker': speaker
            })

            # If we should break, create the caption
            if should_break:
                # Calculate caption timing
                caption_start = group_start
                caption_end = queued_words[-1]['end']  # End of last word
                
                # Ensure we don't exceed clip duration
                if caption_end > clip.duration:
                    caption_end = clip.duration
                
                # Round timestamps to 3 decimal places to avoid floating-point precision issues
                caption_start = round(caption_start, 3)
                caption_end = round(caption_end, 3)
                current_time_rounded = round(current_time, 3)
                
                # Ensure caption_start doesn't exceed caption_end
                if caption_start >= caption_end:
                    # Skip this caption if timing is invalid
                    queued_words = []
                    group_start = None
                    group_speaker = None
                    continue
                
                # Add gap clip if there's a gap before this caption
                if caption_start > current_time_rounded:
                    gap_duration = caption_start - current_time_rounded
                    if gap_duration > 0.01:  # Only add if gap is meaningful
                        clips.append(clip.subclipped(current_time_rounded, caption_start))
                
                # Color by the majority speaker, not the first word: a
                # mislabeled first word must not repaint the whole caption.
                caption_speaker = group_speaker  # Default: first speaker

                if len(queued_words) > 1:  # Only check if multiple words
                    speaker_counts = {}
                    for word in queued_words:
                        word_speaker = word.get('speaker')
                        if word_speaker:
                            speaker_counts[word_speaker] = speaker_counts.get(word_speaker, 0) + 1

                    if speaker_counts:
                        total_words = sum(speaker_counts.values())
                        winner, wcount = max(speaker_counts.items(), key=lambda kv: kv[1])
                        if (winner != group_speaker
                                and wcount > speaker_counts.get(group_speaker, 0)
                                and wcount / total_words >= config.SPEAKER_DOMINANCE_THRESHOLD):
                            caption_speaker = winner  # Override with majority speaker
                # Combine all queued words into one caption text
                caption_text = " ".join([w['text'] for w in queued_words])
                
                # Remove punctuation if enabled
                if self.remove_punctuation:
                    import string
                    # Remove all punctuation except apostrophes (for contractions like "don't")
                    caption_text = ''.join(char if char not in string.punctuation or char == "'" else ' ' for char in caption_text)
                    # Clean up multiple spaces
                    caption_text = ' '.join(caption_text.split())
                
                # Add the captioned clip
                clips.append(
                    self.add_text_to_video(
                        clip.subclipped(caption_start, caption_end),
                        caption_text,
                        caption_speaker  # Use group speaker
                    )
                )
                
                # Update current time to end of this caption (rounded)
                current_time = caption_end
                
                # Reset for next group
                queued_words = []
                group_start = None
                group_speaker = None

        # Add any remaining video after the last caption
        if current_time < clip.duration:
            remaining_duration = clip.duration - current_time
            if remaining_duration > 0.01:
                clips.append(clip.subclipped(current_time, clip.duration))

        from moviepy import concatenate_videoclips
        clip = concatenate_videoclips(clips)  # Concatenate all clips with captions

        return clip  # Return the final clip with captions

    def add_text_to_video(self, clip, text, speaker=None):
        """Add text overlay to the video clip with optional speaker color."""
        from moviepy import ImageClip, CompositeVideoClip
        text_image = self.create_text_image(
            text,
            os.path.join(FONTS_DIR, FONT_NAME),
            FONT_SIZE,
            clip.size[0],
            speaker  # Pass speaker for color selection
        )

        image_clip = ImageClip(np.array(text_image), duration=clip.duration)  # Create an image clip for the text

        # Calculate vertical position for text based on caption_position
        if self.caption_position == 'top':
            y_offset = round(config.FULL_RESOLUTION[1] * (CAPTION_POSITION_TOP / 100))
        elif self.caption_position == 'center':
            y_offset = round(config.FULL_RESOLUTION[1] * (CAPTION_POSITION_CENTER / 100))
        elif self.caption_position == 'bottom':
            y_offset = round(config.FULL_RESOLUTION[1] * (CAPTION_POSITION_BOTTOM / 100))
        elif self.caption_position is not None:
            # Try to parse as a numeric percentage (0-100)
            try:
                position_percent = float(self.caption_position)
                if 0 <= position_percent <= 100:
                    y_offset = round(config.FULL_RESOLUTION[1] * (position_percent / 100))
                else:
                    logging.warning(f"Caption position {position_percent}% out of range (0-100), using default")
                    # Use smart default
                    if self.background_path or USE_BACKGROUND_VIDEO:
                        y_offset = round(config.FULL_RESOLUTION[1] * (CAPTION_POSITION_TOP / 100))
                    else:
                        y_offset = round(config.FULL_RESOLUTION[1] * (CAPTION_POSITION_BOTTOM / 100))
            except ValueError:
                logging.warning(f"Invalid caption position '{self.caption_position}', using default")
                # Use smart default
                if self.background_path or USE_BACKGROUND_VIDEO:
                    y_offset = round(config.FULL_RESOLUTION[1] * (CAPTION_POSITION_TOP / 100))
                else:
                    y_offset = round(config.FULL_RESOLUTION[1] * (CAPTION_POSITION_BOTTOM / 100))
        else:
            # Smart default: bottom for caption-only, top for combined mode
            if self.background_path or USE_BACKGROUND_VIDEO:
                y_offset = round(config.FULL_RESOLUTION[1] * (CAPTION_POSITION_TOP / 100))  # Top for combined mode
            else:
                y_offset = round(config.FULL_RESOLUTION[1] * (CAPTION_POSITION_BOTTOM / 100))  # Bottom for caption-only
        
        clip = CompositeVideoClip([clip, image_clip.with_position((0, y_offset,))])  # Overlay text on the video

        return clip  # Return the video clip with text

    def create_text_image(self, text, font_path, font_size, max_width, speaker=None):
        """Create an image with the specified text and speaker-based color, with word wrapping."""
        from PIL import Image, ImageDraw, ImageFont
        # Add speaker label if enabled
        if speaker and SHOW_SPEAKER_LABELS:
            # Format speaker ID nicely (e.g., "SPEAKER_00" -> "Speaker 1")
            speaker_num = int(speaker.split('_')[-1]) + 1 if '_' in speaker else 1
            text = f"[Speaker {speaker_num}]: {text}"
        
        # Get color for this speaker (or use default if single_color mode)
        if self.single_color:
            text_color = DEFAULT_SPEAKER_COLOR  # Use default color for all captions
        else:
            text_color = get_speaker_color(speaker)  # Use speaker-specific color
        
        font = ImageFont.truetype(font_path, font_size)
        
        # Add padding to prevent text from touching edges
        usable_width = max_width - (TEXT_PADDING * 2)
        
        # Word wrapping logic
        words = text.split()
        lines = []
        current_line = []
        
        # Create a temporary draw object to measure text
        temp_image = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
        temp_draw = ImageDraw.Draw(temp_image)
        
        for word in words:
            # Try adding this word to the current line
            test_line = ' '.join(current_line + [word])
            bbox = temp_draw.textbbox((0, 0), test_line, font=font, stroke_width=FONT_BORDER_WEIGHT)
            line_width = bbox[2] - bbox[0]
            
            if line_width <= usable_width:
                # Word fits, add it to current line
                current_line.append(word)
            else:
                # Word doesn't fit, start a new line
                if current_line:
                    lines.append(' '.join(current_line))
                    current_line = [word]
                else:
                    # Single word is too long, add it anyway
                    lines.append(word)
                    current_line = []
        
        # Add the last line
        if current_line:
            lines.append(' '.join(current_line))
        
        # Calculate total height needed
        line_height = font_size + 20  # Add spacing between lines
        total_text_height = len(lines) * line_height
        image_height = total_text_height + 100  # Add some padding
        
        # Create the final image
        image = Image.new("RGBA", (max_width, image_height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        
        # Draw each line centered
        y_position = 20
        for line in lines:
            # Get the bounding box for this line
            bbox = draw.textbbox((0, 0), line, font=font, stroke_width=FONT_BORDER_WEIGHT)
            line_width = bbox[2] - bbox[0]
            line_height_actual = bbox[3] - bbox[1]
            
            # Center the line horizontally
            x_position = (max_width - line_width) / 2
            
            # Draw the text with stroke for better visibility
            draw.text(
                (x_position, y_position),
                line,
                font=font,
                fill=text_color,
                stroke_width=FONT_BORDER_WEIGHT,
                stroke_fill='black'
            )
            
            y_position += line_height
        
        # Crop to actual content size
        image = image.crop((0, 0, max_width, y_position + 20))
        
        return image


def apply_config_overrides(overrides: dict = None):
    """Apply runtime config overrides (CLI flags) to the config module.

    Worker processes are spawned on Windows and re-import config.py with its defaults,
    so overrides must be re-applied explicitly in each worker.
    """
    for key, value in (overrides or {}).items():
        if key == 'SPEAKER_COLORS':
            config.SPEAKER_COLORS.update(value)
        else:
            setattr(config, key, value)


def start_process(file_name, background_path: str = None, caption_position: str = None, output_folder: str = None, single_color: bool = False, max_words: int = None, remove_punctuation: bool = None, whisper_model: str = None, render_options: dict = None):
    """
    Process a video file by applying transformations and saving the output.

    Args:
        file_name (str): The name of the video file to process.
        background_path (str): Optional path to background video file.
        caption_position (str): Optional caption position (top/center/bottom).
        output_folder (str): Optional output folder path.
        single_color (bool): If True, use single color for all captions.
        max_words (int): Maximum words per caption.
        remove_punctuation (bool): If True, remove punctuation from captions.
        whisper_model (str): Optional WhisperX model name.
        render_options (dict): Extra kwargs for the ffmpeg renderer (audio overlays, custom caption, smart crop).

    Returns:
        str: Path of the rendered output video.
    """
    
    logging.info(f"Processing: {file_name}")  # Log the start of processing
    start_time = time.time()  # Record the start time

    # Locate the input file
    if os.path.exists(file_name):
        input_path = file_name
    else:
        input_path = os.path.join(INPUT_VIDEOS_DIR, file_name)

    # Determine output folder (use custom or default)
    final_output_folder = output_folder if output_folder else OUTPUT_VIDEOS_DIR
    os.makedirs(final_output_folder, exist_ok=True)

    # Generate unique filename with numbered suffix if file exists
    base_name = os.path.splitext(os.path.basename(file_name))[0]
    extension = os.path.splitext(file_name)[1]

    # Add _output suffix
    base_name = f"{base_name}_output"

    output_dir = os.path.join(final_output_folder, f"{base_name}{extension}")

    # If file exists, add numbered suffix (_1, _2, _3, etc.)
    counter = 1
    while os.path.exists(output_dir):
        output_dir = os.path.join(final_output_folder, f"{base_name}_{counter}{extension}")
        counter += 1

    if background_path or USE_BACKGROUND_VIDEO:
        # Fallback to MoviePy pipeline for background/combined mode
        from moviepy import VideoFileClip
        input_video = VideoFileClip(input_path)
        output_video = VideoCreation(input_video, background_path, caption_position, single_color, max_words, remove_punctuation, input_path, whisper_model).process()

        logging.info(f"Saving: {file_name}")

        end_time = round(((output_video.duration * 100 // output_video.fps) * output_video.fps / 100), 2)

        # Create a subclip of the output video
        output_video = output_video.subclipped(t_end=end_time)

        # Determine codec and preset
        video_codec = VIDEO_CODEC_CPU
        encoding_preset = ENCODING_PRESET
        output_threads = NUM_THREADS

        if USE_GPU_ENCODING:
            try:
                import torch
                if torch.cuda.is_available():
                    video_codec = VIDEO_CODEC_NVENC
                    output_threads = None
                    logging.info("Using GPU encoding (NVENC)")
            except:
                pass

        # Attempt to save the output video, retrying up to 5 times on failure
        for pos in range(5):
            try:
                output_video.write_videofile(
                    output_dir,
                    codec=video_codec,
                    preset=encoding_preset,
                    audio_codec="aac",
                    fps=output_video.fps,
                    threads=output_threads,
                    logger=None
                )
                break  # Exit the loop if saving is successful
            except IOError:
                logging.warning(f"ERROR Saving: {file_name}. Trying again {pos + 1}/5")
                time.sleep(1)
        else:
            logging.error(f"ERROR Saving: {file_name}")

        input_video.close()
        output_video.close()
    else:
        # Fast path: use ffmpeg directly without loading the video into MoviePy
        logging.info(f"Saving: {file_name}")
        vc = VideoCreation(
            clip=None,
            background_path=background_path,
            caption_position=caption_position,
            single_color=single_color,
            max_words=max_words,
            remove_punctuation=remove_punctuation,
            video_path=input_path,
            whisper_model=whisper_model,
        )
        transcription = vc.get_transcription()
        try:
            render_ffmpeg(
                input_path,
                output_dir,
                transcription,
                caption_position=caption_position,
                single_color=single_color,
                max_words=max_words,
                remove_punctuation=remove_punctuation,
                resolution=config.FULL_RESOLUTION,
                **(render_options or {}),
            )
        except Exception as e:
            logging.error(f"ERROR Saving: {file_name}: {e}")
            raise

    # Log the runtime of the processing
    logging.info(f"Runtime: {round(time.time() - start_time, 2)} - {file_name}")
    return output_dir


def delete_temp_folder():
    """
    Delete the temporary folder used for processing videos.
    No-op now — temp files are created in the system temp directory and cleaned up individually.
    """
    pass


if __name__ == '__main__':
    from cli import app
    app()
