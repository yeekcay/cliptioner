## Model settings
LANGUAGE = 'en'

## Processing settings
MAX_NUMBER_OF_PROCESSES = 1 # The maximum number of videos which can be processed simultaneously
MAX_RENDER_WORKERS = 2 # Parallel ffmpeg clip encodes in extract mode (consumer NVENC supports 3-8 concurrent sessions)
NUM_THREADS = 8 # The number of threads used to save the editted video (reduce if using GPU encoding)

## GPU Encoding Settings
USE_GPU_ENCODING = True  # Set to True to use NVIDIA NVENC (requires compatible GPU and ffmpeg)
VIDEO_CODEC_NVENC = 'h264_nvenc'  # GPU hardware encoder
VIDEO_CODEC_CPU = 'libx264'  # CPU software encoder
ENCODING_PRESET = 'fast'  # Preset for encoding speed (p1-p7 for NVENC, ultrafast-veryslow for CPU)

## Font settings
FONT_NAME = 'Satoshi-Variable.ttf' # The name of the font file used for captions
FONT_SIZE = 100
FONT_BORDER_WEIGHT = 10
TEXT_PADDING = 40  # Horizontal padding in pixels (prevents text from touching edges)

## Video settings
USE_BACKGROUND_VIDEO = False # Set to False to caption videos without background footage
CAPTION_START_OFFSET = 0.03 # Delay in seconds (0.05 = 50ms) to prevent early captions due to breath/noise detection
MIN_CAPTION_DURATION = 0.7 # Minimum duration for each caption in seconds (increase to slow down captions)
MAX_CAPTION_DURATION = 2.5 # Max caption duration in seconds (0 = disabled). Caps lingering captions from WhisperX end-timestamp overestimation.
FULL_RESOLUTION = (1080, 1920) # Resolution of the outputted video (width, height) in pixels
PERCENT_MAIN_CLIP = 40 # Percentage of output video height which is the main video (not the background video)
MAX_WORDS_PER_CAPTION = 3  # Maximum number of words to show in a single caption (lower = faster, more frequent captions)
MAX_CHARS_PER_CAPTION = 22  # Soft character-width limit per caption (0 = disabled; keeps vertical captions from wrapping awkwardly)
BREAK_ON_SENTENCE_END = True  # End a caption group after . ? ! instead of merging two sentences into one caption
WORD_HIGHLIGHT = True  # Highlight the actively spoken word inside each caption group (pure ASS, zero extra render cost)
WORD_HIGHLIGHT_COLOR = '#FFD700'  # Active word highlight color in single-color mode
REMOVE_PUNCTUATION = True  # Remove commas, periods, and other punctuation from captions (cleaner look)

## Smart crop (optional): keep faces / the active speaker in frame instead of a plain center crop
SMART_CROP = False  # Default for --smart-crop (requires opencv-python-headless)
SMART_CROP_SAMPLE_FPS = 4.0  # Frames per second analysed for face detection
SMART_CROP_MIN_SHOT = 1.5  # Minimum seconds between crop "cuts" (prevents jittery switching)
SMART_CROP_MAX_SHOTS = 400  # Upper bound on crop changes per video/clip (keeps the ffmpeg command line short)

## Caption position percentages (from top of video, 0-100)
CAPTION_POSITION_TOP = 30      # Position when using --caption-position top
CAPTION_POSITION_CENTER = 50   # Position when using --caption-position center
CAPTION_POSITION_BOTTOM = 70   # Position when using --caption-position bottom

## Source folders
import sys
import os
import logging

if getattr(sys, 'frozen', False):
    _APP_DATA = os.path.join(os.path.expanduser('~'), 'Cliptioner')
    os.makedirs(_APP_DATA, exist_ok=True)
    _MODEL_CACHE = os.path.join(_APP_DATA, 'models')
    os.makedirs(_MODEL_CACHE, exist_ok=True)
    os.environ['HF_HOME'] = _MODEL_CACHE
    os.environ['TORCH_HOME'] = _MODEL_CACHE

    # File logging for debugging crashes
    _log_path = os.path.join(_APP_DATA, 'cliptioner.log')
    _file_handler = logging.FileHandler(_log_path, encoding='utf-8')
    _file_handler.setLevel(logging.DEBUG)
    _file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(name)s - %(message)s'))
    logging.getLogger().addHandler(_file_handler)
    logging.info(f'=== Cliptioner started (frozen) — log file: {_log_path} ===')

    # Catch unhandled exceptions and log them before exit
    def _excepthook(exc_type, exc_value, exc_tb):
        logging.error('UNHANDLED EXCEPTION', exc_info=(exc_type, exc_value, exc_tb))
        import traceback
        traceback.print_exception(exc_type, exc_value, exc_tb)
    sys.excepthook = _excepthook

    INPUT_VIDEOS_DIR = os.path.join(_APP_DATA, 'INPUT_VIDEOS')
    OUTPUT_VIDEOS_DIR = os.path.join(_APP_DATA, 'OUTPUT_VIDEOS')
    BACKGROUND_VIDEOS_DIR = os.path.join(_APP_DATA, 'BACKGROUND_VIDEOS')
    FONTS_DIR = os.path.join(os.path.dirname(sys.executable), 'fonts')
    TRANSCRIPTIONS_DIR = os.path.join(_APP_DATA, 'TRANSCRIPTIONS')
else:
    INPUT_VIDEOS_DIR = 'INPUT_VIDEOS'
    OUTPUT_VIDEOS_DIR = 'OUTPUT_VIDEOS'
    BACKGROUND_VIDEOS_DIR = 'BACKGROUND_VIDEOS'
    FONTS_DIR = 'fonts'
    TRANSCRIPTIONS_DIR = 'TRANSCRIPTIONS'

## WhisperX Settings
USE_WHISPERX = True  # Set to False to use legacy whisper-timestamped (fallback)
WHISPERX_MODEL = 'large-v3'  # Options: 'tiny', 'base', 'small', 'medium', 'large-v2', 'large-v3', 'large-v3-turbo'
COMPUTE_TYPE = 'float16'  # Options: 'float32' (CPU), 'float16' (GPU), 'int8' (GPU, lower quality but faster)
BATCH_SIZE = 16  # Reduce if running out of GPU memory (try 8, 4, or 2)

from dotenv import load_dotenv

# Load environment variables
if getattr(sys, 'frozen', False):
    load_dotenv(os.path.join(os.path.expanduser('~'), 'Cliptioner', '.env'))
else:
    load_dotenv()

## Speaker Diarization Settings
ENABLE_DIARIZATION = True  # Enable speaker detection (requires HuggingFace token)
HUGGINGFACE_TOKEN = os.getenv("HUGGINGFACE_TOKEN")  # Get from .env file
SHOW_SPEAKER_LABELS = False  # Show "[Speaker 1]:" prefix in captions (set to True for debugging)
MIN_SPEAKERS = None  # Let the model automatically determine the minimum (more flexible)
MAX_SPEAKERS = 5  # Maximum number of speakers (increased to allow 3+ speakers)
SPEAKER_MERGE_SIMILARITY = 0.75  # Cosine similarity above which two speaker clusters are merged as the same voice (fixes "3rd color" for one person)
SPEAKER_DOMINANCE_THRESHOLD = 0.5  # Color a caption by the majority speaker when they hold >= this share of its words (protects against a single mislabeled word recoloring a caption)
DIARIZE_BANDPASS = True  # Apply lightweight 80Hz-7.5kHz voice band-pass filter before pyannote (reduces game/music rumble)
NORMALIZE_SPEAKER_IDS = True  # Renumber SPEAKER_00..N by descending speaking share so primary speaker is always SPEAKER_00

## Speaker Color Mapping (used when ENABLE_DIARIZATION = True)
SPEAKER_COLORS = {
    'SPEAKER_00': '#FFFFFF',  # White
    'SPEAKER_01': '#FFD700',  # Gold
    'SPEAKER_02': '#00FFFF',  # Cyan
    'SPEAKER_03': '#FF69B4',  # Hot Pink
    'SPEAKER_04': '#7FFF00',  # Chartreuse
    'SPEAKER_05': '#FF6347',  # Tomato
    'SPEAKER_06': '#9370DB',  # Medium Purple
    'SPEAKER_07': '#00FA9A',  # Medium Spring Green
}
DEFAULT_SPEAKER_COLOR = '#FFFFFF'  # Fallback color for unknown speakers

def get_speaker_color(speaker_id):
    """Get color for a speaker ID, with fallback to default color.
    Reads SPEAKER_COLORS at call-time so runtime overrides work."""
    if speaker_id is None:
        return DEFAULT_SPEAKER_COLOR
    return SPEAKER_COLORS.get(speaker_id, DEFAULT_SPEAKER_COLOR)

## LLM Clip Extraction Settings
LLM_MODEL = 'llama3.1:8b'  # Ollama model for clip extraction
LLM_MAX_CLIPS = 10  # Maximum number of clips to extract
LLM_MIN_CLIP_DURATION = 30.0  # Minimum clip duration in seconds
LLM_MAX_CLIP_DURATION = 180.0  # Maximum clip duration in seconds
LLM_NUM_CTX = 16384  # Ollama context window (tokens). Ollama's small default silently truncates long transcript chunks

## OpenRouter API Settings (Alternative to Ollama - Cloud-based LLM)
USE_OPENROUTER = False  # Set to True to use OpenRouter instead of Ollama
OPENROUTER_API_KEY = os.getenv('OPENROUTER_API_KEY', '')  # Get from https://openrouter.ai/keys
OPENROUTER_MODEL = 'nousresearch/hermes-3-llama-3.1-405b:free'  # FREE 405B model! Other options:
# 'google/gemini-2.0-flash-exp:free' - Google's Gemini 2.0 (FREE)
# 'meta-llama/llama-3.1-405b-instruct:free' - Meta's Llama 3.1 405B (FREE)
# 'qwen/qwen-2.5-7b-instruct' - Qwen 2.5 7B (paid but cheap)

## Custom Intro Caption Settings
CUSTOM_CAPTION_TEXT = None  # Custom text to show at the beginning of the video (e.g. "Subscribe for more!")
CUSTOM_CAPTION_DURATION = 3.0  # How long the custom caption stays on screen (seconds)
CUSTOM_CAPTION_POSITION = 'center'  # Position: top, center, bottom
CUSTOM_CAPTION_COLOR = '#FFFFFF'  # Text color (hex)
CUSTOM_CAPTION_FONT_SIZE = 80  # Font size for custom caption (0 = use default FONT_SIZE)

## Audio Overlay Settings
INTRO_AUDIO_PATH = None  # Path to audio file played at the beginning of each clip
OUTRO_AUDIO_PATH = None  # Path to audio file played at the end of each clip
BACKGROUND_AUDIO_PATH = None  # Path to background audio played during clip at reduced volume (single file)
BACKGROUND_AUDIO_PATHS = []  # List of background audio files played sequentially during clip
BACKGROUND_AUDIO_VOLUME = 0.15  # Background audio volume (0.0-1.0, where 1.0 = original volume)
BACKGROUND_AUDIO_LOOP = True  # Loop background audio sequence if it runs out before clip ends
AUDIO_MODE = 'overlap'  # 'overlap' (mix-in, no duration change) or 'extend' (pad before/after clip with transition)
AUDIO_TRANSITION = 'slideleft'  # xfade transition for extend mode: slideleft, slideright, slideup, slidedown, fade, wipeleft, wiperight
AUDIO_TRANSITION_DURATION = 0.5  # Transition duration in seconds

