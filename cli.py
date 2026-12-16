"""Cliptioner - AI video captioning and clip extraction CLI.

Commands:
    process     Add captions to one or more videos (default pipeline).
    extract     Extract interesting clips from a long video using an LLM.
"""

import json
import logging
import os
import subprocess
import sys
import time
from typing import Optional

# Under pythonw.exe on Windows, ensure third-party libraries (e.g. whisperx.load_audio)
# never pop open visible console windows when spawning ffmpeg or helper processes.
if os.name == 'nt' and os.path.basename(sys.executable).lower() == 'pythonw.exe':
    _orig_popen_init = subprocess.Popen.__init__
    _CREATE_NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0x08000000)

    def _silent_popen_init(self, *args, **kwargs):
        flags = kwargs.get('creationflags', 0)
        if not (flags & getattr(subprocess, 'CREATE_NEW_CONSOLE', 0x00000010)):
            kwargs['creationflags'] = flags | _CREATE_NO_WINDOW
        if kwargs.get('startupinfo') is None:
            si = subprocess.STARTUPINFO()
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            si.wShowWindow = 0  # SW_HIDE
            kwargs['startupinfo'] = si
        return _orig_popen_init(self, *args, **kwargs)

    subprocess.Popen.__init__ = _silent_popen_init

import typer

import config
from config import (
    ENABLE_DIARIZATION,
    INPUT_VIDEOS_DIR,
    INTRO_AUDIO_PATH,
    OUTRO_AUDIO_PATH,
    BACKGROUND_AUDIO_PATH,
    BACKGROUND_AUDIO_PATHS,
    BACKGROUND_AUDIO_VOLUME,
    BACKGROUND_AUDIO_LOOP,
    AUDIO_MODE,
    AUDIO_TRANSITION,
    AUDIO_TRANSITION_DURATION,
    LLM_MAX_CLIPS,
    LLM_MAX_CLIP_DURATION,
    LLM_MIN_CLIP_DURATION,
    LLM_MODEL,
    MAX_NUMBER_OF_PROCESSES,
    MAX_WORDS_PER_CAPTION,
    OPENROUTER_MODEL,
    OUTPUT_VIDEOS_DIR,
    SMART_CROP,
    USE_OPENROUTER,
    WHISPERX_MODEL,
    WORD_HIGHLIGHT,
)
from main import start_process, apply_config_overrides, VideoCreation
from modules.captioner.ffmpeg_renderer import render as render_ffmpeg
from modules.captioner.ffmpeg_renderer import render_clip as render_clip_ffmpeg
from modules.captioner.ffmpeg_renderer import mix_bg_audio_over_video
from modules.clipper import LLMClipExtractor

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

app = typer.Typer(help='Cliptioner - AI video captioning and clip extraction')

VIDEO_EXTENSIONS = ('.mp4', '.mov', '.avi', '.mkv', '.webm')


def _resolve_input(input_path: Optional[str]) -> list:
    """Resolve --input to a list of video paths."""
    if input_path:
        if os.path.isdir(input_path):
            files = os.listdir(input_path)
            video_paths = [os.path.join(input_path, f) for f in files if f.lower().endswith(VIDEO_EXTENSIONS)]
            if not video_paths:
                raise typer.BadParameter(f'No video files found in directory: {input_path}')
            return video_paths
        elif os.path.exists(input_path):
            return [input_path]
        elif os.path.exists(os.path.join(INPUT_VIDEOS_DIR, input_path)):
            return [os.path.join(INPUT_VIDEOS_DIR, input_path)]
        else:
            raise typer.BadParameter(f'Input video or directory not found: {input_path}')

    if not os.path.exists(INPUT_VIDEOS_DIR):
        raise typer.BadParameter(f'No --input provided and default folder {INPUT_VIDEOS_DIR} does not exist')

    return [f for f in os.listdir(INPUT_VIDEOS_DIR) if f.lower().endswith(VIDEO_EXTENSIONS)]


def _build_config_overrides(diarize: bool, min_speakers: Optional[int], max_speakers: Optional[int], orientation: str,
                            speaker_colors: Optional[str], audio_mode: str, audio_transition: str,
                            audio_transition_duration: float, bg_volume: float, bg_loop: bool) -> dict:
    """Collect CLI flags that override config.py values."""
    overrides = {
        'ENABLE_DIARIZATION': diarize,
        'FULL_RESOLUTION': (1920, 1080) if orientation == 'horizontal' else (1080, 1920),
        'AUDIO_MODE': audio_mode,
        'AUDIO_TRANSITION': audio_transition,
        'AUDIO_TRANSITION_DURATION': audio_transition_duration,
        'BACKGROUND_AUDIO_VOLUME': bg_volume,
        'BACKGROUND_AUDIO_LOOP': bg_loop,
    }
    if min_speakers is not None:
        overrides['MIN_SPEAKERS'] = min_speakers
    if max_speakers is not None:
        overrides['MAX_SPEAKERS'] = max_speakers
    if speaker_colors:
        try:
            colors = json.loads(speaker_colors)
            overrides['SPEAKER_COLORS'] = colors
            logging.info(f'Custom speaker colors: {colors}')
        except Exception as e:
            logging.warning(f'Failed to parse speaker_colors: {e}')
    return overrides


def _parse_bg_paths(bg_audio_paths: Optional[str]) -> list:
    return [p.strip() for p in bg_audio_paths.split(',') if p.strip()] if bg_audio_paths else []


def _unique_output_path(output_dir: str, filename: str, reserved: set = None) -> tuple:
    """Return a unique (filename, full_path) inside output_dir, avoiding collisions."""
    base, ext = os.path.splitext(filename)
    candidate_name = filename
    candidate_path = os.path.join(output_dir, candidate_name)
    counter = 2
    while os.path.exists(candidate_path) or (reserved is not None and candidate_path in reserved):
        candidate_name = f'{base}_{counter}{ext}'
        candidate_path = os.path.join(output_dir, candidate_name)
        counter += 1
    if reserved is not None:
        reserved.add(candidate_path)
    return candidate_name, candidate_path


def _concat_and_mix_clips(captioned_clips: list, output: str, bg_paths: list, bg_volume: float, bg_loop: bool) -> None:
    """Concatenate captioned clips into one video, optionally mix bg audio, and clean up intermediates."""
    if len(captioned_clips) <= 1:
        return
    logging.info('Concatenating captioned clips into one video...')
    try:
        import subprocess as _sp
        import shutil as _shutil
        ffmpeg_exe = _shutil.which('ffmpeg') or 'ffmpeg'
        concat_path = os.path.join(output, 'all_clips_captioned_combined.mp4')
        list_file = os.path.join(output, '.concat_captioned_list.txt')
        with open(list_file, 'w', encoding='utf-8') as f:
            for p in captioned_clips:
                print(f"file '{os.path.abspath(p).replace(os.sep, '/')}'", file=f)
        _sp.run(
            [ffmpeg_exe, '-y', '-f', 'concat', '-safe', '0', '-i', list_file,
             '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', concat_path],
            stdout=_sp.PIPE, stderr=_sp.PIPE, check=True, text=True,
            stdin=_sp.DEVNULL, creationflags=getattr(_sp, 'CREATE_NO_WINDOW', 0)
        )
        os.remove(list_file)
        logging.info(f'✅ Concatenated captioned video saved: {concat_path}')

        if bg_paths:
            final_path = os.path.join(output, 'all_clips_final.mp4')
            mix_bg_audio_over_video(concat_path, final_path, bg_paths, bg_volume, bg_loop)
            try:
                os.remove(concat_path)
            except OSError:
                pass
            logging.info(f'✅ Final video with bg audio: {final_path}')

        cleaned = 0
        for clip_file in captioned_clips:
            try:
                os.remove(clip_file)
                cleaned += 1
            except OSError as e:
                logging.warning(f'Failed to remove {clip_file}: {e}')
        logging.info(f'🧹 Cleaned up {cleaned}/{len(captioned_clips)} individual clip files')
    except Exception as e:
        logging.error(f'Failed to concatenate captioned clips: {e}')


def _process_queue(video_names: list, process_options: dict, overrides: dict):
    """Run the caption pipeline over a list of video files."""
    os.makedirs(INPUT_VIDEOS_DIR, exist_ok=True)
    os.makedirs(OUTPUT_VIDEOS_DIR, exist_ok=True)
    logging.info('STARTED')

    failures = 0
    if MAX_NUMBER_OF_PROCESSES <= 1 or len(video_names) <= 1:
        for name in video_names:
            try:
                start_process(name, **process_options)
            except Exception as e:
                failures += 1
                logging.error(f'Failed to process {name}: {e}')
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=MAX_NUMBER_OF_PROCESSES, initializer=apply_config_overrides, initargs=(overrides,)) as executor:
            futures = {executor.submit(start_process, name, **process_options): name for name in video_names}
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as e:
                    failures += 1
                    logging.error(f'Failed to process {futures[future]}: {e}')

    logging.info(f'MAIN PROCESS COMPLETE ({len(video_names) - failures}/{len(video_names)} succeeded)')
    if failures:
        raise typer.Exit(code=1)


@app.command()
def process(
    input: Optional[str] = typer.Option(None, '--input', '-i', help='Path to input video file or directory. Default: INPUT_VIDEOS folder.'),
    background: Optional[str] = typer.Option(None, '--background', '-b', help='Path to background video file.'),
    caption_position: Optional[str] = typer.Option(None, '--caption-position', '-p', help='Caption position: top, center, bottom, or percent from top.'),
    output: Optional[str] = typer.Option(None, '--output', '-o', help='Output folder. Default: OUTPUT_VIDEOS.'),
    single_color: bool = typer.Option(False, '--single-color', '-s', help='Use one color for all captions.'),
    max_words: int = typer.Option(MAX_WORDS_PER_CAPTION, '--max-words', '-w', help='Maximum words per caption.'),
    no_punctuation: bool = typer.Option(False, '--no-punctuation', help='Remove punctuation from captions.'),
    word_highlight: bool = typer.Option(WORD_HIGHLIGHT, '--word-highlight/--no-word-highlight', help='Highlight the actively spoken word inside each caption.'),
    whisper_model: str = typer.Option(WHISPERX_MODEL, '--whisper-model', help='WhisperX model for transcription.'),
    diarize: bool = typer.Option(ENABLE_DIARIZATION, '--diarize/--no-diarize', help='Enable speaker diarization (requires HuggingFace token).'),
    min_speakers: Optional[int] = typer.Option(None, '--min-speakers', help='Minimum number of speakers for diarization. Forces pyannote to find at least this many.'),
    max_speakers: Optional[int] = typer.Option(None, '--max-speakers', help='Maximum number of speakers for diarization. Forces pyannote to cluster into at most this many.'),
    orientation: str = typer.Option('vertical', '--orientation', help='Video orientation: vertical (1080x1920) or horizontal (1920x1080).'),
    speaker_colors: Optional[str] = typer.Option(None, '--speaker-colors', help='Custom speaker colors as JSON: {"SPEAKER_00":"#FF0000","SPEAKER_01":"#00FF00"}'),
    smart_crop: bool = typer.Option(SMART_CROP, '--smart-crop/--no-smart-crop', help='Keep faces / the active speaker in frame when cropping (requires opencv-python-headless). Default: off'),
    intro_audio: Optional[str] = typer.Option(None, '--intro-audio', help='Path to audio file played at the beginning of the video.'),
    outro_audio: Optional[str] = typer.Option(None, '--outro-audio', help='Path to audio file played at the end of the video.'),
    bg_audio: Optional[str] = typer.Option(None, '--bg-audio', help='Path to background audio file played at reduced volume.'),
    bg_audio_paths: Optional[str] = typer.Option(None, '--bg-audio-paths', help='Comma-separated list of background audio files played sequentially.'),
    bg_volume: float = typer.Option(BACKGROUND_AUDIO_VOLUME, '--bg-volume', help='Background audio volume (0.0-1.0). Default: 0.15'),
    bg_loop: bool = typer.Option(BACKGROUND_AUDIO_LOOP, '--bg-loop/--no-bg-loop', help='Loop background audio sequence if it runs out. Default: enabled'),
    audio_mode: str = typer.Option(AUDIO_MODE, '--audio-mode', help='Audio overlay mode: overlap or extend. Default: overlap'),
    audio_transition: str = typer.Option(AUDIO_TRANSITION, '--audio-transition', help='Transition effect for extend mode. Default: slideleft'),
    audio_transition_duration: float = typer.Option(AUDIO_TRANSITION_DURATION, '--audio-transition-duration', help='Transition duration in seconds for extend mode. Default: 0.5'),
    custom_caption_text: Optional[str] = typer.Option(None, '--custom-caption-text', help='Custom text to show at the beginning of the video.'),
    custom_caption_duration: float = typer.Option(3.0, '--custom-caption-duration', help='How long the custom caption stays on screen (seconds). Default: 3.0'),
    custom_caption_position: str = typer.Option('center', '--custom-caption-position', help='Position for custom caption: top, center, bottom. Default: center'),
    custom_caption_color: str = typer.Option('#FFFFFF', '--custom-caption-color', help='Text color for custom caption (hex). Default: #FFFFFF'),
    custom_caption_font_size: int = typer.Option(80, '--custom-caption-font-size', help='Font size for custom caption. Default: 80'),
):
    """Add captions to one or more videos."""
    overrides = _build_config_overrides(diarize, min_speakers, max_speakers, orientation, speaker_colors,
                                        audio_mode, audio_transition, audio_transition_duration, bg_volume, bg_loop)
    apply_config_overrides(overrides)

    custom_caption = None
    if custom_caption_text:
        custom_caption = {
            'text': custom_caption_text,
            'duration': custom_caption_duration,
            'position': custom_caption_position,
            'color': custom_caption_color,
            'font_size': custom_caption_font_size,
        }

    process_options = {
        'background_path': background,
        'caption_position': caption_position,
        'output_folder': output,
        'single_color': single_color,
        'max_words': max_words,
        'remove_punctuation': no_punctuation,
        'whisper_model': whisper_model,
        'render_options': {
            'intro_audio': intro_audio,
            'outro_audio': outro_audio,
            'bg_audio': bg_audio,
            'bg_audio_paths': _parse_bg_paths(bg_audio_paths) or None,
            'bg_volume': bg_volume,
            'bg_loop': bg_loop,
            'custom_caption': custom_caption,
            'smart_crop': smart_crop,
            'word_highlight': word_highlight,
        },
    }

    video_names = _resolve_input(input)
    _process_queue(video_names, process_options, overrides)


@app.command()
def extract(
    input: str = typer.Option(..., '--input', '-i', help='Path to input video file.'),
    output: Optional[str] = typer.Option('EXTRACTED_CLIPS', '--output', '-o', help='Output folder for extracted clips.'),
    llm_model: str = typer.Option(LLM_MODEL, '--llm-model', help='Ollama model for clip extraction.'),
    max_clips: int = typer.Option(LLM_MAX_CLIPS, '--max-clips', help='Maximum number of clips to extract.'),
    min_duration: float = typer.Option(LLM_MIN_CLIP_DURATION, '--min-duration', help='Minimum clip duration in seconds.'),
    max_duration: float = typer.Option(LLM_MAX_CLIP_DURATION, '--max-duration', help='Maximum clip duration in seconds.'),
    custom_prompt: Optional[str] = typer.Option(None, '--custom-prompt', help='Custom instructions for the LLM.'),
    sort_by_rating: bool = typer.Option(False, '--sort-by-rating', help='Sort clips by LLM rating instead of chronological.'),
    add_captions: bool = typer.Option(False, '--add-captions', help='Add captions to extracted clips.'),
    whisper_model: str = typer.Option(WHISPERX_MODEL, '--whisper-model', help='WhisperX model for transcription.'),
    separate_clips: bool = typer.Option(False, '--separate-clips', help='Save clips as separate files instead of concatenating.'),
    use_openrouter: bool = typer.Option(False, '--use-openrouter', help='Use OpenRouter instead of Ollama.'),
    openrouter_key: Optional[str] = typer.Option(None, '--openrouter-key', help='OpenRouter API key.'),
    openrouter_model: str = typer.Option(OPENROUTER_MODEL, '--openrouter-model', help='OpenRouter model.'),
    caption_position: Optional[str] = typer.Option(None, '--caption-position', help='Caption position for extracted clips.'),
    single_color: bool = typer.Option(False, '--single-color', help='Use one color for captions.'),
    max_words: int = typer.Option(MAX_WORDS_PER_CAPTION, '--max-words', help='Maximum words per caption.'),
    no_punctuation: bool = typer.Option(False, '--no-punctuation', help='Remove punctuation from captions.'),
    word_highlight: bool = typer.Option(WORD_HIGHLIGHT, '--word-highlight/--no-word-highlight', help='Highlight the actively spoken word inside each caption.'),
    skip_first_seconds: float = typer.Option(30.0, '--skip-first-seconds', help='Filter clips starting before this many seconds (only for videos > 60s). Set 0 to disable.'),
    diarize: bool = typer.Option(ENABLE_DIARIZATION, '--diarize/--no-diarize', help='Enable speaker diarization (requires HuggingFace token).'),
    min_speakers: Optional[int] = typer.Option(None, '--min-speakers', help='Minimum number of speakers for diarization. Forces pyannote to find at least this many.'),
    max_speakers: Optional[int] = typer.Option(None, '--max-speakers', help='Maximum number of speakers for diarization. Forces pyannote to cluster into at most this many.'),
    orientation: str = typer.Option('vertical', '--orientation', help='Video orientation: vertical (1080x1920) or horizontal (1920x1080).'),
    speaker_colors: Optional[str] = typer.Option(None, '--speaker-colors', help='Custom speaker colors as JSON: {"SPEAKER_00":"#FF0000","SPEAKER_01":"#00FF00"}'),
    intro_audio: Optional[str] = typer.Option(None, '--intro-audio', help='Path to audio file played at the beginning of each clip (overlaps clip audio).'),
    outro_audio: Optional[str] = typer.Option(None, '--outro-audio', help='Path to audio file played at the end of each clip (overlaps clip audio).'),
    bg_audio: Optional[str] = typer.Option(None, '--bg-audio', help='Path to background audio file played during clip at reduced volume.'),
    bg_audio_paths: Optional[str] = typer.Option(None, '--bg-audio-paths', help='Comma-separated list of background audio files played sequentially during clip.'),
    bg_volume: float = typer.Option(BACKGROUND_AUDIO_VOLUME, '--bg-volume', help='Background audio volume (0.0-1.0). Default: 0.15'),
    bg_loop: bool = typer.Option(BACKGROUND_AUDIO_LOOP, '--bg-loop/--no-bg-loop', help='Loop background audio sequence if it runs out before clip ends. Default: enabled'),
    audio_mode: str = typer.Option(AUDIO_MODE, '--audio-mode', help='Audio overlay mode: overlap (mix-in, no duration change) or extend (pad before/after clip with transition). Default: overlap'),
    audio_transition: str = typer.Option(AUDIO_TRANSITION, '--audio-transition', help='Transition effect for extend mode: slideleft, slideright, slideup, slidedown, fade, wipeleft, wiperight. Default: slideleft'),
    audio_transition_duration: float = typer.Option(AUDIO_TRANSITION_DURATION, '--audio-transition-duration', help='Transition duration in seconds for extend mode. Default: 0.5'),
    single_pass: bool = typer.Option(False, '--single-pass', help='Single-pass mode: extract + caption in one ffmpeg call per clip (faster, less disk space). Default: two-step (extract raw clips, then caption separately).'),
    custom_caption_text: Optional[str] = typer.Option(None, '--custom-caption-text', help='Custom text to show at the beginning of each clip (e.g. "Subscribe for more!").'),
    custom_caption_duration: float = typer.Option(3.0, '--custom-caption-duration', help='How long the custom caption stays on screen (seconds). Default: 3.0'),
    custom_caption_position: str = typer.Option('center', '--custom-caption-position', help='Position for custom caption: top, center, bottom. Default: center'),
    custom_caption_color: str = typer.Option('#FFFFFF', '--custom-caption-color', help='Text color for custom caption (hex). Default: #FFFFFF'),
    custom_caption_font_size: int = typer.Option(80, '--custom-caption-font-size', help='Font size for custom caption. Default: 80'),
    custom_caption_use_title: bool = typer.Option(False, '--custom-caption-use-title', help='Use the LLM-generated clip title as the custom intro caption text for each clip.'),
    avoid_previous_clips: bool = typer.Option(False, '--avoid-previous-clips', help='Tell the LLM to avoid clips found in previous runs for this video.'),
    eliminate_previous_clips: bool = typer.Option(False, '--eliminate-previous-clips', help='Programmatically remove clips that overlap with previously found clips.'),
    smart_crop: bool = typer.Option(SMART_CROP, '--smart-crop/--no-smart-crop', help='Keep faces / the active speaker in frame when cropping (requires opencv-python-headless). Default: off'),
):
    """Extract interesting clips from a long video using an LLM."""
    import config as _cfg
    overrides = _build_config_overrides(diarize, min_speakers, max_speakers, orientation, speaker_colors,
                                        audio_mode, audio_transition, audio_transition_duration, bg_volume, bg_loop)
    overrides.update({
        'INTRO_AUDIO_PATH': intro_audio,
        'OUTRO_AUDIO_PATH': outro_audio,
        'BACKGROUND_AUDIO_PATH': bg_audio,
    })
    if bg_audio_paths:
        overrides['BACKGROUND_AUDIO_PATHS'] = _parse_bg_paths(bg_audio_paths)
    apply_config_overrides(overrides)
    logging.info('=' * 60)
    logging.info('LLM CLIP EXTRACTION MODE')
    logging.info('=' * 60)

    # Build custom caption base dict if text is provided or use_title is enabled
    custom_caption = None
    if custom_caption_text or custom_caption_use_title:
        custom_caption = {
            'text': custom_caption_text or '',
            'duration': custom_caption_duration,
            'position': custom_caption_position,
            'color': custom_caption_color,
            'font_size': custom_caption_font_size,
            'use_title': custom_caption_use_title,
        }
        if custom_caption_use_title:
            logging.info(f'Custom caption: using LLM clip titles ({custom_caption_duration}s, {custom_caption_position}, {custom_caption_color})')
        else:
            logging.info(f'Custom caption: "{custom_caption_text}" ({custom_caption_duration}s, {custom_caption_position}, {custom_caption_color})')

    if not os.path.exists(input):
        raise typer.BadParameter(f'Input video not found: {input}')

    logging.info(f'Video: {input}')
    logging.info(f'Model: {llm_model}')
    logging.info(f'Max clips: {max_clips}')
    logging.info(f'Duration range: {min_duration}s - {max_duration}s')
    logging.info(f'Whisper model: {whisper_model}')
    logging.info('Transcribing audio with WhisperX...')

    workflow_start = time.time()
    transcribe_start = time.time()

    vc = VideoCreation(clip=None, video_path=input, whisper_model=whisper_model)
    transcription = vc.get_transcription()

    transcribe_time = time.time() - transcribe_start
    logging.info(f'✅ Transcription complete: {transcribe_time:.1f}s ({transcribe_time/60:.1f} min).')

    use_openrouter = use_openrouter or USE_OPENROUTER
    openrouter_key = openrouter_key or os.getenv('OPENROUTER_API_KEY') or _cfg.OPENROUTER_API_KEY
    openrouter_model = openrouter_model or OPENROUTER_MODEL

    extractor = LLMClipExtractor(
        model=llm_model,
        max_clips=max_clips,
        min_clip_duration=min_duration,
        max_clip_duration=max_duration,
        use_openrouter=use_openrouter,
        openrouter_key=openrouter_key,
        openrouter_model=openrouter_model,
    )

    logging.info('Analyzing transcript with LLM and extracting clips...')
    extraction_start = time.time()
    
    if single_pass and (add_captions or custom_caption):
        # Single-pass mode: get clip plans, then extract+caption in one ffmpeg call per clip
        clips_info = extractor.extract_clips(
            input,
            transcription,
            output,
            custom_prompt=custom_prompt,
            sort_by_rating=sort_by_rating,
            separate_files=separate_clips,
            skip_first_seconds=skip_first_seconds,
            plan_only=True,
            avoid_previous_clips=avoid_previous_clips,
            eliminate_previous_clips=eliminate_previous_clips,
        )
        extraction_time = time.time() - extraction_start
        logging.info(f'✅ LLM analysis complete: {extraction_time:.1f}s ({extraction_time/60:.1f} min)')
        
        if not clips_info:
            logging.warning('No clips to render')
            return
        
        logging.info('')
        logging.info('=' * 60)
        logging.info('SINGLE-PASS: EXTRACTING + CAPTIONING CLIPS')
        logging.info('=' * 60)
        
        caption_start = time.time()
        reserved_paths = set()
        tasks = []
        for idx, clip_info in enumerate(clips_info):
            start = clip_info['start']
            end = clip_info['end']
            title = clip_info.get('title', f'Clip_{idx+1}')
            title = title.replace(' ', '_').replace('/', '_')
            title = ''.join(c for c in title if c.isalnum() or c in ('_', '-'))
            output_filename, output_path = _unique_output_path(
                output, f'clip_{idx+1:02d}_{title}_captioned.mp4', reserved_paths
            )
            clip_custom_caption = None
            if custom_caption:
                clip_custom_caption = dict(custom_caption)
                if custom_caption.get('use_title'):
                    clip_custom_caption['text'] = clip_info.get('title', f'Clip {idx+1}')
            tasks.append((idx, start, end, title, output_filename, output_path, clip_custom_caption))

        # When concatenating, skip bg audio per-clip (it will be mixed over the full video after concat)
        per_clip_bg_audio = bg_audio if separate_clips else None
        per_clip_bg_paths = _cfg.BACKGROUND_AUDIO_PATHS if (bg_audio_paths and separate_clips) else None

        def _render_one_single_pass(task):
            idx, start, end, title, output_filename, output_path, clip_custom_caption = task
            logging.info(f'Rendering clip {idx+1}/{len(tasks)}: {start:.1f}s - {end:.1f}s ({title})')
            try:
                render_clip_ffmpeg(
                    input,
                    output_path,
                    transcription if add_captions else [],
                    clip_start=start,
                    clip_end=end,
                    caption_position=caption_position,
                    single_color=single_color,
                    max_words=max_words,
                    remove_punctuation=no_punctuation,
                    resolution=config.FULL_RESOLUTION,
                    intro_audio=intro_audio,
                    outro_audio=outro_audio,
                    bg_audio=per_clip_bg_audio,
                    bg_audio_paths=per_clip_bg_paths,
                    bg_volume=bg_volume,
                    bg_loop=bg_loop,
                    custom_caption=clip_custom_caption,
                    smart_crop=smart_crop,
                    word_highlight=word_highlight,
                )
                logging.info(f'✅ Saved: {output_filename}')
                return output_path
            except Exception as e:
                logging.error(f'Failed to render clip {idx+1}: {e}')
                import traceback
                traceback.print_exc()
                return None

        render_workers = max(1, min(getattr(config, 'MAX_RENDER_WORKERS', 2), len(tasks)))
        if render_workers > 1:
            from concurrent.futures import ThreadPoolExecutor
            logging.info(f'Rendering {len(tasks)} clips in parallel ({render_workers} workers)...')
            with ThreadPoolExecutor(max_workers=render_workers) as pool:
                results = list(pool.map(_render_one_single_pass, tasks))
        else:
            results = [_render_one_single_pass(t) for t in tasks]
        captioned_clips = [p for p in results if p]

        caption_time = time.time() - caption_start
        logging.info(f'✅ Captioning complete: {caption_time:.1f}s ({caption_time/60:.1f} min)')

        # Concatenate captioned clips if not separate
        if not separate_clips and len(captioned_clips) > 1:
            bg_paths = _cfg.BACKGROUND_AUDIO_PATHS if bg_audio_paths else ([bg_audio] if bg_audio else None)
            _concat_and_mix_clips(captioned_clips, output, bg_paths, bg_volume, bg_loop)
        
        total_time = time.time() - workflow_start
        logging.info('=' * 60)
        logging.info(f'⏱️ TOTAL WORKFLOW TIME: {total_time:.1f}s ({total_time/60:.1f} min)')
        logging.info(f'   - Transcription: {transcribe_time:.1f}s ({transcribe_time/total_time*100:.1f}%)')
        logging.info(f'   - LLM Analysis: {extraction_time:.1f}s ({extraction_time/total_time*100:.1f}%)')
        logging.info(f'   - Extract+Caption: {caption_time:.1f}s ({caption_time/total_time*100:.1f}%)')
        logging.info('=' * 60)
        logging.info(f'COMPLETE: {len(captioned_clips)} captioned clips saved to {output}')
        return
    
    # Two-step mode: extract raw clips, then caption separately
    output_paths = extractor.extract_clips(
        input,
        transcription,
        output,
        custom_prompt=custom_prompt,
        sort_by_rating=sort_by_rating,
        separate_files=separate_clips,
        skip_first_seconds=skip_first_seconds,
        avoid_previous_clips=avoid_previous_clips,
        eliminate_previous_clips=eliminate_previous_clips,
        concatenate=not separate_clips and not (add_captions or custom_caption),
    )
    extraction_time = time.time() - extraction_start
    logging.info(f'✅ Extraction complete: {extraction_time:.1f}s ({extraction_time/60:.1f} min)')

    if (add_captions or custom_caption) and output_paths:
        logging.info('')
        logging.info('=' * 60)
        if add_captions:
            logging.info('ADDING CAPTIONS TO EXTRACTED CLIPS')
        else:
            logging.info('ADDING CUSTOM CAPTION TO EXTRACTED CLIPS')
        logging.info('=' * 60)

        caption_start = time.time()
        reserved_paths = set()
        raw_clips = [p for p in output_paths if not p.endswith('_combined.mp4')]
        two_step_tasks = [
            (clip_path, *_unique_output_path(output, os.path.splitext(os.path.basename(clip_path))[0] + '_captioned.mp4', reserved_paths))
            for clip_path in raw_clips
        ]
        per_clip_bg_audio = bg_audio if separate_clips else None
        per_clip_bg_paths = _cfg.BACKGROUND_AUDIO_PATHS if (bg_audio_paths and separate_clips) else None

        def _caption_one_two_step(task):
            clip_path, output_filename, output_path = task
            try:
                logging.info(f'Captioning: {os.path.basename(clip_path)}')
                clip_vc = VideoCreation(
                    clip=None,
                    background_path=None,
                    caption_position=caption_position,
                    single_color=single_color,
                    max_words=max_words,
                    remove_punctuation=no_punctuation,
                    video_path=clip_path,
                    whisper_model=whisper_model,
                )
                clip_transcription = clip_vc.get_transcription()
                if not add_captions:
                    clip_transcription = []

                clip_custom_caption = None
                if custom_caption:
                    clip_custom_caption = dict(custom_caption)
                    if custom_caption.get('use_title'):
                        clip_title = ''
                        trans_json = os.path.splitext(clip_path)[0] + '_transcription.json'
                        if os.path.exists(trans_json):
                            try:
                                with open(trans_json, 'r', encoding='utf-8') as f:
                                    td = json.load(f)
                                clip_title = td.get('title', '')
                            except Exception:
                                pass
                        clip_custom_caption['text'] = clip_title or os.path.splitext(os.path.basename(clip_path))[0]

                render_ffmpeg(
                    clip_path,
                    output_path,
                    clip_transcription,
                    caption_position=caption_position,
                    single_color=single_color,
                    max_words=max_words,
                    remove_punctuation=no_punctuation,
                    resolution=config.FULL_RESOLUTION,
                    intro_audio=intro_audio,
                    outro_audio=outro_audio,
                    bg_audio=per_clip_bg_audio,
                    bg_audio_paths=per_clip_bg_paths,
                    bg_volume=bg_volume,
                    bg_loop=bg_loop,
                    custom_caption=clip_custom_caption,
                    smart_crop=smart_crop,
                    word_highlight=word_highlight,
                )

                logging.info(f'✅ Saved: {output_filename}')
                if separate_clips and os.path.exists(clip_path):
                    try:
                        os.remove(clip_path)
                    except OSError:
                        pass
                return output_path
            except Exception as e:
                logging.error(f'Failed to caption {clip_path}: {e}')
                import traceback
                traceback.print_exc()
                return None

        render_workers = max(1, min(getattr(config, 'MAX_RENDER_WORKERS', 2), len(two_step_tasks))) if two_step_tasks else 1
        if render_workers > 1:
            from concurrent.futures import ThreadPoolExecutor
            logging.info(f'Captioning {len(two_step_tasks)} clips in parallel ({render_workers} workers)...')
            with ThreadPoolExecutor(max_workers=render_workers) as pool:
                results = list(pool.map(_caption_one_two_step, two_step_tasks))
        else:
            results = [_caption_one_two_step(t) for t in two_step_tasks]
        captioned_clips = [p for p in results if p]

        caption_time = time.time() - caption_start
        logging.info(f'✅ Captioning complete: {caption_time:.1f}s ({caption_time/60:.1f} min)')

        # Concatenate captioned clips if not separate
        if not separate_clips and len(captioned_clips) > 1:
            bg_paths = _cfg.BACKGROUND_AUDIO_PATHS if bg_audio_paths else ([bg_audio] if bg_audio else None)
            _concat_and_mix_clips(captioned_clips, output, bg_paths, bg_volume, bg_loop)

        total_time = time.time() - workflow_start
        logging.info('=' * 60)
        logging.info(f'⏱️ TOTAL WORKFLOW TIME: {total_time:.1f}s ({total_time/60:.1f} min)')
        logging.info(f'   - Transcription: {transcribe_time:.1f}s ({transcribe_time/total_time*100:.1f}%)')
        logging.info(f'   - LLM + Extraction: {extraction_time:.1f}s ({extraction_time/total_time*100:.1f}%)')
        logging.info(f'   - Captioning: {caption_time:.1f}s ({caption_time/total_time*100:.1f}%)')
        logging.info('=' * 60)
        logging.info(f'COMPLETE: {len(captioned_clips)} captioned clips saved to {output}')
        logging.info('=' * 60)
    else:
        total_time = time.time() - workflow_start
        logging.info('=' * 60)
        logging.info(f'⏱️ TOTAL WORKFLOW TIME: {total_time:.1f}s ({total_time/60:.1f} min)')
        logging.info(f'   - Transcription: {transcribe_time:.1f}s ({transcribe_time/total_time*100:.1f}%)')
        logging.info(f'   - LLM + Extraction: {extraction_time:.1f}s ({extraction_time/total_time*100:.1f}%)')
        logging.info('=' * 60)
        logging.info(f'EXTRACTION COMPLETE: {len(output_paths)} clips saved to {output}')
        logging.info('=' * 60)


if __name__ == '__main__':
    app()
