"""Cliptioner - AI video captioning and clip extraction CLI.

Commands:
    process     Add captions to one or more videos (default pipeline).
    extract     Extract interesting clips from a long video using an LLM.
"""

import logging
import multiprocessing
import os
import sys
import time
from typing import Optional

import typer

import config
from config import (
    ENABLE_DIARIZATION,
    INPUT_VIDEOS_DIR,
    LLM_MAX_CLIPS,
    LLM_MAX_CLIP_DURATION,
    LLM_MIN_CLIP_DURATION,
    LLM_MODEL,
    MAX_NUMBER_OF_PROCESSES,
    MAX_WORDS_PER_CAPTION,
    MODEL_NAME,
    OPENROUTER_API_KEY,
    OPENROUTER_MODEL,
    OUTPUT_VIDEOS_DIR,
    USE_OPENROUTER,
    WHISPERX_MODEL,
)
from main import start_process, delete_temp_folder, VideoCreation
from modules.captioner.ffmpeg_renderer import render as render_ffmpeg
from modules.captioner.ffmpeg_renderer import render_clip as render_clip_ffmpeg
from modules.clipper import LLMClipExtractor

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

app = typer.Typer(help='Cliptioner - AI video captioning and clip extraction')


def _clone_respository():
    """Clone the Whisper model from HuggingFace if not present."""
    import subprocess

    git_version = subprocess.run(['git', '--version'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if git_version.returncode != 0:
        raise Exception('Git is not installed. Git is required to download the model.')

    git_lfs_version = subprocess.run(['git', 'lfs', 'version'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if git_lfs_version.returncode != 0:
        raise Exception('Git LFS is not installed. LFS is required to download the model.')

    repo_url = f'https://huggingface.co/openai/{MODEL_NAME}'
    if getattr(sys, 'frozen', False):
        clone_dir = os.path.join(os.path.expanduser('~'), 'Cliptioner', 'models')
        os.makedirs(clone_dir, exist_ok=True)
        target = os.path.join(clone_dir, MODEL_NAME)
    else:
        target = MODEL_NAME
    logging.info(f'Cloning {repo_url}')
    subprocess.run(['git', 'clone', repo_url, target], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    logging.info(f'Cloned {repo_url}')


def _resolve_input(input_path: Optional[str]) -> list:
    """Resolve --input to a list of video paths."""
    if input_path:
        if os.path.isdir(input_path):
            files = os.listdir(input_path)
            valid_extensions = ('.mp4', '.mov', '.avi', '.mkv')
            video_paths = [os.path.join(input_path, f) for f in files if f.lower().endswith(valid_extensions)]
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

    return os.listdir(INPUT_VIDEOS_DIR)


def _process_queue(video_names: list, background: Optional[str], caption_position: Optional[str], output: Optional[str], single_color: bool, max_words: int, no_punctuation: bool, whisper_model: Optional[str] = None):
    """Run the main pipeline over a list of video files."""
    manager = multiprocessing.Manager()
    processes_status_dict = manager.dict()
    video_queue = multiprocessing.Queue()

    for name in video_names:
        video_queue.put(name)

    os.makedirs(INPUT_VIDEOS_DIR, exist_ok=True)
    os.makedirs(OUTPUT_VIDEOS_DIR, exist_ok=True)

    processes = {}
    num_active_processes = 0
    logging.info('STARTED')

    while (video_queue.qsize() != 0) or (len(processes) != 0):
        if (num_active_processes < MAX_NUMBER_OF_PROCESSES) and (video_queue.qsize() > 0):
            file_name = video_queue.get()
            p = multiprocessing.Process(
                target=start_process,
                args=(file_name, processes_status_dict, video_queue, background, caption_position, output, single_color, max_words, no_punctuation, whisper_model),
            )
            p.start()
            processes[p.pid] = p
            num_active_processes += 1

        for pid, complete in list(processes_status_dict.items()):
            if complete:
                processes[pid].join()
                del processes[pid]
                del processes_status_dict[pid]
                num_active_processes -= 1

    delete_temp_folder()
    logging.info('MAIN PROCESS COMPLETE')


@app.command()
def process(
    input: Optional[str] = typer.Option(None, '--input', '-i', help='Path to input video file or directory. Default: INPUT_VIDEOS folder.'),
    background: Optional[str] = typer.Option(None, '--background', '-b', help='Path to background video file.'),
    caption_position: Optional[str] = typer.Option(None, '--caption-position', '-p', help='Caption position: top, center, bottom, or percent from top.'),
    output: Optional[str] = typer.Option(None, '--output', '-o', help='Output folder. Default: OUTPUT_VIDEOS.'),
    single_color: bool = typer.Option(False, '--single-color', '-s', help='Use one color for all captions.'),
    max_words: int = typer.Option(MAX_WORDS_PER_CAPTION, '--max-words', '-w', help='Maximum words per caption.'),
    no_punctuation: bool = typer.Option(False, '--no-punctuation', help='Remove punctuation from captions.'),
    whisper_model: str = typer.Option(WHISPERX_MODEL, '--whisper-model', help='WhisperX model for transcription.'),
    diarize: bool = typer.Option(ENABLE_DIARIZATION, '--diarize/--no-diarize', help='Enable speaker diarization (requires HuggingFace token).'),
    orientation: str = typer.Option('vertical', '--orientation', help='Video orientation: vertical (1080x1920) or horizontal (1920x1080).'),
    speaker_colors: Optional[str] = typer.Option(None, '--speaker-colors', help='Custom speaker colors as JSON: {"SPEAKER_00":"#FF0000","SPEAKER_01":"#00FF00"}'),
):
    """Add captions to one or more videos."""
    import config as _cfg
    _cfg.ENABLE_DIARIZATION = diarize
    if orientation == 'horizontal':
        _cfg.FULL_RESOLUTION = (1920, 1080)
    else:
        _cfg.FULL_RESOLUTION = (1080, 1920)
    if speaker_colors:
        try:
            import json as _json
            colors = _json.loads(speaker_colors)
            _cfg.SPEAKER_COLORS.update(colors)
            logging.info(f'Custom speaker colors: {colors}')
        except Exception as e:
            logging.warning(f'Failed to parse speaker_colors: {e}')
    if getattr(sys, 'frozen', False):
        _model_path = os.path.join(os.path.expanduser('~'), 'Cliptioner', 'models', MODEL_NAME)
    else:
        _model_path = MODEL_NAME
    if not os.path.exists(_model_path):
        logging.warning(f'Model {MODEL_NAME} not found.')
        logging.info('Downloading model...')
        _clone_respository()

    video_names = _resolve_input(input)
    _process_queue(video_names, background, caption_position, output, single_color, max_words, no_punctuation, whisper_model)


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
    skip_first_seconds: float = typer.Option(30.0, '--skip-first-seconds', help='Filter clips starting before this many seconds (only for videos > 60s). Set 0 to disable.'),
    diarize: bool = typer.Option(ENABLE_DIARIZATION, '--diarize/--no-diarize', help='Enable speaker diarization (requires HuggingFace token).'),
    orientation: str = typer.Option('vertical', '--orientation', help='Video orientation: vertical (1080x1920) or horizontal (1920x1080).'),
    speaker_colors: Optional[str] = typer.Option(None, '--speaker-colors', help='Custom speaker colors as JSON: {"SPEAKER_00":"#FF0000","SPEAKER_01":"#00FF00"}'),
    single_pass: bool = typer.Option(False, '--single-pass', help='Single-pass mode: extract + caption in one ffmpeg call per clip (faster, less disk space). Default: two-step (extract raw clips, then caption separately).'),
):
    """Extract interesting clips from a long video using an LLM."""
    import config as _cfg
    _cfg.ENABLE_DIARIZATION = diarize
    if orientation == 'horizontal':
        _cfg.FULL_RESOLUTION = (1920, 1080)
    else:
        _cfg.FULL_RESOLUTION = (1080, 1920)
    if speaker_colors:
        try:
            import json as _json
            colors = _json.loads(speaker_colors)
            _cfg.SPEAKER_COLORS.update(colors)
            logging.info(f'Custom speaker colors: {colors}')
        except Exception as e:
            logging.warning(f'Failed to parse speaker_colors: {e}')
    logging.info('=' * 60)
    logging.info('LLM CLIP EXTRACTION MODE')
    logging.info('=' * 60)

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
    transcription = vc.create_transcription(audio_path=input)

    transcribe_time = time.time() - transcribe_start
    logging.info(f'✅ Transcription complete: {transcribe_time:.1f}s ({transcribe_time/60:.1f} min).')

    use_openrouter = use_openrouter or USE_OPENROUTER
    openrouter_key = openrouter_key or OPENROUTER_API_KEY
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
    
    if single_pass and add_captions:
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
        captioned_clips = []
        
        for idx, clip_info in enumerate(clips_info):
            start = clip_info['start']
            end = clip_info['end']
            title = clip_info.get('title', f'Clip_{idx+1}')
            title = title.replace(' ', '_').replace('/', '_')
            title = ''.join(c for c in title if c.isalnum() or c in ('_', '-'))
            
            logging.info(f'Rendering clip {idx+1}/{len(clips_info)}: {start:.1f}s - {end:.1f}s ({title})')
            
            try:
                output_filename = f'clip_{idx+1:02d}_{title}_captioned.mp4'
                output_path = os.path.join(output, output_filename)
                
                # Avoid overwriting existing files
                if os.path.exists(output_path):
                    base = os.path.splitext(output_filename)[0]
                    counter = 2
                    while os.path.exists(os.path.join(output, f'{base}_{counter}.mp4')):
                        counter += 1
                    output_filename = f'{base}_{counter}.mp4'
                    output_path = os.path.join(output, output_filename)
                
                render_clip_ffmpeg(
                    input,
                    output_path,
                    transcription,
                    clip_start=start,
                    clip_end=end,
                    caption_position=caption_position,
                    single_color=single_color,
                    max_words=max_words,
                    remove_punctuation=no_punctuation,
                    resolution=config.FULL_RESOLUTION,
                )
                
                captioned_clips.append(output_path)
                logging.info(f'✅ Saved: {output_filename}')
            except Exception as e:
                logging.error(f'Failed to render clip {idx+1}: {e}')
                import traceback
                traceback.print_exc()
                continue
        
        caption_time = time.time() - caption_start
        logging.info(f'✅ Captioning complete: {caption_time:.1f}s ({caption_time/60:.1f} min)')
        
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
    )
    extraction_time = time.time() - extraction_start
    logging.info(f'✅ Extraction complete: {extraction_time:.1f}s ({extraction_time/60:.1f} min)')

    if add_captions and output_paths:
        logging.info('')
        logging.info('=' * 60)
        logging.info('ADDING CAPTIONS TO EXTRACTED CLIPS')
        logging.info('=' * 60)

        caption_start = time.time()
        captioned_clips = []

        for clip_path in output_paths:
            if clip_path.endswith('_combined.mp4'):
                continue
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

                output_filename = os.path.splitext(os.path.basename(clip_path))[0] + '_captioned.mp4'
                output_path = os.path.join(output, output_filename)
                
                # Avoid overwriting existing captioned files
                if os.path.exists(output_path):
                    base = os.path.splitext(output_filename)[0]
                    counter = 2
                    while os.path.exists(os.path.join(output, f'{base}_{counter}.mp4')):
                        counter += 1
                    output_filename = f'{base}_{counter}.mp4'
                    output_path = os.path.join(output, output_filename)

                render_ffmpeg(
                    clip_path,
                    output_path,
                    clip_transcription,
                    caption_position=caption_position,
                    single_color=single_color,
                    max_words=max_words,
                    remove_punctuation=no_punctuation,
                    resolution=config.FULL_RESOLUTION,
                )

                captioned_clips.append(output_path)
                logging.info(f'✅ Saved: {output_filename}')
            except Exception as e:
                logging.error(f'Failed to caption {clip_path}: {e}')
                import traceback
                traceback.print_exc()
                continue

        caption_time = time.time() - caption_start
        logging.info(f'✅ Captioning complete: {caption_time:.1f}s ({caption_time/60:.1f} min)')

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
