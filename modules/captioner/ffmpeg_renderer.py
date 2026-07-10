"""Render captions using ffmpeg directly (no full MoviePy caption overlay)."""

import os
import shutil
import subprocess
import tempfile
import logging
from typing import List, Dict, Tuple

from PIL import ImageFont

import config
from config import (
    FONTS_DIR,
    FONT_NAME,
    FONT_SIZE,
    FONT_BORDER_WEIGHT,
    DEFAULT_SPEAKER_COLOR,
    CAPTION_POSITION_TOP,
    CAPTION_POSITION_CENTER,
    CAPTION_POSITION_BOTTOM,
    USE_GPU_ENCODING,
    VIDEO_CODEC_NVENC,
    VIDEO_CODEC_CPU,
    ENCODING_PRESET,
    get_speaker_color,
)
from modules.captioner.caption_groups import get_caption_groups


def _get_ffmpeg_exe() -> str:
    """Return the ffmpeg executable path, preferring system ffmpeg over bundled."""
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg:
        return ffmpeg
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    raise FileNotFoundError('ffmpeg not found. Install it or add it to PATH.')


def _encoder_available(ffmpeg: str, encoder: str) -> bool:
    """Check whether ffmpeg supports the requested encoder."""
    try:
        result = subprocess.run([ffmpeg, '-encoders'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        return encoder in result.stdout
    except Exception:
        return False


def _detect_video_codec(ffmpeg: str) -> str:
    """Pick h264_nvenc only if GPU encoding is enabled and the encoder exists."""
    if USE_GPU_ENCODING and _encoder_available(ffmpeg, VIDEO_CODEC_NVENC):
        return VIDEO_CODEC_NVENC
    return VIDEO_CODEC_CPU


def _ass_color(hex_color: str) -> str:
    """Convert #RRGGBB to ASS &H00BBGGRR format."""
    hex_color = hex_color.lstrip('#')
    if len(hex_color) != 6:
        return '&H00FFFFFF'
    r, g, b = hex_color[0:2], hex_color[2:4], hex_color[4:6]
    return f'&H00{b}{g}{r}'.upper()


def _ass_escape(text: str) -> str:
    """Escape characters that are special in ASS text."""
    # Order matters: backslash first, then braces.
    return text.replace('\\', '\\\\').replace('{', '\\{').replace('}', '\\}')


def _detect_font_name() -> str:
    """Try to get the font family name from the configured font file."""
    font_path = os.path.join(FONTS_DIR, FONT_NAME)
    if not os.path.exists(font_path):
        return 'Arial'
    try:
        font = ImageFont.truetype(font_path, FONT_SIZE)
        name = font.getname()
        return name[0] if name and name[0] else 'Arial'
    except Exception:
        return 'Arial'


def _generate_ass(
    captions: List[Dict],
    caption_position: str,
    single_color: bool,
    resolution: Tuple[int, int],
    fonts_dir: str,
    output_path: str,
) -> str:
    """Generate an ASS subtitle file for the given captions."""
    width, height = resolution
    font_name = _detect_font_name()
    font_size = FONT_SIZE
    outline = FONT_BORDER_WEIGHT
    default_color = _ass_color(DEFAULT_SPEAKER_COLOR)
    outline_color = '&H00000000'
    back_color = '&H00000000'

    # Determine alignment and vertical margin
    position = caption_position or ''
    if position == 'top':
        alignment = 8
        margin_v = round(height * (CAPTION_POSITION_TOP / 100))
    elif position == 'center':
        alignment = 5
        margin_v = round(height * (CAPTION_POSITION_CENTER / 100))
    elif position == 'bottom':
        alignment = 2
        margin_v = round(height * ((100 - CAPTION_POSITION_BOTTOM) / 100))
    else:
        try:
            position_percent = float(position)
            if 0 <= position_percent <= 100:
                alignment = 8
                margin_v = round(height * (position_percent / 100))
            else:
                alignment = 2
                margin_v = round(height * ((100 - CAPTION_POSITION_BOTTOM) / 100))
        except (ValueError, TypeError):
            # Default to bottom
            alignment = 2
            margin_v = round(height * ((100 - CAPTION_POSITION_BOTTOM) / 100))

    lines = [
        '[Script Info]',
        'Title: Auto-generated captions',
        'ScriptType: v4.00+',
        f'PlayResX: {width}',
        f'PlayResY: {height}',
        'ScaledBorderAndShadow: yes',
        '',
        '[V4+ Styles]',
        'Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding',
        f'Style: Default,{font_name},{font_size},{default_color},&H000000FF,{outline_color},{back_color},0,0,0,0,100,100,0,0,1,{outline},0,2,40,40,40,0',
        '',
        '[Events]',
        'Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text',
    ]

    for cap in captions:
        start = cap['caption_start']
        end = cap['caption_end']
        speaker = cap['caption_speaker']
        text = cap['caption_text']

        if single_color:
            speaker = None
        color = _ass_color(get_speaker_color(speaker))

        h_start = _format_ass_time(start)
        h_end = _format_ass_time(end)
        escaped_text = _ass_escape(text)

        dialogue_text = f'{{\\an{alignment}\\1c{color}}}{escaped_text}'
        lines.append(
            f'Dialogue: 0,{h_start},{h_end},Default,,0,0,{margin_v},,{dialogue_text}'
        )

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    return output_path


def _format_ass_time(seconds: float) -> str:
    """Format seconds as ASS time (h:mm:ss.cc)."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    centis = int(round((seconds - int(seconds)) * 100))
    if centis >= 100:
        centis = 99
    return f'{hours}:{minutes:02d}:{secs:02d}.{centis:02d}'


def _build_filter(width: int, height: int, ass_path: str, fonts_dir: str) -> str:
    """Build the ffmpeg video filter chain."""
    # Use absolute paths with forward slashes for ffmpeg filter parser.
    # On Windows, escape colons in drive letters (C:\\ -> C\:) and backslashes.
    def _ffmpeg_path(p):
        p = os.path.abspath(p)
        # Replace backslashes with forward slashes
        p = p.replace(os.sep, '/')
        # Escape colons for ffmpeg filter syntax (e.g. C:/ -> C\:/)
        p = p.replace(':', '\\:')
        return p
    ass_path = _ffmpeg_path(ass_path)
    fonts_dir = _ffmpeg_path(fonts_dir)
    # Scale to cover the target, then center crop. Then burn subtitles.
    return (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height}:(iw-{width})/2:(ih-{height})/2,"
        f"setsar=1,"
        f"subtitles='{ass_path}':fontsdir='{fonts_dir}'"
    )


def _encoding_args(video_codec: str) -> List[str]:
    """Build encoding-specific args for ffmpeg."""
    args = []
    if video_codec == 'h264_nvenc':
        args = ['-c:v', 'h264_nvenc', '-preset', 'p4', '-tune', 'hq', '-rc', 'vbr', '-cq', '20', '-b:v', '0']
    else:
        args = ['-c:v', 'libx264', '-crf', '23']
        if ENCODING_PRESET:
            args += ['-preset', ENCODING_PRESET]
    return args


def render(
    video_path: str,
    output_path: str,
    transcription: List[Dict],
    caption_position: str = None,
    single_color: bool = False,
    max_words: int = None,
    remove_punctuation: bool = None,
    background_path: str = None,
    resolution: Tuple[int, int] = None,
) -> str:
    """Render a captioned video using ffmpeg directly.

    Args:
        video_path: Input video file.
        output_path: Destination for the rendered video.
        transcription: Word-level transcription data.
        caption_position: 'top', 'center', 'bottom', or numeric percent.
        single_color: If True, use one color for all captions.
        max_words: Maximum words per caption.
        remove_punctuation: If True, strip punctuation from captions.
        background_path: Not supported yet (falls back to None).
        resolution: Output resolution (width, height). Defaults to FULL_RESOLUTION.

    Returns:
        output_path on success.
    """
    if resolution is None:
        resolution = config.FULL_RESOLUTION
    width, height = resolution

    if background_path is not None:
        logging.warning('ffmpeg caption renderer does not support background videos; ignoring background')

    # Build captions from word-level timestamps
    captions = get_caption_groups(
        transcription,
        max_words=max_words,
        remove_punctuation=remove_punctuation,
    )

    if not captions:
        logging.warning('No captions to render; copying input to output')
        shutil.copy2(video_path, output_path)
        return output_path

    # Generate ASS file
    ass_fd, ass_path = tempfile.mkstemp(suffix='.ass', prefix='captions_')
    os.close(ass_fd)
    try:
        _generate_ass(
            captions,
            caption_position=caption_position,
            single_color=single_color,
            resolution=resolution,
            fonts_dir=FONTS_DIR,
            output_path=ass_path,
        )

        ffmpeg = _get_ffmpeg_exe()
        video_codec = _detect_video_codec(ffmpeg)
        if video_codec == VIDEO_CODEC_CPU and USE_GPU_ENCODING:
            logging.warning('h264_nvenc not available; falling back to libx264 CPU encoding')
        vf = _build_filter(width, height, ass_path, FONTS_DIR)

        cmd = [
            ffmpeg,
            '-y',
            '-i', video_path,
            '-vf', vf,
            *_encoding_args(video_codec),
            '-c:a', 'aac',
            '-b:a', '128k',
            '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart',
            output_path,
        ]

        logging.info(f'Rendering captioned video with ffmpeg ({video_codec}): {output_path}')
        try:
            subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, text=True)
        except subprocess.CalledProcessError as e:
            logging.error(f'ffmpeg failed with exit code {e.returncode}')
            logging.error(f'ffmpeg stderr: {e.stderr}')
            if video_codec == VIDEO_CODEC_NVENC:
                logging.warning('NVENC render failed; retrying with CPU encoder (libx264)...')
                video_codec = VIDEO_CODEC_CPU
                cmd = [
                    ffmpeg,
                    '-y',
                    '-i', video_path,
                    '-vf', vf,
                    *_encoding_args(video_codec),
                    '-c:a', 'aac',
                    '-b:a', '128k',
                    '-pix_fmt', 'yuv420p',
                    '-movflags', '+faststart',
                    output_path,
                ]
                subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, text=True)
                logging.info(f'✅ Rendered with CPU fallback: {output_path}')
                return output_path
            raise
        logging.info(f'✅ Rendered: {output_path}')
        return output_path

    finally:
        try:
            os.remove(ass_path)
        except FileNotFoundError:
            pass


def render_clip(
    video_path: str,
    output_path: str,
    transcription: List[Dict],
    clip_start: float,
    clip_end: float,
    caption_position: str = None,
    single_color: bool = False,
    max_words: int = None,
    remove_punctuation: bool = None,
    resolution: Tuple[int, int] = None,
) -> str:
    """Extract a clip from a video and burn captions in a single ffmpeg pass.

    Combines clip extraction + caption rendering into one ffmpeg call:
    seeks to clip_start, extracts (clip_end - clip_start) seconds,
    burns ASS subtitles, scales/crops to target resolution, encodes.

    Args:
        video_path: Source video file.
        output_path: Destination for the rendered clip.
        transcription: Word-level transcription data (full video, will be sliced).
        clip_start: Start time in seconds (in source video).
        clip_end: End time in seconds (in source video).
        caption_position: 'top', 'center', 'bottom', or numeric percent.
        single_color: If True, use one color for all captions.
        max_words: Maximum words per caption.
        remove_punctuation: If True, strip punctuation from captions.
        resolution: Output resolution (width, height).

    Returns:
        output_path on success.
    """
    if resolution is None:
        resolution = config.FULL_RESOLUTION
    width, height = resolution

    # Slice transcription to clip range and adjust timestamps to start from 0
    clip_transcription = []
    for word_data in transcription:
        if 'timestamp' in word_data:
            ws, we = word_data['timestamp']
            if ws < clip_end and we > clip_start:
                adjusted = word_data.copy()
                adjusted['timestamp'] = (
                    max(0, ws - clip_start),
                    min(clip_end - clip_start, we - clip_start)
                )
                clip_transcription.append(adjusted)
        elif 'start' in word_data:
            ss, se = word_data.get('start', 0), word_data.get('end', ss)
            if ss < clip_end and se > clip_start:
                adjusted = word_data.copy()
                adjusted['start'] = max(0, ss - clip_start)
                adjusted['end'] = min(clip_end - clip_start, se - clip_start)
                clip_transcription.append(adjusted)

    if not clip_transcription:
        logging.warning(f'No transcription for clip {clip_start:.1f}-{clip_end:.1f}s; extracting without captions')

    # Build captions from sliced transcription
    captions = get_caption_groups(
        clip_transcription,
        max_words=max_words,
        remove_punctuation=remove_punctuation,
    )

    # Generate ASS file (even if empty, we still need the filter for scale/crop)
    ass_fd, ass_path = tempfile.mkstemp(suffix='.ass', prefix='captions_')
    os.close(ass_fd)
    try:
        if captions:
            _generate_ass(
                captions,
                caption_position=caption_position,
                single_color=single_color,
                resolution=resolution,
                fonts_dir=FONTS_DIR,
                output_path=ass_path,
            )

        ffmpeg = _get_ffmpeg_exe()
        video_codec = _detect_video_codec(ffmpeg)
        if video_codec == VIDEO_CODEC_CPU and USE_GPU_ENCODING:
            logging.warning('h264_nvenc not available; falling back to libx264 CPU encoding')

        duration = clip_end - clip_start
        vf = _build_filter(width, height, ass_path, FONTS_DIR) if captions else \
             f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}:(iw-{width})/2:(ih-{height})/2,setsar=1"

        cmd = [
            ffmpeg,
            '-y',
            '-ss', str(clip_start),
            '-i', video_path,
            '-t', str(duration),
            '-vf', vf,
            *_encoding_args(video_codec),
            '-c:a', 'aac',
            '-b:a', '128k',
            '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart',
            output_path,
        ]

        logging.info(f'Rendering clip {clip_start:.1f}s-{clip_end:.1f}s with captions ({video_codec}): {output_path}')
        try:
            subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, text=True)
        except subprocess.CalledProcessError as e:
            logging.error(f'ffmpeg failed with exit code {e.returncode}')
            logging.error(f'ffmpeg stderr: {e.stderr}')
            if video_codec == VIDEO_CODEC_NVENC:
                logging.warning('NVENC render failed; retrying with CPU encoder (libx264)...')
                video_codec = VIDEO_CODEC_CPU
                cmd = [
                    ffmpeg,
                    '-y',
                    '-ss', str(clip_start),
                    '-i', video_path,
                    '-t', str(duration),
                    '-vf', vf,
                    *_encoding_args(video_codec),
                    '-c:a', 'aac',
                    '-b:a', '128k',
                    '-pix_fmt', 'yuv420p',
                    '-movflags', '+faststart',
                    output_path,
                ]
                subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, text=True)
                logging.info(f'✅ Rendered with CPU fallback: {output_path}')
                return output_path
            raise
        logging.info(f'✅ Rendered: {output_path}')
        return output_path

    finally:
        try:
            os.remove(ass_path)
        except FileNotFoundError:
            pass
