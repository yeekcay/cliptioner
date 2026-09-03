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
    INTRO_AUDIO_PATH,
    OUTRO_AUDIO_PATH,
    BACKGROUND_AUDIO_PATH,
    BACKGROUND_AUDIO_PATHS,
    BACKGROUND_AUDIO_VOLUME,
    BACKGROUND_AUDIO_LOOP,
    AUDIO_MODE,
    AUDIO_TRANSITION,
    AUDIO_TRANSITION_DURATION,
    get_speaker_color,
)
from modules.captioner.caption_groups import get_caption_groups


def _get_ffprobe_exe() -> str:
    """Return the ffprobe executable path, preferring system ffprobe."""
    ffprobe = shutil.which('ffprobe')
    if ffprobe:
        return ffprobe
    raise FileNotFoundError('ffprobe not found. Install it or add it to PATH.')


def _get_audio_duration(ffprobe: str, audio_path: str) -> float:
    """Get duration of an audio file in seconds using ffprobe."""
    try:
        result = subprocess.run(
            [ffprobe, '-v', 'error', '-show_entries', 'format=duration',
             '-of', 'default=noprint_wrappers=1:nokey=1', audio_path],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True
        )
        return float(result.stdout.strip())
    except Exception:
        return 0.0


def _resolve_bg_paths(bg_path: str = None, bg_paths: list = None) -> list:
    """Resolve background audio paths from single path or list, filtering to existing files."""
    paths = []
    if bg_paths:
        paths.extend(bg_paths)
    if bg_path:
        paths.append(bg_path)
    if not paths and BACKGROUND_AUDIO_PATHS:
        paths.extend(BACKGROUND_AUDIO_PATHS)
    if not paths and BACKGROUND_AUDIO_PATH:
        paths.append(BACKGROUND_AUDIO_PATH)
    return [p for p in paths if p and os.path.exists(p)]


def _create_bg_concat_list(bg_paths: list) -> str:
    """Write a temp concat list file for multiple bg audio files and return its path."""
    fd, list_path = tempfile.mkstemp(suffix='.txt', prefix='bg_concat_')
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        for p in bg_paths:
            abs_path = os.path.abspath(p).replace(os.sep, '/')
            f.write(f"file '{abs_path}'\n")
    return list_path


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
    custom_caption: dict = None,
) -> str:
    """Generate an ASS subtitle file for the given captions.

    Args:
        custom_caption: Optional dict with keys: text, duration, position, color, font_size.
                        If provided, adds an extra Dialogue line at the start of the video.
    """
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
    ]

    # Add custom caption style if needed
    custom_style_name = None
    if custom_caption and custom_caption.get('text'):
        cc_font_size = custom_caption.get('font_size') or font_size
        cc_color = _ass_color(custom_caption.get('color', '#FFFFFF'))
        custom_style_name = 'CustomCaption'
        lines.append(
            f'Style: {custom_style_name},{font_name},{cc_font_size},{cc_color},&H000000FF,{outline_color},{back_color},1,0,0,0,100,100,0,0,1,{outline},0,2,40,40,40,0'
        )

    lines.extend([
        '',
        '[Events]',
        'Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text',
    ])

    # Add custom caption Dialogue line first (layer 1 so it renders above regular captions)
    if custom_caption and custom_caption.get('text') and custom_style_name:
        cc_text = custom_caption['text']
        cc_duration = custom_caption.get('duration', 3.0)
        cc_position = custom_caption.get('position', 'center')

        # Calculate alignment and margin for custom caption
        if cc_position == 'top':
            cc_alignment = 8
            cc_margin_v = round(height * (CAPTION_POSITION_TOP / 100))
        elif cc_position == 'center':
            cc_alignment = 5
            cc_margin_v = round(height * (CAPTION_POSITION_CENTER / 100))
        elif cc_position == 'bottom':
            cc_alignment = 2
            cc_margin_v = round(height * ((100 - CAPTION_POSITION_BOTTOM) / 100))
        else:
            cc_alignment = 5
            cc_margin_v = round(height * (CAPTION_POSITION_CENTER / 100))

        cc_h_start = _format_ass_time(0.0)
        cc_h_end = _format_ass_time(cc_duration)
        cc_escaped = _ass_escape(cc_text)
        cc_dialogue = f'{{\\an{cc_alignment}}}{cc_escaped}'
        lines.append(
            f'Dialogue: 1,{cc_h_start},{cc_h_end},{custom_style_name},,0,0,{cc_margin_v},,{cc_dialogue}'
        )

    # Determine the custom caption end time (if any) to suppress overlapping transcription captions
    cc_end_time = 0.0
    if custom_caption and custom_caption.get('text') and custom_style_name:
        cc_end_time = custom_caption.get('duration', 3.0)

    for cap in captions:
        start = cap['caption_start']
        end = cap['caption_end']
        speaker = cap['caption_speaker']
        text = cap['caption_text']

        # Suppress transcription captions that start during the custom intro caption period
        if cc_end_time > 0 and start < cc_end_time:
            continue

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


def _generate_custom_caption_ass(
    custom_caption: dict,
    resolution: Tuple[int, int],
    fonts_dir: str,
    output_path: str,
) -> str:
    """Generate an ASS file containing only a custom intro caption (no transcription captions).

    Args:
        custom_caption: dict with keys: text, duration, position, color, font_size.
        resolution: (width, height) of the output video.
        fonts_dir: Path to fonts directory.
        output_path: Where to write the .ass file.
    """
    width, height = resolution
    font_name = _detect_font_name()
    font_size = FONT_SIZE
    outline = FONT_BORDER_WEIGHT
    cc_font_size = custom_caption.get('font_size') or font_size
    cc_color = _ass_color(custom_caption.get('color', '#FFFFFF'))
    outline_color = '&H00000000'
    back_color = '&H00000000'

    cc_position = custom_caption.get('position', 'center')
    if cc_position == 'top':
        cc_alignment = 8
        cc_margin_v = round(height * (CAPTION_POSITION_TOP / 100))
    elif cc_position == 'center':
        cc_alignment = 5
        cc_margin_v = round(height * (CAPTION_POSITION_CENTER / 100))
    elif cc_position == 'bottom':
        cc_alignment = 2
        cc_margin_v = round(height * ((100 - CAPTION_POSITION_BOTTOM) / 100))
    else:
        cc_alignment = 5
        cc_margin_v = round(height * (CAPTION_POSITION_CENTER / 100))

    cc_duration = custom_caption.get('duration', 3.0)
    cc_text = custom_caption['text']
    cc_escaped = _ass_escape(cc_text)

    lines = [
        '[Script Info]',
        'Title: Custom caption',
        'ScriptType: v4.00+',
        f'PlayResX: {width}',
        f'PlayResY: {height}',
        'ScaledBorderAndShadow: yes',
        '',
        '[V4+ Styles]',
        'Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding',
        f'Style: CustomCaption,{font_name},{cc_font_size},{cc_color},&H000000FF,{outline_color},{back_color},1,0,0,0,100,100,0,0,1,{outline},0,2,40,40,40,0',
        '',
        '[Events]',
        'Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text',
        f'Dialogue: 0,{_format_ass_time(0.0)},{_format_ass_time(cc_duration)},CustomCaption,,0,0,{cc_margin_v},,{{\\an{cc_alignment}}}{cc_escaped}',
    ]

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


def _build_audio_filter(
    duration: float,
    intro_path: str = None,
    outro_path: str = None,
    bg_path: str = None,
    bg_paths: list = None,
    bg_volume: float = 0.15,
    bg_loop: bool = None,
) -> Tuple[str, List[str], List[str]]:
    """Build ffmpeg audio filter chain for intro/outro/background mixing (overlap mode).

    Audio timeline (all overlapping, no duration extension):
    [intro over clip start] -> [clip audio + bg at reduced volume] -> [outro over clip end]

    BG plays between intro end and outro start. Supports multiple bg files played
    sequentially, with optional looping of the entire sequence.

    Returns:
        (filter_complex_audio_part, extra_input_args, temp_files)
    """
    intro_path = intro_path or INTRO_AUDIO_PATH
    outro_path = outro_path or OUTRO_AUDIO_PATH
    bg_volume = bg_volume if bg_volume is not None else BACKGROUND_AUDIO_VOLUME
    bg_loop = bg_loop if bg_loop is not None else BACKGROUND_AUDIO_LOOP

    resolved_bg_paths = _resolve_bg_paths(bg_path, bg_paths)

    if not intro_path and not outro_path and not resolved_bg_paths:
        return None, [], []

    extra_inputs = []
    filter_parts = []
    temp_files = []
    mix_inputs = ['[0:a]']
    input_idx = 1

    # Normalize clip audio
    filter_parts.append('[0:a]aformat=fltp:44100[clip_a]')
    mix_inputs = ['[clip_a]']

    # Get audio durations for delay calculations
    intro_dur = 0.0
    outro_dur = 0.0
    if intro_path or outro_path:
        try:
            ffprobe = _get_ffprobe_exe()
            if intro_path and os.path.exists(intro_path):
                intro_dur = _get_audio_duration(ffprobe, intro_path)
            if outro_path and os.path.exists(outro_path):
                outro_dur = _get_audio_duration(ffprobe, outro_path)
        except Exception as e:
            logging.warning(f'Could not get audio durations via ffprobe: {e}')

    # Intro: play at start (delay=0), overlap with clip audio
    if intro_path and os.path.exists(intro_path):
        extra_inputs.extend(['-i', intro_path])
        filter_parts.append(
            f'[{input_idx}:a]aformat=fltp:44100,adelay=0|0[intro_d]'
        )
        mix_inputs.append('[intro_d]')
        input_idx += 1

    # BG: play after intro, before outro, at reduced volume (loops sequence if enabled)
    if resolved_bg_paths:
        if len(resolved_bg_paths) == 1:
            if bg_loop:
                extra_inputs.extend(['-stream_loop', '-1', '-i', resolved_bg_paths[0]])
            else:
                extra_inputs.extend(['-i', resolved_bg_paths[0]])
        else:
            bg_list_path = _create_bg_concat_list(resolved_bg_paths)
            temp_files.append(bg_list_path)
            concat_args = ['-f', 'concat', '-safe', '0']
            if bg_loop:
                concat_args.extend(['-stream_loop', '-1'])
            concat_args.extend(['-i', bg_list_path])
            extra_inputs.extend(concat_args)
        bg_delay_ms = int(intro_dur * 1000)
        bg_end = duration - outro_dur
        bg_play_duration = max(0.1, bg_end - intro_dur)
        filter_parts.append(
            f'[{input_idx}:a]aformat=fltp:44100,volume={bg_volume},'
            f'atrim=duration={bg_play_duration:.3f},adelay={bg_delay_ms}|{bg_delay_ms}[bg_d]'
        )
        mix_inputs.append('[bg_d]')
        input_idx += 1

    # Outro: delay so it plays at the end of clip
    if outro_path and os.path.exists(outro_path):
        extra_inputs.extend(['-i', outro_path])
        outro_delay_ms = max(0, int((duration - outro_dur) * 1000))
        filter_parts.append(
            f'[{input_idx}:a]aformat=fltp:44100,adelay={outro_delay_ms}|{outro_delay_ms}[outro_d]'
        )
        mix_inputs.append('[outro_d]')
        input_idx += 1

    # Mix all audio streams
    n_inputs = len(mix_inputs)
    mix_str = ''.join(mix_inputs)
    filter_parts.append(
        f'{mix_str}amix=inputs={n_inputs}:duration=first:dropout_transition=0[aout]'
    )

    audio_filter = ';'.join(filter_parts)
    return audio_filter, extra_inputs, temp_files


def _build_extend_filter(
    vf: str,
    duration: float,
    width: int,
    height: int,
    intro_path: str = None,
    outro_path: str = None,
    bg_path: str = None,
    bg_paths: list = None,
    bg_volume: float = 0.15,
    bg_loop: bool = None,
    transition: str = None,
    transition_duration: float = None,
) -> Tuple[str, List[str], float, List[str]]:
    """Build ffmpeg filter_complex for extend mode with xfade transitions.

    Timeline: [frozen frame + intro audio] ->xfade-> [clip + bg audio] ->xfade-> [frozen frame + outro audio]

    Returns:
        (filter_complex, extra_input_args, total_duration, temp_files)
    """
    intro_path = intro_path or INTRO_AUDIO_PATH
    outro_path = outro_path or OUTRO_AUDIO_PATH
    bg_volume = bg_volume if bg_volume is not None else BACKGROUND_AUDIO_VOLUME
    bg_loop = bg_loop if bg_loop is not None else BACKGROUND_AUDIO_LOOP
    transition = transition or AUDIO_TRANSITION
    transition_duration = transition_duration if transition_duration is not None else AUDIO_TRANSITION_DURATION

    resolved_bg_paths = _resolve_bg_paths(bg_path, bg_paths)

    extra_inputs = []
    filter_parts = []
    temp_files = []
    input_idx = 1  # input 0 is the video

    # Get audio durations
    intro_dur = 0.0
    outro_dur = 0.0
    try:
        ffprobe = _get_ffprobe_exe()
        if intro_path and os.path.exists(intro_path):
            intro_dur = _get_audio_duration(ffprobe, intro_path)
        if outro_path and os.path.exists(outro_path):
            outro_dur = _get_audio_duration(ffprobe, outro_path)
    except Exception as e:
        logging.warning(f'Could not get audio durations via ffprobe: {e}')

    # Apply video filter to main video (scale, crop, subtitles) -> [vmain]
    filter_parts.append(f'{vf}[vmain]')

    # Create frozen first frame for intro
    if intro_dur > 0:
        filter_parts.append(
            f'[0:v]trim=duration=0.04,setpts=PTS-STARTPTS,'
            f'loop=loop={int(intro_dur*25)-1}:size=1:start=0,'
            f'scale={width}:{height}:force_original_aspect_ratio=increase,'
            f'crop={width}:{height}:(iw-{width})/2:(ih-{height})/2,setsar=1[vintro]'
        )

    # Create frozen last frame for outro
    if outro_dur > 0:
        last_frame_time = max(0, duration - 0.04)
        filter_parts.append(
            f'[0:v]trim=start={last_frame_time:.3f}:duration=0.04,setpts=PTS-STARTPTS,'
            f'loop=loop={int(outro_dur*25)-1}:size=1:start=0,'
            f'scale={width}:{height}:force_original_aspect_ratio=increase,'
            f'crop={width}:{height}:(iw-{width})/2:(ih-{height})/2,setsar=1[voutro]'
        )

    # Build video chain with xfade transitions
    video_labels = []
    video_offsets = []

    if intro_dur > 0:
        video_labels.append('[vintro]')
        video_offsets.append(intro_dur - transition_duration if intro_dur > transition_duration else intro_dur)

    video_labels.append('[vmain]')
    if outro_dur > 0:
        if intro_dur > 0:
            main_offset = intro_dur + duration - transition_duration
        else:
            main_offset = duration - transition_duration
        video_offsets.append(main_offset)
    else:
        video_offsets.append(None)

    if outro_dur > 0:
        video_labels.append('[voutro]')

    # Chain xfade transitions
    current_label = video_labels[0]
    for i in range(1, len(video_labels)):
        offset = video_offsets[i - 1] if i - 1 < len(video_offsets) else None
        if offset is not None:
            xfade_offset = max(0, offset)
            filter_parts.append(
                f'{current_label}{video_labels[i]}xfade=transition={transition}:duration={transition_duration}:offset={xfade_offset:.3f}[vxfade{i}]'
            )
            current_label = f'[vxfade{i}]'

    filter_parts.append(f'{current_label}format=yuv420p[vout]')

    # --- Audio chain ---
    filter_parts.append('[0:a]aformat=fltp:44100[clip_a]')
    audio_parts = ['[clip_a]']

    # Intro audio (no delay, plays at start)
    if intro_path and os.path.exists(intro_path) and intro_dur > 0:
        extra_inputs.extend(['-i', intro_path])
        filter_parts.append(f'[{input_idx}:a]aformat=fltp:44100[intro_a]')
        audio_parts.append('[intro_a]')
        input_idx += 1

    # BG audio (loops sequence if enabled, plays during clip portion only)
    if resolved_bg_paths:
        if len(resolved_bg_paths) == 1:
            if bg_loop:
                extra_inputs.extend(['-stream_loop', '-1', '-i', resolved_bg_paths[0]])
            else:
                extra_inputs.extend(['-i', resolved_bg_paths[0]])
        else:
            bg_list_path = _create_bg_concat_list(resolved_bg_paths)
            temp_files.append(bg_list_path)
            concat_args = ['-f', 'concat', '-safe', '0']
            if bg_loop:
                concat_args.extend(['-stream_loop', '-1'])
            concat_args.extend(['-i', bg_list_path])
            extra_inputs.extend(concat_args)
        bg_delay_ms = int(intro_dur * 1000)
        bg_play_duration = max(0.1, duration)
        filter_parts.append(
            f'[{input_idx}:a]aformat=fltp:44100,volume={bg_volume},'
            f'atrim=duration={bg_play_duration:.3f},adelay={bg_delay_ms}|{bg_delay_ms}[bg_a]'
        )
        audio_parts.append('[bg_a]')
        input_idx += 1

    # Outro audio (delayed to play after clip)
    if outro_path and os.path.exists(outro_path) and outro_dur > 0:
        extra_inputs.extend(['-i', outro_path])
        outro_delay_ms = int((intro_dur + duration) * 1000)
        filter_parts.append(
            f'[{input_idx}:a]aformat=fltp:44100,adelay={outro_delay_ms}|{outro_delay_ms}[outro_a]'
        )
        audio_parts.append('[outro_a]')
        input_idx += 1

    # Mix all audio
    n_audio = len(audio_parts)
    audio_mix_str = ''.join(audio_parts)
    filter_parts.append(
        f'{audio_mix_str}amix=inputs={n_audio}:duration=first:dropout_transition=0[aout]'
    )

    filter_complex = ';'.join(filter_parts)
    total_duration = intro_dur + duration + outro_dur
    return filter_complex, extra_inputs, total_duration, temp_files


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
    intro_audio: str = None,
    outro_audio: str = None,
    bg_audio: str = None,
    bg_audio_paths: list = None,
    bg_volume: float = None,
    bg_loop: bool = None,
    custom_caption: dict = None,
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
        intro_audio: Path to intro audio file (overlaps clip start).
        outro_audio: Path to outro audio file (overlaps clip end).
        bg_audio: Path to background audio file (plays at reduced volume).
        bg_audio_paths: List of background audio files played sequentially.
        bg_volume: Background audio volume (0.0-1.0).
        bg_loop: If True, loop the bg audio sequence.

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

    if not captions and not custom_caption:
        logging.warning('No captions to render; copying input to output')
        shutil.copy2(video_path, output_path)
        return output_path

    # Generate ASS file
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
                custom_caption=custom_caption,
            )
        elif custom_caption:
            _generate_custom_caption_ass(
                custom_caption,
                resolution=resolution,
                fonts_dir=FONTS_DIR,
                output_path=ass_path,
            )

        ffmpeg = _get_ffmpeg_exe()
        video_codec = _detect_video_codec(ffmpeg)
        if video_codec == VIDEO_CODEC_CPU and USE_GPU_ENCODING:
            logging.warning('h264_nvenc not available; falling back to libx264 CPU encoding')
        vf = _build_filter(width, height, ass_path, FONTS_DIR)

        # Get video duration for audio filter
        try:
            ffprobe = _get_ffprobe_exe()
            video_duration = _get_audio_duration(ffprobe, video_path)
        except Exception:
            video_duration = 0.0

        use_extend = (config.AUDIO_MODE == 'extend' and
                      any(p and os.path.exists(p) for p in [
                          intro_audio or INTRO_AUDIO_PATH,
                          outro_audio or OUTRO_AUDIO_PATH]))

        temp_bg_files = []
        if use_extend:
            filter_complex, audio_inputs, _, temp_bg_files = _build_extend_filter(
                vf, video_duration, width, height,
                intro_audio, outro_audio, bg_audio, bg_audio_paths, bg_volume, bg_loop,
            )
            cmd = [
                ffmpeg, '-y',
                '-i', video_path,
                *audio_inputs,
                '-filter_complex', filter_complex,
                '-map', '[vout]', '-map', '[aout]',
                *_encoding_args(video_codec),
                '-c:a', 'aac', '-b:a', '128k',
                '-pix_fmt', 'yuv420p',
                '-movflags', '+faststart',
                output_path,
            ]
        else:
            audio_filter, audio_inputs, temp_bg_files = _build_audio_filter(
                video_duration, intro_audio, outro_audio, bg_audio, bg_audio_paths, bg_volume, bg_loop
            )

            if audio_filter:
                filter_complex = f"{vf}[v];{audio_filter}"
                cmd = [
                    ffmpeg, '-y',
                    '-i', video_path,
                    *audio_inputs,
                    '-filter_complex', filter_complex,
                    '-map', '[v]', '-map', '[aout]',
                    *_encoding_args(video_codec),
                    '-c:a', 'aac', '-b:a', '128k',
                    '-pix_fmt', 'yuv420p',
                    '-movflags', '+faststart',
                    output_path,
                ]
            else:
                cmd = [
                    ffmpeg, '-y',
                    '-i', video_path,
                    '-vf', vf,
                    *_encoding_args(video_codec),
                    '-c:a', 'aac', '-b:a', '128k',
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
                if use_extend:
                    cmd = [
                        ffmpeg, '-y',
                        '-i', video_path,
                        *audio_inputs,
                        '-filter_complex', filter_complex,
                        '-map', '[vout]', '-map', '[aout]',
                        *_encoding_args(video_codec),
                        '-c:a', 'aac', '-b:a', '128k',
                        '-pix_fmt', 'yuv420p',
                        '-movflags', '+faststart',
                        output_path,
                    ]
                elif audio_filter:
                    cmd = [
                        ffmpeg, '-y',
                        '-i', video_path,
                        *audio_inputs,
                        '-filter_complex', filter_complex,
                        '-map', '[v]', '-map', '[aout]',
                        *_encoding_args(video_codec),
                        '-c:a', 'aac', '-b:a', '128k',
                        '-pix_fmt', 'yuv420p',
                        '-movflags', '+faststart',
                        output_path,
                    ]
                else:
                    cmd = [
                        ffmpeg, '-y',
                        '-i', video_path,
                        '-vf', vf,
                        *_encoding_args(video_codec),
                        '-c:a', 'aac', '-b:a', '128k',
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
        for tmp in temp_bg_files:
            try:
                os.remove(tmp)
            except (FileNotFoundError, UnboundLocalError):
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
    intro_audio: str = None,
    outro_audio: str = None,
    bg_audio: str = None,
    bg_audio_paths: list = None,
    bg_volume: float = None,
    bg_loop: bool = None,
    custom_caption: dict = None,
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
        intro_audio: Path to intro audio file (overlaps clip start).
        outro_audio: Path to outro audio file (overlaps clip end).
        bg_audio: Path to background audio file (plays at reduced volume).
        bg_audio_paths: List of background audio files played sequentially.
        bg_volume: Background audio volume (0.0-1.0).
        bg_loop: If True, loop the bg audio sequence.

    Returns:
        output_path on success.
    """
    if resolution is None:
        resolution = config.FULL_RESOLUTION
    width, height = resolution

    # Slice transcription to clip range and adjust timestamps to start from 0
    # Skip words that started more than 0.3s before the clip to avoid captions
    # appearing before their audio is actually heard in the clip.
    clip_transcription = []
    boundary_tolerance = 0.3
    for word_data in transcription:
        if 'timestamp' in word_data:
            ws, we = word_data['timestamp']
            if ws < clip_end and we > clip_start:
                if ws < clip_start - boundary_tolerance:
                    continue
                adjusted = word_data.copy()
                adjusted['timestamp'] = (
                    max(0, ws - clip_start),
                    min(clip_end - clip_start, we - clip_start)
                )
                clip_transcription.append(adjusted)
        elif 'start' in word_data:
            ss, se = word_data.get('start', 0), word_data.get('end', ss)
            if ss < clip_end and se > clip_start:
                if ss < clip_start - boundary_tolerance:
                    continue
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
                custom_caption=custom_caption,
            )
        elif custom_caption:
            _generate_custom_caption_ass(
                custom_caption,
                resolution=resolution,
                fonts_dir=FONTS_DIR,
                output_path=ass_path,
            )

        ffmpeg = _get_ffmpeg_exe()
        video_codec = _detect_video_codec(ffmpeg)
        if video_codec == VIDEO_CODEC_CPU and USE_GPU_ENCODING:
            logging.warning('h264_nvenc not available; falling back to libx264 CPU encoding')

        duration = clip_end - clip_start
        has_ass = captions or custom_caption
        vf = _build_filter(width, height, ass_path, FONTS_DIR) if has_ass else \
             f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}:(iw-{width})/2:(ih-{height})/2,setsar=1"

        use_extend = (config.AUDIO_MODE == 'extend' and
                      any(p and os.path.exists(p) for p in [
                          intro_audio or INTRO_AUDIO_PATH,
                          outro_audio or OUTRO_AUDIO_PATH]))

        temp_bg_files = []
        if use_extend:
            filter_complex, audio_inputs, _, temp_bg_files = _build_extend_filter(
                vf, duration, width, height,
                intro_audio, outro_audio, bg_audio, bg_audio_paths, bg_volume, bg_loop,
            )
            cmd = [
                ffmpeg, '-y',
                '-ss', str(clip_start),
                '-i', video_path,
                *audio_inputs,
                '-t', str(duration),
                '-filter_complex', filter_complex,
                '-map', '[vout]', '-map', '[aout]',
                *_encoding_args(video_codec),
                '-c:a', 'aac', '-b:a', '128k',
                '-pix_fmt', 'yuv420p',
                '-movflags', '+faststart',
                output_path,
            ]
        else:
            audio_filter, audio_inputs, temp_bg_files = _build_audio_filter(
                duration, intro_audio, outro_audio, bg_audio, bg_audio_paths, bg_volume, bg_loop
            )

            if audio_filter:
                filter_complex = f"{vf}[v];{audio_filter}"
                cmd = [
                    ffmpeg, '-y',
                    '-ss', str(clip_start),
                    '-i', video_path,
                    *audio_inputs,
                    '-t', str(duration),
                    '-filter_complex', filter_complex,
                    '-map', '[v]', '-map', '[aout]',
                    *_encoding_args(video_codec),
                    '-c:a', 'aac', '-b:a', '128k',
                    '-pix_fmt', 'yuv420p',
                    '-movflags', '+faststart',
                    output_path,
                ]
            else:
                cmd = [
                    ffmpeg, '-y',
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
                if use_extend:
                    cmd = [
                        ffmpeg, '-y',
                        '-ss', str(clip_start),
                        '-i', video_path,
                        *audio_inputs,
                        '-t', str(duration),
                        '-filter_complex', filter_complex,
                        '-map', '[vout]', '-map', '[aout]',
                        *_encoding_args(video_codec),
                        '-c:a', 'aac', '-b:a', '128k',
                        '-pix_fmt', 'yuv420p',
                        '-movflags', '+faststart',
                        output_path,
                    ]
                elif audio_filter:
                    cmd = [
                        ffmpeg, '-y',
                        '-ss', str(clip_start),
                        '-i', video_path,
                        *audio_inputs,
                        '-t', str(duration),
                        '-filter_complex', filter_complex,
                        '-map', '[v]', '-map', '[aout]',
                        *_encoding_args(video_codec),
                        '-c:a', 'aac', '-b:a', '128k',
                        '-pix_fmt', 'yuv420p',
                        '-movflags', '+faststart',
                        output_path,
                    ]
                else:
                    cmd = [
                        ffmpeg, '-y',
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
        for tmp in temp_bg_files:
            try:
                os.remove(tmp)
            except (FileNotFoundError, UnboundLocalError):
                pass


def mix_bg_audio_over_video(
    video_path: str,
    output_path: str,
    bg_audio_paths: list,
    bg_volume: float = 0.15,
    bg_loop: bool = True,
) -> str:
    """Mix background audio over a video, spanning the full duration.

    Concatenates multiple bg audio files if provided, loops if needed,
    and mixes with the video's existing audio at the specified volume.

    Args:
        video_path: Path to the input video (already has clip audio + intro/outro).
        output_path: Path for the output video with bg audio mixed in.
        bg_audio_paths: List of background audio file paths (played sequentially).
        bg_volume: Background audio volume (0.0-1.0).
        bg_loop: If True, loop the bg audio sequence to cover full video duration.

    Returns:
        output_path on success.
    """
    if not bg_audio_paths:
        return video_path

    ffmpeg = _get_ffmpeg_exe()
    ffprobe = _get_ffprobe_exe()

    # Get video duration
    video_duration = _get_audio_duration(ffprobe, video_path)
    if video_duration <= 0:
        logging.warning(f"Could not determine video duration for bg audio mix: {video_path}")
        return video_path

    # Build the bg audio input chain
    valid_paths = [p for p in bg_audio_paths if p and os.path.exists(p)]
    if not valid_paths:
        logging.warning("No valid bg audio files found, skipping bg audio mix")
        return video_path

    temp_files = []
    try:
        # If multiple files, concatenate them into a single temp file
        if len(valid_paths) > 1:
            concat_audio = tempfile.mktemp(suffix='.txt', prefix='bg_concat_list_')
            temp_files.append(concat_audio)
            with open(concat_audio, 'w', encoding='utf-8') as f:
                for p in valid_paths:
                    print(f"file '{os.path.abspath(p).replace(os.sep, '/')}'", file=f)
            bg_input = concat_audio
            bg_input_args = ['-f', 'concat', '-safe', '0', '-i', bg_input]
        else:
            bg_input = valid_paths[0]
            bg_input_args = ['-i', bg_input]

        # Build filter: volume adjust + loop if needed + amix with video audio
        if bg_loop:
            bg_filter = f"[1:a]volume={bg_volume},aloop=loop=-1:size=2e9,atrim=0:{video_duration}[bg]"
        else:
            bg_filter = f"[1:a]volume={bg_volume},atrim=0:{video_duration}[bg]"

        filter_complex = f"[0:a]volume=1.0[clipaudio];{bg_filter};[clipaudio][bg]amix=inputs=2:duration=first:dropout_transition=0[aout]"

        cmd = [
            ffmpeg, '-y',
            '-i', video_path,
            *bg_input_args,
            '-filter_complex', filter_complex,
            '-map', '0:v',
            '-map', '[aout]',
            '-c:v', 'copy',
            '-c:a', 'aac', '-b:a', '128k',
            '-movflags', '+faststart',
            output_path,
        ]

        logging.info(f'Mixing bg audio over concatenated video: {output_path}')
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, text=True)
        logging.info(f'✅ Bg audio mixed: {output_path}')
        return output_path

    except subprocess.CalledProcessError as e:
        logging.error(f'Failed to mix bg audio: {e.stderr}')
        return video_path
    finally:
        for tmp in temp_files:
            try:
                os.remove(tmp)
            except (FileNotFoundError, OSError):
                pass
