"""Render captions using ffmpeg directly (no full MoviePy caption overlay)."""

import functools
import json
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
    get_speaker_color,
)
from modules.captioner.caption_groups import get_caption_groups


def _get_ffprobe_exe() -> str:
    """Return the ffprobe executable path, checking PATH and alongside ffmpeg."""
    ffprobe = shutil.which('ffprobe')
    if ffprobe:
        return ffprobe
    try:
        ffmpeg = _get_ffmpeg_exe()
        candidate = os.path.join(os.path.dirname(ffmpeg), 'ffprobe.exe' if os.name == 'nt' else 'ffprobe')
        if os.path.exists(candidate):
            return candidate
    except Exception:
        pass
    raise FileNotFoundError('ffprobe not found. Install it or add it to PATH.')


def _get_audio_duration(ffprobe: str, audio_path: str) -> float:
    """Get duration of an audio file in seconds using ffprobe."""
    try:
        result = subprocess.run(
            [ffprobe, '-v', 'error', '-show_entries', 'format=duration',
             '-of', 'default=noprint_wrappers=1:nokey=1', audio_path],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True,
            stdin=subprocess.DEVNULL,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)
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
    if not paths and config.BACKGROUND_AUDIO_PATHS:
        paths.extend(config.BACKGROUND_AUDIO_PATHS)
    if not paths and config.BACKGROUND_AUDIO_PATH:
        paths.append(config.BACKGROUND_AUDIO_PATH)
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


@functools.lru_cache(maxsize=None)
def _encoder_available(ffmpeg: str, encoder: str) -> bool:
    """Check whether ffmpeg supports the requested encoder."""
    try:
        result = subprocess.run([ffmpeg, '-encoders'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False, stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        return encoder in result.stdout
    except Exception:
        return False


def _detect_video_codec(ffmpeg: str) -> str:
    """Pick h264_nvenc only if GPU encoding is enabled and the encoder exists."""
    if config.USE_GPU_ENCODING and _encoder_available(ffmpeg, VIDEO_CODEC_NVENC):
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
    word_highlight: bool = None,
) -> str:
    """Generate an ASS subtitle file for the given captions.

    Args:
        custom_caption: Optional dict with keys: text, duration, position, color, font_size.
                        If provided, adds an extra Dialogue line at the start of the video.
        word_highlight: Highlight the actively spoken word inside each caption group.
    """
    if word_highlight is None:
        word_highlight = getattr(config, 'WORD_HIGHLIGHT', True)
    highlight_color = _ass_color(getattr(config, 'WORD_HIGHLIGHT_COLOR', '#FFD700'))

    width, height = resolution
    font_name = _detect_font_name()
    font_size = FONT_SIZE
    outline = FONT_BORDER_WEIGHT
    default_color = _ass_color(DEFAULT_SPEAKER_COLOR)
    outline_color = '&H00000000'
    back_color = '&H80000000'  # 50% translucent drop shadow for readability
    shadow_depth = 3
    margin_lr = 60  # safe side margins clear of Shorts/TikTok/Reels UI overlays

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
        f'Style: Default,{font_name},{font_size},{default_color},&H000000FF,{outline_color},{back_color},0,0,0,0,100,100,0,0,1,{outline},{shadow_depth},2,{margin_lr},{margin_lr},40,0',
    ]

    # Add custom caption style if needed
    custom_style_name = None
    if custom_caption and custom_caption.get('text'):
        cc_font_size = custom_caption.get('font_size') or font_size
        cc_color = _ass_color(custom_caption.get('color', '#FFFFFF'))
        custom_style_name = 'CustomCaption'
        lines.append(
            f'Style: {custom_style_name},{font_name},{cc_font_size},{cc_color},&H000000FF,{outline_color},{back_color},1,0,0,0,100,100,0,0,1,{outline},{shadow_depth},2,{margin_lr},{margin_lr},40,0'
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

        words = cap.get('words') if word_highlight else None
        if words and len(words) >= 2:
            # Partition [start, end] into adjacent non-overlapping per-word slices
            # so libass highlights the actively spoken word with zero extra encode cost.
            prefix = _ass_escape(cap.get('speaker_prefix', ''))
            active_color = highlight_color if single_color else color
            inactive_alpha = '&H28&' if single_color else '&H40&'

            boundaries = [start]
            for idx_w in range(1, len(words)):
                t_b = words[idx_w]['start']
                t_b = max(boundaries[-1] + 0.02, min(t_b, end - 0.02 * (len(words) - idx_w)))
                boundaries.append(t_b)
            boundaries.append(end)

            for idx_w in range(len(words)):
                s_t, e_t = boundaries[idx_w], boundaries[idx_w + 1]
                if e_t <= s_t:
                    continue
                parts = []
                if prefix:
                    parts.append(f'{{\\1c{color}\\1a&H00&\\b0\\fscx100\\fscy100}}{prefix}')
                for j_w, w_obj in enumerate(words):
                    w_esc = _ass_escape(w_obj['text'])
                    if j_w == idx_w:
                        parts.append(f'{{\\1c{active_color}\\1a&H00&\\b1\\fscx106\\fscy106}}{w_esc}')
                    else:
                        parts.append(f'{{\\1c{color}\\1a{inactive_alpha}\\b0\\fscx100\\fscy100}}{w_esc}')
                dialogue_text = f'{{\\an{alignment}}}' + ' '.join(parts)
                lines.append(
                    f'Dialogue: 0,{_format_ass_time(s_t)},{_format_ass_time(e_t)},Default,,0,0,{margin_v},,{dialogue_text}'
                )
        else:
            h_start = _format_ass_time(start)
            h_end = _format_ass_time(end)
            escaped_text = _ass_escape(text)
            pop = '\\b1' if (word_highlight and words) else ''
            dialogue_text = f'{{\\an{alignment}\\1c{color}{pop}\\fad(25,25)}}{escaped_text}'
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


def _ffmpeg_filter_path(p: str) -> str:
    """Absolute path with forward slashes and escaped colons (C:/ -> C\\:/) for ffmpeg filter syntax."""
    return os.path.abspath(p).replace(os.sep, '/').replace(':', '\\:')


def _scale_crop(width: int, height: int, crop_x: str = None) -> str:
    """Scale to cover the target, then crop. crop_x is an ffmpeg expression (default: centered)."""
    x = f"'{crop_x}'" if crop_x else f'(iw-{width})/2'
    return (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height}:{x}:(ih-{height})/2,"
        f"setsar=1"
    )


def _build_filter(width: int, height: int, ass_path: str = None, fonts_dir: str = None, crop_x: str = None) -> str:
    """Build the ffmpeg video filter chain: scale/crop, then burn subtitles (if any)."""
    vf = _scale_crop(width, height, crop_x)
    if ass_path:
        vf += f",subtitles='{_ffmpeg_filter_path(ass_path)}':fontsdir='{_ffmpeg_filter_path(fonts_dir)}'"
    return vf


def _probe_video(video_path: str) -> Dict:
    """Return duration, frame rate (as ffmpeg rational string) and size of a video."""
    info = {'duration': 0.0, 'fps': '30', 'width': 0, 'height': 0}
    try:
        result = subprocess.run(
            [_get_ffprobe_exe(), '-v', 'error', '-select_streams', 'v:0',
             '-show_entries', 'stream=width,height,r_frame_rate:format=duration', '-of', 'json', video_path],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True,
            stdin=subprocess.DEVNULL,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        )
        data = json.loads(result.stdout)
        stream = (data.get('streams') or [{}])[0]
        info['duration'] = float(data.get('format', {}).get('duration') or 0.0)
        info['width'] = int(stream.get('width') or 0)
        info['height'] = int(stream.get('height') or 0)
        rate = stream.get('r_frame_rate') or '30'
        if rate not in ('0/0', '0'):
            info['fps'] = rate
    except Exception as e:
        logging.warning(f'Could not probe video {video_path}: {e}')
    return info


def _encoding_args(video_codec: str) -> List[str]:
    """Build encoding-specific args for ffmpeg."""
    args = []
    if video_codec == 'h264_nvenc':
        args = ['-c:v', 'h264_nvenc', '-preset', 'p4', '-tune', 'hq', '-rc', 'vbr', '-cq', '20', '-b:v', '0']
    else:
        args = ['-c:v', 'libx264', '-crf', '23']
        if config.ENCODING_PRESET:
            args += ['-preset', config.ENCODING_PRESET]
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
    intro_path = intro_path or config.INTRO_AUDIO_PATH
    outro_path = outro_path or config.OUTRO_AUDIO_PATH
    bg_volume = bg_volume if bg_volume is not None else config.BACKGROUND_AUDIO_VOLUME
    bg_loop = bg_loop if bg_loop is not None else config.BACKGROUND_AUDIO_LOOP

    resolved_bg_paths = _resolve_bg_paths(bg_path, bg_paths)

    # Guard against accidentally assigning the same music track as both bg_audio
    # and intro/outro (which causes volume to jump from bg_volume to 100%).
    bg_norm = {os.path.normcase(os.path.abspath(p)) for p in resolved_bg_paths}
    if intro_path and os.path.exists(intro_path) and os.path.normcase(os.path.abspath(intro_path)) in bg_norm:
        logging.warning('Intro audio is the same file as background music — skipping duplicate intro so volume stays consistent.')
        intro_path = None
    if outro_path and os.path.exists(outro_path) and os.path.normcase(os.path.abspath(outro_path)) in bg_norm:
        logging.warning('Outro audio is the same file as background music — skipping duplicate outro so volume stays consistent.')
        outro_path = None

    if not intro_path and not outro_path and not resolved_bg_paths:
        return None, [], []

    extra_inputs = []
    filter_parts = []
    temp_files = []
    input_idx = 1

    # Normalize clip audio
    filter_parts.append('[0:a]aformat=fltp:44100,asetpts=PTS-STARTPTS[clip_a]')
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
                if outro_dur > 15.0 and outro_dur >= duration * 0.5:
                    logging.warning(
                        f'Outro audio is {outro_dur:.1f}s long (plays at 100% volume). '
                        'Use Background music for full tracks and Outro sound only for short SFX.'
                    )
        except Exception as e:
            logging.warning(f'Could not get audio durations via ffprobe: {e}')

    # Intro: play at start (delay=0), overlap with clip audio
    if intro_path and os.path.exists(intro_path):
        extra_inputs.extend(['-i', intro_path])
        filter_parts.append(f'[{input_idx}:a]aformat=fltp:44100,asetpts=PTS-STARTPTS[intro_d]')
        mix_inputs.append('[intro_d]')
        input_idx += 1

    # BG: play after intro, before outro, at reduced volume (loops sequence if enabled)
    if resolved_bg_paths:
        extra_inputs.extend(_bg_input_args(resolved_bg_paths, bg_loop, temp_files))
        bg_delay_ms = int(intro_dur * 1000)
        bg_play_duration = max(0.1, duration - outro_dur - intro_dur)
        fade_part = (
            f',afade=t=out:st={max(0.0, bg_play_duration - 0.35):.3f}:d=0.35'
            if bg_play_duration > 1.0
            else ''
        )
        filter_parts.append(
            f'[{input_idx}:a]aformat=fltp:44100,asetpts=PTS-STARTPTS,volume={bg_volume},'
            f'atrim=duration={bg_play_duration:.3f}{fade_part},adelay=delays={bg_delay_ms}:all=1,asetpts=N/SR/TB[bg_d]'
        )
        mix_inputs.append('[bg_d]')
        input_idx += 1

    # Outro: delay so it plays at the end of clip
    if outro_path and os.path.exists(outro_path):
        extra_inputs.extend(['-i', outro_path])
        outro_delay_ms = max(0, int((duration - outro_dur) * 1000))
        filter_parts.append(
            f'[{input_idx}:a]aformat=fltp:44100,asetpts=PTS-STARTPTS,adelay=delays={outro_delay_ms}:all=1,asetpts=N/SR/TB[outro_d]'
        )
        mix_inputs.append('[outro_d]')
        input_idx += 1

    # Mix all audio streams (normalize=0 keeps speech at full volume)
    filter_parts.append(
        f'{"".join(mix_inputs)}amix=inputs={len(mix_inputs)}:duration=first:dropout_transition=0:normalize=0,asetpts=N/SR/TB[aout]'
    )

    return ';'.join(filter_parts), extra_inputs, temp_files


def _bg_input_args(bg_paths: list, bg_loop: bool, temp_files: list) -> List[str]:
    """ffmpeg input args for one or more (optionally looped) background audio files."""
    loop_args = ['-stream_loop', '-1'] if bg_loop else []
    if len(bg_paths) == 1:
        return [*loop_args, '-i', bg_paths[0]]
    bg_list_path = _create_bg_concat_list(bg_paths)
    temp_files.append(bg_list_path)
    return ['-f', 'concat', '-safe', '0', *loop_args, '-i', bg_list_path]


def _build_extend_filter(
    vf: str,
    duration: float,
    width: int,
    height: int,
    fps: str,
    intro_path: str = None,
    outro_path: str = None,
    bg_path: str = None,
    bg_paths: list = None,
    bg_volume: float = 0.15,
    bg_loop: bool = None,
    transition: str = None,
    transition_duration: float = None,
    intro_crop_x: str = None,
    outro_crop_x: str = None,
) -> Tuple[str, List[str], float, List[str]]:
    """Build ffmpeg filter_complex for extend mode with xfade transitions.

    Timeline: [frozen first frame + intro audio] ->xfade-> [clip + bg audio] ->xfade-> [frozen last frame + outro audio]

    With I/D/O = intro/clip/outro durations and td = transition duration, the clip starts at
    I - td, the outro transition starts at (clip start) + D - td, and the total is
    I + D + O - td * (number of transitions).

    Returns:
        (filter_complex, extra_input_args, total_duration, temp_files)
    """
    intro_path = intro_path or config.INTRO_AUDIO_PATH
    outro_path = outro_path or config.OUTRO_AUDIO_PATH
    bg_volume = bg_volume if bg_volume is not None else config.BACKGROUND_AUDIO_VOLUME
    bg_loop = bg_loop if bg_loop is not None else config.BACKGROUND_AUDIO_LOOP
    transition = transition or config.AUDIO_TRANSITION
    transition_duration = transition_duration if transition_duration is not None else config.AUDIO_TRANSITION_DURATION

    resolved_bg_paths = _resolve_bg_paths(bg_path, bg_paths)

    extra_inputs = []
    filter_parts = []
    temp_files = []
    input_idx = 1  # input 0 is the video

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

    # Clamp the transition so it never exceeds any segment it overlaps
    limits = [transition_duration, duration / 2] + [d for d in (intro_dur, outro_dur) if d > 0]
    td = max(0.04, min(limits))

    main_start = intro_dur - td if intro_dur > 0 else 0.0
    outro_start = main_start + duration - td
    total_duration = outro_start + outro_dur if outro_dur > 0 else main_start + duration

    normalize = f'fps={fps},format=yuv420p,settb=AVTB'

    # Main video (scale, crop, subtitles)
    filter_parts.append(f'{vf},{normalize}[vmain]')

    # Frozen first frame for intro, frozen last frame for outro (cloned at the source frame rate)
    if intro_dur > 0:
        filter_parts.append(
            f'[0:v]trim=end_frame=1,setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop_duration={intro_dur:.3f},'
            f'{_scale_crop(width, height, intro_crop_x)},{normalize}[vintro]'
        )
    if outro_dur > 0:
        last_frame_time = max(0.0, duration - 0.1)
        filter_parts.append(
            f'[0:v]trim=start={last_frame_time:.3f},setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop_duration={outro_dur:.3f},'
            f'{_scale_crop(width, height, outro_crop_x)},{normalize}[voutro]'
        )

    current = '[vmain]'
    if intro_dur > 0:
        filter_parts.append(
            f'[vintro][vmain]xfade=transition={transition}:duration={td:.3f}:offset={main_start:.3f}[vx1]'
        )
        current = '[vx1]'
    if outro_dur > 0:
        filter_parts.append(
            f'{current}[voutro]xfade=transition={transition}:duration={td:.3f}:offset={outro_start:.3f}[vx2]'
        )
        current = '[vx2]'
    filter_parts.append(f'{current}trim=duration={total_duration:.3f},format=yuv420p[vout]')

    # --- Audio chain ---
    main_delay_ms = int(main_start * 1000)
    filter_parts.append(f'[0:a]aformat=fltp:44100,asetpts=PTS-STARTPTS,adelay=delays={main_delay_ms}:all=1,asetpts=N/SR/TB[clip_a]')
    audio_parts = ['[clip_a]']

    if intro_dur > 0:
        extra_inputs.extend(['-i', intro_path])
        filter_parts.append(f'[{input_idx}:a]aformat=fltp:44100,asetpts=PTS-STARTPTS[intro_a]')
        audio_parts.append('[intro_a]')
        input_idx += 1

    # BG audio plays during the clip portion only
    if resolved_bg_paths:
        extra_inputs.extend(_bg_input_args(resolved_bg_paths, bg_loop, temp_files))
        filter_parts.append(
            f'[{input_idx}:a]aformat=fltp:44100,asetpts=PTS-STARTPTS,volume={bg_volume},'
            f'atrim=duration={max(0.1, duration):.3f},adelay=delays={main_delay_ms}:all=1,asetpts=N/SR/TB[bg_a]'
        )
        audio_parts.append('[bg_a]')
        input_idx += 1

    if outro_dur > 0:
        extra_inputs.extend(['-i', outro_path])
        outro_delay_ms = int(outro_start * 1000)
        filter_parts.append(
            f'[{input_idx}:a]aformat=fltp:44100,asetpts=PTS-STARTPTS,adelay=delays={outro_delay_ms}:all=1,asetpts=N/SR/TB[outro_a]'
        )
        audio_parts.append('[outro_a]')
        input_idx += 1

    filter_parts.append(
        f'{"".join(audio_parts)}amix=inputs={len(audio_parts)}:duration=longest:dropout_transition=0:normalize=0,'
        f'atrim=duration={total_duration:.3f},asetpts=N/SR/TB[aout]'
    )

    return ';'.join(filter_parts), extra_inputs, total_duration, temp_files


def _run_ffmpeg(build_cmd, video_codec: str, output_path: str) -> None:
    """Run an ffmpeg command, retrying with the CPU encoder if NVENC fails."""
    run_kwargs = dict(stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, text=True, encoding='utf-8', errors='replace', stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    try:
        subprocess.run(build_cmd(video_codec), **run_kwargs)
    except subprocess.CalledProcessError as e:
        logging.error(f'ffmpeg failed with exit code {e.returncode}')
        logging.error(f'ffmpeg stderr: {(e.stderr or "")[-3000:]}')
        if video_codec != VIDEO_CODEC_NVENC:
            raise
        logging.warning('NVENC render failed; retrying with CPU encoder (libx264)...')
        subprocess.run(build_cmd(VIDEO_CODEC_CPU), **run_kwargs)
        logging.info(f'✅ Rendered with CPU fallback: {output_path}')
        return
    logging.info(f'✅ Rendered: {output_path}')


def _plan_smart_crop(video_path: str, ffmpeg: str, info: Dict, start: float, duration: float, words: List[Dict]):
    """Run smart-crop analysis; returns shots or None (falls back to center crop on any problem)."""
    try:
        from modules.captioner.smart_crop import plan_shots
    except ImportError:
        logging.warning('Smart crop requires opencv-python-headless (pip install opencv-python-headless); using center crop')
        return None
    try:
        logging.info('Smart crop: analysing faces...')
        return plan_shots(video_path, ffmpeg, (info['width'], info['height']), start, duration, words)
    except Exception as e:
        logging.warning(f'Smart crop failed ({type(e).__name__}: {e}); using center crop')
        return None


def _render_video(
    video_path: str,
    output_path: str,
    captions: List[Dict],
    words: List[Dict],
    clip_start: float = None,
    clip_duration: float = None,
    caption_position: str = None,
    single_color: bool = False,
    resolution: Tuple[int, int] = None,
    intro_audio: str = None,
    outro_audio: str = None,
    bg_audio: str = None,
    bg_audio_paths: list = None,
    bg_volume: float = None,
    bg_loop: bool = None,
    custom_caption: dict = None,
    smart_crop: bool = False,
    word_highlight: bool = None,
) -> str:
    """Shared ffmpeg render: (optional seek) -> scale/crop -> subtitles -> audio overlays -> encode."""
    width, height = resolution or config.FULL_RESOLUTION
    temp_files = []
    try:
        ass_path = None
        if captions or (custom_caption and custom_caption.get('text')):
            ass_fd, ass_path = tempfile.mkstemp(suffix='.ass', prefix='captions_')
            os.close(ass_fd)
            temp_files.append(ass_path)
            if captions:
                _generate_ass(captions, caption_position=caption_position, single_color=single_color,
                              resolution=(width, height), fonts_dir=FONTS_DIR, output_path=ass_path,
                              custom_caption=custom_caption, word_highlight=word_highlight)
            else:
                _generate_custom_caption_ass(custom_caption, resolution=(width, height),
                                             fonts_dir=FONTS_DIR, output_path=ass_path)

        ffmpeg = _get_ffmpeg_exe()
        video_codec = _detect_video_codec(ffmpeg)
        if video_codec == VIDEO_CODEC_CPU and config.USE_GPU_ENCODING:
            logging.warning('h264_nvenc not available; falling back to libx264 CPU encoding')

        info = _probe_video(video_path)
        duration = clip_duration if clip_duration is not None else info['duration']

        shots = _plan_smart_crop(video_path, ffmpeg, info, clip_start or 0.0, duration, words) if smart_crop else None
        crop_x = intro_x = outro_x = None
        if shots:
            from modules.captioner.smart_crop import shots_to_crop_x, constant_crop_x
            crop_x = shots_to_crop_x(shots)
            intro_x, outro_x = constant_crop_x(shots[0][1]), constant_crop_x(shots[-1][1])

        vf = _build_filter(width, height, ass_path, FONTS_DIR, crop_x)

        # Input seeking (-ss/-t before -i) is fast and frame-accurate when re-encoding
        input_args = ['-i', video_path]
        if clip_start is not None:
            input_args = ['-ss', f'{clip_start:.3f}', '-t', f'{duration:.3f}', *input_args]

        use_extend = (config.AUDIO_MODE == 'extend' and
                      any(p and os.path.exists(p) for p in [
                          intro_audio or config.INTRO_AUDIO_PATH,
                          outro_audio or config.OUTRO_AUDIO_PATH]))

        if use_extend:
            filter_complex, audio_inputs, _, tmp = _build_extend_filter(
                vf, duration, width, height, info['fps'],
                intro_audio, outro_audio, bg_audio, bg_audio_paths, bg_volume, bg_loop,
                intro_crop_x=intro_x, outro_crop_x=outro_x,
            )
            filter_args = ['-filter_complex', filter_complex, '-map', '[vout]', '-map', '[aout]']
        else:
            audio_filter, audio_inputs, tmp = _build_audio_filter(
                duration, intro_audio, outro_audio, bg_audio, bg_audio_paths, bg_volume, bg_loop
            )
            if audio_filter:
                filter_args = ['-filter_complex', f'{vf}[v];{audio_filter}', '-map', '[v]', '-map', '[aout]']
            else:
                filter_args = ['-vf', vf]
        temp_files.extend(tmp)

        def build_cmd(codec):
            return [
                ffmpeg, '-y',
                *input_args,
                *audio_inputs,
                *filter_args,
                *_encoding_args(codec),
                '-c:a', 'aac', '-b:a', '128k',
                '-pix_fmt', 'yuv420p',
                '-movflags', '+faststart',
                output_path,
            ]

        logging.info(f'Rendering with ffmpeg ({video_codec}): {output_path}')
        _run_ffmpeg(build_cmd, video_codec, output_path)
        return output_path

    finally:
        for tmp in temp_files:
            try:
                os.remove(tmp)
            except OSError:
                pass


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
    smart_crop: bool = False,
    word_highlight: bool = None,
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
        custom_caption: Optional intro caption dict (text, duration, position, color, font_size).
        smart_crop: If True, keep faces / the active speaker in frame instead of center-cropping.

    Returns:
        output_path on success.
    """
    if background_path is not None:
        logging.warning('ffmpeg caption renderer does not support background videos; ignoring background')

    captions = get_caption_groups(
        transcription,
        max_words=max_words,
        remove_punctuation=remove_punctuation,
    )
    if not captions and not custom_caption:
        logging.warning('No captions to render; rendering without captions')

    return _render_video(
        video_path, output_path, captions, transcription,
        caption_position=caption_position, single_color=single_color, resolution=resolution,
        intro_audio=intro_audio, outro_audio=outro_audio, bg_audio=bg_audio, bg_audio_paths=bg_audio_paths,
        bg_volume=bg_volume, bg_loop=bg_loop, custom_caption=custom_caption, smart_crop=smart_crop,
        word_highlight=word_highlight,
    )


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
    smart_crop: bool = False,
    word_highlight: bool = None,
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
        custom_caption: Optional intro caption dict (text, duration, position, color, font_size).
        smart_crop: If True, keep faces / the active speaker in frame instead of center-cropping.

    Returns:
        output_path on success.
    """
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
            ss, se = word_data.get('start', 0), word_data.get('end', word_data.get('start', 0))
            if ss < clip_end and se > clip_start:
                if ss < clip_start - boundary_tolerance:
                    continue
                adjusted = word_data.copy()
                adjusted['start'] = max(0, ss - clip_start)
                adjusted['end'] = min(clip_end - clip_start, se - clip_start)
                clip_transcription.append(adjusted)

    if not clip_transcription:
        logging.warning(f'No transcription for clip {clip_start:.1f}-{clip_end:.1f}s; extracting without captions')

    captions = get_caption_groups(
        clip_transcription,
        max_words=max_words,
        remove_punctuation=remove_punctuation,
    )

    logging.info(f'Rendering clip {clip_start:.1f}s-{clip_end:.1f}s')
    return _render_video(
        video_path, output_path, captions, clip_transcription,
        clip_start=clip_start, clip_duration=clip_end - clip_start,
        caption_position=caption_position, single_color=single_color, resolution=resolution,
        intro_audio=intro_audio, outro_audio=outro_audio, bg_audio=bg_audio, bg_audio_paths=bg_audio_paths,
        bg_volume=bg_volume, bg_loop=bg_loop, custom_caption=custom_caption, smart_crop=smart_crop,
        word_highlight=word_highlight,
    )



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
        # Use demuxer-level -stream_loop -1 instead of aloop (avoids buffering huge audio in RAM)
        bg_input_args = _bg_input_args(valid_paths, bg_loop, temp_files)
        bg_filter = f"[1:a]aformat=fltp:44100,asetpts=PTS-STARTPTS,volume={bg_volume},atrim=0:{video_duration:.3f},asetpts=N/SR/TB[bg]"
        filter_complex = f"[0:a]aformat=fltp:44100,asetpts=PTS-STARTPTS,volume=1.0[clipaudio];{bg_filter};[clipaudio][bg]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,asetpts=N/SR/TB[aout]"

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
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, text=True, stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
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
