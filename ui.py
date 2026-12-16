"""Desktop UI for Cliptioner (Flask backend + pywebview window).

Run with the project virtual environment:

    venv_py312\\Scripts\\python ui.py

The frontend lives in web/ (index.html, app.css, app.js). It is also reachable in a
browser at http://localhost:5000 while the app is running.
"""
import importlib.util
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import json

from flask import Flask, Response, jsonify, request, send_from_directory

# Under pythonw.exe on Windows, prevent any subprocess (including third-party
# libraries) from flashing or popping visible console windows.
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

if getattr(sys, 'frozen', False):
    APP_DIR = getattr(sys, '_MEIPASS', os.path.dirname(sys.executable))
else:
    APP_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(APP_DIR, 'web')
OLLAMA_URL = 'http://127.0.0.1:11434'

app = Flask(__name__, static_folder=WEB_DIR, static_url_path='/static')

job_lock = threading.Lock()
current_job = None
_active_process = None
_ollama_process = None
_ollama_started_by_us = False


# ---------------------------------------------------------------------------
# Command building / job execution
# ---------------------------------------------------------------------------

def _build_command(params: dict) -> list:
    """Build a cli.py command from the UI payload."""
    mode = params.get('mode')
    cmd = [sys.executable, 'cli.py', mode]

    if params.get('input'):
        cmd.extend(['--input', params['input']])
    if params.get('output'):
        cmd.extend(['--output', params['output']])
    if params.get('whisper_model'):
        cmd.extend(['--whisper-model', params['whisper_model']])

    if mode == 'process':
        if params.get('background'):
            cmd.extend(['--background', params['background']])
    else:
        if params.get('max_clips'):
            cmd.extend(['--max-clips', str(params['max_clips'])])
        if params.get('min_duration'):
            cmd.extend(['--min-duration', str(params['min_duration'])])
        if params.get('max_duration'):
            cmd.extend(['--max-duration', str(params['max_duration'])])
        if params.get('llm_model'):
            cmd.extend(['--llm-model', params['llm_model']])
        if params.get('custom_prompt'):
            cmd.extend(['--custom-prompt', params['custom_prompt']])
        if params.get('separate_clips'):
            cmd.append('--separate-clips')
        if params.get('sort_by_rating'):
            cmd.append('--sort-by-rating')
        if params.get('avoid_previous_clips'):
            cmd.append('--avoid-previous-clips')
        if params.get('eliminate_previous_clips'):
            cmd.append('--eliminate-previous-clips')
        if params.get('use_openrouter'):
            cmd.append('--use-openrouter')
        # The OpenRouter key is passed via the OPENROUTER_API_KEY env var (see _job_env), never on the command line
        if params.get('openrouter_model'):
            cmd.extend(['--openrouter-model', params['openrouter_model']])
        if params.get('add_captions'):
            cmd.append('--add-captions')
        if params.get('render_mode') == 'single_pass':
            cmd.append('--single-pass')
        if params.get('skip_first') is not None:
            cmd.extend(['--skip-first-seconds', str(params['skip_first'])])

    # Shared caption options (both modes)
    if params.get('max_words'):
        cmd.extend(['--max-words', str(params['max_words'])])
    if params.get('no_punctuation'):
        cmd.append('--no-punctuation')
    if params.get('word_highlight') is False:
        cmd.append('--no-word-highlight')
    elif params.get('word_highlight'):
        cmd.append('--word-highlight')
    if params.get('single_color'):
        cmd.append('--single-color')
    if params.get('smart_crop'):
        cmd.append('--smart-crop')
    if params.get('caption_position'):
        cmd.extend(['--caption-position', params['caption_position']])
    if params.get('orientation'):
        cmd.extend(['--orientation', params['orientation']])
    if params.get('diarize'):
        cmd.append('--diarize')
    else:
        cmd.append('--no-diarize')
    if params.get('speaker_count'):
        cmd.extend(['--min-speakers', str(params['speaker_count'])])
        cmd.extend(['--max-speakers', str(params['speaker_count'])])
    if params.get('speaker_colors'):
        cmd.extend(['--speaker-colors', params['speaker_colors']])
    if params.get('intro_audio'):
        cmd.extend(['--intro-audio', params['intro_audio']])
    if params.get('outro_audio'):
        cmd.extend(['--outro-audio', params['outro_audio']])
    if params.get('bg_audio'):
        cmd.extend(['--bg-audio', params['bg_audio']])
    if params.get('bg_audio_paths') and len(params['bg_audio_paths']) > 0:
        cmd.extend(['--bg-audio-paths', ','.join(params['bg_audio_paths'])])
    if params.get('bg_volume') is not None:
        cmd.extend(['--bg-volume', str(params['bg_volume'])])
    if params.get('bg_loop'):
        cmd.append('--bg-loop')
    else:
        cmd.append('--no-bg-loop')
    if params.get('audio_mode'):
        cmd.extend(['--audio-mode', params['audio_mode']])
    if params.get('audio_transition'):
        cmd.extend(['--audio-transition', params['audio_transition']])

    # Custom caption options (clip titles only exist in extract mode)
    use_title = params.get('custom_caption_use_title') and mode == 'extract'
    if params.get('custom_caption_text') or use_title:
        if use_title:
            cmd.append('--custom-caption-use-title')
        elif params.get('custom_caption_text'):
            cmd.extend(['--custom-caption-text', params['custom_caption_text']])
        cmd.extend(['--custom-caption-duration', str(params.get('custom_caption_duration', 3))])
        cmd.extend(['--custom-caption-position', params.get('custom_caption_position', 'center')])
        cmd.extend(['--custom-caption-color', params.get('custom_caption_color', '#FFFFFF')])
        cmd.extend(['--custom-caption-font-size', str(params.get('custom_caption_font_size', 80))])

    return cmd


def _run_in_process(params: dict, q: queue.Queue) -> None:
    """Run cli logic in-process (for frozen/PyInstaller builds).

    Captures stdout/stderr and logging output, forwarding lines to the queue.
    """
    import io
    import logging as _logging
    import contextlib

    mode = params.get('mode', 'process')
    q.put(f'Command: cli.py {mode} (in-process)')

    argv = _build_argv(params)

    class QueueHandler(_logging.Handler):
        def emit(self, record):
            q.put(self.format(record))

    buf = io.StringIO()

    handler = QueueHandler()
    handler.setFormatter(_logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    root_logger = _logging.getLogger()
    root_logger.addHandler(handler)

    old_argv = sys.argv
    job_env = _job_env(params)
    old_env = {k: os.environ.get(k) for k in job_env}
    os.environ.update(job_env)
    try:
        import cli as cli_module
        sys.argv = ['cli.py'] + argv
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            cli_module.app(standalone_mode=False)
        sys.argv = old_argv
        for line in buf.getvalue().splitlines():
            if line.strip():
                q.put(line.rstrip())
        q.put('DONE exit=0')
    except SystemExit as e:
        for line in buf.getvalue().splitlines():
            if line.strip():
                q.put(line.rstrip())
        q.put(f'DONE exit={e.code if isinstance(e.code, int) else 0}')
    except Exception as exc:
        for line in buf.getvalue().splitlines():
            if line.strip():
                q.put(line.rstrip())
        q.put(f'ERROR: {exc}')
        q.put('DONE exit=-1')
    finally:
        root_logger.removeHandler(handler)
        sys.argv = old_argv
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _build_argv(params: dict) -> list:
    """Build argv list (without python executable) from UI payload."""
    return _build_command(params)[2:]  # strip sys.executable and 'cli.py'


def _job_env(params: dict) -> dict:
    """Secrets for the job, passed via environment instead of argv (argv is logged and visible in the process list)."""
    env = {}
    if params.get('mode') == 'extract' and params.get('openrouter_key'):
        env['OPENROUTER_API_KEY'] = params['openrouter_key']
    return env


def _run_job(params: dict, job: dict) -> None:
    """Run cli.py in a subprocess and stream lines to the job queue."""
    global _active_process
    q = job['queue']
    needs_ollama = (params.get('mode') == 'extract' and not params.get('use_openrouter'))
    started_ollama_here = False
    try:
        if needs_ollama and _ollama_models_live() is None:
            q.put('Starting Ollama on demand...')
            if ensure_ollama(wait_seconds=15):
                started_ollama_here = _ollama_started_by_us
                q.put('Ollama is ready.')
            else:
                q.put('ERROR: Could not start Ollama. Check that Ollama is installed.')
                q.put('DONE exit=-1')
                return

        if getattr(sys, 'frozen', False):
            _run_in_process(params, q)
            return
        cmd = _build_command(params)
        q.put('Command: ' + ' '.join(cmd))
        process = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding='utf-8',
            errors='replace',
            bufsize=1,
            cwd=APP_DIR,
            env={**os.environ, 'PYTHONIOENCODING': 'utf-8', 'PYTHONUTF8': '1', 'PYTHONUNBUFFERED': '1', **_job_env(params)},
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
        _active_process = process
        for line in process.stdout:
            q.put(line.rstrip())
        process.stdout.close()
        returncode = process.wait()
        q.put('DONE cancelled' if job.get('cancelled') else f'DONE exit={returncode}')
    except Exception as exc:  # pragma: no cover
        q.put(f'ERROR: {exc}')
        q.put('DONE exit=-1')
    finally:
        _active_process = None
        if started_ollama_here:
            _stop_owned_ollama()


def _kill_process_tree(process) -> None:
    """Stop the job and any ffmpeg children it started."""
    if process is None or process.poll() is not None:
        return
    if os.name == 'nt':
        subprocess.run(['taskkill', '/T', '/F', '/PID', str(process.pid)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    else:
        process.terminate()


# ---------------------------------------------------------------------------
# Environment helpers (.env keys, Ollama, system checks)
# ---------------------------------------------------------------------------

ENV_KEYS = {'hf_token': 'HUGGINGFACE_TOKEN', 'openrouter_key': 'OPENROUTER_API_KEY'}


def _env_path() -> str:
    if getattr(sys, 'frozen', False):
        return os.path.join(os.path.expanduser('~'), 'Cliptioner', '.env')
    return os.path.join(APP_DIR, '.env')


def _read_env() -> dict:
    values = {}
    path = _env_path()
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                stripped = line.strip()
                if stripped and '=' in stripped and not stripped.startswith('#'):
                    k, v = stripped.split('=', 1)
                    values[k.strip()] = v.strip().strip('"').strip("'")
    return values


def _update_env(updates: dict, remove: list) -> None:
    """Update/remove keys in .env, keeping other lines and comments intact."""
    path = _env_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lines = []
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            lines = f.read().splitlines()
    seen = set()
    out = []
    for line in lines:
        key = line.split('=', 1)[0].strip() if '=' in line and not line.strip().startswith('#') else None
        if key in remove:
            continue
        if key in updates:
            out.append(f'{key}={updates[key]}')
            seen.add(key)
        else:
            out.append(line)
    out.extend(f'{k}={v}' for k, v in updates.items() if k not in seen)
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(out) + '\n')

    # Keep an already-imported config (in-process/frozen mode) in sync
    cfg = sys.modules.get('config')
    for key in remove:
        os.environ.pop(key, None)
    for key, value in updates.items():
        os.environ[key] = value
    if cfg is not None:
        cfg.HUGGINGFACE_TOKEN = os.environ.get('HUGGINGFACE_TOKEN')
        cfg.OPENROUTER_API_KEY = os.environ.get('OPENROUTER_API_KEY', '')


def _ollama_exe():
    exe = shutil.which('ollama')
    if exe:
        return exe
    default = os.path.join(os.environ.get('LOCALAPPDATA', ''), 'Programs', 'Ollama', 'ollama.exe')
    return default if os.path.exists(default) else None


def _ollama_models_live():
    """Return installed models from a running Ollama server, or None if not running."""
    try:
        with urllib.request.urlopen(OLLAMA_URL + '/api/tags', timeout=1.5) as resp:
            data = json.loads(resp.read())
        return [m['name'] for m in data.get('models', [])]
    except Exception:
        return None


def _ollama_models_from_disk() -> list:
    """Read installed Ollama models directly from its manifests folder without starting the server."""
    models_root = os.environ.get('OLLAMA_MODELS') or os.path.join(os.path.expanduser('~'), '.ollama', 'models')
    manifests_dir = os.path.join(models_root, 'manifests')
    if not os.path.isdir(manifests_dir):
        return []
    found = []
    for root, _, files in os.walk(manifests_dir):
        for tag in files:
            rel = os.path.relpath(os.path.join(root, tag), manifests_dir)
            parts = rel.replace('\\', '/').split('/')
            if len(parts) == 4:
                registry, namespace, model, mtag = parts
                if registry == 'registry.ollama.ai' and namespace == 'library':
                    found.append(f'{model}:{mtag}')
                elif registry == 'registry.ollama.ai':
                    found.append(f'{namespace}/{model}:{mtag}')
                else:
                    found.append(f'{registry}/{namespace}/{model}:{mtag}')
    return sorted(set(found))


def _ollama_models():
    """Backwards-compatible helper returning live Ollama models or None."""
    return _ollama_models_live()


def ensure_ollama(wait_seconds: float = 0) -> bool:
    """Start `ollama serve` silently (no console window) if installed and not running."""
    global _ollama_started_by_us, _ollama_process
    if _ollama_models_live() is not None:
        return True
    exe = _ollama_exe()
    if not exe:
        return False
    try:
        kwargs = dict(
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if os.name == 'nt':
            # Use CREATE_NO_WINDOW (not DETACHED_PROCESS) so Ollama and its child
            # LLM runner processes never pop open visible terminal windows.
            kwargs['creationflags'] = getattr(subprocess, 'CREATE_NO_WINDOW', 0x08000000)
            si = subprocess.STARTUPINFO()
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            si.wShowWindow = 0
            kwargs['startupinfo'] = si
        _ollama_process = subprocess.Popen([exe, 'serve'], **kwargs)
        _ollama_started_by_us = True
        if wait_seconds > 0:
            deadline = time.time() + wait_seconds
            while time.time() < deadline:
                if _ollama_models_live() is not None:
                    return True
                if _ollama_process.poll() is not None:
                    return False
                time.sleep(0.35)
            return _ollama_models_live() is not None
        return True
    except Exception as e:
        logging.warning(f'Could not auto-start Ollama: {e}')
        return False


def _stop_owned_ollama() -> None:
    """Stop the Ollama server and its runners if Cliptioner started it."""
    global _ollama_started_by_us, _ollama_process
    if not _ollama_started_by_us:
        return
    try:
        with urllib.request.urlopen(OLLAMA_URL + '/api/ps', timeout=1.5) as r:
            models = [m['name'] for m in json.load(r).get('models', [])]
        exe = _ollama_exe()
        if exe:
            for name in models:
                subprocess.run([exe, 'stop', name], stdin=subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               timeout=5, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except Exception:
        pass
    proc = _ollama_process
    _ollama_process = None
    _ollama_started_by_us = False
    if proc is not None and proc.poll() is None:
        _kill_process_tree(proc)


def _gpu_name():
    smi = shutil.which('nvidia-smi')
    if not smi:
        return None
    try:
        result = subprocess.run([smi, '--query-gpu=name', '--format=csv,noheader'], capture_output=True, text=True,
                                timeout=5, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        name = result.stdout.strip().splitlines()
        return name[0] if result.returncode == 0 and name else None
    except Exception:
        return None


def _default_output(mode: str) -> str:
    if mode == 'extract':
        return 'EXTRACTED_CLIPS'
    try:
        import config
        return config.OUTPUT_VIDEOS_DIR
    except Exception:
        return 'OUTPUT_VIDEOS'


def _pick(kind: str):
    """Open a native file/folder dialog (runs in its own thread with a hidden Tk root)."""
    result = {'value': None}

    def run():
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            root.attributes('-topmost', True)
            video_types = [('Video files', '*.mp4 *.mov *.mkv *.avi *.webm'), ('All files', '*.*')]
            audio_types = [('Audio files', '*.mp3 *.wav *.aac *.flac *.ogg *.m4a *.wma'), ('All files', '*.*')]
            if kind == 'file':
                result['value'] = filedialog.askopenfilename(title='Select video file', filetypes=video_types)
            elif kind == 'audio':
                result['value'] = filedialog.askopenfilename(title='Select audio file', filetypes=audio_types)
            elif kind == 'audio-multi':
                result['value'] = list(filedialog.askopenfilenames(title='Select audio files (in playback order)', filetypes=audio_types))
            elif kind == 'folder':
                result['value'] = filedialog.askdirectory(title='Select output folder')
            root.destroy()
        except Exception:
            result['value'] = None

    t = threading.Thread(target=run)
    t.start()
    t.join(timeout=300)
    return result['value']


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route('/')
def index():
    return send_from_directory(WEB_DIR, 'index.html')


@app.route('/app-icon.png')
def app_icon():
    return send_from_directory(os.path.join(APP_DIR, 'branding'), 'app-icon-256.png')


@app.route('/favicon.ico')
def favicon():
    return send_from_directory(os.path.join(APP_DIR, 'branding'), 'cliptioner.ico')


@app.route('/pick/<kind>')
def pick(kind):
    if kind not in ('file', 'audio', 'audio-multi', 'folder'):
        return jsonify({'error': 'unknown picker'}), 400
    value = _pick(kind)
    if kind == 'audio-multi':
        return jsonify({'paths': value or []})
    return jsonify({'path': value or ''})


@app.route('/ollama/models')
def ollama_models():
    live = _ollama_models_live()
    installed = _ollama_exe() is not None
    if live is not None:
        return jsonify({'models': live, 'running': True, 'installed': installed, 'on_demand': False})
    disk_models = _ollama_models_from_disk() if installed else []
    return jsonify({'models': disk_models, 'running': False, 'installed': installed, 'on_demand': installed and bool(disk_models)})


@app.route('/ollama/start', methods=['POST'])
def ollama_start():
    return jsonify({'started': ensure_ollama()})


def _settings_path() -> str:
    return os.path.join(os.path.dirname(_env_path()), '.ui-settings.json')


@app.route('/settings', methods=['GET', 'POST'])
def ui_settings():
    """Persist UI options across restarts (video input/output stay session-only)."""
    path = _settings_path()
    if request.method == 'POST':
        try:
            data = request.get_json(force=True) or {}
            data.pop('input', None)
            data.pop('output', None)
            tmp = path + '.tmp'
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(data, f)
            os.replace(tmp, path)
        except Exception as e:
            logging.warning(f'Could not save UI settings: {e}')
        return jsonify({'ok': True})
    try:
        with open(path, encoding='utf-8') as f:
            return jsonify(json.load(f))
    except Exception:
        return jsonify({})


def _diarization_model_cached() -> bool:
    """Return True if pyannote/speaker-diarization-community-1 is already in the local HF cache."""
    hub_candidates = []
    if os.environ.get('HUGGINGFACE_HUB_CACHE'):
        hub_candidates.append(os.environ['HUGGINGFACE_HUB_CACHE'])
    if os.environ.get('HF_HOME'):
        hub_candidates.append(os.path.join(os.environ['HF_HOME'], 'hub'))
    hub_candidates.append(os.path.join(os.path.expanduser('~'), '.cache', 'huggingface', 'hub'))
    for hub in hub_candidates:
        repo_dir = os.path.join(hub, 'models--pyannote--speaker-diarization-community-1')
        for sub in ('materialized', 'snapshots'):
            parent = os.path.join(repo_dir, sub)
            if os.path.isdir(parent):
                for entry in os.listdir(parent):
                    cfg = os.path.join(parent, entry, 'config.yaml')
                    if os.path.islink(cfg) or os.path.exists(cfg):
                        return True
    return False


@app.route('/keys', methods=['GET'])
def get_keys():
    """Report which keys are saved and whether the diarization model is cached locally."""
    env = _read_env()
    data = {f'{name}_set': bool(env.get(key)) for name, key in ENV_KEYS.items()}
    data['diarization_cached'] = _diarization_model_cached()
    return jsonify(data)


@app.route('/keys', methods=['POST'])
def save_keys():
    data = request.get_json(silent=True) or {}
    updates = {key: str(data[name]).strip() for name, key in ENV_KEYS.items() if str(data.get(name) or '').strip()}
    remove = [ENV_KEYS[name] for name in data.get('remove', []) if name in ENV_KEYS]
    _update_env(updates, remove)
    return jsonify({'status': 'saved'})


@app.route('/system')
def system_status():
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        try:
            import imageio_ffmpeg
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg = None
    return jsonify({
        'ffmpeg': bool(ffmpeg),
        'gpu': _gpu_name(),
        'ollama_installed': _ollama_exe() is not None,
        'opencv': importlib.util.find_spec('cv2') is not None,
        'default_outputs': {'process': _default_output('process'), 'extract': _default_output('extract')},
    })


@app.route('/open-folder', methods=['POST'])
def open_folder():
    data = request.get_json(silent=True) or {}
    path = data.get('path') or _default_output(data.get('mode', 'process'))
    if not os.path.isabs(path):
        path = os.path.join(APP_DIR, path)
    if not os.path.isdir(path):
        return jsonify({'status': 'missing', 'path': path}), 404
    if os.name == 'nt':
        os.startfile(path)
    else:
        subprocess.Popen(['xdg-open', path])
    return jsonify({'status': 'opened'})


@app.route('/start', methods=['POST'])
def start():
    """Start a new job if none is running."""
    global current_job
    with job_lock:
        if current_job is not None and current_job['thread'].is_alive():
            return jsonify({'status': 'busy'}), 429
        params = request.get_json(silent=True) or {}
        job = {'queue': queue.Queue(), 'params': params, 'cmd': _build_command(params), 'cancelled': False}
        job['thread'] = threading.Thread(target=_run_job, args=(params, job), daemon=True)
        current_job = job
        job['thread'].start()
    return jsonify({'status': 'started'})


@app.route('/cancel', methods=['POST'])
def cancel():
    job = current_job
    if job is None or not job['thread'].is_alive():
        return jsonify({'status': 'idle', 'message': 'Nothing is running'})
    if getattr(sys, 'frozen', False) or _active_process is None:
        return jsonify({'status': 'unsupported', 'message': 'This job cannot be cancelled'}), 409
    job['cancelled'] = True
    _kill_process_tree(_active_process)
    return jsonify({'status': 'cancelling'})


@app.route('/job')
def job_status():
    job = current_job
    running = job is not None and job['thread'].is_alive()
    return jsonify({'running': running, 'params': job['params'] if running else None})


@app.route('/events')
def events():
    """Server-sent events endpoint for the active job log."""
    def generate():
        job = current_job
        if job is None:
            yield 'data: DONE exit=-1\n\n'
            return
        q = job['queue']
        while True:
            try:
                line = q.get(timeout=1)
            except queue.Empty:
                if job['thread'].is_alive():
                    yield ': keepalive\n\n'
                    continue
                yield 'data: DONE exit=-1\n\n'
                break
            for part in line.splitlines() or ['']:
                yield f'data: {part}\n\n'
            if line.startswith('DONE'):
                break

    return Response(generate(), mimetype='text/event-stream')


def _on_closing():
    _kill_process_tree(_active_process)
    _stop_owned_ollama()


def _set_window_icon():
    """Apply the Cliptioner icon to the pywebview window (title bar + taskbar).

    The window is owned by pythonw.exe, so Windows would otherwise show the
    generic Python icon.
    """
    if os.name != 'nt':
        return
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    pid, found = os.getpid(), []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _enum(hwnd, _):
        wpid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(wpid))
        if wpid.value == pid and user32.IsWindowVisible(hwnd):
            found.append(hwnd)
        return True

    for _ in range(40):
        found.clear()
        user32.EnumWindows(_enum, 0)
        if found:
            break
        time.sleep(0.25)
    if not found:
        return

    ico = os.path.join(APP_DIR, 'branding', 'cliptioner.ico')
    if not os.path.exists(ico):
        return
    LR_LOADFROMFILE, LR_DEFAULTSIZE, IMAGE_ICON, WM_SETICON = 0x10, 0x40, 1, 0x0080
    big = user32.LoadImageW(None, ico, IMAGE_ICON, 0, 0, LR_LOADFROMFILE | LR_DEFAULTSIZE)
    small = user32.LoadImageW(None, ico, IMAGE_ICON, 16, 16, LR_LOADFROMFILE)
    if big:
        user32.SendMessageW(found[0], WM_SETICON, 1, big)   # taskbar / alt-tab
    if small:
        user32.SendMessageW(found[0], WM_SETICON, 0, small)  # title bar


if __name__ == '__main__':
    import atexit
    import webview

    if os.name == 'nt':
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID('Cliptioner.App')
        except Exception:
            pass

    # Ollama is started on demand when a local AI job begins (and stopped when
    # it finishes) so opening Cliptioner spawns zero background daemons or windows.
    threading.Thread(target=lambda: app.run(host='127.0.0.1', port=5000, debug=False, threaded=True), daemon=True).start()
    time.sleep(0.5)
    atexit.register(_on_closing)

    webview.create_window('Cliptioner', 'http://127.0.0.1:5000', width=1280, height=860, min_size=(960, 640))
    webview.start(_set_window_icon)
