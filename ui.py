"""Web UI for Cliptioner.

Run with the project virtual environment:

    venv_new\\Scripts\\python ui.py

Then open http://localhost:5000 in a browser.
"""
import os
import queue
import subprocess
import sys
import threading

from flask import Flask, Response, jsonify, render_template_string, request

app = Flask(__name__)

job_lock = threading.Lock()
current_job = None

HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Cliptioner</title>
    <style>
        :root {
            --bg: #0f1115;
            --panel: #1a1d23;
            --panel-2: #22262e;
            --accent: #00d4ff;
            --text: #e5e7eb;
            --muted: #9ca3af;
            --border: #2f3640;
            --danger: #ff6b6b;
        }
        * { box-sizing: border-box; }
        body {
            margin: 0;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            background: var(--bg);
            color: var(--text);
        }
        header {
            padding: 1rem 1.5rem;
            border-bottom: 1px solid var(--border);
            display: flex;
            align-items: center;
            gap: 0.75rem;
        }
        header h1 { margin: 0; font-size: 1.25rem; font-weight: 600; }
        .accent { color: var(--accent); }
        .container {
            display: grid;
            grid-template-columns: 360px 1fr;
            gap: 1.5rem;
            padding: 1.5rem;
            height: calc(100vh - 70px);
        }
        @media (max-width: 900px) {
            .container { grid-template-columns: 1fr; height: auto; }
        }
        .panel {
            background: var(--panel);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 1.25rem;
            overflow-y: auto;
        }
        .panel h2 { margin: 0 0 1rem 0; font-size: 1rem; font-weight: 600; }
        label {
            display: block;
            margin-top: 0.75rem;
            font-size: 0.85rem;
            color: var(--muted);
        }
        input, select, textarea {
            width: 100%;
            margin-top: 0.35rem;
            padding: 0.55rem 0.7rem;
            background: var(--panel-2);
            border: 1px solid var(--border);
            border-radius: 8px;
            color: var(--text);
            font-size: 0.9rem;
        }
        input[type="checkbox"] {
            width: auto;
            margin-top: 0.5rem;
            accent-color: var(--accent);
        }
        .checkbox-row {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            margin-top: 0.5rem;
        }
        .checkbox-row label { margin: 0; color: var(--text); }
        .row { display: flex; gap: 0.75rem; }
        .row > div { flex: 1; }
        button#run {
            width: 100%;
            margin-top: 1.25rem;
            padding: 0.75rem;
            background: var(--accent);
            color: #000;
            border: none;
            border-radius: 8px;
            font-weight: 700;
            cursor: pointer;
            font-size: 0.95rem;
        }
        button#run:disabled {
            background: #2c3e50;
            color: var(--muted);
            cursor: not-allowed;
        }
        .status {
            margin-top: 0.75rem;
            font-size: 0.85rem;
            color: var(--muted);
            min-height: 1.25rem;
        }
        .log-wrap {
            display: flex;
            flex-direction: column;
            height: 100%;
        }
        #log {
            flex: 1;
            background: #000;
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 1rem;
            font-family: "SFMono-Regular", Consolas, "Liberation Mono", monospace;
            font-size: 0.8rem;
            color: #00ff00;
            white-space: pre-wrap;
            overflow-y: auto;
            line-height: 1.45;
        }
        .log-bar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.5rem;
        }
        .log-bar button {
            background: transparent;
            border: 1px solid var(--border);
            color: var(--muted);
            padding: 0.35rem 0.7rem;
            border-radius: 6px;
            cursor: pointer;
        }
        .hidden { display: none; }
    </style>
</head>
<body>
<header>
    <span style="font-size:1.5rem">🎬</span>
    <h1><span class="accent">Cliptioner</span></h1>
</header>
<div class="container">
    <div class="panel">
        <h2>Workflow</h2>
        <label for="mode">Mode</label>
        <select id="mode">
            <option value="process">📝 Process (add captions)</option>
            <option value="extract">✂️ Extract (LLM clips)</option>
        </select>

        <label for="input">Input video</label>
        <input type="text" id="input" value="INPUT_VIDEOS/example.mp4">

        <label for="output">Output folder</label>
        <input type="text" id="output" value="OUTPUT_VIDEOS">

        <label for="whisper_model">Whisper model</label>
        <select id="whisper_model">
            <option value="tiny">tiny</option>
            <option value="base">base</option>
            <option value="small">small</option>
            <option value="medium">medium</option>
            <option value="large-v2">large-v2</option>
            <option value="large-v3" selected>large-v3</option>
        </select>

        <div id="processOptions">
            <label for="caption_position">Caption position</label>
            <select id="caption_position">
                <option value="top">top</option>
                <option value="center">center</option>
                <option value="bottom" selected>bottom</option>
            </select>

            <div class="row">
                <div>
                    <label for="max_words">Max words / caption</label>
                    <input type="number" id="max_words" value="3" min="1" max="20">
                </div>
                <div>
                    <label for="background">Background</label>
                    <input type="text" id="background" placeholder="optional">
                </div>
            </div>

            <div class="checkbox-row">
                <input type="checkbox" id="no_punctuation" checked>
                <label for="no_punctuation">Remove punctuation</label>
            </div>
            <div class="checkbox-row">
                <input type="checkbox" id="single_color">
                <label for="single_color">Single caption color</label>
            </div>
        </div>

        <div id="extractOptions" class="hidden">
            <label for="llm_backend">LLM backend</label>
            <select id="llm_backend">
                <option value="ollama" selected>Ollama (local)</option>
                <option value="openrouter">OpenRouter (cloud)</option>
            </select>

            <div id="ollamaOptions">
                <label for="llm_model">Ollama model</label>
                <select id="llm_model">
                    <option value="">Loading models...</option>
                </select>
            </div>

            <div id="openrouterOptions" class="hidden">
                <label for="openrouter_key">OpenRouter API key</label>
                <input type="text" id="openrouter_key" placeholder="sk-or-v1-...">
                <label for="openrouter_model">OpenRouter model</label>
                <select id="openrouter_model">
                    <option value="nousresearch/hermes-3-llama-3.1-405b:free">Hermes 3 Llama 405B (free)</option>
                    <option value="openai/gpt-4o-mini">GPT-4o mini</option>
                    <option value="openai/gpt-4o">GPT-4o</option>
                    <option value="anthropic/claude-3.5-sonnet">Claude 3.5 Sonnet</option>
                    <option value="meta-llama/llama-3.1-70b-instruct">Llama 3.1 70B</option>
                    <option value="meta-llama/llama-3.1-405b-instruct">Llama 3.1 405B</option>
                    <option value="google/gemini-pro-1.5">Gemini 1.5 Pro</option>
                    <option value="mistralai/mistral-large">Mistral Large</option>
                    <option value="qwen/qwen-2.5-72b-instruct">Qwen 2.5 72B</option>
                </select>
            </div>

            <div class="row">
                <div>
                    <label for="max_clips">Max clips</label>
                    <input type="number" id="max_clips" value="5" min="1">
                </div>
                <div>
                    <label for="skip_first">Skip first (s)</label>
                    <input type="number" id="skip_first" value="30" min="0">
                </div>
            </div>

            <div class="row">
                <div>
                    <label for="min_duration">Min duration (s)</label>
                    <input type="number" id="min_duration" value="30" min="1">
                </div>
                <div>
                    <label for="max_duration">Max duration (s)</label>
                    <input type="number" id="max_duration" value="180" min="1">
                </div>
            </div>

            <label for="custom_prompt">Custom prompt</label>
            <textarea id="custom_prompt" rows="2" placeholder="Optional instructions for the LLM"></textarea>

            <div class="checkbox-row">
                <input type="checkbox" id="add_captions">
                <label for="add_captions">Caption extracted clips</label>
            </div>
            <div class="checkbox-row">
                <input type="checkbox" id="separate_clips">
                <label for="separate_clips">Separate clips (do not concatenate)</label>
            </div>
            <div class="checkbox-row">
                <input type="checkbox" id="sort_by_rating">
                <label for="sort_by_rating">Sort by rating</label>
            </div>
        </div>

        <button id="run">Run</button>
        <div class="status" id="status">Ready</div>
    </div>

    <div class="panel log-wrap">
        <div class="log-bar">
            <h2 style="margin:0">Log</h2>
            <button id="clear">Clear</button>
        </div>
        <div id="log"></div>
    </div>
</div>

<script>
    const mode = document.getElementById('mode');
    const processOptions = document.getElementById('processOptions');
    const extractOptions = document.getElementById('extractOptions');
    const runBtn = document.getElementById('run');
    const clearBtn = document.getElementById('clear');
    const logEl = document.getElementById('log');
    const statusEl = document.getElementById('status');
    let es = null;

    const llmBackend = document.getElementById('llm_backend');
    const ollamaOptions = document.getElementById('ollamaOptions');
    const openrouterOptions = document.getElementById('openrouterOptions');

    function toggleMode() {
        if (mode.value === 'process') {
            processOptions.classList.remove('hidden');
            extractOptions.classList.add('hidden');
        } else {
            processOptions.classList.add('hidden');
            extractOptions.classList.remove('hidden');
        }
    }
    function toggleLLMBackend() {
        if (llmBackend.value === 'ollama') {
            ollamaOptions.classList.remove('hidden');
            openrouterOptions.classList.add('hidden');
        } else {
            ollamaOptions.classList.add('hidden');
            openrouterOptions.classList.remove('hidden');
        }
    }
    mode.addEventListener('change', toggleMode);
    llmBackend.addEventListener('change', toggleLLMBackend);
    toggleMode();
    toggleLLMBackend();

    // Fetch available Ollama models from local instance
    fetch('/ollama/models')
        .then(r => r.json())
        .then(data => {
            const select = document.getElementById('llm_model');
            select.innerHTML = '';
            if (data.models && data.models.length > 0) {
                data.models.forEach(m => {
                    const opt = document.createElement('option');
                    opt.value = m;
                    opt.textContent = m;
                    select.appendChild(opt);
                });
                // Select llama3.1:8b if available, else first
                const preferred = Array.from(select.options).find(o => o.value === 'llama3.1:8b');
                if (preferred) preferred.selected = true;
            } else {
                select.innerHTML = '<option value="">No models found</option>';
            }
        })
        .catch(() => {
            const select = document.getElementById('llm_model');
            select.innerHTML = '<option value="">Ollama not running</option>';
        });

    function get(id) { return document.getElementById(id).value; }
    function getNum(id) { return document.getElementById(id).value; }
    function getCheck(id) { return document.getElementById(id).checked; }

    function appendLog(text) {
        logEl.textContent += text + String.fromCharCode(10);
        logEl.scrollTop = logEl.scrollHeight;
    }

    clearBtn.addEventListener('click', () => { logEl.textContent = ''; });

    runBtn.addEventListener('click', async () => {
        if (runBtn.disabled) return;
        runBtn.disabled = true;
        logEl.textContent = '';
        statusEl.textContent = 'Starting...';

        const payload = {
            mode: mode.value,
            input: get('input'),
            output: get('output'),
            whisper_model: get('whisper_model'),
            max_words: getNum('max_words'),
            no_punctuation: getCheck('no_punctuation'),
            single_color: getCheck('single_color'),
            caption_position: get('caption_position'),
            background: get('background'),
            max_clips: getNum('max_clips'),
            skip_first: getNum('skip_first'),
            min_duration: getNum('min_duration'),
            max_duration: getNum('max_duration'),
            add_captions: getCheck('add_captions'),
            llm_model: get('llm_model'),
            custom_prompt: get('custom_prompt'),
            separate_clips: getCheck('separate_clips'),
            sort_by_rating: getCheck('sort_by_rating'),
            use_openrouter: llmBackend.value === 'openrouter',
            openrouter_key: get('openrouter_key'),
            openrouter_model: get('openrouter_model')
        };

        try {
            const res = await fetch('/start', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify(payload)
            });
            const data = await res.json();
            if (data.status !== 'started') {
                appendLog('Could not start: ' + JSON.stringify(data));
                statusEl.textContent = 'Failed to start';
                runBtn.disabled = false;
                return;
            }
            statusEl.textContent = 'Running...';
            appendLog('Started: ' + data.cmd);

            es = new EventSource('/events');
            es.onmessage = (e) => {
                if (e.data.startsWith('DONE')) {
                    appendLog('--- ' + e.data + ' ---');
                    statusEl.textContent = 'Finished';
                    es.close();
                    runBtn.disabled = false;
                } else if (e.data.startsWith('ERROR')) {
                    appendLog(e.data);
                    statusEl.textContent = 'Error';
                } else {
                    appendLog(e.data);
                }
            };
            es.onerror = () => {
                appendLog('--- connection closed ---');
                statusEl.textContent = 'Idle';
                runBtn.disabled = false;
                es.close();
            };
        } catch (err) {
            appendLog('ERROR: ' + err.message);
            statusEl.textContent = 'Error';
            runBtn.disabled = false;
        }
    });
</script>
</body>
</html>
"""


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
        if params.get('max_words'):
            cmd.extend(['--max-words', str(params['max_words'])])
        if params.get('no_punctuation'):
            cmd.append('--no-punctuation')
        if params.get('single_color'):
            cmd.append('--single-color')
        if params.get('caption_position'):
            cmd.extend(['--caption-position', params['caption_position']])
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
        if params.get('use_openrouter'):
            cmd.append('--use-openrouter')
        if params.get('openrouter_key'):
            cmd.extend(['--openrouter-key', params['openrouter_key']])
        if params.get('openrouter_model'):
            cmd.extend(['--openrouter-model', params['openrouter_model']])
        if params.get('add_captions'):
            cmd.append('--add-captions')
        if params.get('max_words'):
            cmd.extend(['--max-words', str(params['max_words'])])
        if params.get('no_punctuation'):
            cmd.append('--no-punctuation')
        if params.get('single_color'):
            cmd.append('--single-color')
        if params.get('caption_position'):
            cmd.extend(['--caption-position', params['caption_position']])
        if params.get('skip_first') is not None:
            cmd.extend(['--skip-first-seconds', str(params['skip_first'])])

    return cmd


def _run_job(params: dict, q: queue.Queue) -> None:
    """Run cli.py in a subprocess and stream lines to a queue."""
    try:
        cmd = _build_command(params)
        q.put('Command: ' + ' '.join(cmd))
        cwd = os.path.dirname(os.path.abspath(__file__))
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            cwd=cwd,
        )
        for line in process.stdout:
            q.put(line.rstrip())
        process.stdout.close()
        returncode = process.wait()
        q.put(f'DONE exit={returncode}')
    except Exception as exc:  # pragma: no cover
        q.put(f'ERROR: {exc}')
        q.put('DONE exit=-1')


@app.route('/')
def index():
    return render_template_string(HTML)


@app.route('/ollama/models')
def ollama_models():
    """Return list of available Ollama models from the local instance."""
    import urllib.request
    import json as _json
    try:
        req = urllib.request.Request('http://127.0.0.1:11434/api/tags')
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = _json.loads(resp.read())
        models = [m['name'] for m in data.get('models', [])]
        return jsonify({'models': models})
    except Exception:
        return jsonify({'models': []}), 200


@app.route('/start', methods=['POST'])
def start():
    """Start a new job if none is running."""
    global current_job
    with job_lock:
        if current_job is not None and current_job['thread'].is_alive():
            return jsonify({'status': 'busy'}), 429
        params = request.get_json(silent=True) or {}
        q = queue.Queue()
        t = threading.Thread(target=_run_job, args=(params, q), daemon=True)
        current_job = {'thread': t, 'queue': q, 'params': params, 'cmd': _build_command(params)}
        t.start()
    return jsonify({'status': 'started', 'cmd': ' '.join(current_job['cmd'])})


@app.route('/events')
def events():
    """Server-sent events endpoint for the active job log."""
    def generate():
        job = current_job
        if job is None:
            yield 'data: No job running\n\n'
            return
        q = job['queue']
        while True:
            try:
                line = q.get(timeout=1)
            except queue.Empty:
                if job is not None and job['thread'].is_alive():
                    yield 'data: \n\n'
                    continue
                yield 'data: DONE\n\n'
                break
            if line.startswith('DONE'):
                yield f'data: {line}\n\n'
                break
            yield f'data: {line}\n\n'

    return Response(generate(), mimetype='text/event-stream')


if __name__ == '__main__':
    print('Starting UI server on http://localhost:5000')
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
