"""Web UI for Cliptioner.

Run with the project virtual environment:

    venv_py312\\Scripts\\python ui.py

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
            user-select: text;
            -webkit-user-select: text;
            cursor: text;
        }
        .toast {
            position: fixed;
            bottom: 24px;
            right: 24px;
            background: var(--panel-2);
            border: 1px solid var(--accent);
            border-radius: 10px;
            padding: 14px 20px;
            color: var(--text);
            font-size: 0.9rem;
            box-shadow: 0 8px 24px rgba(0,0,0,0.4);
            z-index: 9999;
            opacity: 0;
            transform: translateY(20px);
            transition: opacity 0.3s, transform 0.3s;
            max-width: 360px;
        }
        .toast.show {
            opacity: 1;
            transform: translateY(0);
        }
        .toast.success { border-color: #22c55e; }
        .toast.error { border-color: var(--danger); }
        .toast.info { border-color: var(--accent); }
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
        .browse-btn {
            background: var(--panel-2);
            border: 1px solid var(--border);
            color: var(--text);
            padding: 0.5rem 0.8rem;
            border-radius: 6px;
            cursor: pointer;
            white-space: nowrap;
            font-size: 0.85rem;
        }
        .browse-btn:hover { border-color: var(--accent); }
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
        <div style="display:flex; gap:0.5rem">
            <input type="text" id="input" placeholder="Select a video file..." style="flex:1">
            <button type="button" id="browse_input" class="browse-btn">Browse</button>
        </div>

        <label for="output">Output folder</label>
        <div style="display:flex; gap:0.5rem">
            <input type="text" id="output" placeholder="Select output folder..." style="flex:1">
            <button type="button" id="browse_output" class="browse-btn">Browse</button>
        </div>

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
            <label for="background">Background video</label>
            <div style="display:flex; gap:0.5rem">
                <input type="text" id="background" placeholder="optional" style="flex:1; min-width:0">
                <button type="button" id="browse_background" class="browse-btn">Browse</button>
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
            <div id="renderModeDiv" style="display:none; padding-left:1.5rem; margin-top:0.25rem">
                <label for="render_mode" style="font-size:0.85em; color:#888">Render mode</label>
                <select id="render_mode" style="width:auto">
                    <option value="two_step" selected>Two-step (raw clip + captioned)</option>
                    <option value="single_pass">Single-pass (captioned only, faster)</option>
                </select>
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

        <h2 style="margin-top:1.5rem">Caption Settings</h2>
        <div id="captionOptions">
            <div class="row">
                <div>
                    <label for="caption_position">Caption position</label>
                    <select id="caption_position">
                        <option value="top">top</option>
                        <option value="center">center</option>
                        <option value="bottom" selected>bottom</option>
                    </select>
                </div>
                <div>
                    <label for="orientation">Orientation</label>
                    <select id="orientation">
                        <option value="vertical" selected>Vertical (1080x1920)</option>
                        <option value="horizontal">Horizontal (1920x1080)</option>
                    </select>
                </div>
            </div>

            <div class="row">
                <div>
                    <label for="max_words">Max words / caption</label>
                    <input type="number" id="max_words" value="3" min="1" max="20">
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
            <div class="checkbox-row">
                <input type="checkbox" id="diarize" checked>
                <label for="diarize">Speaker diarization <span style="font-weight:normal; font-size:0.85em; color:#888">(different colors per speaker, requires HF token)</span></label>
            </div>
            <div id="speakerColors" style="margin-top:0.5rem; padding-left:1.5rem; display:none">
                <label style="font-size:0.85em; color:#888; display:block; margin-bottom:0.25rem">Speaker colors (click to customize)</label>
                <div style="display:flex; flex-wrap:wrap; gap:0.75rem; align-items:center">
                    <div style="display:flex; align-items:center; gap:0.3rem">
                        <input type="color" id="spk_color_0" value="#FFFFFF" style="width:32px; height:32px; border:1px solid #555; border-radius:4px; cursor:pointer; background:none">
                        <label for="spk_color_0" style="font-size:0.8em">Speaker 1</label>
                    </div>
                    <div style="display:flex; align-items:center; gap:0.3rem">
                        <input type="color" id="spk_color_1" value="#FFD700" style="width:32px; height:32px; border:1px solid #555; border-radius:4px; cursor:pointer; background:none">
                        <label for="spk_color_1" style="font-size:0.8em">Speaker 2</label>
                    </div>
                    <div style="display:flex; align-items:center; gap:0.3rem">
                        <input type="color" id="spk_color_2" value="#00FFFF" style="width:32px; height:32px; border:1px solid #555; border-radius:4px; cursor:pointer; background:none">
                        <label for="spk_color_2" style="font-size:0.8em">Speaker 3</label>
                    </div>
                    <div style="display:flex; align-items:center; gap:0.3rem">
                        <input type="color" id="spk_color_3" value="#FF69B4" style="width:32px; height:32px; border:1px solid #555; border-radius:4px; cursor:pointer; background:none">
                        <label for="spk_color_3" style="font-size:0.8em">Speaker 4</label>
                    </div>
                </div>
            </div>
        </div>

        <details id="apiSettings" style="margin-top:1rem">
            <summary style="cursor:pointer; font-weight:600; padding:0.5rem 0">API Keys & Settings</summary>
            <div style="padding-top:0.75rem">
                <label for="hf_token">HuggingFace Token <span style="font-weight:normal; font-size:0.85em; color:#888">(required for speaker diarization)</span></label>
                <input type="password" id="hf_token" placeholder="hf_...">
                <label for="openrouter_key_settings">OpenRouter API Key <span style="font-weight:normal; font-size:0.85em; color:#888">(for cloud LLM clip extraction)</span></label>
                <input type="password" id="openrouter_key_settings" placeholder="sk-or-v1-...">
                <button type="button" id="save_keys" style="margin-top:0.5rem">Save Keys</button>
                <span id="keys_saved" style="color:#4ade80; margin-left:0.5rem; display:none">Saved!</span>
            </div>
        </details>

        <button id="run">Run</button>
        <div class="status" id="status">Ready</div>
    </div>

    <div class="panel log-wrap">
        <div class="log-bar">
            <h2 style="margin:0">Log</h2>
            <div style="display:flex; gap:0.5rem">
                <button id="copy">Copy</button>
                <button id="clear">Clear</button>
            </div>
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
    const copyBtn = document.getElementById('copy');
    const logEl = document.getElementById('log');
    const statusEl = document.getElementById('status');
    let es = null;

    // Toggle speaker color picker visibility based on diarize checkbox
    const diarizeCheckbox = document.getElementById('diarize');
    const speakerColorsDiv = document.getElementById('speakerColors');
    function updateSpeakerColorsVisibility() {
        speakerColorsDiv.style.display = diarizeCheckbox.checked ? 'block' : 'none';
    }
    diarizeCheckbox.addEventListener('change', updateSpeakerColorsVisibility);
    updateSpeakerColorsVisibility();

    // Toggle render mode dropdown visibility based on add_captions checkbox
    const addCaptionsCheckbox = document.getElementById('add_captions');
    const renderModeDiv = document.getElementById('renderModeDiv');
    function updateRenderModeVisibility() {
        renderModeDiv.style.display = addCaptionsCheckbox.checked ? 'block' : 'none';
    }
    addCaptionsCheckbox.addEventListener('change', updateRenderModeVisibility);
    updateRenderModeVisibility();

    function showToast(msg, type) {
        var t = document.createElement('div');
        t.className = 'toast ' + (type || 'info');
        t.textContent = msg;
        document.body.appendChild(t);
        setTimeout(function() { t.classList.add('show'); }, 10);
        setTimeout(function() {
            t.classList.remove('show');
            setTimeout(function() { t.remove(); }, 300);
        }, 5000);
    }

    copyBtn.addEventListener('click', () => {
        var text = logEl.textContent;
        if (navigator.clipboard) {
            navigator.clipboard.writeText(text).then(() => {
                showToast('Log copied to clipboard', 'success');
            });
        } else {
            var ta = document.createElement('textarea');
            ta.value = text;
            document.body.appendChild(ta);
            ta.select();
            document.execCommand('copy');
            ta.remove();
            showToast('Log copied to clipboard', 'success');
        }
    });

    document.getElementById('browse_input').addEventListener('click', () => {
        fetch('/pick/file').then(r => r.json()).then(data => {
            if (data.path) document.getElementById('input').value = data.path;
        }).catch(() => showToast('Could not open file picker', 'error'));
    });

    document.getElementById('browse_output').addEventListener('click', () => {
        fetch('/pick/folder').then(r => r.json()).then(data => {
            if (data.path) document.getElementById('output').value = data.path;
        }).catch(() => showToast('Could not open folder picker', 'error'));
    });

    document.getElementById('browse_background').addEventListener('click', () => {
        fetch('/pick/file').then(r => r.json()).then(data => {
            if (data.path) document.getElementById('background').value = data.path;
        }).catch(() => showToast('Could not open file picker', 'error'));
    });

    // Load saved API keys on startup
    fetch('/keys').then(r => r.json()).then(data => {
        if (data.hf_token) document.getElementById('hf_token').value = data.hf_token;
        if (data.openrouter_key) {
            document.getElementById('openrouter_key_settings').value = data.openrouter_key;
            document.getElementById('openrouter_key').value = data.openrouter_key;
        }
    });

    // Save API keys
    document.getElementById('save_keys').addEventListener('click', () => {
        const hfToken = document.getElementById('hf_token').value.trim();
        const orKey = document.getElementById('openrouter_key_settings').value.trim();
        fetch('/keys', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({hf_token: hfToken, openrouter_key: orKey})
        }).then(r => r.json()).then(() => {
            document.getElementById('openrouter_key').value = orKey;
            const saved = document.getElementById('keys_saved');
            saved.style.display = 'inline';
            setTimeout(() => saved.style.display = 'none', 2000);
            showToast('API keys saved', 'success');
        }).catch(() => showToast('Failed to save keys', 'error'));
    });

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

    // Fetch available Ollama models from local instance (with retries for auto-start)
    function fetchOllamaModels(retries) {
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
                    const preferred = Array.from(select.options).find(o => o.value === 'llama3.1:8b');
                    if (preferred) preferred.selected = true;
                } else if (retries > 0) {
                    select.innerHTML = '<option value="">Starting Ollama...</option>';
                    setTimeout(() => fetchOllamaModels(retries - 1), 2000);
                } else {
                    select.innerHTML = '<option value="">No models found</option>';
                }
            })
            .catch(() => {
                const select = document.getElementById('llm_model');
                if (retries > 0) {
                    select.innerHTML = '<option value="">Starting Ollama...</option>';
                    setTimeout(() => fetchOllamaModels(retries - 1), 2000);
                } else {
                    select.innerHTML = '<option value="">Ollama not running</option>';
                }
            });
    }
    fetchOllamaModels(5);

    function get(id) { return document.getElementById(id).value; }
    function getNum(id) { return document.getElementById(id).value; }
    function getCheck(id) { return document.getElementById(id).checked; }

    function appendLog(text) {
        if (!text || !text.trim()) return;
        logEl.textContent += text + String.fromCharCode(10);
        logEl.scrollTop = logEl.scrollHeight;
    }

    let processingTimer = null;
    let processingDots = 0;
    function startProcessingIndicator() {
        stopProcessingIndicator();
        processingTimer = setInterval(() => {
            processingDots = (processingDots + 1) % 4;
            statusEl.textContent = 'Processing' + '.'.repeat(processingDots);
        }, 1000);
    }
    function stopProcessingIndicator() {
        if (processingTimer) { clearInterval(processingTimer); processingTimer = null; }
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
            orientation: get('orientation'),
            max_words: getNum('max_words'),
            no_punctuation: getCheck('no_punctuation'),
            single_color: getCheck('single_color'),
            diarize: getCheck('diarize'),
            speaker_colors: getCheck('diarize') ? JSON.stringify({
                'SPEAKER_00': document.getElementById('spk_color_0').value,
                'SPEAKER_01': document.getElementById('spk_color_1').value,
                'SPEAKER_02': document.getElementById('spk_color_2').value,
                'SPEAKER_03': document.getElementById('spk_color_3').value,
            }) : null,
            caption_position: get('caption_position'),
            background: get('background'),
            max_clips: getNum('max_clips'),
            skip_first: getNum('skip_first'),
            min_duration: getNum('min_duration'),
            max_duration: getNum('max_duration'),
            add_captions: getCheck('add_captions'),
            render_mode: get('render_mode'),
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
            startProcessingIndicator();

            es = new EventSource('/events');
            es.onmessage = (e) => {
                if (e.data.startsWith('DONE')) {
                    stopProcessingIndicator();
                    appendLog('--- ' + e.data + ' ---');
                    statusEl.textContent = 'Finished';
                    es.close();
                    runBtn.disabled = false;
                    if (e.data.includes('exit=0')) {
                        showToast('Processing complete!', 'success');
                    } else {
                        showToast('Processing finished with errors', 'error');
                    }
                } else if (e.data.startsWith('ERROR')) {
                    stopProcessingIndicator();
                    appendLog(e.data);
                    statusEl.textContent = 'Error';
                    showToast(e.data.replace('ERROR: ', ''), 'error');
                } else {
                    appendLog(e.data);
                    var lower = e.data.toLowerCase();
                    if (lower.includes('stage 1/3') && lower.includes('loading whisperx')) {
                        showToast('Loading WhisperX model (may download on first run)...', 'info');
                    } else if (lower.includes('stage 2/3') && lower.includes('alignment')) {
                        showToast('Loading alignment model...', 'info');
                    } else if (lower.includes('stage 3/3') && lower.includes('diarization')) {
                        showToast('Loading speaker diarization model...', 'info');
                    } else if (lower.includes('transcribing audio')) {
                        showToast('Transcribing audio...', 'info');
                    } else if (lower.includes('analyzing transcript') || lower.includes('llm')) {
                        showToast('Analyzing transcript with LLM...', 'info');
                    } else if (lower.includes('captioning') || lower.includes('rendering') || lower.includes('burning')) {
                        showToast('Adding captions to clips...', 'info');
                    } else if (lower.includes('rendered') && lower.includes('cpu fallback')) {
                        showToast('Rendered with CPU fallback', 'info');
                    } else if (lower.includes('extracting clips')) {
                        showToast('Extracting clips...', 'info');
                    }
                }
            };
            es.onerror = () => {
                stopProcessingIndicator();
                appendLog('--- connection closed ---');
                statusEl.textContent = 'Idle';
                runBtn.disabled = false;
                es.close();
            };
        } catch (err) {
            stopProcessingIndicator();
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
        if params.get('render_mode') == 'single_pass':
            cmd.append('--single-pass')
        if params.get('skip_first') is not None:
            cmd.extend(['--skip-first-seconds', str(params['skip_first'])])

    # Shared caption options (both modes)
    if params.get('max_words'):
        cmd.extend(['--max-words', str(params['max_words'])])
    if params.get('no_punctuation'):
        cmd.append('--no-punctuation')
    if params.get('single_color'):
        cmd.append('--single-color')
    if params.get('caption_position'):
        cmd.extend(['--caption-position', params['caption_position']])
    if params.get('orientation'):
        cmd.extend(['--orientation', params['orientation']])
    if params.get('diarize'):
        cmd.append('--diarize')
    else:
        cmd.append('--no-diarize')
    if params.get('speaker_colors'):
        cmd.extend(['--speaker-colors', params['speaker_colors']])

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

    try:
        import cli as cli_module
        old_argv = sys.argv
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


def _build_argv(params: dict) -> list:
    """Build argv list (without python executable) from UI payload."""
    return _build_command(params)[2:]  # strip sys.executable and 'cli.py'


def _run_job(params: dict, q: queue.Queue) -> None:
    """Run cli.py in a subprocess and stream lines to a queue."""
    try:
        if getattr(sys, 'frozen', False):
            _run_in_process(params, q)
        else:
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


@app.route('/pick/file')
def pick_file():
    """Open a native file picker dialog and return the selected path."""
    import threading
    result = {'path': ''}
    def _pick():
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            root.attributes('-topmost', True)
            path = filedialog.askopenfilename(
                title='Select video file',
                filetypes=[('Video files', '*.mp4 *.mov *.mkv *.avi *.webm'), ('All files', '*.*')]
            )
            root.destroy()
            result['path'] = path or ''
        except Exception:
            result['path'] = ''
    t = threading.Thread(target=_pick)
    t.start()
    t.join(timeout=60)
    return jsonify({'path': result['path']})


@app.route('/pick/folder')
def pick_folder():
    """Open a native folder picker dialog and return the selected path."""
    import threading
    result = {'path': ''}
    def _pick():
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            root.attributes('-topmost', True)
            path = filedialog.askdirectory(title='Select output folder')
            root.destroy()
            result['path'] = path or ''
        except Exception:
            result['path'] = ''
    t = threading.Thread(target=_pick)
    t.start()
    t.join(timeout=60)
    return jsonify({'path': result['path']})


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


@app.route('/keys', methods=['GET'])
def get_keys():
    """Return saved API keys from the .env file."""
    import os, sys
    if getattr(sys, 'frozen', False):
        env_path = os.path.join(os.path.expanduser('~'), 'Cliptioner', '.env')
    else:
        env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env')
    keys = {'hf_token': '', 'openrouter_key': ''}
    if os.path.exists(env_path):
        with open(env_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line.startswith('HUGGINGFACE_TOKEN='):
                    keys['hf_token'] = line.split('=', 1)[1].strip().strip('"').strip("'")
                elif line.startswith('OPENROUTER_API_KEY='):
                    keys['openrouter_key'] = line.split('=', 1)[1].strip().strip('"').strip("'")
    return jsonify(keys)


@app.route('/keys', methods=['POST'])
def save_keys():
    """Save API keys to the .env file."""
    import os, sys
    if getattr(sys, 'frozen', False):
        env_dir = os.path.join(os.path.expanduser('~'), 'Cliptioner')
        env_path = os.path.join(env_dir, '.env')
    else:
        env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env')
    os.makedirs(os.path.dirname(env_path), exist_ok=True)
    data = request.get_json(silent=True) or {}
    lines = []
    if os.path.exists(env_path):
        with open(env_path, 'r') as f:
            existing = {}
            for line in f:
                stripped = line.strip()
                if stripped and '=' in stripped and not stripped.startswith('#'):
                    k, v = stripped.split('=', 1)
                    existing[k.strip()] = v.strip()
            existing['HUGGINGFACE_TOKEN'] = data.get('hf_token', existing.get('HUGGINGFACE_TOKEN', ''))
            existing['OPENROUTER_API_KEY'] = data.get('openrouter_key', existing.get('OPENROUTER_API_KEY', ''))
            for k, v in existing.items():
                lines.append(f'{k}={v}')
    else:
        lines.append(f'HUGGINGFACE_TOKEN={data.get("hf_token", "")}')
        lines.append(f'OPENROUTER_API_KEY={data.get("openrouter_key", "")}')
    with open(env_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return jsonify({'status': 'saved'})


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
    import threading
    import webview
    import subprocess
    import shutil

    # Auto-start Ollama if not already running
    def ensure_ollama():
        try:
            import urllib.request
            req = urllib.request.Request('http://127.0.0.1:11434/api/tags')
            urllib.request.urlopen(req, timeout=2)
        except Exception:
            ollama_exe = shutil.which('ollama')
            if ollama_exe:
                try:
                    subprocess.Popen([ollama_exe, 'serve'],
                                     stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL,
                                     creationflags=0x00000008)  # DETACHED_PROCESS
                except Exception:
                    pass

    ensure_ollama()

    def start_server():
        app.run(host='127.0.0.1', port=5000, debug=False, threaded=True)

    server_thread = threading.Thread(target=start_server, daemon=True)
    server_thread.start()

    import time
    time.sleep(1)

    webview.create_window('Cliptioner', 'http://127.0.0.1:5000', width=1200, height=800, min_size=(900, 600))
    webview.start()
