'use strict';

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
const STORAGE_KEY = 'cliptioner.options.v1';
const RADIO_GROUPS = ['mode', 'llm_backend', 'separate', 'sort', 'caption_position', 'orientation', 'audio_mode'];

const state = {
    keys: { hf_token_set: false, openrouter_key_set: false },
    system: null,
    running: false,
    eventSource: null,
    timer: null,
    startedAt: 0,
    steps: [],
    stepIndex: -1,
    savedLlmModel: '',
};

/* ---------------- Helpers ---------------- */
function radio(name) {
    const el = $(`input[name="${name}"]:checked`);
    return el ? el.value : null;
}
function setRadio(name, value) {
    const el = $(`input[name="${name}"][value="${value}"]`);
    if (el) el.checked = true;
}
function val(id) { return $('#' + id).value.trim(); }
function checked(id) { return $('#' + id).checked; }
function mode() { return radio('mode'); }
function basename(p) { return p ? p.split(/[\\/]/).pop() : ''; }

async function api(url, options = {}) {
    const res = await fetch(url, {
        headers: options.body ? { 'Content-Type': 'application/json' } : undefined,
        ...options,
        body: options.body ? JSON.stringify(options.body) : undefined,
    });
    return res.json();
}

function toast(message, type = 'info') {
    const icons = { success: '\uE930', error: '\uE783', info: '\uE946' };
    const el = document.createElement('div');
    el.className = `toast ${type}`;
    el.innerHTML = `<i class="icon">${icons[type] || icons.info}</i><span></span>`;
    el.querySelector('span').textContent = message;
    $('#toastHost').appendChild(el);
    requestAnimationFrame(() => el.classList.add('show'));
    setTimeout(() => { el.classList.remove('show'); setTimeout(() => el.remove(), 250); }, 4500);
}

function infobar(container, type, html, action) {
    const icons = { warning: '\uE7BA', error: '\uE783', info: '\uE946', success: '\uE930' };
    container.innerHTML = '';
    if (!html) return;
    const bar = document.createElement('div');
    bar.className = `infobar ${type}`;
    bar.innerHTML = `<i class="icon">${icons[type]}</i><div class="infobar-text">${html}</div>`;
    if (action) {
        const btn = document.createElement('button');
        btn.className = 'btn';
        btn.textContent = action.label;
        btn.onclick = action.onClick;
        bar.appendChild(btn);
    }
    container.appendChild(bar);
}

/* ---------------- Navigation ---------------- */
const navStack = [];

function goto(page, fromBack) {
    if (!$('#page-' + page)) return;
    const cur = $('.page.active');
    const curName = cur ? cur.id.replace('page-', '') : null;
    if (!fromBack && curName && curName !== page) navStack.push(curName);
    $$('.nav-item').forEach(n => n.classList.toggle('active', n.dataset.page === page));
    $$('.page').forEach(p => p.classList.toggle('active', p.id === 'page-' + page));
    $('main').scrollTop = 0;
    history.replaceState(null, '', page === 'start' ? location.pathname : '#' + page);
    updateBack();
}

function goBack() {
    const prev = navStack.pop();
    if (prev) goto(prev, true);
    updateBack();
}

function updateBack() {
    const btn = $('#backBtn');
    if (!btn) return;
    const prev = navStack[navStack.length - 1];
    btn.hidden = !prev;
    if (prev) {
        const label = $(`.nav-item[data-page="${prev}"] > span:not(.badge):not(.dot)`);
        $('#backLabel').textContent = 'Back to ' + (label ? label.textContent : 'Start');
    }
}
$('#backBtn').addEventListener('click', goBack);

$$('.nav-item').forEach(n => n.addEventListener('click', () => goto(n.dataset.page)));
document.addEventListener('click', e => {
    const g = e.target.closest('[data-goto]');
    if (g) goto(g.dataset.goto);
});

/* ---------------- Persistence ---------------- */
function saveOptions() {
    const data = {};
    $$('[data-persist]').forEach(el => { data[el.id] = el.type === 'checkbox' ? el.checked : el.value; });
    RADIO_GROUPS.forEach(name => { data['radio:' + name] = radio(name); });
    data.llm_model = $('#llm_model').value || state.savedLlmModel;
    localStorage.setItem(STORAGE_KEY, JSON.stringify(data));
    const srv = { ...data }; delete srv.input; delete srv.output;
    api('/settings', { method: 'POST', body: srv }).catch(() => {});
}
async function loadOptions() {
    let data = {};
    try { data = JSON.parse(localStorage.getItem(STORAGE_KEY) || '{}'); } catch (e) { data = {}; }
    try {
        const srv = await api('/settings');
        if (srv && Object.keys(srv).length) data = { ...data, ...srv };
    } catch (e) {}
    delete data.input; delete data.output;
    $$('[data-persist]').forEach(el => {
        if (!(el.id in data)) return;
        if (el.type === 'checkbox') el.checked = !!data[el.id];
        else el.value = data[el.id];
    });
    RADIO_GROUPS.forEach(name => { if (data['radio:' + name]) setRadio(name, data['radio:' + name]); });
    state.savedLlmModel = data.llm_model || '';
}

/* ---------------- Dynamic UI ---------------- */
function setRowDisabled(id, disabled) { $('#' + id).classList.toggle('disabled', disabled); }
function show(id, visible) { $('#' + id).classList.toggle('hidden', !visible); }

function refreshToggles() {
    $$('.toggle').forEach(t => {
        const input = t.querySelector('input');
        t.querySelector('.state').textContent = input.checked ? 'On' : 'Off';
    });
}

function refreshUI() {
    const m = mode();
    const extract = m === 'extract';

    // Mode-specific pages and rows
    show('clipsModeNotice', !extract);
    show('navClipsBadge', !extract);
    $('#navClips').classList.toggle('disabled', !extract);
    setRowDisabled('useTitleRow', !extract);
    setRowDisabled('backgroundRow', extract);

    // Output folder hint
    const defaults = state.system ? state.system.default_outputs : null;
    const def = defaults ? defaults[m] : (extract ? 'EXTRACTED_CLIPS' : 'OUTPUT_VIDEOS');
    $('#output').placeholder = `Default: ${def}`;
    $('#outputHint').textContent = `Leave empty to save in ${def}`;

    // LLM backend
    const cloud = radio('llm_backend') === 'openrouter';
    show('ollamaRow', !cloud);
    show('openrouterRow', cloud);
    $('#openrouterStatus').innerHTML = state.keys.openrouter_key_set
        ? '<span class="status-ok">API key saved</span>'
        : '<span class="status-warn">No API key — add one in </span><a class="link" data-goto="settings">Settings</a>';

    // Speakers (needs a Hugging Face token unless the model is already cached locally)
    const canDiarize = !!(state.keys.hf_token_set || state.keys.diarization_cached);
    show('hfNotice', !canDiarize);
    setRowDisabled('diarizeRow', !canDiarize);
    if (!canDiarize) $('#diarize').checked = false;
    const diar = checked('diarize');
    show('speakerCountRow', diar);
    show('speakerColorsRow', diar && !checked('single_color'));

    // Intro caption style only matters when there is an intro caption
    const intro = val('custom_caption_text') || (extract && checked('custom_caption_use_title'));
    setRowDisabled('introStyleRow', !intro);

    // Audio
    show('transitionRow', radio('audio_mode') === 'extend');
    $('#bgVolumeValue').textContent = $('#bg_volume').value + '%';
    const bgNorm = val('bg_audio').split(',').map(s => s.trim().toLowerCase()).filter(Boolean);
    const introDup = val('intro_audio') && bgNorm.includes(val('intro_audio').toLowerCase());
    const outroDup = val('outro_audio') && bgNorm.includes(val('outro_audio').toLowerCase());
    if (introDup || outroDup) {
        infobar($('#audioWarning'), 'warning',
            '<strong>Same file used for sound effect and background music.</strong> Intro/outro sounds play at 100% volume and are meant for short SFX — clear the duplicate to keep music volume steady.');
    } else {
        $('#audioWarning').innerHTML = '';
    }

    // Single pass only matters when captions/intro are rendered
    refreshToggles();
    renderSummary();
}

function renderSummary() {
    const m = mode();
    const extract = m === 'extract';
    const input = val('input');
    $('#summaryIcon').textContent = extract ? '\uE8C6' : '\uE7F0';
    $('#summaryText').textContent = `${extract ? 'Find clips with AI' : 'Caption a video'} · ${input ? basename(input) : 'no video selected'}`;

    const rows = [];
    if (extract) {
        const cloud = radio('llm_backend') === 'openrouter';
        const model = cloud ? $('#openrouter_model').selectedOptions[0].textContent : ($('#llm_model').value || 'no model');
        rows.push(['\uE8C6', 'AI clips', `${cloud ? 'Cloud' : 'Local'} · ${model} · up to ${val('max_clips')} clips, ${val('min_duration')}–${val('max_duration')} s`, 'clips']);
    }
    const captionsOn = !extract || checked('add_captions');
    rows.push(['\uE7F0', 'Captions', captionsOn
        ? `${val('max_words')} words · ${radio('caption_position')}${checked('word_highlight') ? ' · word highlight' : ''}${checked('no_punctuation') ? ' · no punctuation' : ''}${val('custom_caption_text') ? ' · intro text' : ''}`
        : 'Off', 'captions']);
    rows.push(['\uE716', 'Speakers', checked('diarize') ? `Colored by speaker${val('speaker_count') ? ` (${val('speaker_count')})` : ''}` : 'One color', 'speakers']);
    rows.push(['\uE714', 'Video', `${radio('orientation') === 'vertical' ? 'Vertical 9:16' : 'Horizontal 16:9'}${checked('smart_crop') ? ' · smart crop' : ''}`, 'video']);
    const audio = [];
    if (val('intro_audio')) audio.push('intro');
    if (val('outro_audio')) audio.push('outro');
    if (val('bg_audio')) audio.push(`music ${$('#bg_volume').value}%`);
    rows.push(['\uE8D6', 'Audio', audio.length ? audio.join(' · ') : 'Original audio only', 'audio']);

    const host = $('#settingsSummary');
    host.innerHTML = '';
    rows.forEach(([icon, title, desc, page]) => {
        const row = document.createElement('div');
        row.className = 'row';
        row.innerHTML = `<i class="icon row-icon">${icon}</i><div class="row-text"><span class="row-title"></span><span class="row-desc"></span></div>
            <div class="row-control"><button class="btn subtle" data-goto="${page}">Change <i class="icon">\uE76C</i></button></div>`;
        row.querySelector('.row-title').textContent = title;
        row.querySelector('.row-desc').textContent = desc;
        host.appendChild(row);
    });
}

document.addEventListener('input', e => { if (e.target.closest('main')) { refreshUI(); saveOptions(); } });
document.addEventListener('change', e => { if (e.target.closest('main')) { refreshUI(); saveOptions(); } });

$('#switchToExtract').addEventListener('click', () => { setRadio('mode', 'extract'); refreshUI(); saveOptions(); });

/* ---------------- File pickers ---------------- */
$$('[data-pick]').forEach(btn => btn.addEventListener('click', async () => {
    const kind = btn.dataset.pick;
    try {
        const data = await api('/pick/' + kind);
        const target = $('#' + btn.dataset.target);
        if (kind === 'audio-multi') {
            if (data.paths && data.paths.length) target.value = data.paths.join(', ');
        } else if (data.path) {
            target.value = data.path;
        }
        refreshUI(); saveOptions();
    } catch (e) { toast('Could not open the file picker', 'error'); }
}));
$$('[data-clear]').forEach(btn => btn.addEventListener('click', () => {
    $('#' + btn.dataset.clear).value = '';
    refreshUI(); saveOptions();
}));

/* ---------------- Ollama ---------------- */
async function loadOllama() {
    const status = $('#ollamaStatus');
    const select = $('#llm_model');
    let data;
    try { data = await api('/ollama/models'); } catch (e) { data = { models: [], running: false, installed: false }; }
    // ensure_ollama() spawns the server at launch — it can take a few seconds
    // to bind, so poll briefly instead of showing "not running" right away
    if (data.installed && !data.running) {
        status.innerHTML = '<span class="status-warn">Ollama is starting…</span>';
        for (let i = 0; i < 6 && !data.running; i++) {
            await new Promise(r => setTimeout(r, 2000));
            try { data = await api('/ollama/models'); } catch (e) {}
        }
    }
    show('startOllama', data.installed && !data.running);
    select.innerHTML = '';
    if (!data.installed) {
        status.innerHTML = '<span class="status-warn">Ollama is not installed.</span> Install it from ollama.com, or use Cloud.';
        select.innerHTML = '<option value="">Not available</option>';
    } else if (!data.running) {
        status.innerHTML = '<span class="status-warn">Ollama is not running.</span>';
        select.innerHTML = '<option value="">Not running</option>';
    } else if (!data.models.length) {
        status.innerHTML = '<span class="status-warn">No models installed.</span> Run <code>ollama pull llama3.1:8b</code>';
        select.innerHTML = '<option value="">No models</option>';
    } else {
        status.innerHTML = `<span class="status-ok">Ollama running</span> · ${data.models.length} model${data.models.length > 1 ? 's' : ''} installed`;
        data.models.forEach(m => select.add(new Option(m, m)));
        const preferred = [state.savedLlmModel, 'llama3.1:8b'].find(m => data.models.includes(m));
        if (preferred) select.value = preferred;
    }
    refreshUI();
}
$('#refreshOllama').addEventListener('click', loadOllama);
$('#startOllama').addEventListener('click', async () => {
    $('#ollamaStatus').textContent = 'Starting Ollama...';
    await api('/ollama/start', { method: 'POST', body: {} });
    for (let i = 0; i < 10; i++) {
        await new Promise(r => setTimeout(r, 1500));
        const data = await api('/ollama/models');
        if (data.running) break;
    }
    loadOllama();
});
$('#llm_model').addEventListener('change', () => { state.savedLlmModel = $('#llm_model').value; saveOptions(); });

/* ---------------- Keys & system ---------------- */
async function loadKeys() {
    state.keys = await api('/keys');
    $('#hfState').innerHTML = state.keys.hf_token_set
        ? '· <span class="status-ok">saved</span>'
        : (state.keys.diarization_cached ? '· <span class="status-ok">model cached (offline ready)</span>' : '· not set');
    $('#orState').innerHTML = state.keys.openrouter_key_set ? '· <span class="status-ok">saved</span>' : '· not set';
    $('#removeHf').disabled = !state.keys.hf_token_set;
    $('#removeOr').disabled = !state.keys.openrouter_key_set;
    refreshUI();
}
$('#saveKeys').addEventListener('click', async () => {
    const body = {};
    if (val('hf_token')) body.hf_token = val('hf_token');
    if (val('openrouter_key')) body.openrouter_key = val('openrouter_key');
    if (!Object.keys(body).length) { toast('Enter a key to save', 'info'); return; }
    await api('/keys', { method: 'POST', body });
    $('#hf_token').value = ''; $('#openrouter_key').value = '';
    toast('Keys saved', 'success');
    loadKeys();
});
$('#removeHf').addEventListener('click', async () => { await api('/keys', { method: 'POST', body: { remove: ['hf_token'] } }); toast('Hugging Face token removed', 'info'); loadKeys(); });
$('#removeOr').addEventListener('click', async () => { await api('/keys', { method: 'POST', body: { remove: ['openrouter_key'] } }); toast('OpenRouter key removed', 'info'); loadKeys(); });
$('#resetOptions').addEventListener('click', async () => {
    localStorage.removeItem(STORAGE_KEY);
    try { await api('/settings', { method: 'POST', body: {} }); } catch (e) {}
    location.reload();
});

async function loadSystem() {
    try { state.system = await api('/system'); } catch (e) { return; }
    const s = state.system;
    const items = [
        ['\uE714', 'ffmpeg', s.ffmpeg ? ['ok', 'Installed'] : ['err', 'Not found — required for rendering']],
        ['\uE950', 'NVIDIA GPU', s.gpu ? ['ok', s.gpu] : ['warn', 'Not detected — transcription will be slow on CPU']],
        ['\uE99A', 'Ollama (local AI)', s.ollama_installed ? ['ok', 'Installed'] : ['warn', 'Not installed — only needed for local AI clips']],
        ['\uE7A8', 'Smart crop support', s.opencv ? ['ok', 'Available'] : ['warn', 'Not installed (opencv-python-headless)']],
    ];
    const host = $('#systemStatus');
    host.innerHTML = '';
    items.forEach(([icon, title, [cls, text]]) => {
        const row = document.createElement('div');
        row.className = 'row';
        row.innerHTML = `<i class="icon row-icon">${icon}</i><div class="row-text"><span class="row-title"></span><span class="row-desc status-${cls}"></span></div>`;
        row.querySelector('.row-title').textContent = title;
        row.querySelector('.row-desc').textContent = text;
        host.appendChild(row);
    });
    refreshUI();
}

/* ---------------- Validation & payload ---------------- */
function validate() {
    const extract = mode() === 'extract';
    const alert = $('#startAlert');
    const fail = (html, page, action) => {
        infobar(alert, 'error', html, action);
        goto('start');
        return false;
    };
    if (!val('input')) return fail('<strong>No video selected.</strong> Choose an input video to continue.');
    if (state.system && !state.system.ffmpeg) return fail('<strong>ffmpeg is missing.</strong> Install ffmpeg and restart the app.');
    if (extract) {
        const cloud = radio('llm_backend') === 'openrouter';
        if (cloud && !state.keys.openrouter_key_set) {
            return fail('<strong>No OpenRouter key.</strong> Add a key in Settings or switch to a local model.', null, { label: 'Open Settings', onClick: () => goto('settings') });
        }
        if (!cloud && !$('#llm_model').value) {
            return fail('<strong>No local AI model available.</strong> Start Ollama and install a model, or use a cloud model.', null, { label: 'AI clips', onClick: () => goto('clips') });
        }
        if (Number(val('min_duration')) >= Number(val('max_duration'))) {
            return fail('<strong>Clip length is invalid.</strong> The minimum length must be shorter than the maximum.', null, { label: 'AI clips', onClick: () => goto('clips') });
        }
    }
    alert.innerHTML = '';
    return true;
}

function buildPayload() {
    const extract = mode() === 'extract';
    const bgFiles = val('bg_audio').split(',').map(s => s.trim()).filter(Boolean);
    const diarize = checked('diarize');
    return {
        mode: mode(),
        input: val('input'),
        output: val('output'),
        whisper_model: val('whisper_model'),
        orientation: radio('orientation'),
        max_words: val('max_words'),
        no_punctuation: checked('no_punctuation'),
        word_highlight: checked('word_highlight'),
        single_color: checked('single_color'),
        smart_crop: checked('smart_crop'),
        diarize,
        speaker_count: val('speaker_count') || null,
        speaker_colors: diarize ? JSON.stringify({
            SPEAKER_00: val('spk_color_0'), SPEAKER_01: val('spk_color_1'),
            SPEAKER_02: val('spk_color_2'), SPEAKER_03: val('spk_color_3'),
        }) : null,
        caption_position: radio('caption_position'),
        background: extract ? '' : val('background'),
        max_clips: val('max_clips'),
        skip_first: val('skip_first'),
        min_duration: val('min_duration'),
        max_duration: val('max_duration'),
        add_captions: checked('add_captions'),
        render_mode: checked('single_pass') ? 'single_pass' : 'two_step',
        llm_model: $('#llm_model').value,
        custom_prompt: val('custom_prompt'),
        separate_clips: radio('separate') === 'separate',
        sort_by_rating: radio('sort') === 'rating',
        avoid_previous_clips: checked('avoid_previous_clips'),
        eliminate_previous_clips: checked('eliminate_previous_clips'),
        use_openrouter: radio('llm_backend') === 'openrouter',
        openrouter_model: val('openrouter_model'),
        intro_audio: val('intro_audio') || null,
        outro_audio: val('outro_audio') || null,
        bg_audio: bgFiles.length === 1 ? bgFiles[0] : null,
        bg_audio_paths: bgFiles.length > 1 ? bgFiles : [],
        bg_volume: Number($('#bg_volume').value) / 100,
        bg_loop: checked('bg_loop'),
        audio_mode: radio('audio_mode'),
        audio_transition: val('audio_transition'),
        custom_caption_text: val('custom_caption_text') || null,
        custom_caption_use_title: extract && checked('custom_caption_use_title'),
        custom_caption_duration: val('custom_caption_duration') || 3,
        custom_caption_position: val('custom_caption_position') || 'center',
        custom_caption_color: val('custom_caption_color') || '#FFFFFF',
        custom_caption_font_size: val('custom_caption_font_size') || 80,
    };
}

/* ---------------- Progress ---------------- */
function buildSteps(p) {
    const extract = p.mode === 'extract';
    const steps = [{ key: 'prepare', label: 'Preparing' }, { key: 'transcribe', label: 'Transcribing speech' }];
    if (p.diarize) steps.push({ key: 'speakers', label: 'Detecting speakers' });
    if (extract) steps.push({ key: 'ai', label: 'Finding the best moments with AI' });
    if (p.smart_crop) steps.push({ key: 'faces', label: 'Finding faces for smart crop' });
    steps.push({ key: 'render', label: extract ? 'Creating clips' : 'Rendering video' });
    steps.push({ key: 'done', label: 'Done' });
    return steps;
}
const STEP_PATTERNS = [
    ['transcribe', /stage 1\/3|transcribing audio|using saved transcription|loaded transcription/i],
    ['speakers', /stage 3\/3/i],
    ['ai', /analyzing (transcript|chunk)|llm clip extraction/i],
    ['faces', /smart crop: analysing/i],
    ['render', /rendering|captioning:|extracting clip/i],
    // 'done' has no log pattern on purpose: intermediate lines like
    // "Transcription complete: 3.5s" must not finish the run early. The Done
    // step is only reached via finishJob() when the real DONE marker arrives.
];

function renderSteps() {
    const host = $('#steps');
    host.innerHTML = '';
    state.steps.forEach((s, i) => {
        const el = document.createElement('div');
        let cls = '';
        if (s.failed) cls = 'failed';
        else if (i < state.stepIndex || (i === state.stepIndex && s.key === 'done')) cls = 'done';
        else if (i === state.stepIndex) cls = 'active';
        el.className = 'step ' + cls;
        const glyph = cls === 'done' ? '\uE73E' : cls === 'failed' ? '\uE711' : '';
        el.innerHTML = `<span class="step-dot">${glyph}</span><span></span>`;
        el.lastChild.textContent = s.label;
        host.appendChild(el);
    });
}
function advanceTo(key) {
    const idx = state.steps.findIndex(s => s.key === key);
    if (idx > state.stepIndex) { state.stepIndex = idx; renderSteps(); }
}
function handleProgressLine(line) {
    for (const [key, re] of STEP_PATTERNS) {
        if (re.test(line)) advanceTo(key);
    }
    const m = line.match(/Rendering clip (\d+)\/(\d+)/i);
    if (m) $('#progressTitle').textContent = `Creating clip ${m[1]} of ${m[2]}`;
    else if (state.steps[state.stepIndex]) $('#progressTitle').textContent = state.steps[state.stepIndex].label + '...';
}

function appendLog(text) {
    if (!text || !text.trim()) return;
    const log = $('#log');
    const atBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 40;
    const line = document.createElement('div');
    line.textContent = text;
    if (/\bERROR\b|Traceback|Error:/.test(text)) line.className = 'err';
    else if (/\bWARNING\b/.test(text)) line.className = 'warn';
    else if (/✅|COMPLETE/.test(text)) line.className = 'ok';
    log.appendChild(line);
    if (atBottom) log.scrollTop = log.scrollHeight;
}

function formatElapsed(ms) {
    const s = Math.floor(ms / 1000);
    const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
    return (h ? h + ':' + String(m).padStart(2, '0') : m) + ':' + String(sec).padStart(2, '0');
}

function setRunning(running) {
    state.running = running;
    $('#runBtn').disabled = running;
    show('cancelBtn', running);
    show('cancelBtn2', running);
    $('#navActivityDot').classList.toggle('show', running);
    $('#progressBar').classList.toggle('indeterminate', running);
    if (running) {
        state.startedAt = Date.now();
        clearInterval(state.timer);
        state.timer = setInterval(() => {
            const t = formatElapsed(Date.now() - state.startedAt);
            $('#elapsed').textContent = t;
            $('#runStatus').textContent = `Running · ${t}`;
        }, 1000);
    } else {
        clearInterval(state.timer);
    }
}

function finishJob(result) {
    setRunning(false);
    const ok = result === 'ok';
    $('#progressFill').style.width = ok ? '100%' : '0';
    if (ok) {
        advanceTo('done');
        $('#progressTitle').textContent = 'Finished';
        $('#runStatus').textContent = `Finished in ${formatElapsed(Date.now() - state.startedAt)}`;
        show('openFolderBtn', true);
        toast('Your video is ready', 'success');
    } else {
        const cur = state.steps[state.stepIndex];
        if (cur && cur.key !== 'done') { cur.failed = true; renderSteps(); }
        const cancelled = result === 'cancelled';
        $('#progressTitle').textContent = cancelled ? 'Cancelled' : 'Something went wrong';
        $('#runStatus').textContent = cancelled ? 'Cancelled' : 'Failed — see details';
        toast(cancelled ? 'Job cancelled' : 'The job failed. Check the details in Activity.', cancelled ? 'info' : 'error');
    }
}

function attachEvents() {
    if (state.eventSource) state.eventSource.close();
    const es = new EventSource('/events');
    state.eventSource = es;
    es.onmessage = e => {
        const line = e.data;
        if (line.startsWith('DONE')) {
            es.close();
            appendLog('— ' + line + ' —');
            finishJob(line.includes('cancelled') ? 'cancelled' : line.includes('exit=0') ? 'ok' : 'failed');
            return;
        }
        if (line.startsWith('ERROR')) { appendLog(line); return; }
        appendLog(line);
        handleProgressLine(line);
    };
    es.onerror = () => {
        es.close();
        if (state.running) finishJob('failed');
    };
}

async function startJob() {
    if (state.running || !validate()) return;
    const payload = buildPayload();
    state.steps = buildSteps(payload);
    state.stepIndex = 0;
    state.lastOutput = payload.output;
    state.lastMode = payload.mode;
    $('#log').innerHTML = '';
    $('#progressFill').style.width = '0';
    $('#elapsed').textContent = '0:00';
    $('#progressTitle').textContent = 'Preparing...';
    show('openFolderBtn', false);
    renderSteps();
    goto('activity');
    setRunning(true);
    try {
        const data = await api('/start', { method: 'POST', body: payload });
        if (data.status !== 'started') {
            appendLog('Could not start: ' + JSON.stringify(data));
            finishJob('failed');
            return;
        }
        attachEvents();
    } catch (err) {
        appendLog('ERROR: ' + err.message);
        finishJob('failed');
    }
}

async function cancelJob() {
    $('#runStatus').textContent = 'Cancelling...';
    const data = await api('/cancel', { method: 'POST', body: {} });
    if (data.status !== 'cancelling') toast(data.message || 'Could not cancel this job', 'error');
}

$('#runBtn').addEventListener('click', startJob);
$('#cancelBtn').addEventListener('click', cancelJob);
$('#cancelBtn2').addEventListener('click', cancelJob);
$('#openFolderBtn').addEventListener('click', () => api('/open-folder', { method: 'POST', body: { path: state.lastOutput || '', mode: state.lastMode } }));
$('#copyLog').addEventListener('click', () => {
    navigator.clipboard.writeText($('#log').innerText).then(() => toast('Details copied', 'success'));
});
$('#clearLog').addEventListener('click', () => { $('#log').innerHTML = ''; });

/* ---------------- Init ---------------- */
async function init() {
    await loadOptions();
    refreshUI();
    renderSteps();
    if (location.hash) goto(location.hash.slice(1));
    await Promise.all([loadKeys(), loadSystem()]);
    loadOllama();
    const job = await api('/job');
    if (job.running) {
        state.steps = buildSteps(job.params || {});
        state.stepIndex = 0;
        renderSteps();
        setRunning(true);
        attachEvents();
        goto('activity');
    }
}
init();
