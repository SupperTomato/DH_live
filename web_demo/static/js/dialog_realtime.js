// DH_live fast dialog: hands-free voice chat with streamed, lip-synced replies.
//
// Tap once to switch the microphone on. The face engine's voice detector (in the parent page's
// WebAssembly module) decides when someone talks; their speech streams to /asr, which answers
// with text when they stop. The text goes to /eb_stream, which answers with one JSON line per
// sentence ({text, audio, endpoint}). Each sentence plays as soon as the previous one ends, the
// face moves its lips to it, and then the page listens again.
//
// Page options (add to the address, for example ?silence=900):
//   silence=700   quiet time in ms that ends your turn (300 to 3000)
//   early=0       switch off early speech-to-text during short pauses
//   bargein=1     let you interrupt the avatar by talking (use headphones)
'use strict';

function readParam(name, fallback) {
    const places = [window.location];
    try { places.push(window.parent.location); } catch (e) { /* not same-origin */ }
    for (const place of places) {
        const value = new URLSearchParams(place.search).get(name);
        if (value !== null && value !== '') return value;
    }
    return fallback;
}

const CHUNK_MS = 64;                       // the recorder hands over 1024 samples at 16 kHz
const SILENCE_MS = Math.min(3000, Math.max(300, parseInt(readParam('silence', '700'), 10) || 700));
const PAUSE_MS = Math.min(320, SILENCE_MS - 192);
const EARLY_STT = readParam('early', '1') !== '0';
const BARGE_IN = readParam('bargein', '0') === '1';
const SPEECH_SCORE = 0.5;
const BARGE_SCORE = 0.7;
const BARGE_CHUNKS = 3;
const MIN_VOICED_CHUNKS = 3;               // shorter sounds (a click, a cough) are ignored
const MAX_TURN_MS = 30000;
const HISTORY_SEND = 12;
const HISTORY_KEEP = 40;
const MAX_BUBBLES = 60;

const server_url = new URL('/eb_stream', window.location.href).href;
const websocket_url = (window.location.protocol === 'https:' ? 'wss://' : 'ws://') +
    window.location.host + '/asr?samplerate=16000';

const toggleButton = document.getElementById('toggle-button');
const chatContainer = document.getElementById('chat-container');
const sendButton = document.getElementById('send-button');
const textInput = document.getElementById('text-input');
const voiceInputArea = document.getElementById('voice-input-area');
const voiceInputText = voiceInputArea.querySelector('span');

const STATUS = {
    idle: 'Tap to start talking',
    listening: 'Listening… (tap to pause)',
    recording: 'Hearing you…',
    thinking: 'Thinking…',
    speaking: BARGE_IN ? 'Speaking… (talk or tap to interrupt)' : 'Speaking… (tap to interrupt)',
};

let state = 'idle';            // idle | listening | recording | thinking | speaking
let isVoiceMode = true;
let micOn = false;
const recorder = new PCMAudioRecorder();

// speech-to-text socket
let ws = null;
const outbox = [];
let awaitingTranscript = false;
let pendingTranscript = '';

// the current turn
let recent = [];               // the last few quiet chunks, sent first so no syllable is lost
let voicedChunks = 0;
let silentMs = 0;
let turnMs = 0;
let paused = false;
let bargeRun = 0;
let vadPtr = 0;

// replies
const history = [];
let turn = 0;                  // grows with every reply; events from older replies are ignored
let replyAbort = null;
let replyText = '';
let replyDone = true;
let playCtx = null;
let playing = false;
let waitingForMouth = false;   // the next sentence waits for its mouth track
let currentSource = null;
const playQueue = [];

let userBubble = null;
let aiBubble = null;

// ---------------------------------------------------------------- user interface

function setState(next) {
    state = next;
    voiceInputText.textContent = STATUS[next];
    voiceInputArea.dataset.state = next;
}

function setSendIcon(name) {
    sendButton.dataset.mode = name;
    sendButton.querySelector('i').textContent = name;
}

function setVoiceMode() {
    isVoiceMode = true;
    toggleButton.querySelector('i').textContent = 'keyboard';
    textInput.style.display = 'none';
    sendButton.style.display = 'none';
    voiceInputArea.style.display = 'flex';
    if (!micOn && state === 'listening') setState('idle');
    voiceInputText.textContent = STATUS[state];
}

function setTextMode() {
    isVoiceMode = false;
    toggleButton.querySelector('i').textContent = 'mic';
    textInput.style.display = 'block';
    sendButton.style.display = 'block';
    voiceInputArea.style.display = 'none';
    if (micOn) {
        if (state === 'recording') wsSend('reset');
        stopMic();
        if (state === 'listening' || state === 'recording') setState('idle');
    }
    textInput.focus();
}

function addBubble(kind) {
    const message = document.createElement('div');
    message.className = 'message ' + kind;
    const content = document.createElement('div');
    content.className = 'message-content';
    message.appendChild(content);
    chatContainer.appendChild(message);
    while (chatContainer.children.length > MAX_BUBBLES) chatContainer.firstElementChild.remove();
    return content;
}

function scrollChat() {
    chatContainer.scrollTop = chatContainer.scrollHeight;
}

function showUserText(text, preview) {
    if (!userBubble || !userBubble.isConnected) userBubble = addBubble('user');
    userBubble.textContent = text;
    userBubble.classList.toggle('preview', preview);
    if (!preview) userBubble = null;
    scrollChat();
}

function dropUserPreview() {
    if (userBubble) {
        userBubble.parentElement.remove();
        userBubble = null;
    }
}

function showAiText(text) {
    if (!aiBubble || !aiBubble.isConnected) aiBubble = addBubble('ai');
    aiBubble.textContent = text;
    scrollChat();
}

function showNotice(text) {
    const bubble = addBubble('notice');
    bubble.textContent = text;
    scrollChat();
    setTimeout(() => bubble.parentElement && bubble.parentElement.remove(), 6000);
}

function voiceIndex() {
    const dropdown = window.parent.document.getElementById('voiceDropdown');
    const value = dropdown ? parseInt(dropdown.value, 10) : 0;
    return Number.isNaN(value) ? 0 : value;
}

function faceModule() {
    return window.parent && window.parent.Module;
}

// A tap counts as user permission to play, so restart the face video if the browser paused it.
function resumeFaceVideo() {
    try {
        if (window.parent && window.parent.dhResumeVideo) window.parent.dhResumeVideo();
    } catch (e) { /* not on the face page */ }
}

// ---------------------------------------------------------------- microphone and voice detection

async function startMic() {
    if (micOn) return true;
    if (!window.isSecureContext || !navigator.mediaDevices) {
        showNotice('The microphone only works on a secure page. Open the https:// address instead.');
        return false;
    }
    voiceInputText.textContent = 'Starting the microphone…';
    try {
        await recorder.connect(onMicChunk);
    } catch (e) {
        console.error('microphone', e);
        showNotice(e && e.name === 'NotAllowedError'
            ? 'Microphone access is blocked. Allow it for this site, then tap again.'
            : 'The microphone could not start. Check that one is connected, then tap again.');
        voiceInputText.textContent = STATUS[state];
        return false;
    }
    micOn = true;
    recent = [];
    bargeRun = 0;
    connectSocket();
    return true;
}

function stopMic() {
    micOn = false;
    recorder.stop();
    recent = [];
}

function remember(pcm) {
    recent.push(pcm);
    if (recent.length > 3) recent.shift();
}

// Highest speech probability over both 32 ms halves of a chunk (the detector takes 512 samples).
function speechScore(pcm) {
    const M = faceModule();
    if (!M || !M._getAudioVad) return 0;
    if (!vadPtr) vadPtr = M._malloc(1024);
    let best = 0;
    for (let offset = 0; offset + 512 <= pcm.length; offset += 512) {
        M.HEAPU8.set(new Uint8Array(pcm.buffer, pcm.byteOffset + offset * 2, 1024), vadPtr);
        const score = M._getAudioVad(vadPtr, 1024);
        if (score > best) best = score;
    }
    return best;
}

function onMicChunk(pcm) {
    if (!micOn) return;
    if (state === 'listening' || state === 'recording') {
        listen(pcm);
    } else if (BARGE_IN && (state === 'speaking' || (state === 'thinking' && !awaitingTranscript))) {
        watchForInterruption(pcm);
    }
}

function beginRecording(voiced) {
    setState('recording');
    voicedChunks = voiced;
    silentMs = 0;
    turnMs = recent.length * CHUNK_MS;
    paused = false;
    pendingTranscript = '';
    userBubble = null;
    wsSend('reset');
    for (const chunk of recent) wsSend(chunk.buffer);
    recent = [];
}

function listen(pcm) {
    const voiced = speechScore(pcm) > SPEECH_SCORE;
    if (state === 'listening') {
        if (!voiced) {
            remember(pcm);
            return;
        }
        beginRecording(0);
    }
    wsSend(pcm.buffer);
    turnMs += CHUNK_MS;
    if (voiced) {
        voicedChunks++;
        silentMs = 0;
        if (paused) {
            wsSend('resume');
            paused = false;
        }
    } else {
        silentMs += CHUNK_MS;
        if (EARLY_STT && !paused && silentMs >= PAUSE_MS && voicedChunks >= MIN_VOICED_CHUNKS) {
            wsSend('pause');
            paused = true;
        }
        if (silentMs >= SILENCE_MS) {
            endTurn();
            return;
        }
    }
    if (turnMs >= MAX_TURN_MS) endTurn();
}

function endTurn() {
    if (voicedChunks < MIN_VOICED_CHUNKS) {
        wsSend('reset');
        setState('listening');
        return;
    }
    wsSend('vad');
    awaitingTranscript = true;
    setState('thinking');
}

function watchForInterruption(pcm) {
    remember(pcm);
    bargeRun = speechScore(pcm) > BARGE_SCORE ? bargeRun + 1 : 0;
    if (bargeRun < BARGE_CHUNKS) return;
    bargeRun = 0;
    stopReply();
    beginRecording(BARGE_CHUNKS);
}

// ---------------------------------------------------------------- speech-to-text socket

function connectSocket() {
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) return;
    const socket = new WebSocket(websocket_url);
    socket.binaryType = 'arraybuffer';
    socket.onopen = () => {
        while (outbox.length && socket.readyState === WebSocket.OPEN) socket.send(outbox.shift());
    };
    socket.onmessage = onTranscript;
    socket.onerror = () => {};
    socket.onclose = () => {
        if (ws !== socket) return;
        ws = null;
        if (awaitingTranscript) {
            awaitingTranscript = false;
            dropUserPreview();
            showNotice('Lost the connection for a moment. Please say that again.');
            setState(micOn ? 'listening' : 'idle');
        } else if (state === 'recording') {
            setState('listening');
        }
    };
    ws = socket;
}

function wsSend(data) {
    if (ws && ws.readyState === WebSocket.OPEN && outbox.length === 0) {
        ws.send(data);
        return;
    }
    outbox.push(data);
    if (outbox.length > 600) outbox.splice(0, outbox.length - 600);
    connectSocket();
}

function onTranscript(event) {
    let data;
    try {
        data = JSON.parse(event.data);
    } catch (e) {
        return;
    }
    if (data.idx === -1) {
        if (!awaitingTranscript) return;
        awaitingTranscript = false;
        const text = pendingTranscript.trim();
        pendingTranscript = '';
        if (text) {
            sendTextMessage(text, true);
        } else {
            dropUserPreview();
            if (data.error) showNotice('Speech recognition did not answer. Please try again.');
            setState(micOn && isVoiceMode ? 'listening' : 'idle');
        }
        return;
    }
    if (!data.text) return;
    if (data.finished) {
        if (!awaitingTranscript) return;
        pendingTranscript = data.text;
        showUserText(data.text, false);
    } else if (state === 'recording' || awaitingTranscript) {
        showUserText(data.text, true);
    }
}

// ---------------------------------------------------------------- replies

function ensurePlayback() {
    if (!playCtx || playCtx.state === 'closed') {
        const Ctx = window.AudioContext || window.webkitAudioContext;
        playCtx = new Ctx({ latencyHint: 'interactive' });
    }
    if (playCtx.state === 'suspended') playCtx.resume().catch(() => {});
}

function trimHistory() {
    if (history.length > HISTORY_KEEP) history.splice(0, history.length - HISTORY_KEEP);
}

async function sendTextMessage(text, fromVoice) {
    text = (text || '').trim();
    if (!text) return;
    stopReply();
    if (!fromVoice) {
        dropUserPreview();
        showUserText(text, false);
    }
    const myTurn = ++turn;
    ensurePlayback();
    replyAbort = new AbortController();
    replyText = '';
    replyDone = false;
    aiBubble = null;
    setState('thinking');
    setSendIcon('stop');
    const body = {
        input_mode: 'text',
        prompt: text,
        voice_id: voiceIndex(),
        voice_speed: '',
        history: history.slice(-HISTORY_SEND),
    };
    history.push({ role: 'user', content: text });
    trimHistory();
    try {
        const response = await fetch(server_url, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
            signal: replyAbort.signal,
        });
        if (!response.ok) throw new Error('HTTP ' + response.status);
        await readReply(response.body, myTurn);
    } catch (error) {
        if (error.name !== 'AbortError' && myTurn === turn) {
            console.error('reply', error);
            showNotice('The reply did not come through. Please try again.');
        }
    } finally {
        if (myTurn === turn) {
            replyDone = true;
            pump();
        }
    }
}

async function readReply(stream, myTurn) {
    const reader = stream.getReader();
    const decoder = new TextDecoder();
    let pending = '';
    while (true) {
        const { done, value } = await reader.read();
        if (myTurn !== turn) {
            reader.cancel().catch(() => {});
            return;
        }
        if (done) break;
        pending += decoder.decode(value, { stream: true });
        let newline;
        while ((newline = pending.indexOf('\n')) >= 0) {
            const line = pending.slice(0, newline).trim();
            pending = pending.slice(newline + 1);
            if (line) handleReplyLine(line);
        }
    }
}

function handleReplyLine(line) {
    let data;
    try {
        data = JSON.parse(line);
    } catch (e) {
        return;
    }
    if (data.text || data.audio) {
        let wav = null;
        let buffer = null;
        let mouth = null;
        if (data.audio) {
            // "audio" is the 16 kHz copy the face engine reads; "audio_hq" (when sent) is the
            // same speech at the voice's own quality, which is what the visitor hears.
            wav = base64ToBytes(data.audio);
            const voice = data.audio_hq ? base64ToBytes(data.audio_hq) : null;
            buffer = (voice && wavToAudioBuffer(voice)) || wavToAudioBuffer(wav);
            const face = faceMouth();
            if (face && buffer) mouth = face.read(wav);
        }
        playQueue.push({ text: data.text || '', wav, buffer, mouth, track: undefined });
    }
    if (data.endpoint) replyDone = true;
    pump();
}

// Play queued sentences one after another; each sentence's text appears as it starts.
function pump() {
    if (playing || waitingForMouth) return;
    while (playQueue.length) {
        const item = playQueue[0];
        if (item.buffer && item.mouth && item.track === undefined) {
            // The face is still working out this sentence's mouth movement (a few milliseconds).
            waitingForMouth = true;
            const myTurn = turn;
            item.mouth
                .then((track) => { item.track = track || null; }, () => { item.track = null; })
                .then(() => {
                    if (myTurn !== turn) return;
                    waitingForMouth = false;
                    pump();
                });
            return;
        }
        playQueue.shift();
        if (item.text) {
            replyText += item.text;
            showAiText(replyText);
        }
        if (item.buffer) {
            startPlayback(item);
            return;
        }
    }
    if (replyDone && (state === 'thinking' || state === 'speaking') && !awaitingTranscript) finishReply();
}

function startPlayback(item) {
    playing = true;
    setState('speaking');
    const face = faceMouth();
    const source = playCtx.createBufferSource();
    source.buffer = item.buffer;
    source.connect(playCtx.destination);
    source.onended = () => {
        if (currentSource !== source) return;
        currentSource = null;
        playing = false;
        pump();
    };
    currentSource = source;
    // Start a moment from now so the face knows exactly when the first sound is heard.
    const startAt = playCtx.currentTime + 0.03;
    source.start(startAt);
    if (face && item.track) {
        face.play(item.track, speechClock(playCtx, startAt));
    } else if (face) {
        face.playLive(item.wav);
    } else {
        const M = faceModule();
        if (M && M._setAudioBuffer && item.wav) {
            const ptr = M._malloc(item.wav.byteLength);
            M.HEAPU8.set(item.wav, ptr);
            M._setAudioBuffer(ptr, item.wav.byteLength);
            M._free(ptr);
        }
    }
}

// Seconds of a sentence (started at startAt on ctx's clock) the visitor has heard so far, counting
// the delay of the sound card and speakers; null while the sound is not running.
function speechClock(ctx, startAt) {
    return () => {
        if (ctx.state !== 'running') return null;
        const elapsed = ctx.currentTime - startAt;
        let heard = elapsed - (ctx.outputLatency || ctx.baseLatency || 0);
        if (ctx.getOutputTimestamp) {
            const stamp = ctx.getOutputTimestamp();
            if (stamp && stamp.contextTime > 0 && stamp.performanceTime > 0) {
                heard = stamp.contextTime + (performance.now() - stamp.performanceTime) / 1000 - startAt;
            }
        }
        return Math.min(elapsed + 0.05, Math.max(elapsed - 0.5, heard));
    };
}

function faceMouth() {
    try {
        return window.parent.dhMouth || null;
    } catch (e) {
        return null;
    }
}

function finishReply() {
    if (replyText.trim()) history.push({ role: 'assistant', content: replyText.trim() });
    trimHistory();
    replyText = '';
    setSendIcon('send');
    recent = [];
    setState(micOn && isVoiceMode ? 'listening' : 'idle');
}

// Stop the current reply at once: network, queued sentences, sound and lip movement.
function stopReply() {
    turn++;
    if (replyAbort) {
        replyAbort.abort();
        replyAbort = null;
    }
    playQueue.length = 0;
    if (currentSource) {
        const source = currentSource;
        currentSource = null;
        try { source.stop(); } catch (e) { /* already stopped */ }
    }
    playing = false;
    waitingForMouth = false;
    const face = faceMouth();
    if (face) {
        face.stop();
    } else {
        try { faceModule()._clearAudio(); } catch (e) { /* face not ready */ }
    }
    if (replyText.trim()) {
        history.push({ role: 'assistant', content: replyText.trim() + ' …' });
        trimHistory();
    }
    replyText = '';
    replyDone = true;
    setSendIcon('send');
}

function base64ToBytes(base64) {
    const binary = atob(base64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    return bytes;
}

// The server sends 16-bit PCM WAV; building the AudioBuffer directly skips the async decoder.
function wavToAudioBuffer(bytes) {
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    let rate = 16000;
    let channels = 1;
    let pos = 12;
    while (pos + 8 <= bytes.byteLength) {
        const id = String.fromCharCode(bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]);
        const size = view.getUint32(pos + 4, true);
        if (id === 'fmt ') {
            channels = view.getUint16(pos + 10, true) || 1;
            rate = view.getUint32(pos + 12, true) || 16000;
        } else if (id === 'data') {
            const start = pos + 8;
            const frames = Math.floor(Math.min(size, bytes.byteLength - start) / (2 * channels));
            if (!frames) return null;
            const buffer = playCtx.createBuffer(1, frames, rate);
            const out = buffer.getChannelData(0);
            for (let i = 0; i < frames; i++) out[i] = view.getInt16(start + i * 2 * channels, true) / 32768;
            return buffer;
        }
        pos += 8 + size + (size & 1);
    }
    return null;
}

// ---------------------------------------------------------------- events

toggleButton.addEventListener('click', () => {
    if (isVoiceMode) setTextMode();
    else setVoiceMode();
});

voiceInputArea.addEventListener('keydown', (event) => {
    if ((event.key === 'Enter' || event.key === ' ') && !event.repeat) {
        event.preventDefault();
        voiceInputArea.click();
    }
});

voiceInputArea.addEventListener('click', async (event) => {
    event.preventDefault();
    ensurePlayback();
    resumeFaceVideo();
    if (state === 'idle') {
        if (await startMic()) setState('listening');
    } else if (state === 'listening' || state === 'recording') {
        if (state === 'recording') wsSend('reset');
        stopMic();
        setState('idle');
    } else {
        awaitingTranscript = false;
        stopReply();
        dropUserPreview();
        if (!micOn) await startMic();
        setState(micOn ? 'listening' : 'idle');
    }
});

function submitTyped() {
    const value = textInput.value.trim();
    if (!value) return;
    textInput.value = '';
    ensurePlayback();
    resumeFaceVideo();
    sendTextMessage(value, false);
}

sendButton.addEventListener('click', () => {
    if (sendButton.dataset.mode === 'stop') {
        stopReply();
        setState(micOn && isVoiceMode ? 'listening' : 'idle');
        return;
    }
    submitTyped();
});

textInput.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && !event.isComposing) {
        event.preventDefault();
        submitTyped();
    }
});

setVoiceMode();
setState('idle');
setSendIcon('send');
if (!window.isSecureContext) {
    voiceInputText.textContent = 'Open the https:// address to use the microphone';
}
