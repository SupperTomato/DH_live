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
//   hold=1500     quiet time in ms that ends your turn when you stop mid-sentence, after words such
//                 as "and", "the", "because" or "um" (the silence time to 4000; 0 switches it off)
//   early=0       switch off early speech-to-text during short pauses (and with it the hold)
//   bargein=1     let you interrupt the avatar by talking (use headphones)
//
// How a turn ends: after a short pause the server already transcribes what was said (the "early"
// text). Text that ends a sentence (".", "?" or "!") ends the turn as soon as it arrives; text that
// stops on a word people rarely finish on, or on a comma, waits for the longer hold time; anything
// else ends the turn after the normal silence time.
//
// Going on after a pause: if they talk again while the avatar is still preparing its answer (it is
// silent then), they had not finished. The answer is dropped, the recording carries on, and what
// they said before is sent together with the rest as one message. The sound just before speech
// starts is always sent first, also when they answer right as the avatar stops, so no first
// syllable is lost.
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
const HOLD_MS = (() => {
    const value = parseInt(readParam('hold', '1500'), 10);
    if (Number.isNaN(value)) return Math.max(SILENCE_MS, 1500);
    return value <= 0 ? SILENCE_MS : Math.min(4000, Math.max(SILENCE_MS, value));
})();
const EARLY_WAIT_MS = 600;                 // longest extra wait for the early text before the turn ends anyway
const EARLY_STT = readParam('early', '1') !== '0';
const BARGE_IN = readParam('bargein', '0') === '1';
const SPEECH_SCORE = 0.5;                  // a chunk this likely to be speech starts a turn...
const SPEECH_KEEP = 0.35;                  // ...and right after speech, this much still counts (Silero's own gap)
const SOFT_MAX_MS = 320;
const BARGE_SCORE = 0.7;
const BARGE_CHUNKS = 3;
const MIN_VOICED_CHUNKS = 3;               // shorter sounds (a click, a cough) are ignored
const PRE_ROLL = 5;                        // chunks kept from before speech starts and sent first (320 ms)
const MORE_KEEP = 47;                      // chunks kept while the avatar prepares its answer (3 s)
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
let recent = [];               // the last few chunks before speech, sent first so no syllable is lost
let carried = '';              // what they said before going on after a pause, sent with the rest
let moreRun = 0;               // speech chunks in a row while the avatar prepares its answer
let voicedChunks = 0;
let silentMs = 0;
let softMs = 0;                // soft sound since the last clear speech
let turnMs = 0;
let paused = false;
let pauseTag = 0;              // numbers each early speech-to-text request
let early = null;              // the early text for the current pause once it arrives: {text, failed}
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
let lastUserBubble = null;     // their last finished message on screen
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
        keepCarried();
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
    if (!preview) {
        lastUserBubble = userBubble;
        userBubble = null;
    }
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
    moreRun = 0;
}

function remember(pcm, keep = PRE_ROLL) {
    recent.push(pcm);
    while (recent.length > keep) recent.shift();
}

// Highest speech probability over both 32 ms halves of a chunk (the detector takes 512 samples of
// 16 kHz sound; its second number is the sample rate, and only 8000 would change how it reads).
function speechScore(pcm) {
    const M = faceModule();
    if (!M || !M._getAudioVad) return 0;
    if (!vadPtr) vadPtr = M._malloc(1024);
    let best = 0;
    for (let offset = 0; offset + 512 <= pcm.length; offset += 512) {
        M.HEAPU8.set(new Uint8Array(pcm.buffer, pcm.byteOffset + offset * 2, 1024), vadPtr);
        const score = M._getAudioVad(vadPtr, 16000);
        if (score > best) best = score;
    }
    return best;
}

function onMicChunk(pcm) {
    if (!micOn) return;
    if (state === 'listening' || state === 'recording') {
        listen(pcm);
    } else if (state === 'thinking') {
        watchForMore(pcm);
    } else if (BARGE_IN && state === 'speaking') {
        watchForInterruption(pcm);
    } else {
        remember(pcm);      // for an answer that starts right as the avatar stops
    }
}

// Start recording a turn. Speech-to-text first hears the last `keep` chunks from before it: the
// usual 320 ms, or everything kept while the avatar prepared its answer when they went on.
function beginRecording(voiced, keep = PRE_ROLL) {
    const before = recent.slice(-keep);
    recent = [];
    setState('recording');
    moreRun = 0;
    voicedChunks = voiced;
    silentMs = 0;
    softMs = 0;
    turnMs = before.length * CHUNK_MS;
    paused = false;
    early = null;
    pendingTranscript = '';
    userBubble = null;
    wsSend('reset');
    for (const chunk of before) wsSend(chunk.buffer);
}

function listen(pcm) {
    const score = speechScore(pcm);
    if (state === 'listening') {
        if (score <= SPEECH_SCORE) {
            remember(pcm);
            return;
        }
        beginRecording(0);
    }
    wsSend(pcm.buffer);
    turnMs += CHUNK_MS;
    if (score > SPEECH_SCORE) {
        voicedChunks++;
        silentMs = 0;
        softMs = 0;
        if (paused) {
            wsSend('resume');
            paused = false;
            early = null;
        }
    } else if (score > SPEECH_KEEP && silentMs === 0 && softMs < SOFT_MAX_MS) {
        // A soft sound right after speech (a quiet word ending, a trailing "s") still counts as
        // talking, so the quiet time starts when the words really stop. As in the Silero voice
        // detector, soft sounds never stop a quiet spell that has begun, and here they hold a turn
        // open for a third of a second at most, so steady background noise cannot keep it going.
        softMs += CHUNK_MS;
    } else {
        silentMs += CHUNK_MS;
        if (EARLY_STT && !paused && silentMs >= PAUSE_MS && voicedChunks >= MIN_VOICED_CHUNKS) {
            pauseTag++;
            early = null;
            wsSend('pause ' + pauseTag);
            paused = true;
        }
        if (turnIsOver()) {
            endTurn();
            return;
        }
    }
    if (turnMs >= MAX_TURN_MS) endTurn();
}

// Whether the quiet so far ends the turn, judged by the early text of this pause when there is one.
function turnIsOver() {
    if (silentMs < PAUSE_MS) return false;
    if (!paused) return silentMs >= SILENCE_MS;            // no early text asked for
    if (!early) return silentMs >= SILENCE_MS + EARLY_WAIT_MS;   // the early text is on its way
    if (early.failed) return silentMs >= SILENCE_MS;
    const sense = turnSense(early.text);
    if (sense === 'done') return true;
    return silentMs >= (sense === 'more' ? HOLD_MS : SILENCE_MS);
}

// Words people rarely stop on for good: after them they are thinking, or about to go on.
const GOING_ON = new Set(('and but or because cause cos if unless whether although until than as ' +
    'the a an my your our their its every some ' +
    'to of for with from into onto at about like ' +
    "um umm uh uhh uhm er erm hmm mm i'm i'll i've i'd it's there's we're you're they're just very").split(' '));
const SO_DONE = new Set(['think', 'hope', 'guess', 'believe', 'suppose', 'said', 'say', 'told', 'do', 'did',
    'does', 'if', 'even', 'not', 'is', "isn't", 'be']);
const SUBJECTS = new Set(['i', 'he', 'she', 'we', 'they']);
// ...unless the word before makes it the end of a question or comparison ("can I", "than she")
const SUBJECT_DONE = new Set(['do', 'did', 'does', 'am', 'is', 'are', 'was', 'were', 'can', 'could', 'will',
    'would', 'should', 'shall', 'may', 'might', 'must', 'have', 'has', 'had', 'than', 'as', 'me']);
const GOING_ON_CJK = ['然后', '然後', '就是', '那个', '那個', '这个', '這個', '因为', '因為', '所以', '但是', '而且',
    '还有', '還有', '如果', '同埋', '跟住', '但係', '呃'];
const SENTENCE_END = '.!?。！？';
const GOES_ON_MARK = ',;:-–—…，、；：';
const CLOSING = '"\'”’)]）】」』';

// 'done' when the text ends a sentence, 'more' when it stops mid-sentence, otherwise 'unsure'.
// (Speech-to-text writes no full stop on speech cut off mid-sentence, and usually one or a
// question mark on finished sentences; questions get theirs reliably.)
function turnSense(text) {
    let t = (text || '').trim();
    while (t && CLOSING.includes(t[t.length - 1])) t = t.slice(0, -1).trimEnd();
    if (!t) return 'unsure';
    if (t.endsWith('...') || t.endsWith('..')) return 'more';
    const mark = t[t.length - 1];
    if (SENTENCE_END.includes(mark)) return 'done';
    if (GOES_ON_MARK.includes(mark)) return 'more';
    for (const cue of GOING_ON_CJK) if (t.endsWith(cue)) return 'more';
    if (t.endsWith('嗯') && t.length > 1) return 'more';   // alone it means "yes"
    const words = t.toLowerCase().replace(/[’‘]/g, "'").match(/[\p{L}\p{N}']+/gu) || [];
    const last = words[words.length - 1] || '';
    const before = words[words.length - 2] || '';
    let goesOn = GOING_ON.has(last);
    if (last === 'so') goesOn = !SO_DONE.has(before);
    else if (last === 'then') goesOn = before === 'and' || before === 'but' || before === 'so';
    else if (last === 'mean') goesOn = before === 'i';
    else if (SUBJECTS.has(last)) goesOn = !SUBJECT_DONE.has(before);
    return goesOn ? 'more' : 'unsure';
}

function endTurn() {
    moreRun = 0;
    if (voicedChunks < MIN_VOICED_CHUNKS) {
        wsSend('reset');
        if (carried) sendTextMessage('', true);
        else setState('listening');
        return;
    }
    wsSend('vad');
    awaitingTranscript = true;
    setState('thinking');
}

// While the avatar prepares its answer it is silent, so speech now means they had not finished.
// Once they have clearly gone on (a few speech chunks in a row), the answer is dropped and the
// recording carries on. While their text is still on its way this waits for it (see onTranscript).
function watchForMore(pcm) {
    remember(pcm, MORE_KEEP);
    if (moreRun < MIN_VOICED_CHUNKS) moreRun = speechScore(pcm) > SPEECH_SCORE ? moreRun + 1 : 0;
    if (moreRun < MIN_VOICED_CHUNKS || awaitingTranscript || replyText) return;
    const last = history[history.length - 1];
    if (last && last.role === 'user') {
        history.pop();
        carried = joinSpeech(carried, last.content);
    }
    stopReply();
    goOnRecording();
}

// Record what they add; their earlier words stay on screen as the start of the same message.
function goOnRecording() {
    beginRecording(MIN_VOICED_CHUNKS, MORE_KEEP);
    if (!carried) return;
    if (lastUserBubble && lastUserBubble.isConnected) userBubble = lastUserBubble;
    showUserText(carried, true);
}

// Two pieces of speech-to-text as one: with a space, except between Chinese, Japanese or Korean.
function joinSpeech(a, b) {
    a = (a || '').trim();
    b = (b || '').trim();
    if (!a || !b) return a || b;
    const cjk = /[　-鿿가-힯＀-￯]/;
    return cjk.test(a[a.length - 1]) || cjk.test(b[0]) ? a + b : a + ' ' + b;
}

// What they have said in this message so far, with the words from before a pause.
function heard(text) {
    return joinSpeech(carried, text);
}

// When the microphone stops while they were going on, what they said before is still answered.
function keepCarried() {
    if (carried) sendTextMessage('', true);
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
            showNotice('Lost the connection for a moment. Please say that again.');
            if (carried) {
                sendTextMessage('', true);
            } else {
                dropUserPreview();
                setState(micOn ? 'listening' : 'idle');
            }
        } else if (state === 'recording') {
            setState('listening');
            keepCarried();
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
        if (data.error && !text) showNotice('Speech recognition did not answer. Please try again.');
        if (moreRun >= MIN_VOICED_CHUNKS && state === 'thinking' && micOn) {
            // They went on talking before this text came back: keep it and record the rest.
            dropUserPreview();
            carried = joinSpeech(carried, text);
            goOnRecording();
        } else if (text || carried) {
            sendTextMessage(text, true);
        } else {
            dropUserPreview();
            setState(micOn && isVoiceMode ? 'listening' : 'idle');
        }
        return;
    }
    if (data.early !== undefined && data.early !== null) {
        // The early text of a pause (empty when nothing was heard). Only the current pause counts:
        // if they went on talking, a newer pause will ask again.
        if (state !== 'recording' || !paused || String(data.early) !== String(pauseTag)) {
            if (data.text && awaitingTranscript) showUserText(heard(data.text), true);
            return;
        }
        early = { text: data.text || '', failed: !!data.failed };
        if (early.text) showUserText(heard(early.text), true);
        if (turnIsOver()) endTurn();
        return;
    }
    if (!data.text) return;
    if (data.finished) {
        if (!awaitingTranscript) return;
        pendingTranscript = data.text;
        showUserText(heard(data.text), false);
    } else if (state === 'recording' || awaitingTranscript) {
        showUserText(heard(data.text), true);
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
    text = joinSpeech(carried, text);
    carried = '';
    if (!text) return;
    stopReply();
    if (!fromVoice) {
        dropUserPreview();
        showUserText(text, false);
    } else if (userBubble) {
        showUserText(text, false);      // their earlier words, still shown as unfinished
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
        keepCarried();
    } else {
        awaitingTranscript = false;
        stopReply();
        if (carried) {
            // The tap also stops what they were adding; their earlier words stay, unanswered.
            if (!userBubble && lastUserBubble && lastUserBubble.isConnected) userBubble = lastUserBubble;
            history.push({ role: 'user', content: carried });
            trimHistory();
            showUserText(carried, false);
            carried = '';
        } else {
            dropUserPreview();
        }
        recent = [];
        moreRun = 0;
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
