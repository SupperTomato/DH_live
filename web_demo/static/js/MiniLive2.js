// ==================== Main settings ====================
let CONFIG = {
    showFPS: false,              // show speed figures (or add ?fps=1 to the page address)
    chromaKeyEnabled: true,      // remove the green screen behind the character
    backgroundVideoSrc: "background/bg.mp4",  // background video (used with green-screen removal)
    videoSrc: "assets/01.mp4",                // default character video
    dataSrc: "assets/combined_data.json.gz",   // default character data
    // green-screen removal
    chromaKey: {
        // 'unmix': made for the pure green (0, 255, 0) that the character prep tool lays the
        // person over. It works out how much of each edge pixel is person and how much is green,
        // and takes the green away, so hair and edges keep their own colour with no green rim.
        // 'classic': the original colour-distance removal (also ?key=classic).
        style: 'unmix',
        screenGreen: 0.92,    // unmix: how far green stands out above red and blue on the screen itself
        edgeLow: 0.05,        // unmix: pixels with less person than this are fully see-through
        edgeHigh: 0.95,       // unmix: pixels with more person than this are fully solid
        // Where the video cuts the person off at its left or right side (wide shoulders, a long
        // robe), fade them out over this share of the video's width instead of showing a hard
        // straight edge in the middle of the room. 0 = off (also ?sidefade=0 to 0.2).
        sideFade: 0.05,
        keyColor: { r: 0.0, g: 1.0, b: 0.0 },  // classic: colour to remove (green)
        similarity: 0.4,      // classic: smaller values remove less
        smoothness: 0.1,      // classic: larger values give softer edges
        spill: 0.5            // classic: reduces green fringes on the character
    }
};
// ==================================================
// Page options:
//   ?fps=1   show speed figures on the video
//   ?rvfc=0  time frames with the page timer instead of the video's own frame callbacks
//   ?gpu=0   use the original frame path (a full CPU copy of every video frame)
//   ?onepass=0  make the face engine's two input pictures in separate steps, as before
//   ?key=classic  use the original green-screen removal
//   ?bgblur=3  how soft the room behind the character looks (0 = sharp, up to 12)
//   ?sidefade=0.05  soften a person cut off by the video's left or right side (0 = hard edge)
//   ?paste=box  paste the face engine's whole picture over the face, as before (see "Face paste")
const PAGE_PARAMS = new URLSearchParams(window.location.search);
if (PAGE_PARAMS.get('fps') === '1') CONFIG.showFPS = true;
if (PAGE_PARAMS.get('key') === 'classic') CONFIG.chromaKey.style = 'classic';
if (PAGE_PARAMS.has('sidefade')) CONFIG.chromaKey.sideFade = pageNumber('sidefade', CONFIG.chromaKey.sideFade, 0, 0.2);
const ALLOW_GPU_PATH = PAGE_PARAMS.get('gpu') !== '0';
const ALLOW_FACE_PASS = PAGE_PARAMS.get('onepass') !== '0';
const ALLOW_RVFC = PAGE_PARAMS.get('rvfc') !== '0' &&
    typeof HTMLVideoElement !== 'undefined' &&
    'requestVideoFrameCallback' in HTMLVideoElement.prototype;

const model_size = 184;
let frameTimes = [];
const VIDEO_FPS = 25;
const FRAME_INTERVAL = 1000 / VIDEO_FPS;
const MODULO_N = 16;
const THRESHOLD = 128;

let chromaKeyCanvas = null;
let chromaKeyGl = null;
let chromaKeyProgram = null;
let chromaKeyUniforms = null;
let chromaKeyTextures = { foreground: null };

let frameIndexCanvas = null;
let frameIndexCtx = null;

// frame loop bookkeeping
let loopGeneration = 0;      // every (re)start of the frame loop gets a new number; older loops stop
let frameCallbackVideo = null;
let frameCallbackHandle = 0;
let rvfcBroken = false;      // video frame callbacks did not work well here; use the timer instead
let gpuPathBroken = false;   // the GPU path kept failing; use the original CPU copy path
let fastErrors = 0;
window.dhStats = { mode: 'starting', fps: 0, workMs: 0, frames: 0, errors: 0, waits: null, pasteMs: 0, pasted: null };

// ==================== Mouth movement ====================
// The face engine turns speech into six mouth-shape numbers, one set per 40 ms step, but only
// when it is called exactly once per step. On a slow or busy device the mouth then falls behind
// the voice, and the raw numbers open the mouth very little and jump from step to step. So each
// sentence's mouth track is worked out in full before it plays (a few milliseconds), smoothed,
// made livelier, and shown in step with the sound the visitor actually hears.
// Page options:
//   ?mouth=engine     the original behaviour: one engine step per drawn frame
//   ?mouthgain=1.25   how much livelier the lips move than the engine's own numbers (0.5 to 2.5)
//   ?mouthjaw=1.6     the same for how far the jaw opens (0.5 to 3)
//   ?mouthsmooth=0.1  smoothing between steps (0 to 0.33)
//   ?mouthlead=0      extra milliseconds to show the mouth before the sound (-300 to 300)
//   ?mouthguard=0     switch off the soft limits on lip pressing and very wide openings
function pageNumber(name, fallback, min, max) {
    const raw = PAGE_PARAMS.get(name);
    const value = raw === null || raw.trim() === '' ? NaN : Number(raw);
    return Number.isFinite(value) ? Math.min(max, Math.max(min, value)) : fallback;
}
const MOUTH_FROM_ENGINE = PAGE_PARAMS.get('mouth') === 'engine';
const MOUTH_GAIN = pageNumber('mouthgain', 1.25, 0.5, 2.5);
const MOUTH_JAW = pageNumber('mouthjaw', 1.6, 0.5, 3);
// The engine's steps barely jitter (almost all of their movement is below 6 Hz), so a light touch
// is enough; heavier smoothing flattens the quick lip moves of normal speech.
const MOUTH_SMOOTH = pageNumber('mouthsmooth', 0.1, 0, 0.33);
// On real speech the engine already moves the mouth 20 to 30 ms before the sound, as people do,
// and each frame is timed for the moment it is on screen (see placeMouth), so no extra lead.
const MOUTH_LEAD = pageNumber('mouthlead', 0, -300, 300) / 1000;
const MOUTH_GUARD = PAGE_PARAMS.get('mouthguard') !== '0';
const MOUTH_STEP = 0.04;            // seconds per engine step
const MOUTH_STEP_SAMPLES = 640;     // one step of 16 kHz sound
// Silence added before and after each sentence. The engine's memory is wiped before every
// sentence (see resetMouthMemory) and the lead-in lets it settle from there the same way each
// time. It costs 25 extra engine steps (about 4 ms) per sentence.
const MOUTH_PAD_BEFORE = 25;
const MOUTH_PAD_AFTER = 5;
const MOUTH_JAW_RANGE = [-10, 34];  // past this the jaw shape breaks up (purple lips, odd teeth)
// How open the lips are, from the six numbers (the gap measure of the original demo_mini.py):
// lower is more open. The resting shape below scores about 8.5.
const MOUTH_GAP = [-0.462745, -0.494118, -1.584314, -0.690196, 0.313725, 0.596078];
// Soft limits, measured on rendered faces: pressing more than about 3 past rest thins and curls
// the lips (the engine does this after every sentence and in pauses), and opening past about -30
// looks like a yawn. Inside the limits nothing changes; past them the shape eases toward rest
// and never goes beyond 6 more pressed or 40 more open than rest.
const MOUTH_PRESS_SOFT = 2.5, MOUTH_PRESS_MAX = 6;
const MOUTH_OPEN_SOFT = 36.5, MOUTH_OPEN_MAX = 48.5;
const MOUTH_EASE = 0.09;            // seconds to ease into and out of a sentence
// The closed mouth between sentences: what the engine itself settles on after real speech. (Its
// own answer to silence depends on the last open shape its lip guard remembers, so a fixed shape
// is steadier.)
const MOUTH_REST = [-0.17, 0.28, -5.96, -2.17, -1.73, -3.13];
const MOUTH_REST_GAP = MOUTH_REST.reduce((sum, value, i) => sum + value * MOUTH_GAP[i], 0);

const mouthOut = new Float32Array(12);    // the shape this frame is drawn with (only 0-5 are used)
mouthOut.set(MOUTH_REST);
const mouthTarget = new Float32Array(6);
let mouthTrack = null;     // { frames: Float32Array(count * 6), count } for the sentence playing
let mouthClock = null;      // returns the seconds of that sentence heard so far, or null
let mouthFrom = null;       // shape to ease away from after a sentence starts or stops
let mouthFromAt = 0;
let mouthLive = false;      // fallback: the engine follows the sound one step per drawn frame
let mouthBusy = false;      // a track is being read, so the engine's sound state is in use
let mouthBroken = false;    // reading tracks failed here; use the fallback from now on
let mouthQueue = Promise.resolve();
let mouthGeneration = 0;    // grows on stop(); reads asked for before it are dropped
let mouthShowAt = 0;        // when the frame being made is expected on screen (performance.now() ms)
let mouthResetWorks = null; // whether the last memory reset worked (null: not tried yet)

// Give the page a turn between slices of work (timers are slowed down in background tabs).
const mouthYield = (() => {
    if (typeof MessageChannel === 'undefined') return () => new Promise((resolve) => setTimeout(resolve, 0));
    const channel = new MessageChannel();
    const waiting = [];
    channel.port1.onmessage = () => {
        const resolve = waiting.shift();
        if (resolve) resolve();
    };
    return () => new Promise((resolve) => {
        waiting.push(resolve);
        channel.port2.postMessage(0);
    });
})();

// Where the sound sits in a WAV file, or null when it is not one.
function wavInfo(bytes) {
    if (!bytes || bytes.byteLength < 12) return null;
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    if (view.getUint32(0) !== 0x52494646 || view.getUint32(8) !== 0x57415645) return null;
    const info = { format: 0, channels: 1, rate: 16000, bits: 16, start: 0, length: 0 };
    let pos = 12;
    while (pos + 8 <= bytes.byteLength) {
        const id = view.getUint32(pos);
        const size = view.getUint32(pos + 4, true);
        if (id === 0x666d7420 && pos + 24 <= bytes.byteLength) {
            info.format = view.getUint16(pos + 8, true);
            info.channels = view.getUint16(pos + 10, true) || 1;
            info.rate = view.getUint32(pos + 12, true) || 16000;
            info.bits = view.getUint16(pos + 22, true) || 16;
            // "Extensible" files name the real format further on.
            if (info.format === 0xfffe && size >= 26 && pos + 34 <= bytes.byteLength) {
                info.format = view.getUint16(pos + 32, true);
            }
        } else if (id === 0x64617461) {
            info.start = pos + 8;
            info.length = Math.max(0, Math.min(size, bytes.byteLength - info.start));
            return info;
        }
        pos += 8 + size + (size & 1);
    }
    return null;
}

// A WAV file's sound as 16 kHz mono 16-bit samples, the only kind the engine understands (it reads
// plain samples and would take a file's header for sound), or null when it cannot be read.
// The server sends 16 kHz already; anything else is mixed down and resampled here.
function soundSamples(wav) {
    const info = wavInfo(wav);
    if (!info || !info.length) return null;
    const { format, channels, rate, bits } = info;
    const pcm = format === 1 && (bits === 8 || bits === 16 || bits === 24 || bits === 32);
    if (!pcm && !(format === 3 && bits === 32)) return null;
    const size = bits / 8;
    const count = Math.floor(info.length / (size * channels));
    if (!count || rate < 4000 || rate > 384000) return null;
    const view = new DataView(wav.buffer, wav.byteOffset + info.start, count * size * channels);
    if (pcm && bits === 16 && channels === 1 && rate === 16000) {
        const out = new Int16Array(count);
        for (let i = 0; i < count; i++) out[i] = view.getInt16(2 * i, true);
        return out;
    }
    const mono = new Float32Array(count);
    for (let i = 0; i < count; i++) {
        let sum = 0;
        for (let c = 0; c < channels; c++) {
            const at = (i * channels + c) * size;
            sum += !pcm ? view.getFloat32(at, true)
                : bits === 16 ? view.getInt16(at, true) / 32768
                : bits === 8 ? (view.getUint8(at) - 128) / 128
                : bits === 24 ? ((view.getInt8(at + 2) << 16) | (view.getUint8(at + 1) << 8) | view.getUint8(at)) / 8388608
                : view.getInt32(at, true) / 2147483648;
        }
        mono[i] = sum / channels;
    }
    return resampleTo16k(mono, rate);
}

// Windowed-sinc resampling, shaped like the server's (soxr): everything up to about 7.3 kHz is kept
// and the rest is cut off before 8 kHz, so nothing folds back into the speech the engine hears.
// The engine does use the top of that range: cutting it from 7.4 kHz moves the mouth by up to 5.
function resampleTo16k(x, rate) {
    const n = Math.floor(x.length * 16000 / rate);
    const out = new Int16Array(n);
    const toInt = (v) => Math.max(-32768, Math.min(32767, Math.round(v * 32768)));
    if (rate === 16000) {
        for (let i = 0; i < n; i++) out[i] = toInt(x[i]);
        return out;
    }
    // Output sample i sits at source position i * down / up; its fraction repeats every `up`
    // samples, so the filter for each fraction is worked out once.
    let g = rate;
    for (let b = 16000; b;) [g, b] = [b, g % b];
    const up = 16000 / g;
    const down = rate / g;
    const cut = 0.48 * Math.min(1, up / down);    // half-strength point, in cycles per source sample
    const half = Math.ceil(16 / cut);             // 32 zero crossings each side
    const taps = 2 * half;
    const table = new Float32Array(up * taps);
    for (let p = 0; p < up; p++) {
        let sum = 0;
        for (let k = 0; k < taps; k++) {
            const t = k - half + 1 - p / up;
            const sinc = t === 0 ? 2 * cut : Math.sin(2 * Math.PI * cut * t) / (Math.PI * t);
            const w = Math.abs(t) < half ? sinc * (0.5 + 0.5 * Math.cos(Math.PI * t / half)) : 0;
            table[p * taps + k] = w;
            sum += w;
        }
        for (let k = 0; k < taps; k++) table[p * taps + k] /= sum;
    }
    for (let i = 0; i < n; i++) {
        const pos = i * down;
        const first = Math.floor(pos / up) - half + 1;
        const row = (pos % up) * taps;
        const from = Math.max(0, -first);
        const to = Math.min(taps, x.length - first);
        let sum = 0;
        for (let k = from; k < to; k++) sum += x[first + k] * table[row + k];
        out[i] = toInt(sum);
    }
    return out;
}

// The sound the engine reads for one sentence: the speech with silence before and after, so the
// mouth starts from and returns to the engine's closed shape.
function mouthSound(wav) {
    const samples = soundSamples(wav);
    if (!samples || !samples.length) return null;
    const before = MOUTH_PAD_BEFORE * MOUTH_STEP_SAMPLES;
    const out = new Int16Array(before + samples.length + MOUTH_PAD_AFTER * MOUTH_STEP_SAMPLES);
    out.set(samples, before);
    return { bytes: new Uint8Array(out.buffer), steps: Math.ceil(out.length / MOUTH_STEP_SAMPLES), skip: MOUTH_PAD_BEFORE };
}

// The engine remembers the last sentence, and clearing its sound does not reset that: its two
// speech layers carry on. Left alone, the sentence before changes how the next one starts (its
// first second) by up to 12 on the engine's scale, even after a long silence. Zeroing that memory
// gives exactly what a freshly loaded engine gives (checked bit for bit). (Its lip guard, which
// averages every closed shape with the last open one, has a memory too, but the engine empties
// that with the sound and sets it afresh with the next sound, so in this build it is already gone
// here; it is cleared as well in case another build keeps it.) This is only done when the memory
// is laid out as in this engine build; otherwise it is left alone, as before.
const ENGINE_AT = 2440656;          // where the engine keeps its main object
const GUARD_SHAPE_AT = 2440660;     // where its lip guard keeps the last open shape (12 numbers)
function resetMouthMemory() {
    try {
        const buffer = Module.HEAPU8.buffer;
        const u32 = new Uint32Array(buffer);
        const i32 = new Int32Array(buffer);
        const words = u32.length;
        const engine = u32[ENGINE_AT >> 2];
        if (!engine || engine & 3 || (engine >> 2) + 5 > words) return false;
        const model = u32[(engine + 16) >> 2];
        if (!model || model & 3 || (model >> 2) + 47 > words) return false;
        const layers = [];
        for (const at of [100, 144]) {
            // A layer's memory: 2 x 192 numbers, described by an ncnn::Mat (data, refcount,
            // elemsize, elempack, allocator, dims, w, h, d, c, cstep).
            const m = (model + at) >> 2;
            if (i32[m + 2] !== 4 || i32[m + 3] !== 1 || i32[m + 5] !== 3 || i32[m + 6] !== 192
                || i32[m + 7] !== 1 || i32[m + 9] !== 2 || i32[m + 10] !== 192) return false;
            const data = u32[m];
            if (!data || data & 3 || (data >> 2) + 384 > words) return false;
            layers.push(data >> 2);
        }
        const f32 = new Float32Array(buffer);
        for (const at of layers) f32.fill(0, at, at + 384);
        const begin = u32[GUARD_SHAPE_AT >> 2];
        const end = u32[(GUARD_SHAPE_AT >> 2) + 1];
        if (begin && end - begin === 48 && !(begin & 3) && (begin >> 2) + 12 <= words) {
            f32.fill(0, begin >> 2, (begin >> 2) + 12);
        }
        return true;
    } catch (e) {
        return false;
    }
}

function setEngineSound(bytes) {
    const ptr = Module._malloc(bytes.byteLength);
    Module.HEAPU8.set(bytes, ptr);
    Module._setAudioBuffer(ptr, bytes.byteLength);
    Module._free(ptr);
}

function engineStep() {
    Module._updateBlendShape(bsPtr, 12 * 4);
    return new Float32Array(Module.HEAPU8.buffer, bsPtr, 6);
}

function shapeMouthValue(value, i, rest) {
    const shaped = rest[i] + (i === 2 ? MOUTH_JAW : MOUTH_GAIN) * (value - rest[i]);
    return i === 2 ? Math.min(MOUTH_JAW_RANGE[1], Math.max(MOUTH_JAW_RANGE[0], shaped)) : shaped;
}

// Unchanged up to `soft`, then bends smoothly and never passes `max`.
function softLimit(d, soft, max) {
    return d <= soft ? d : soft + (max - soft) * Math.tanh((d - soft) / (max - soft));
}

// Keep a shape inside the soft limits (see MOUTH_PRESS_SOFT). The whole difference from rest
// shrinks by one factor, so the lips keep their shape and only press or open less.
function guardMouth(target) {
    let gap = 0;
    for (let i = 0; i < 6; i++) gap += target[i] * MOUTH_GAP[i];
    const d = gap - MOUTH_REST_GAP;
    const limited = d > 0 ? softLimit(d, MOUTH_PRESS_SOFT, MOUTH_PRESS_MAX)
        : -softLimit(-d, MOUTH_OPEN_SOFT, MOUTH_OPEN_MAX);
    if (limited === d) return;
    const s = limited / d;
    for (let i = 0; i < 6; i++) target[i] = MOUTH_REST[i] + (target[i] - MOUTH_REST[i]) * s;
}

// Smooth each step with its neighbours (no delay), then make the movement livelier.
function shapeMouthTrack(raw, count) {
    const rest = MOUTH_REST;
    const w = MOUTH_SMOOTH;
    const frames = new Float32Array(count * 6);
    for (let k = 0; k < count; k++) {
        const a = Math.max(0, k - 1) * 6;
        const b = k * 6;
        const c = Math.min(count - 1, k + 1) * 6;
        for (let i = 0; i < 6; i++) {
            frames[b + i] = shapeMouthValue(w * raw[a + i] + (1 - 2 * w) * raw[b + i] + w * raw[c + i], i, rest);
        }
    }
    return { frames, count };
}

async function readMouthTrack(wav, generation) {
    const sound = mouthSound(wav);
    if (!sound || sound.steps <= sound.skip) return null;
    mouthBusy = true;
    try {
        Module._clearAudio();
        mouthResetWorks = resetMouthMemory();
        setEngineSound(sound.bytes);
        const raw = new Float32Array(sound.steps * 6);
        for (let k = 0; k < sound.steps; k++) {
            if (k && k % 50 === 0) {
                await mouthYield();
                if (generation !== mouthGeneration) return null;
            }
            raw.set(engineStep(), k * 6);
        }
        Module._clearAudio();
        return shapeMouthTrack(raw.subarray(sound.skip * 6), sound.steps - sound.skip);
    } finally {
        mouthBusy = false;
    }
}

// Work out a sentence's mouth track (16 kHz WAV bytes in, a promise of a track or null out).
function mouthRead(wav) {
    if (mouthBroken || typeof Module === 'undefined' || !Module._updateBlendShape || !bsPtr) {
        return Promise.resolve(null);
    }
    const generation = mouthGeneration;
    const job = mouthQueue
        .then(() => (generation === mouthGeneration ? readMouthTrack(wav, generation) : null))
        .catch((error) => {
            mouthBusy = false;
            mouthBroken = true;
            console.warn('Could not work out the mouth track; following the sound step by step instead.', error);
            return null;
        });
    mouthQueue = job;
    return job;
}

function freezeMouth() {
    mouthFrom = Float32Array.from(mouthOut.subarray(0, 6));
    mouthFromAt = performance.now();
}

// Show a track; clock() returns the seconds of the sentence heard so far (or null).
function mouthPlay(track, clock) {
    freezeMouth();
    mouthLive = false;
    mouthTrack = track && track.count ? track : null;
    mouthClock = typeof clock === 'function' ? clock : null;
}

// Fallback: hand the sound to the engine and let it follow one step per drawn frame, as before.
function mouthPlayLive(wav) {
    freezeMouth();
    mouthTrack = null;
    mouthClock = null;
    if (typeof Module === 'undefined' || !Module._setAudioBuffer || !wav) return;
    const sound = mouthSound(wav);
    if (!sound) return;
    mouthLive = true;
    if (mouthBusy) return;
    Module._clearAudio();
    mouthResetWorks = resetMouthMemory();
    setEngineSound(sound.bytes);
    // Go through the silent lead-in now, so the mouth starts with the sound.
    for (let k = 0; k < sound.skip; k++) engineStep();
}

function mouthStop() {
    mouthGeneration++;
    freezeMouth();
    mouthTrack = null;
    mouthClock = null;
    if (mouthLive) {
        mouthLive = false;
        try { Module._clearAudio(); } catch (e) { /* engine not ready */ }
    }
}

// The track's shape for the frame being made: the sentence as heard at the moment the frame is on
// screen, plus half a video frame, because each frame stays up for a whole frame time.
function placeMouth(target, rest) {
    let heard = null;
    try { heard = mouthClock ? mouthClock() : null; } catch (e) { heard = null; }
    if (heard === null || !Number.isFinite(heard)) return;
    const { frames, count } = mouthTrack;
    const ahead = Math.min(0.15, Math.max(0, (mouthShowAt - performance.now()) / 1000)) + 0.5 / VIDEO_FPS;
    const pos = (heard + ahead + MOUTH_LEAD) / MOUTH_STEP;
    const last = count - 1;
    const easeSteps = MOUTH_EASE / MOUTH_STEP;
    if (pos <= 0) {
        const s = Math.max(0, 1 + pos / easeSteps);
        for (let i = 0; i < 6; i++) target[i] = rest[i] + (frames[i] - rest[i]) * s;
    } else if (pos < last) {
        // A Catmull-Rom curve through the four steps around this moment. Video frames rarely land
        // exactly on a step, and a straight line between two steps blunts quick lip moves (by
        // about a quarter at 6 Hz, halfway between steps); the curve keeps about 90% of them.
        const k = Math.floor(pos);
        const f = pos - k;
        const a = Math.max(0, k - 1) * 6, b = k * 6, c = b + 6, d = Math.min(last, k + 2) * 6;
        for (let i = 0; i < 6; i++) {
            const p0 = frames[a + i], p1 = frames[b + i], p2 = frames[c + i], p3 = frames[d + i];
            target[i] = p1 + 0.5 * f * (p2 - p0 + f * (2 * p0 - 5 * p1 + 4 * p2 - p3 + f * (3 * (p1 - p2) + p3 - p0)));
        }
        // The curve can overshoot a step a little; keep the jaw inside its safe range.
        target[2] = Math.min(MOUTH_JAW_RANGE[1], Math.max(MOUTH_JAW_RANGE[0], target[2]));
    } else {
        const s = Math.min(1, (pos - last) / easeSteps);
        const a = last * 6;
        for (let i = 0; i < 6; i++) target[i] = frames[a + i] + (rest[i] - frames[a + i]) * s;
        if (s >= 1) {
            mouthTrack = null;
            mouthClock = null;
        }
    }
}

// The mouth shape to draw this frame (12 numbers; the face shader uses the first six).
function mouthValues() {
    if (MOUTH_FROM_ENGINE) {
        Module._updateBlendShape(bsPtr, 12 * 4);
        return new Float32Array(Module.HEAPU8.buffer, bsPtr, 12);
    }
    const rest = MOUTH_REST;
    const target = mouthTarget;
    let fresh = true;
    if (mouthLive) {
        if (mouthBusy) {
            target.set(mouthOut.subarray(0, 6));
            fresh = false;
        } else {
            const values = engineStep();
            for (let i = 0; i < 6; i++) target[i] = shapeMouthValue(values[i], i, rest);
        }
    } else {
        for (let i = 0; i < 6; i++) target[i] = rest[i];
        if (mouthTrack) placeMouth(target, rest);
    }
    if (MOUTH_GUARD && fresh) guardMouth(target);
    if (mouthFrom) {
        const f = (performance.now() - mouthFromAt) / (MOUTH_EASE * 1000);
        if (f >= 1) {
            mouthFrom = null;
        } else {
            const s = f <= 0 ? 0 : f * f * (3 - 2 * f);
            for (let i = 0; i < 6; i++) target[i] = mouthFrom[i] + (target[i] - mouthFrom[i]) * s;
        }
    }
    mouthOut.set(target);
    return mouthOut;
}

window.dhMouth = MOUTH_FROM_ENGINE ? null : {
    read: mouthRead,
    play: mouthPlay,
    playLive: mouthPlayLive,
    stop: mouthStop,
    state: () => ({ live: mouthLive, playing: !!mouthTrack, broken: mouthBroken, reset: mouthResetWorks, shape: Array.from(mouthOut.subarray(0, 6)) }),
};

class VideoProcessor {
    constructor() {
        this.video = null;
        this.combinedData = null;
        this.lastFrameTime = 0;
        this.pending = null;
        this.loadToken = 0;
    }

    // Start downloading a character (video and data) without waiting for it.
    prepare(videoUrl, gzipUrl) {
        if (this.pending && this.pending.videoUrl === videoUrl && this.pending.gzipUrl === gzipUrl) {
            return this.pending;
        }
        const video = document.createElement('video');
        video.preload = 'auto';
        video.loop = true;
        video.muted = true;
        video.playsInline = true;
        const metadata = new Promise((resolve, reject) => {
            video.addEventListener('loadedmetadata', resolve, { once: true });
            video.addEventListener('error', () => reject(new Error('Could not load ' + videoUrl)), { once: true });
        });
        video.src = videoUrl;
        const data = fetch(gzipUrl)
            .then((response) => {
                if (!response.ok) throw new Error('Could not load ' + gzipUrl + ' (HTTP ' + response.status + ')');
                return response.arrayBuffer();
            })
            .then((compressed) => JSON.parse(pako.inflate(new Uint8Array(compressed), { to: 'string' })));
        // init() reports these errors; this only stops the browser from flagging them early.
        metadata.catch(() => {});
        data.catch(() => {});
        this.pending = { videoUrl, gzipUrl, video, metadata, data };
        return this.pending;
    }

    async init(videoUrl, gzipUrl) {
        const token = ++this.loadToken;
        const job = this.prepare(videoUrl, gzipUrl);
        this.pending = null;
        let combinedData;
        try {
            await job.metadata;
            combinedData = await job.data;
        } catch (error) {
            releaseVideo(job.video);
            throw error;
        }
        if (token !== this.loadToken) {
            releaseVideo(job.video);
            const superseded = new Error('A newer character was selected');
            superseded.superseded = true;
            throw superseded;
        }

        if (this.video && this.video !== job.video) releaseVideo(this.video);
        this.video = job.video;
        this.combinedData = combinedData;

        const videoW = this.video.videoWidth;
        const videoH = this.video.videoHeight;
        canvas_video.width = videoW;
        canvas_video.height = videoH;
        canvasEl.width = videoW;
        canvasEl.height = videoH;
    }

    async fetchVideoUtilData(gzipUrl) {
        const response = await fetch(gzipUrl);
        const compressedData = await response.arrayBuffer();
        const decompressedData = pako.inflate(new Uint8Array(compressedData), { to: 'string' });
        this.combinedData = JSON.parse(decompressedData);
    }

    decodeModuloFromPixels(pixelData) {
        let detected = 0;

        for (let i = 0; i < 4; i++) {
            let r = pixelData[i * 4];
            let bitValue = (r > THRESHOLD) ? 1 : 0;

            switch(i) {
                case 0:
                    if (bitValue) detected |= (1 << 1);
                    break;
                case 1:
                    if (bitValue) detected |= (1 << 0);
                    break;
                case 2:
                    if (bitValue) detected |= (1 << 3);
                    break;
                case 3:
                    if (bitValue) detected |= (1 << 2);
                    break;
            }
        }

        return detected;
    }

    getAccurateFrameIndex(pixelData) {
        return this.decodeModuloFromPixels(pixelData);
    }

    // Find the frame number nearest the rough guess whose marker matches. The search goes
    // outwards from the guess and wraps around the end of the video loop.
    findRealFrame(roughFrame, exactModulo) {
        const total = dataSets.length;
        const wrap = (frame) => (total >= MODULO_N ? ((frame % total) + total) % total : frame);
        for (let distance = 0; distance <= 7; distance++) {
            for (let side = 0; side < 2; side++) {
                if (distance === 0 && side === 1) break;
                const candidate = wrap(side === 0 ? roughFrame - distance : roughFrame + distance);
                if (candidate >= 0 && candidate % MODULO_N === exactModulo) {
                    return candidate;
                }
            }
        }
        return wrap(roughFrame);
    }

    getCurrentFrameIndex(pixelData) {
        if (!this.video) return 0;

        const roughFrameByTime = Math.floor(this.video.currentTime * VIDEO_FPS);
        const moduloFromPixel = this.getAccurateFrameIndex(pixelData);
        return this.findRealFrame(roughFrameByTime, moduloFromPixel);
    }

    play() {
        if (this.video) {
            this.video.play().catch((e) => console.warn('Character video could not start yet:', e.name));
        }
    }

    pause() {
        if (this.video) {
            this.video.pause();
        }
    }
}

function releaseVideo(video) {
    video.pause();
    video.removeAttribute('src');
    video.load();
}

// Start the default character download while the face engine is still loading.
function prefetchVideo() {
    try {
        videoProcessor.prepare(CONFIG.videoSrc, CONFIG.dataSrc);
    } catch (e) {
        console.warn('Could not start the early download', e);
    }
}

// Called from the chat frame on a tap, in case the browser blocked automatic playback.
window.dhResumeVideo = function () {
    if (videoProcessor.video && videoProcessor.video.paused) videoProcessor.play();
    const bgVideo = document.getElementById('background_video');
    if (CONFIG.chromaKeyEnabled && bgVideo && bgVideo.paused) bgVideo.play().catch(() => {});
};

function setupBackgroundVideo() {
    const bgVideo = document.getElementById('background_video');
    if (bgVideo) {
        // The page may have started this video already; only reload it if a different one is set.
        if (bgVideo.getAttribute('src') !== CONFIG.backgroundVideoSrc) {
            bgVideo.src = CONFIG.backgroundVideoSrc;
            bgVideo.load();
        }
        bgVideo.style.display = 'block';
        // ?bgblur=0..12: how soft the room looks, in screen pixels (the page's default is 3)
        if (PAGE_PARAMS.has('bgblur')) {
            const blur = pageNumber('bgblur', 3, 0, 12);
            bgVideo.style.filter = blur > 0 ? `blur(${blur}px)` : 'none';
            bgVideo.style.transform = blur > 0 ? `scale(${(1 + blur / 100).toFixed(3)})` : 'none';
        }
        bgVideo.play().catch(e => console.log('Background video autoplay was blocked:', e.name));
    }
}

function hideBackgroundVideo() {
    const bgVideo = document.getElementById('background_video');
    if (bgVideo) {
        bgVideo.pause();
        bgVideo.style.display = 'none';
    }
}

function initChromaKeyGL() {
    chromaKeyCanvas = document.createElement('canvas');
    chromaKeyCanvas.width = canvas_video.width;
    chromaKeyCanvas.height = canvas_video.height;

    chromaKeyGl = chromaKeyCanvas.getContext('webgl2', {
        antialias: false,
        alpha: true,
        depth: false,
        stencil: false,
        premultipliedAlpha: false
    });
    if (!chromaKeyGl) {
        console.warn('WebGL2 is not available; showing the video without green-screen removal.');
        return;
    }

    // u_uvOffset and u_uvScale pick the part of the video to draw: the whole picture for the
    // screen, or the face area and the frame marker for the face engine (see drawFaceInputs).
    const vertexShaderSource = `#version 300 es
        in vec2 a_position;
        in vec2 a_texCoord;
        uniform vec2 u_uvOffset;
        uniform vec2 u_uvScale;
        out vec2 v_texCoord;

        void main() {
            gl_Position = vec4(a_position, 0.0, 1.0);
            v_texCoord = u_uvOffset + a_texCoord * u_uvScale;
        }
    `;

    const fragmentShaderSource = `#version 300 es
        precision highp float;

        in vec2 v_texCoord;
        uniform sampler2D u_foreground;
        uniform vec3 u_keyColor;
        uniform float u_similarity;
        uniform float u_smoothness;
        uniform float u_spill;
        uniform int u_keyStyle;      // 1: unmix (pure green screen), 0: classic colour distance
        uniform float u_screenGreen;
        uniform vec2 u_edge;
        uniform float u_sideFade;   // share of the width over which the left and right sides fade out
        uniform int u_mode;   // 0: the picture as shown, 1: the face area for the face engine
        out vec4 outColor;

        // Two rings of nearby pixels (3 and about 7 pixels out) used to look around the outline.
        const ivec2 EDGE_RING[16] = ivec2[16](
            ivec2(3, 0), ivec2(-3, 0), ivec2(0, 3), ivec2(0, -3),
            ivec2(2, 2), ivec2(2, -2), ivec2(-2, 2), ivec2(-2, -2),
            ivec2(7, 0), ivec2(-7, 0), ivec2(0, 7), ivec2(0, -7),
            ivec2(5, 5), ivec2(5, -5), ivec2(-5, 5), ivec2(-5, -5));

        // How much of a pixel is person (1) rather than green screen (0).
        float coverOf(vec3 c) {
            return clamp(1.0 - (c.g - max(c.r, c.b)) / u_screenGreen, 0.0, 1.0);
        }

        void main() {
            // The face area matches what the original 2D canvas copy gave the face engine:
            // nothing outside the picture, and no colour where the background was removed.
            if (u_mode == 1 && (any(lessThan(v_texCoord, vec2(0.0))) || any(greaterThan(v_texCoord, vec2(1.0))))) {
                outColor = vec4(0.0);
                return;
            }
            vec4 fg = texture(u_foreground, v_texCoord);
            vec3 color;
            float mask;

            if (u_keyStyle == 1) {
                // The prep tool lays the person over pure green: pixel = a * person + (1 - a) * green.
                // How far green stands out above red and blue gives the share a; taking the green
                // share away leaves the person's own colour.
                float own = coverOf(fg.rgb);
                if (own <= 0.0) {
                    mask = 0.0;   // plain screen: nothing to work out
                    color = vec3(0.0);
                } else if (own >= 1.0 && fg.g <= 0.5 * (fg.r + fg.b) + 2.0 / 255.0) {
                    // Solid and not greenish (most skin, clothes and dark hair): the work below
                    // would change this pixel by at most 2 steps, so skip the looking around.
                    mask = 1.0;
                    color = fg.rgb;
                } else {
                    // Near the outline the video's colour is smeared (it keeps colour at half size)
                    // and green light from the screen tints skin and hair. So look around: how close
                    // the screen is, and what colour the solid pixels just inside are.
                    // texelFetch reads exact pixels and, unlike texture(), lets the graphics chip
                    // skip this whole part for the pixels that took the shortcuts above.
                    ivec2 size = textureSize(u_foreground, 0);
                    ivec2 here = ivec2(v_texCoord * vec2(size));
                    float nearest = own;
                    vec3 inside = vec3(0.0);
                    float insideWeight = 0.0;
                    for (int i = 0; i < 16; i++) {
                        vec3 n = texelFetch(u_foreground, clamp(here + EDGE_RING[i], ivec2(0), size - 1), 0).rgb;
                        float c = coverOf(n);
                        nearest = min(nearest, c);
                        if (i < 8) {
                            float w = smoothstep(0.97, 1.0, c);
                            w *= w;
                            vec3 f = clamp(vec3(n.r, min(n.g, max(n.r, n.b)), n.b) / max(c, 0.05), 0.0, 1.0);
                            f.g = min(f.g, 0.5 * (f.r + f.b));
                            inside += w * f;
                            insideWeight += w;
                        }
                    }
                    // Well inside the person green may only reach the higher of red and blue, which
                    // keeps yellows such as blonde hair; near the screen only their average, which
                    // takes away the green tint the screen throws on skin and hair edges.
                    float inner = smoothstep(0.9, 1.0, nearest);
                    float limit = mix(0.5 * (fg.r + fg.b), max(fg.r, fg.b), inner);
                    float cover = clamp(1.0 - (fg.g - limit) / u_screenGreen, 0.0, 1.0);
                    mask = smoothstep(u_edge.x, u_edge.y, cover);
                    color = clamp(vec3(fg.r, min(fg.g, limit), fg.b) / max(cover, 0.05), 0.0, 1.0);
                    // Part see-through edge pixels take the colour of the solid pixels just inside.
                    float borrow = (1.0 - inner) * clamp(insideWeight / 3.0, 0.0, 1.0) * (1.0 - smoothstep(0.97, 1.0, cover));
                    color = mix(color, clamp(inside / max(insideWeight, 1e-4), 0.0, 1.0), borrow);
                }
            } else {
                vec3 keyColor = u_keyColor;

                float diff = distance(fg.rgb, keyColor);
                mask = smoothstep(u_similarity, u_similarity + u_smoothness, diff);

                float spill = max(0.0, fg.g - max(fg.r, fg.b)) * u_spill;
                color = fg.rgb - spill * keyColor;

                float edgeMask = smoothstep(u_similarity * 0.5, u_similarity, diff);
                color = mix(color, fg.rgb, edgeMask * 0.5);
            }

            // A person the video cuts off at its side fades out towards that side. Only the
            // see-through amount changes: the colour stays, so the frame marker in the top-right
            // corner (read from the red channel) still reads right, and the face engine's input
            // (u_mode 1) is left alone.
            if (u_mode == 0 && u_sideFade > 0.0) {
                mask *= smoothstep(0.0, u_sideFade, min(v_texCoord.x, 1.0 - v_texCoord.x));
            }
            outColor = vec4(color, mask);
            if (u_mode == 1 && mask < 0.5 / 255.0) {
                outColor = vec4(0.0);
            }
        }
    `;

    const vertexShader = chromaKeyGl.createShader(chromaKeyGl.VERTEX_SHADER);
    chromaKeyGl.shaderSource(vertexShader, vertexShaderSource);
    chromaKeyGl.compileShader(vertexShader);
    if (!chromaKeyGl.getShaderParameter(vertexShader, chromaKeyGl.COMPILE_STATUS)) {
        console.error('Green-screen vertex shader failed:', chromaKeyGl.getShaderInfoLog(vertexShader));
    }

    const fragmentShader = chromaKeyGl.createShader(chromaKeyGl.FRAGMENT_SHADER);
    chromaKeyGl.shaderSource(fragmentShader, fragmentShaderSource);
    chromaKeyGl.compileShader(fragmentShader);
    if (!chromaKeyGl.getShaderParameter(fragmentShader, chromaKeyGl.COMPILE_STATUS)) {
        console.error('Green-screen fragment shader failed:', chromaKeyGl.getShaderInfoLog(fragmentShader));
    }

    chromaKeyProgram = chromaKeyGl.createProgram();
    chromaKeyGl.attachShader(chromaKeyProgram, vertexShader);
    chromaKeyGl.attachShader(chromaKeyProgram, fragmentShader);
    chromaKeyGl.linkProgram(chromaKeyProgram);
    if (!chromaKeyGl.getProgramParameter(chromaKeyProgram, chromaKeyGl.LINK_STATUS)) {
        console.error('Green-screen shader program failed:', chromaKeyGl.getProgramInfoLog(chromaKeyProgram));
        chromaKeyProgram = null;
        return;
    }

    const positions = new Float32Array([
        -1, -1,  0, 1,
         1, -1,  1, 1,
        -1,  1,  0, 0,
         1,  1,  1, 0,
    ]);

    const buffer = chromaKeyGl.createBuffer();
    chromaKeyGl.bindBuffer(chromaKeyGl.ARRAY_BUFFER, buffer);
    chromaKeyGl.bufferData(chromaKeyGl.ARRAY_BUFFER, positions, chromaKeyGl.STATIC_DRAW);

    const posLoc = chromaKeyGl.getAttribLocation(chromaKeyProgram, 'a_position');
    const texLoc = chromaKeyGl.getAttribLocation(chromaKeyProgram, 'a_texCoord');

    chromaKeyGl.enableVertexAttribArray(posLoc);
    chromaKeyGl.vertexAttribPointer(posLoc, 2, chromaKeyGl.FLOAT, false, 16, 0);
    chromaKeyGl.enableVertexAttribArray(texLoc);
    chromaKeyGl.vertexAttribPointer(texLoc, 2, chromaKeyGl.FLOAT, false, 16, 8);

    chromaKeyTextures.foreground = chromaKeyGl.createTexture();

    chromaKeyGl.bindTexture(chromaKeyGl.TEXTURE_2D, chromaKeyTextures.foreground);
    chromaKeyGl.texParameteri(chromaKeyGl.TEXTURE_2D, chromaKeyGl.TEXTURE_WRAP_S, chromaKeyGl.CLAMP_TO_EDGE);
    chromaKeyGl.texParameteri(chromaKeyGl.TEXTURE_2D, chromaKeyGl.TEXTURE_WRAP_T, chromaKeyGl.CLAMP_TO_EDGE);
    chromaKeyGl.texParameteri(chromaKeyGl.TEXTURE_2D, chromaKeyGl.TEXTURE_MIN_FILTER, chromaKeyGl.LINEAR);
    chromaKeyGl.texParameteri(chromaKeyGl.TEXTURE_2D, chromaKeyGl.TEXTURE_MAG_FILTER, chromaKeyGl.LINEAR);

    chromaKeyUniforms = {
        uvOffset: chromaKeyGl.getUniformLocation(chromaKeyProgram, 'u_uvOffset'),
        uvScale: chromaKeyGl.getUniformLocation(chromaKeyProgram, 'u_uvScale'),
        mode: chromaKeyGl.getUniformLocation(chromaKeyProgram, 'u_mode'),
    };
    updateChromaKeySettings();
    initFacePass();
}

// The settings do not change from frame to frame, so they go to the GPU once instead of
// every frame. Call this again after changing CONFIG.chromaKey.
function updateChromaKeySettings() {
    if (!chromaKeyGl || !chromaKeyProgram) return;
    const g = chromaKeyGl;
    const key = CONFIG.chromaKey;
    g.useProgram(chromaKeyProgram);
    g.uniform1i(g.getUniformLocation(chromaKeyProgram, 'u_foreground'), 0);
    g.uniform3f(g.getUniformLocation(chromaKeyProgram, 'u_keyColor'), key.keyColor.r, key.keyColor.g, key.keyColor.b);
    g.uniform1f(g.getUniformLocation(chromaKeyProgram, 'u_similarity'), key.similarity);
    g.uniform1f(g.getUniformLocation(chromaKeyProgram, 'u_smoothness'), key.smoothness);
    g.uniform1f(g.getUniformLocation(chromaKeyProgram, 'u_spill'), key.spill);
    g.uniform1i(g.getUniformLocation(chromaKeyProgram, 'u_keyStyle'), key.style === 'classic' ? 0 : 1);
    g.uniform1f(g.getUniformLocation(chromaKeyProgram, 'u_screenGreen'), Math.min(1, Math.max(0.5, key.screenGreen || 0.92)));
    const low = Math.min(0.9, Math.max(0, key.edgeLow ?? 0.05));
    g.uniform2f(g.getUniformLocation(chromaKeyProgram, 'u_edge'), low, Math.min(1, Math.max(low + 0.05, key.edgeHigh ?? 0.95)));
    g.uniform1f(g.getUniformLocation(chromaKeyProgram, 'u_sideFade'), Math.min(0.2, Math.max(0, key.sideFade ?? 0)));
}

function processChromaKey(foregroundSource) {
    if (!chromaKeyGl || !chromaKeyProgram) {
        return foregroundSource;
    }
    const g = chromaKeyGl;
    g.bindFramebuffer(g.FRAMEBUFFER, null);
    g.viewport(0, 0, chromaKeyCanvas.width, chromaKeyCanvas.height);
    g.clearColor(0, 0, 0, 0);
    g.clear(g.COLOR_BUFFER_BIT);

    g.useProgram(chromaKeyProgram);
    g.uniform2f(chromaKeyUniforms.uvOffset, 0, 0);
    g.uniform2f(chromaKeyUniforms.uvScale, 1, 1);
    g.uniform1i(chromaKeyUniforms.mode, 0);
    g.activeTexture(g.TEXTURE0);
    g.bindTexture(g.TEXTURE_2D, chromaKeyTextures.foreground);
    g.texImage2D(g.TEXTURE_2D, 0, g.RGBA, g.RGBA, g.UNSIGNED_BYTE, foregroundSource);

    g.drawArrays(g.TRIANGLE_STRIP, 0, 4);

    return chromaKeyCanvas;
}

let asset_dir = "assets";
let loadedAssetDir = "assets";  // the character that is actually on screen
let engineReady = false;        // true once the first character is on screen
let isPaused = false; // stops frame processing while a character is loading
let characterChange = 0;
const characterDropdown = document.getElementById('characterDropdown');

function showStartMessage(show) {
    const startMessage = document.getElementById('startMessage');
    if (startMessage) startMessage.style.display = show ? 'block' : 'none';
}

if (characterDropdown) {
    characterDropdown.addEventListener('change', async function() {
        // Until the first character is on screen, only the menu changes; startup then loads the choice.
        if (!engineReady) return;
        const myChange = ++characterChange;
        isPaused = true;
        showStartMessage(true);
        asset_dir = this.value;
        try {
            await videoProcessor.init(asset_dir + "/01.mp4", asset_dir + "/combined_data.json.gz");
            if (myChange !== characterChange) return;
            await loadCombinedData();
            await setupVertsBuffers();

            if (chromaKeyCanvas) {
                chromaKeyCanvas.width = canvas_video.width;
                chromaKeyCanvas.height = canvas_video.height;
            }

            loadedAssetDir = asset_dir;
            isPaused = false;
            videoProcessor.play();
            processVideoFrames();
            showStartMessage(false);
        } catch (error) {
            if ((error && error.superseded) || myChange !== characterChange) return;
            console.error('Could not load the character', error);
            // The previous character is still loaded, so keep showing it.
            asset_dir = loadedAssetDir;
            characterDropdown.value = loadedAssetDir;
            showStartMessage(false);
            isPaused = false;
            processVideoFrames();
        }
    });
}
const videoProcessor = new VideoProcessor();

const canvas_gl = document.getElementById('canvas_gl');
const gl = canvas_gl.getContext('webgl2', { antialias: false });

// the canvas that is shown
const canvas_video = document.getElementById('canvas_video');
const ctx_video = canvas_video.getContext('2d', {
    alpha: true,
    willReadFrequently: false
});

// the face crop, scaled to model_size
const resizedCanvas = document.createElement('canvas');
const resizedCtx = resizedCanvas.getContext('2d', {
    alpha: true,
    willReadFrequently: true
});
resizedCanvas.width = model_size;
resizedCanvas.height = model_size;

// pixels read back from the face mesh render
const pixels_fbo = new Uint8Array(model_size * model_size * 4);

// Original path only: a CPU copy of the current video frame, so it cannot change mid-way.
const lockedFrameCanvas = document.createElement('canvas');
const lockedFrameCtx = lockedFrameCanvas.getContext('2d', { willReadFrequently: true });

let objData;
let dataSets = [];

let program;
let indexBuffer;
let positionBuffer;
let glUniforms = null;
const texture_bs = gl.createTexture();
var bs_array = new Float32Array(12);

let currentDataSetIndex;
let lastDataSetIndex = -1;

let imageDataPtr = null;
let imageDataGlPtr = null;
let bsPtr = null;

// Parse the face mesh (OBJ text)
function parseObjFile(text) {
    const vertices = [];
    const vt = [];
    const faces = [];
    const lines = text.split('\n');

    lines.forEach(line => {
        const parts = line.trim().split(/\s+/);
        if (parts[0] === 'v') {
            vertices.push(parseFloat(parts[1]), parseFloat(parts[2]), parseFloat(parts[3]),
                parseFloat(parts[4]), parseFloat(parts[5]));
        } else if (parts[0] === 'f') {
            const face = parts.slice(1).map(part => {
                const indices = part.split('/').map(index => parseInt(index, 10) - 1);
                return indices[0];
            });
            faces.push(...face);
        }
    });

    return { vertices, faces };
}

async function loadCombinedData() {
    try {
        let { json_data, ...WasmInputJson } = videoProcessor.combinedData;

        let jsonString = JSON.stringify(WasmInputJson);
        // UTF-8 length plus the closing zero byte
        let lengthBytes = new TextEncoder().encode(jsonString).length + 1;

        let stringPointer = Module._malloc(lengthBytes);
        Module.stringToUTF8(jsonString, stringPointer, lengthBytes);
        const version_valid = Module._processJson(stringPointer);

        Module._free(stringPointer);

        if (version_valid == 0) {
            alert("This DH_live page does not match the face engine version. Please update the web files.");
        }

        dataSets = videoProcessor.combinedData.json_data;

        // The video plays forwards then backwards, so the data gets a reversed copy appended.
        dataSets = dataSets.concat(dataSets.slice().reverse());

        objData = parseObjFile(videoProcessor.combinedData.face3D_obj.join('\n'));
        console.log('Character data loaded:', dataSets.length, 'frames,', objData.vertices.length / 5, 'vertices.');
    } catch (error) {
        console.error('Error loading the combined data:', error);
        throw error;
    }
}


async function init_gl() {
        // WebGL Shaders
        const vertexShaderSource = `#version 300 es
            layout(location = 0) in vec3 a_position;
            layout(location = 1) in vec2 a_texture;
            uniform float bsVec[12];
            uniform mat4 gProjection;
            uniform mat4 gWorld0;
            uniform sampler2D texture_bs;
            uniform vec2 vertBuffer[209];
            out vec2 v_texture;
            out vec2 v_bias;

            vec4 calculateMorphPosition(vec3 position, vec2 textureCoord) {
                vec4 tmp_Position2 = vec4(position, 1.0);
                if (textureCoord.x < 3.0 && textureCoord.x >= 0.0) {
                    vec3 morphSum = vec3(0.0);
                    for (int i = 0; i < 6; i++) {
                        ivec2 coord = ivec2(int(textureCoord.y), i);
                        vec3 morph = texelFetch(texture_bs, coord, 0).xyz * 2.0 - 1.0;
                        morphSum += bsVec[i] * morph;
                    }
                    tmp_Position2.xyz += morphSum;
                }
                else if (textureCoord.x == 4.0) {
                    float z_ = (bsVec[0] + bsVec[1])/ 3.9;
                    z_ = max(z_, 0.0);
                    vec3 morphSum = vec3(0.0, (bsVec[0] + bsVec[1]) / 3.0 + 6.0, z_);
                    tmp_Position2.xyz += morphSum;
                }
                return tmp_Position2;
            }

            void main() {
                mat4 gWorld = gWorld0;

                vec4 tmp_Position2 = calculateMorphPosition(a_position, a_texture);
                vec4 tmp_Position = gWorld * tmp_Position2;

                v_bias = vec2(0.0, 0.0);
                if (a_texture.x == -1.0f) {
                    v_bias = vec2(0.0, 0.0);
                }
                else if (a_texture.y < 209.0f) {
                    vec4 vert_new = gProjection * vec4(tmp_Position.x, tmp_Position.y, tmp_Position.z, 1.0);
                    v_bias = vert_new.xy - (vertBuffer[int(a_texture.y)].xy / 184.0 * 2.0 - 1.0);
                }
                gl_Position = gProjection * vec4(tmp_Position.xyz, 1.0);
                v_texture = a_texture;
            }
        `;

        const fragmentShaderSource = `#version 300 es
            precision mediump float;
            in mediump vec2 v_texture;
            in mediump vec2 v_bias;
            out vec4 out_color;

            void main() {
                if (v_texture.x == 2.0f) {
                    out_color = vec4(1.0, 0.0, 0.0, 1.0);
                }
                else if (v_texture.x > 2.0f && v_texture.x < 2.1f) {
                    out_color = vec4(0.5f, 0.0, 0.0, 1.0);
                }
                else if (v_texture.x == 3.0f) {
                    out_color = vec4(0.0, 1.0, 0.0, 1.0);
                }
                else if (v_texture.x == 4.0f) {
                    out_color = vec4(0.0, 0.0, 1.0, 1.0);
                }
                else if (v_texture.x > 3.0f && v_texture.x < 4.0f) {
                    out_color = vec4(0.0, 0.0, 0.0, 1.0);
                }
                else if (v_texture.x == -2.0f) {
                    out_color = vec4(0.0, 0.0, 0.0, 1.0);
                }
                else {
                    vec2 wrap = (v_bias.xy + 1.0) / 2.0;
                    out_color = vec4(wrap.xy, 0.5, 1.0);
                }
            }
        `;

        // The one-pass face input (initFacePass) builds the same program in the green-screen context.
        meshShaderSources = { vertex: vertexShaderSource, fragment: fragmentShaderSource };

        // Compile shaders and link program
        const vertexShader = gl.createShader(gl.VERTEX_SHADER);
        gl.shaderSource(vertexShader, vertexShaderSource);
        gl.compileShader(vertexShader);

        const fragmentShader = gl.createShader(gl.FRAGMENT_SHADER);
        gl.shaderSource(fragmentShader, fragmentShaderSource);
        gl.compileShader(fragmentShader);

        program = gl.createProgram();
        gl.attachShader(program, vertexShader);
        gl.attachShader(program, fragmentShader);
        gl.linkProgram(program);
        gl.useProgram(program);

        // Look the uniforms up once instead of on every frame.
        glUniforms = {
            world: gl.getUniformLocation(program, "gWorld0"),
            vertBuffer: gl.getUniformLocation(program, "vertBuffer"),
            bsVec: gl.getUniformLocation(program, "bsVec"),
            projection: gl.getUniformLocation(program, "gProjection"),
            textureBs: gl.getUniformLocation(program, "texture_bs"),
        };
        // The projection never changes, so it is set once here.
        gl.uniformMatrix4fv(glUniforms.projection, false, cerateOrthoMatrix());

        // Set up vertex data
        positionBuffer = gl.createBuffer();

        gl.bindBuffer(gl.ARRAY_BUFFER, positionBuffer);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(objData.vertices), gl.STATIC_DRAW);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 20, 0);

        gl.enableVertexAttribArray(1);
        gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 20, 12);

        indexBuffer = gl.createBuffer();
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indexBuffer);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(objData.faces), gl.STATIC_DRAW);

        // Wait for the mouth-shape texture, so the first frames already have it.
        await new Promise((resolve) => {
            const image = new Image();
            image.onload = function () {
                bsTextureImage = image;
                gl.bindTexture(gl.TEXTURE_2D, texture_bs);
                gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

                gl.activeTexture(gl.TEXTURE0);
                gl.uniform1i(glUniforms.textureBs, 0);
                resolve();
            };
            image.onerror = () => {
                console.error('Could not load common/bs_texture_halfFace.png');
                resolve();
            };
            image.src = 'common/bs_texture_halfFace.png';
        });
}
async function setupVertsBuffers() {
        gl.bindBuffer(gl.ARRAY_BUFFER, positionBuffer);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(objData.vertices), gl.STATIC_DRAW);
        updateFaceMeshBuffers();
}

async function newVideoTask() {
    const startDir = CONFIG.videoSrc.slice(0, CONFIG.videoSrc.lastIndexOf('/'));
    if (startDir) asset_dir = loadedAssetDir = startDir;

    await videoProcessor.init(CONFIG.videoSrc, CONFIG.dataSrc);
    await loadCombinedData();
    await init_gl();
    await setupVertsBuffers();
    initMemory();

    if (CONFIG.chromaKeyEnabled) {
        initChromaKeyGL();
        setupBackgroundVideo();
    } else {
        hideBackgroundVideo();
    }

    videoProcessor.play();
    processVideoFrames();
    showStartMessage(false);
    engineReady = true;

    // The menu may show a different character (picked during loading, or restored by the
    // browser on reload); switch to it now.
    if (characterDropdown && characterDropdown.value && characterDropdown.value !== loadedAssetDir) {
        characterDropdown.dispatchEvent(new Event('change'));
    }
}

function cerateOrthoMatrix()
{
    const orthoMatrix = new Float32Array(16);

    // orthographic projection over the model_size square
    const left = 0;
    const right = model_size;
    const bottom = 0;
    const top = model_size;
    const near = 1000;
    const far = -1000;

    const rl = right - left;
    const tb = top - bottom;
    const fn = far - near;

    // column-major
    orthoMatrix[0] = 2 / rl;
    orthoMatrix[1] = 0;
    orthoMatrix[2] = 0;
    orthoMatrix[3] = 0;

    orthoMatrix[4] = 0;
    orthoMatrix[5] = 2 / tb;
    orthoMatrix[6] = 0;
    orthoMatrix[7] = 0;

    orthoMatrix[8] = 0;
    orthoMatrix[9] = 0;
    orthoMatrix[10] = -2 / fn;
    orthoMatrix[11] = 0;

    orthoMatrix[12] = -(right + left) / rl;
    orthoMatrix[13] = -(top + bottom) / tb;
    orthoMatrix[14] = -(far + near) / fn;
    orthoMatrix[15] = 1;
    return orthoMatrix;
}

function render(mat_world, subPoints, bsArray) {
    if (isPaused || !glUniforms) {
        return;
    }
    gl.useProgram(program);
    gl.uniformMatrix4fv(glUniforms.world, false, mat_world);
    gl.uniform2fv(glUniforms.vertBuffer, subPoints);
    gl.uniform1fv(glUniforms.bsVec, bsArray);

    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.CULL_FACE);
    gl.cullFace(gl.BACK);
    gl.frontFace(gl.CW);
    gl.clearColor(0.5, 0.5, 0.5, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indexBuffer);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    const width = gl.drawingBufferWidth;
    const height = gl.drawingBufferHeight;
    gl.drawElements(gl.TRIANGLES, objData.faces.length, gl.UNSIGNED_SHORT, 0);

    gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, pixels_fbo);
}

// ---------------------------------------------------------------- frame loop
//
// GPU path (default): each video frame goes to the GPU once. The green-screen removal, the
// frame-number marker and the picture all come from that single upload. Where the browser has
// requestVideoFrameCallback, the loop runs exactly once per new video frame and gets that
// frame's own timestamp ('video-frame'); otherwise a 25 fps timer drives it ('gpu-timer').
// Original path ('cpu-copy'): every frame is copied through a CPU canvas first. It is used when
// the GPU path is not available, keeps failing, or the page has ?gpu=0.

function gpuPathReady() {
    return ALLOW_GPU_PATH && !gpuPathBroken && CONFIG.chromaKeyEnabled && !!chromaKeyGl && !!chromaKeyProgram;
}

// When a frame started now will be on screen, for the lip timing: the browser's own estimate
// when it gives one, and never before the first screen refresh after the usual work time.
const SCREEN_FRAME_MS = 1000 / 60;
function expectShowAt(now, expected) {
    const work = window.dhStats.workMs || 0;
    const afterWork = now + Math.ceil((work + 1) / SCREEN_FRAME_MS) * SCREEN_FRAME_MS;
    return expected > 0 ? Math.max(expected, afterWork) : afterWork;
}

function processVideoFrames() {
    const generation = ++loopGeneration;
    if (frameCallbackVideo && frameCallbackHandle && frameCallbackVideo.cancelVideoFrameCallback) {
        frameCallbackVideo.cancelVideoFrameCallback(frameCallbackHandle);
    }
    frameCallbackVideo = null;
    frameCallbackHandle = 0;
    frameTimes = [];
    fastErrors = 0;
    if (gpuPathReady() && ALLOW_RVFC && !rvfcBroken && videoProcessor.video) {
        startFrameCallbackLoop(generation);
    } else {
        requestAnimationFrame(() => timerFrame(generation));
    }
}

function restartFrameLoop(reason) {
    console.warn('Changing the frame loop:', reason);
    processVideoFrames();
}

function gpuFrameFailed(error) {
    frameError(error);
    if (++fastErrors >= 10 && !gpuPathBroken) {
        gpuPathBroken = true;
        restartFrameLoop('the GPU frame path keeps failing');
    }
}

function startFrameCallbackLoop(generation) {
    const video = videoProcessor.video;
    let callbacks = 0;
    let slowChecks = 0;

    const onFrame = (now, metadata) => {
        if (generation !== loopGeneration || video !== videoProcessor.video) return;
        callbacks++;
        frameCallbackHandle = video.requestVideoFrameCallback(onFrame);
        if (isPaused) return;
        try {
            mouthShowAt = expectShowAt(performance.now(), metadata.expectedDisplayTime);
            renderFrameGpu(now, Math.round(metadata.mediaTime * VIDEO_FPS), 'video-frame');
            fastErrors = 0;
        } catch (error) {
            gpuFrameFailed(error);
        }
    };
    frameCallbackVideo = video;
    frameCallbackHandle = video.requestVideoFrameCallback(onFrame);

    // Some browsers report frames slowly, or not at all, for a video that is not on the page.
    // If fewer than half the expected frames arrive while the video plays, use the timer instead.
    const watchdog = setInterval(() => {
        if (generation !== loopGeneration) {
            clearInterval(watchdog);
            return;
        }
        const seen = callbacks;
        callbacks = 0;
        if (document.hidden || isPaused || video.paused || video.readyState < 3) {
            slowChecks = 0;
            return;
        }
        if (seen < VIDEO_FPS / 2) {
            if (++slowChecks >= 2) {
                clearInterval(watchdog);
                rvfcBroken = true;
                restartFrameLoop('only ' + seen + ' video frame callbacks per second');
            }
        } else {
            slowChecks = 0;
        }
    }, 1000);
}

function timerFrame(generation) {
    if (generation !== loopGeneration) return;
    const video = videoProcessor.video;
    if (!isPaused && video && video.readyState >= 2) {
        const currentTime = performance.now();
        const deltaTime = currentTime - videoProcessor.lastFrameTime;
        if (deltaTime >= FRAME_INTERVAL) {
            videoProcessor.lastFrameTime = currentTime - (deltaTime % FRAME_INTERVAL);
            mouthShowAt = expectShowAt(currentTime, 0);
            if (gpuPathReady()) {
                try {
                    renderFrameGpu(currentTime, Math.floor(video.currentTime * VIDEO_FPS), 'gpu-timer');
                    fastErrors = 0;
                } catch (error) {
                    gpuFrameFailed(error);
                }
            } else {
                try {
                    renderFrameLegacy(currentTime);
                } catch (error) {
                    frameError(error);
                }
            }
        }
    }
    requestAnimationFrame(() => timerFrame(generation));
}

function clampFrameIndex(index) {
    return Math.min(Math.max(index, 0), dataSets.length - 1);
}

const markerRaw = new Uint8Array(16);
const markerTopDown = new Uint8Array(16);

// Read the 2x2 frame-number marker (top-right corner) from the frame just drawn on the GPU.
// readPixels returns rows bottom-up, so the two rows are swapped back into reading order.
// The marker uses only the red channel, and the green-screen shader keeps its black dark and
// its white bright (no solid person pixels are near that corner for it to borrow colour from).
function readFrameMarker(width, height) {
    chromaKeyGl.readPixels(width - 2, height - 2, 2, 2, chromaKeyGl.RGBA, chromaKeyGl.UNSIGNED_BYTE, markerRaw);
    markerTopDown.set(markerRaw.subarray(8, 16), 0);
    markerTopDown.set(markerRaw.subarray(0, 8), 8);
    return videoProcessor.decodeModuloFromPixels(markerTopDown);
}

// Map a frame number onto the video loop, as findRealFrame does.
function wrapFrameIndex(frame) {
    const total = dataSets.length;
    return total >= MODULO_N ? ((frame % total) + total) % total : frame;
}

// ---------------------------------------------------------------- one-pass face input
//
// The face engine needs two small pictures for every frame: the face area of the video, scaled
// to model_size, and the face mesh drawn for that frame. The original code made them in separate
// places and waited for the graphics chip three times per frame (frame marker, face area, mesh).
// Here the face area, the mesh and a copy of the frame marker are drawn into one off-screen
// picture in the green-screen context and read back with a single wait.
//   'video-frame' mode: the frame's own timestamp gives its number, and the marker in the same
//                       read confirms it, so one wait per frame (two on the rare miss).
//   'gpu-timer' mode:   the marker is read first, as before, then the one pass: two waits.
// Turn it off with ?onepass=0.
//
// Off-screen picture, model_size wide and FACE_ROWS high, rows counted from the bottom:
//   rows   0 .. 183   face mesh, laid out exactly as the separate mesh canvas gave it
//   rows 184 .. 367   face area, drawn upside down so it reads back top row first, like getImageData
//   rows 368 .. 369   the 2x2 frame-number marker, in columns 0 and 1
const FACE_ROWS = model_size * 2 + 2;
const FACE_BYTES = model_size * model_size * 4;
const facePixels = new Uint8Array(model_size * FACE_ROWS * 4);
let faceTarget = null;          // off-screen framebuffer
let faceMesh = null;            // the face mesh program and buffers in the green-screen context
let facePassBroken = false;
let facePassErrors = 0;
let faceImageData = null;
let meshShaderSources = null;   // set by init_gl
let bsTextureImage = null;      // set by init_gl
let frameTimeTrusted = true;    // false once frame timestamps keep disagreeing with the marker
let frameTimeMisses = 0;

function linkProgram(g, vertexSource, fragmentSource) {
    const program = g.createProgram();
    for (const [type, source] of [[g.VERTEX_SHADER, vertexSource], [g.FRAGMENT_SHADER, fragmentSource]]) {
        const shader = g.createShader(type);
        g.shaderSource(shader, source);
        g.compileShader(shader);
        if (!g.getShaderParameter(shader, g.COMPILE_STATUS)) throw new Error(g.getShaderInfoLog(shader));
        g.attachShader(program, shader);
    }
    g.linkProgram(program);
    if (!g.getProgramParameter(program, g.LINK_STATUS)) throw new Error(g.getProgramInfoLog(program));
    return program;
}

function initFacePass() {
    faceTarget = null;
    faceMesh = null;
    if (!ALLOW_FACE_PASS || !chromaKeyGl || !chromaKeyProgram || !meshShaderSources || !objData) return;
    const g = chromaKeyGl;
    try {
        const program = linkProgram(g, meshShaderSources.vertex, meshShaderSources.fragment);
        const uniforms = {
            world: g.getUniformLocation(program, 'gWorld0'),
            vertBuffer: g.getUniformLocation(program, 'vertBuffer'),
            bsVec: g.getUniformLocation(program, 'bsVec'),
        };
        g.useProgram(program);
        g.uniformMatrix4fv(g.getUniformLocation(program, 'gProjection'), false, cerateOrthoMatrix());
        g.uniform1i(g.getUniformLocation(program, 'texture_bs'), 1);   // unit 0 holds the video frame

        // The mesh keeps its vertex layout in its own vertex array, so the green-screen quad's
        // layout (in the default one) stays as it is.
        const vao = g.createVertexArray();
        g.bindVertexArray(vao);
        const positions = g.createBuffer();
        g.bindBuffer(g.ARRAY_BUFFER, positions);
        g.enableVertexAttribArray(0);
        g.vertexAttribPointer(0, 3, g.FLOAT, false, 20, 0);
        g.enableVertexAttribArray(1);
        g.vertexAttribPointer(1, 2, g.FLOAT, false, 20, 12);
        const indices = g.createBuffer();
        g.bindBuffer(g.ELEMENT_ARRAY_BUFFER, indices);
        g.bindVertexArray(null);

        g.activeTexture(g.TEXTURE1);
        g.bindTexture(g.TEXTURE_2D, g.createTexture());
        if (bsTextureImage) {
            g.texImage2D(g.TEXTURE_2D, 0, g.RGBA, g.RGBA, g.UNSIGNED_BYTE, bsTextureImage);
        }
        g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_S, g.CLAMP_TO_EDGE);
        g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_T, g.CLAMP_TO_EDGE);
        g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MIN_FILTER, g.LINEAR);
        g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MAG_FILTER, g.LINEAR);
        g.activeTexture(g.TEXTURE0);

        const fbo = g.createFramebuffer();
        const color = g.createRenderbuffer();
        g.bindRenderbuffer(g.RENDERBUFFER, color);
        g.renderbufferStorage(g.RENDERBUFFER, g.RGBA8, model_size, FACE_ROWS);
        const depth = g.createRenderbuffer();
        g.bindRenderbuffer(g.RENDERBUFFER, depth);
        g.renderbufferStorage(g.RENDERBUFFER, g.DEPTH_COMPONENT16, model_size, FACE_ROWS);
        g.bindRenderbuffer(g.RENDERBUFFER, null);
        g.bindFramebuffer(g.FRAMEBUFFER, fbo);
        g.framebufferRenderbuffer(g.FRAMEBUFFER, g.COLOR_ATTACHMENT0, g.RENDERBUFFER, color);
        g.framebufferRenderbuffer(g.FRAMEBUFFER, g.DEPTH_ATTACHMENT, g.RENDERBUFFER, depth);
        const status = g.checkFramebufferStatus(g.FRAMEBUFFER);
        g.bindFramebuffer(g.FRAMEBUFFER, null);
        if (status !== g.FRAMEBUFFER_COMPLETE) throw new Error('off-screen picture not available (' + status + ')');

        faceMesh = { program, uniforms, vao, positions, indices, count: 0 };
        faceTarget = fbo;
        updateFaceMeshBuffers();
    } catch (error) {
        console.warn('Making the face pictures in separate steps instead:', error);
        faceMesh = null;
        faceTarget = null;
    }
}

// The mesh data changes with the character (see setupVertsBuffers).
function updateFaceMeshBuffers() {
    if (!faceMesh || !objData) return;
    const g = chromaKeyGl;
    g.bindVertexArray(faceMesh.vao);
    g.bindBuffer(g.ARRAY_BUFFER, faceMesh.positions);
    g.bufferData(g.ARRAY_BUFFER, new Float32Array(objData.vertices), g.STATIC_DRAW);
    g.bindBuffer(g.ELEMENT_ARRAY_BUFFER, faceMesh.indices);
    g.bufferData(g.ELEMENT_ARRAY_BUFFER, new Uint16Array(objData.faces), g.STATIC_DRAW);
    g.bindVertexArray(null);
    faceMesh.count = objData.faces.length;
}

function facePassReady() {
    return ALLOW_FACE_PASS && !facePassBroken && !!faceTarget && !!faceMesh && imageDataPtr !== null;
}

// Draw both face pictures and the marker copy for frame `index`, then read them back with one
// wait. The video frame must already be on texture unit 0 (processChromaKey puts it there).
// Returns the frame-number marker found in the same read.
function drawFaceInputs(index, width, height, bsArray) {
    const g = chromaKeyGl;
    const dataSet = dataSets[index];
    const rect = dataSet.rect;
    prepareDataSet(dataSet);
    g.bindFramebuffer(g.FRAMEBUFFER, faceTarget);
    try {
        g.viewport(0, 0, model_size, FACE_ROWS);
        g.clearColor(0.5, 0.5, 0.5, 0);
        g.clear(g.COLOR_BUFFER_BIT | g.DEPTH_BUFFER_BIT);

        // face mesh, with the same settings as render()
        g.viewport(0, 0, model_size, model_size);
        g.useProgram(faceMesh.program);
        g.bindVertexArray(faceMesh.vao);
        g.uniformMatrix4fv(faceMesh.uniforms.world, false, dataSet._matrix);
        g.uniform2fv(faceMesh.uniforms.vertBuffer, dataSet._subPoints);
        g.uniform1fv(faceMesh.uniforms.bsVec, bsArray);
        g.enable(g.DEPTH_TEST);
        g.enable(g.CULL_FACE);
        g.cullFace(g.BACK);
        g.frontFace(g.CW);
        g.drawElements(g.TRIANGLES, faceMesh.count, g.UNSIGNED_SHORT, 0);
        g.disable(g.DEPTH_TEST);
        g.disable(g.CULL_FACE);
        g.bindVertexArray(null);

        // face area: rect is [left, top, right, bottom] in video pixels
        g.useProgram(chromaKeyProgram);
        g.viewport(0, model_size, model_size, model_size);
        g.uniform2f(chromaKeyUniforms.uvOffset, rect[0] / width, rect[3] / height);
        g.uniform2f(chromaKeyUniforms.uvScale, (rect[2] - rect[0]) / width, (rect[1] - rect[3]) / height);
        g.uniform1i(chromaKeyUniforms.mode, 1);
        g.drawArrays(g.TRIANGLE_STRIP, 0, 4);

        // frame-number marker: the video's top-right 2x2 pixels, the right way up
        g.viewport(0, model_size * 2, 2, 2);
        g.uniform2f(chromaKeyUniforms.uvOffset, (width - 2) / width, 0);
        g.uniform2f(chromaKeyUniforms.uvScale, 2 / width, 2 / height);
        g.uniform1i(chromaKeyUniforms.mode, 0);
        g.drawArrays(g.TRIANGLE_STRIP, 0, 4);

        g.readPixels(0, 0, model_size, FACE_ROWS, g.RGBA, g.UNSIGNED_BYTE, facePixels);
    } finally {
        g.disable(g.DEPTH_TEST);
        g.disable(g.CULL_FACE);
        g.bindVertexArray(null);
        g.bindFramebuffer(g.FRAMEBUFFER, null);
    }
    // The marker's top row is the higher of its two rows.
    const row = model_size * 4;
    const marker = row * model_size * 2;
    markerTopDown.set(facePixels.subarray(marker + row, marker + row + 8), 0);
    markerTopDown.set(facePixels.subarray(marker, marker + 8), 8);
    return videoProcessor.decodeModuloFromPixels(markerTopDown);
}

// Make the face pictures for this frame in one pass. Returns the frame number, or -1 when the
// separate steps should be used for this frame.
function faceInputsOnePass(roughFrame, mode, width, height) {
    try {
        const bsArray = mouthValues();
        let frameIndex;
        let waits;
        if (mode === 'video-frame' && frameTimeTrusted) {
            const guess = clampFrameIndex(wrapFrameIndex(roughFrame));
            const marker = drawFaceInputs(guess, width, height, bsArray);
            frameIndex = guess;
            waits = 1;
            if (marker !== guess % MODULO_N) {
                frameIndex = clampFrameIndex(videoProcessor.findRealFrame(roughFrame, marker));
                if (frameIndex !== guess) {
                    drawFaceInputs(frameIndex, width, height, bsArray);
                    waits = 2;
                }
                if (++frameTimeMisses >= 5) {
                    frameTimeTrusted = false;
                    console.warn('Frame timestamps do not match the frames here; reading the frame marker first.');
                }
            } else if (frameTimeMisses > 0) {
                frameTimeMisses = Math.max(0, frameTimeMisses - 0.05);
            }
        } else {
            frameIndex = clampFrameIndex(videoProcessor.findRealFrame(roughFrame, readFrameMarker(width, height)));
            drawFaceInputs(frameIndex, width, height, bsArray);
            waits = 2;
        }
        facePassErrors = 0;
        window.dhStats.waits = waits;
        return frameIndex;
    } catch (error) {
        frameError(error);
        if (++facePassErrors >= 5 && !facePassBroken) {
            facePassBroken = true;
            console.warn('The one-pass face pictures keep failing; using the separate steps.');
        }
        return -1;
    }
}

// Run the face engine on the pictures from drawFaceInputs and paste its result into the frame.
function pasteFace(index) {
    const rect = dataSets[index].rect;
    const heap = Module.HEAPU8;
    heap.set(facePixels.subarray(FACE_BYTES, FACE_BYTES * 2), imageDataPtr);
    heap.set(facePixels.subarray(0, FACE_BYTES), imageDataGlPtr);
    Module._processImage(imageDataPtr, model_size, model_size, imageDataGlPtr, index);
    pasteResult(rect, facePixels);
}

// ==================================================
// Face paste
// The engine returns a 184x184 picture of the whole face box, but it only changes the mouth and
// the parts the jaw moves; everywhere else it gives back the video resampled (about a third of a
// pixel off, and for a smaller face box, scaled up and back down), which softens the skin.
// So only the parts it really changes are pasted, with a soft edge: the mouth box, everything
// its movement map moves by more than about a pixel, and the licence mark exactly as drawn.
// Those parts stay pasted for a moment after they stop moving, so the edge does not flicker
// while the avatar talks. Pasted parts replace the video instead of being drawn over it, so
// see-through edges (hair against a removed background) are no longer drawn twice. The
// licence mark is still drawn over the video exactly as before, so it looks the same.
// ?paste=box pastes the whole box over the video, as before.
const PASTE_WHOLE_BOX = PAGE_PARAMS.get('paste') === 'box';
const PASTE_MOUTH = [36, 52, 148, 132];   // where the engine draws the new mouth (x from, y from, x to, y to)
const PASTE_MARK = [98, 135, 165, 157];   // the licence mark plus a small margin, always pasted as drawn
const PASTE_FEATHER = 6;                  // soft edge outside those two boxes, in pixels
const PASTE_MOVE_FROM = 3;                // movement strength where pasting starts (about 1 pixel of movement)...
const PASTE_MOVE_FULL = 7;                // ...and where it is complete (about 2.5 pixels)
const PASTE_GROW = 2;                     // the moving area grows, then softens, by this many half-size pixels
const PASTE_FADE = 0.05;                  // a part that stops moving goes back to the video over 20 frames
const PASTE_HALF = model_size / 2;        // the movement map is worked out at half size
const pasteNow = new Float32Array(PASTE_HALF * PASTE_HALF);
const pasteTmp = new Float32Array(PASTE_HALF * PASTE_HALF);
const pasteHold = new Float32Array(PASTE_HALF * PASTE_HALF);
const pasteEdge = new Float32Array(model_size);
const pasteUpFrom = new Int32Array(model_size);
const pasteUpTo = new Int32Array(model_size);
const pasteUpWeight = new Float32Array(model_size);
let pasteFixed = null;          // mouth box and licence mark, full size, 0..255
let pasteMark = null;           // licence mark alone, full size, 0..255
let pasteMaskImage = null;      // how much of the video to take out, as alpha
let pasteMaskCtx = null;
let pasteHoldFor = null;        // the character data the held map belongs to

function pasteSetup() {
    for (let i = 0; i < model_size; i++) {
        // The engine fades its movement out towards the box edge (face_fusion_mask: 16 levels
        // per pixel of a 128-pixel picture, stretched to model_size).
        pasteEdge[i] = Math.min(1, (16 / 255) * (128 / model_size) * Math.min(i + 0.5, model_size - 0.5 - i));
        // For stretching the half-size map back to full size.
        const at = Math.min(PASTE_HALF - 1, Math.max(0, (i + 0.5) / 2 - 0.5));
        pasteUpFrom[i] = Math.floor(at);
        pasteUpTo[i] = Math.min(PASTE_HALF - 1, pasteUpFrom[i] + 1);
        pasteUpWeight[i] = at - pasteUpFrom[i];
    }
    pasteFixed = new Uint8ClampedArray(model_size * model_size);
    pasteMark = new Uint8ClampedArray(model_size * model_size);
    for (const box of [PASTE_MOUTH, PASTE_MARK]) {
        for (let y = 0; y < model_size; y++) {
            const dy = Math.max(box[1] - (y + 0.5), y + 0.5 - box[3], 0);
            for (let x = 0; x < model_size; x++) {
                const dx = Math.max(box[0] - (x + 0.5), x + 0.5 - box[2], 0);
                const t = Math.min(1, Math.hypot(dx, dy) / PASTE_FEATHER);
                const v = 255 * (1 - t * t * (3 - 2 * t));
                const i = y * model_size + x;
                pasteFixed[i] = Math.max(pasteFixed[i], v);
                if (box === PASTE_MARK) pasteMark[i] = v;
            }
        }
    }
    pasteMaskImage = new ImageData(model_size, model_size);
    const maskCanvas = document.createElement('canvas');
    maskCanvas.width = model_size;
    maskCanvas.height = model_size;
    pasteMaskCtx = maskCanvas.getContext('2d', { willReadFrequently: true });
}

// How much of each half-size pixel the engine moves, from its face-mesh picture: red and green
// 127.5 mean no movement and each level away moves the pixel about 0.72 pixel, faded towards
// the box edge. Blue near 0 or 255 marks where the engine draws the inside of the mouth.
function pasteMoving(gl) {
    const n = PASTE_HALF;
    const span = PASTE_MOVE_FULL - PASTE_MOVE_FROM;
    for (let hy = 0; hy < n; hy++) {
        for (let hx = 0; hx < n; hx++) {
            let move = 0;
            for (let k = 0; k < 4; k++) {
                const x = 2 * hx + (k & 1);
                const y = 2 * hy + (k >> 1);
                const p = (y * model_size + x) * 4;
                const b = gl[p + 2] * 2 - 255;
                if (b > 229 || b < -229) {
                    move = 255;
                    break;
                }
                const r = Math.abs(gl[p] * 2 - 255);
                const g = Math.abs(gl[p + 1] * 2 - 255);
                const edge = pasteEdge[x] < pasteEdge[y] ? pasteEdge[x] : pasteEdge[y];
                const m = (r > g ? r : g) * edge;
                if (m > move) move = m;
            }
            const t = Math.min(1, Math.max(0, (move - PASTE_MOVE_FROM) / span));
            pasteNow[hy * n + hx] = t * t * (3 - 2 * t);
        }
    }
    pasteSpread(pasteNow, pasteTmp, 1, n, false);
    pasteSpread(pasteTmp, pasteNow, n, 1, false);
    pasteSpread(pasteNow, pasteTmp, 1, n, true);
    pasteSpread(pasteTmp, pasteNow, n, 1, true);
}

// Along every row (step 1) or column (step PASTE_HALF): the largest value, or the average,
// within PASTE_GROW.
function pasteSpread(from, to, step, lineStep, average) {
    const n = PASTE_HALF;
    const r = PASTE_GROW;
    for (let line = 0; line < n; line++) {
        const base = line * lineStep;
        for (let i = 0; i < n; i++) {
            let v = 0;
            const end = Math.min(n - 1, i + r);
            for (let j = Math.max(0, i - r); j <= end; j++) {
                const s = from[base + j * step];
                if (average) v += s;
                else if (s > v) v = s;
            }
            to[base + i * step] = average ? v / (2 * r + 1) : v;
        }
    }
}

// Paste the engine's picture (at imageDataPtr) into the frame; gl is its face-mesh input.
function pasteResult(rect, gl) {
    const start = performance.now();
    if (!faceImageData) faceImageData = new ImageData(model_size, model_size);
    const out = faceImageData.data;
    out.set(Module.HEAPU8.subarray(imageDataPtr, imageDataPtr + FACE_BYTES));
    const width = rect[2] - rect[0];
    const height = rect[3] - rect[1];
    if (PASTE_WHOLE_BOX) {
        resizedCtx.putImageData(faceImageData, 0, 0);
        ctx_video.drawImage(resizedCanvas, 0, 0, model_size, model_size, rect[0], rect[1], width, height);
        return;
    }
    if (!pasteFixed) pasteSetup();
    if (pasteHoldFor !== dataSets) {
        pasteHold.fill(0);
        pasteHoldFor = dataSets;
    }
    pasteMoving(gl);
    const n = PASTE_HALF;
    const hold = pasteHold;
    for (let i = 0; i < hold.length; i++) {
        const held = hold[i] - PASTE_FADE;
        hold[i] = pasteNow[i] > held ? pasteNow[i] : held;
    }
    const mask = pasteMaskImage.data;
    let total = 0;
    for (let y = 0; y < model_size; y++) {
        const row0 = pasteUpFrom[y] * n;
        const row1 = pasteUpTo[y] * n;
        const wy = pasteUpWeight[y];
        for (let x = 0; x < model_size; x++) {
            const x0 = pasteUpFrom[x];
            const x1 = pasteUpTo[x];
            const wx = pasteUpWeight[x];
            const top = hold[row0 + x0] + (hold[row0 + x1] - hold[row0 + x0]) * wx;
            const bottom = hold[row1 + x0] + (hold[row1 + x1] - hold[row1 + x0]) * wx;
            const i = y * model_size + x;
            let m = (top + (bottom - top) * wy) * 255;
            if (pasteFixed[i] > m) m = pasteFixed[i];
            const a = i * 4 + 3;
            const own = out[a];
            const mark = pasteMark[i];
            // Around the licence mark only as much video is taken out as the engine's picture
            // covers, which is how drawing over the video works.
            mask[a] = mark ? m * (255 - mark * (255 - own) / 255) / 255 : m;
            out[a] = own * m / 255;
            total += m;
        }
    }
    resizedCtx.putImageData(faceImageData, 0, 0);
    pasteMaskCtx.putImageData(pasteMaskImage, 0, 0);
    try {
        // Take out what gets replaced, then add the engine's picture in its place.
        ctx_video.globalCompositeOperation = 'destination-out';
        ctx_video.drawImage(pasteMaskCtx.canvas, 0, 0, model_size, model_size, rect[0], rect[1], width, height);
        ctx_video.globalCompositeOperation = 'lighter';
        ctx_video.drawImage(resizedCanvas, 0, 0, model_size, model_size, rect[0], rect[1], width, height);
    } finally {
        ctx_video.globalCompositeOperation = 'source-over';
    }
    const stats = window.dhStats;
    stats.pasted = total / (255 * model_size * model_size);
    const ms = performance.now() - start;
    stats.pasteMs = stats.pasteMs ? stats.pasteMs * 0.9 + ms * 0.1 : ms;
}

function renderFrameGpu(now, roughFrame, mode) {
    const start = performance.now();
    const width = canvas_video.width;
    const height = canvas_video.height;
    if (chromaKeyCanvas.width !== width || chromaKeyCanvas.height !== height) {
        chromaKeyCanvas.width = width;
        chromaKeyCanvas.height = height;
    }
    processChromaKey(videoProcessor.video);

    const onePassIndex = facePassReady() ? faceInputsOnePass(roughFrame, mode, width, height) : -1;
    if (onePassIndex >= 0) {
        ctx_video.clearRect(0, 0, width, height);
        ctx_video.drawImage(chromaKeyCanvas, 0, 0, width, height);
        hideFrameMarker(width, true);
        pasteFace(onePassIndex);
    } else {
        const frameIndex = clampFrameIndex(videoProcessor.findRealFrame(roughFrame, readFrameMarker(width, height)));
        ctx_video.clearRect(0, 0, width, height);
        ctx_video.drawImage(chromaKeyCanvas, 0, 0, width, height);
        hideFrameMarker(width, true);
        processDataSet(frameIndex);
        window.dhStats.waits = 3;
    }
    recordFrame(now, performance.now() - start, mode);
}

function renderFrameLegacy(currentTime) {
    const start = performance.now();
    // Copy the current video frame once, so the frame cannot change during processing.
    if (lockedFrameCanvas.width !== canvas_video.width ||
        lockedFrameCanvas.height !== canvas_video.height) {
        lockedFrameCanvas.width = canvas_video.width;
        lockedFrameCanvas.height = canvas_video.height;
    }
    lockedFrameCtx.drawImage(videoProcessor.video, 0, 0, canvas_video.width, canvas_video.height);

    if (!frameIndexCanvas) {
        frameIndexCanvas = document.createElement('canvas');
        frameIndexCanvas.width = 2;
        frameIndexCanvas.height = 2;
        frameIndexCtx = frameIndexCanvas.getContext('2d', { willReadFrequently: true });
    }

    // read the frame-number marker from the copied frame
    frameIndexCtx.clearRect(0, 0, 2, 2);
    frameIndexCtx.drawImage(lockedFrameCanvas,
        canvas_video.width - 2, 0, 2, 2,
        0, 0, 2, 2);
    const pixelData = frameIndexCtx.getImageData(0, 0, 2, 2);
    const currentFrameIndex = clampFrameIndex(videoProcessor.getCurrentFrameIndex(pixelData.data));

    ctx_video.clearRect(0, 0, canvas_video.width, canvas_video.height);

    if (CONFIG.chromaKeyEnabled && chromaKeyGl) {
        const chromaKeyResult = processChromaKey(lockedFrameCanvas);
        ctx_video.drawImage(chromaKeyResult, 0, 0, canvas_video.width, canvas_video.height);
        hideFrameMarker(canvas_video.width, true);
    } else {
        ctx_video.drawImage(lockedFrameCanvas, 0, 0, canvas_video.width, canvas_video.height);
        hideFrameMarker(canvas_video.width, false);
    }

    processDataSet(currentFrameIndex);
    window.dhStats.waits = null;
    recordFrame(currentTime, performance.now() - start, 'cpu-copy');
}

// The video's top-right 2x2 pixels carry the frame number (see readFrameMarker). They are read
// before this, so keep them off screen: clear them, or cover them with the pixels next to them.
function hideFrameMarker(width, keyed) {
    if (keyed) ctx_video.clearRect(width - 2, 0, 2, 2);
    else ctx_video.drawImage(canvas_video, width - 4, 0, 2, 2, width - 2, 0, 2, 2);
}

function frameError(error) {
    window.dhStats.errors++;
    if (window.dhStats.errors <= 3) console.error('Frame failed:', error);
}

function recordFrame(now, workMs, mode) {
    const stats = window.dhStats;
    stats.mode = mode;
    stats.frames++;
    stats.workMs = stats.frames === 1 ? workMs : stats.workMs * 0.9 + workMs * 0.1;
    frameTimes.push(now);
    while (frameTimes.length > 0 && now - frameTimes[0] > 1000) {
        frameTimes.shift();
    }
    stats.fps = frameTimes.length;

    if (CONFIG.showFPS) {
        ctx_video.fillStyle = 'white';
        ctx_video.font = '16px Arial';
        ctx_video.textAlign = 'right';
        const waits = stats.waits === null ? '' : `  GPU waits: ${stats.waits}`;
        ctx_video.fillText(`FPS: ${stats.fps}  work: ${stats.workMs.toFixed(1)} ms${waits}  (${mode})`, canvas_video.width - 10, 20);
    }
}

async function initMemory() {
    const imageDataSize = model_size * model_size * 4; // RGBA
    imageDataPtr = Module._malloc(imageDataSize);
    imageDataGlPtr = Module._malloc(imageDataSize);
    bsPtr = Module._malloc(12 * 4); // 12 floats for blend shape
}

// Typed copies of a frame's points, made once and reused on every loop of the video.
function prepareDataSet(dataSet) {
    if (!dataSet._matrix) {
        dataSet._matrix = new Float32Array(dataSet.points.slice(0, 16));
        dataSet._subPoints = new Float32Array(dataSet.points.slice(16));
    }
}

function processDataSet(currentDataSetIndex) {
    if (isPaused) {
        return;
    }
    const dataSet = dataSets[currentDataSetIndex];
    if (!dataSet) return;
    const rect = dataSet.rect;
    prepareDataSet(dataSet);

    const bsArray = mouthValues();

    render(dataSet._matrix, dataSet._subPoints, bsArray);
    resizedCtx.clearRect(0, 0, model_size, model_size);
    resizedCtx.drawImage(canvas_video, rect[0], rect[1], rect[2] - rect[0], rect[3] - rect[1], 0, 0, model_size, model_size);

    const imageData = resizedCtx.getImageData(0, 0, model_size, model_size);
    Module.HEAPU8.set(imageData.data, imageDataPtr);

    Module.HEAPU8.set(pixels_fbo, imageDataGlPtr);

    Module._processImage(imageDataPtr, model_size, model_size, imageDataGlPtr, currentDataSetIndex);
    pasteResult(rect, pixels_fbo);
}
