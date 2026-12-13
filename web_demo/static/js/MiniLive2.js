// ==================== Main settings ====================
let CONFIG = {
    showFPS: false,              // show speed figures (or add ?fps=1 to the page address)
    chromaKeyEnabled: true,      // remove the green screen behind the character
    backgroundVideoSrc: "background/bg.mp4",  // background video (used with green-screen removal)
    videoSrc: "assets/01.mp4",                // default character video
    dataSrc: "assets/combined_data.json.gz",   // default character data
    // green-screen removal
    chromaKey: {
        keyColor: { r: 0.0, g: 1.0, b: 0.0 },  // colour to remove (green)
        similarity: 0.4,      // smaller values remove less
        smoothness: 0.1,      // larger values give softer edges
        spill: 0.5            // reduces green fringes on the character
    }
};
// ==================================================
// Page options:
//   ?fps=1   show speed figures on the video
//   ?rvfc=0  time frames with the page timer instead of the video's own frame callbacks
//   ?gpu=0   use the original frame path (a full CPU copy of every video frame)
const PAGE_PARAMS = new URLSearchParams(window.location.search);
if (PAGE_PARAMS.get('fps') === '1') CONFIG.showFPS = true;
const ALLOW_GPU_PATH = PAGE_PARAMS.get('gpu') !== '0';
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
window.dhStats = { mode: 'starting', fps: 0, workMs: 0, frames: 0, errors: 0 };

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

    const vertexShaderSource = `#version 300 es
        in vec2 a_position;
        in vec2 a_texCoord;
        out vec2 v_texCoord;

        void main() {
            gl_Position = vec4(a_position, 0.0, 1.0);
            v_texCoord = a_texCoord;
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
        out vec4 outColor;

        void main() {
            vec4 fg = texture(u_foreground, v_texCoord);

            vec3 keyColor = u_keyColor;

            float diff = distance(fg.rgb, keyColor);
            float mask = smoothstep(u_similarity, u_similarity + u_smoothness, diff);

            float spill = max(0.0, fg.g - max(fg.r, fg.b)) * u_spill;
            vec3 color = fg.rgb - spill * keyColor;

            float edgeMask = smoothstep(u_similarity * 0.5, u_similarity, diff);
            color = mix(color, fg.rgb, edgeMask * 0.5);

            outColor = vec4(color, mask);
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

    updateChromaKeySettings();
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
}

function processChromaKey(foregroundSource) {
    if (!chromaKeyGl || !chromaKeyProgram) {
        return foregroundSource;
    }
    const g = chromaKeyGl;
    g.viewport(0, 0, chromaKeyCanvas.width, chromaKeyCanvas.height);
    g.clearColor(0, 0, 0, 0);
    g.clear(g.COLOR_BUFFER_BIT);

    g.useProgram(chromaKeyProgram);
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
// The green-screen shader never changes the red channel, which is all the marker uses.
function readFrameMarker(width, height) {
    chromaKeyGl.readPixels(width - 2, height - 2, 2, 2, chromaKeyGl.RGBA, chromaKeyGl.UNSIGNED_BYTE, markerRaw);
    markerTopDown.set(markerRaw.subarray(8, 16), 0);
    markerTopDown.set(markerRaw.subarray(0, 8), 8);
    return videoProcessor.decodeModuloFromPixels(markerTopDown);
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
    const frameIndex = clampFrameIndex(videoProcessor.findRealFrame(roughFrame, readFrameMarker(width, height)));

    ctx_video.clearRect(0, 0, width, height);
    ctx_video.drawImage(chromaKeyCanvas, 0, 0, width, height);
    processDataSet(frameIndex);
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
    } else {
        ctx_video.drawImage(lockedFrameCanvas, 0, 0, canvas_video.width, canvas_video.height);
    }

    processDataSet(currentFrameIndex);
    recordFrame(currentTime, performance.now() - start, 'cpu-copy');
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
        ctx_video.fillText(`FPS: ${stats.fps}  work: ${stats.workMs.toFixed(1)} ms  (${mode})`, canvas_video.width - 10, 20);
    }
}

async function initMemory() {
    const imageDataSize = model_size * model_size * 4; // RGBA
    imageDataPtr = Module._malloc(imageDataSize);
    imageDataGlPtr = Module._malloc(imageDataSize);
    bsPtr = Module._malloc(12 * 4); // 12 floats for blend shape
}

function processDataSet(currentDataSetIndex) {
    if (isPaused) {
        return;
    }
    const dataSet = dataSets[currentDataSetIndex];
    if (!dataSet) return;
    const rect = dataSet.rect;

    // Typed copies of this frame's points are made once and reused on every loop of the video.
    if (!dataSet._matrix) {
        dataSet._matrix = new Float32Array(dataSet.points.slice(0, 16));
        dataSet._subPoints = new Float32Array(dataSet.points.slice(16));
    }

    Module._updateBlendShape(bsPtr, 12 * 4);
    const bsArray = new Float32Array(Module.HEAPU8.buffer, bsPtr, 12);

    render(dataSet._matrix, dataSet._subPoints, bsArray);
    resizedCtx.clearRect(0, 0, model_size, model_size);
    resizedCtx.drawImage(canvas_video, rect[0], rect[1], rect[2] - rect[0], rect[3] - rect[1], 0, 0, model_size, model_size);

    const imageData = resizedCtx.getImageData(0, 0, model_size, model_size);
    Module.HEAPU8.set(imageData.data, imageDataPtr);

    Module.HEAPU8.set(pixels_fbo, imageDataGlPtr);

    Module._processImage(imageDataPtr, model_size, model_size, imageDataGlPtr, currentDataSetIndex);
    const result = Module.HEAPU8.subarray(imageDataPtr, imageDataPtr + imageData.data.length);
    imageData.data.set(result);

    resizedCtx.putImageData(imageData, 0, 0);
    ctx_video.drawImage(resizedCanvas, 0, 0, model_size, model_size, rect[0], rect[1], rect[2] - rect[0], rect[3] - rect[1]);
}
