// Microphone capture as 16 kHz, 16-bit mono chunks of 1024 samples (64 ms).
// The microphone stays open between turns, so there is no new permission prompt or start-up
// delay each time; stop() releases it.
const workletCode = `
class PCMProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.size = 1024;
    this.buf = new Int16Array(this.size);
    this.n = 0;
  }

  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (!channel) return true;
    for (let i = 0; i < channel.length; i++) {
      let s = channel[i] * 32767;
      s = s > 32767 ? 32767 : (s < -32768 ? -32768 : s);
      this.buf[this.n++] = Math.round(s);
      if (this.n === this.size) {
        this.port.postMessage(this.buf, [this.buf.buffer]);
        this.buf = new Int16Array(this.size);
        this.n = 0;
      }
    }
    return true;
  }
}

registerProcessor('pcm-processor', PCMProcessor);
`;

class PCMAudioRecorder {
  constructor() {
    this.audioContext = null;
    this.moduleReady = null;
    this.stream = null;
    this.source = null;
    this.node = null;
    this.sink = null;
    this.audioCallback = null;
  }

  get running() {
    return !!this.node;
  }

  async connect(audioCallback) {
    this.audioCallback = audioCallback;
    if (this.node) return;

    if (!this.audioContext || this.audioContext.state === 'closed') {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      this.audioContext = new Ctx({ sampleRate: 16000, latencyHint: 'interactive' });
      this.moduleReady = null;
    }
    if (this.audioContext.state === 'suspended') {
      await this.audioContext.resume();
    }
    if (!this.moduleReady) {
      const url = URL.createObjectURL(new Blob([workletCode], { type: 'application/javascript' }));
      this.moduleReady = this.audioContext.audioWorklet.addModule(url).finally(() => URL.revokeObjectURL(url));
    }
    try {
      await this.moduleReady;
    } catch (e) {
      this.moduleReady = null;
      throw e;
    }

    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
    this.source = this.audioContext.createMediaStreamSource(this.stream);
    this.node = new AudioWorkletNode(this.audioContext, 'pcm-processor', {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      channelCount: 1,
    });
    this.node.port.onmessage = (event) => {
      if (event.data instanceof Int16Array) this.audioCallback?.(event.data);
    };
    // Keep the node in a running graph without making any sound.
    this.sink = this.audioContext.createGain();
    this.sink.gain.value = 0;
    this.source.connect(this.node);
    this.node.connect(this.sink);
    this.sink.connect(this.audioContext.destination);
  }

  stop() {
    if (this.node) {
      this.node.port.onmessage = null;
      this.node.disconnect();
      this.node = null;
    }
    this.sink?.disconnect();
    this.sink = null;
    this.source?.disconnect();
    this.source = null;
    this.stream?.getTracks().forEach((track) => track.stop());
    this.stream = null;
    if (this.audioContext && this.audioContext.state === 'running') {
      this.audioContext.suspend().catch(() => {});
    }
  }
}

window.PCMAudioRecorder = PCMAudioRecorder;
