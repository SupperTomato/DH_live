# Fast realtime web demo

This branch adds a lighter, faster way to run the realtime web demo. Speech-to-text, the chat
model and the voice all come from one OpenAI-compatible API, so the machine that runs it needs
no graphics card and no local models. It only serves the web page; the visitor's browser draws
the face with WebAssembly and WebGL. A small mini PC is plenty.

## What is different from the upstream demo

Server (`web_demo/server_fast.py`, `web_demo/voiceapi/cloud.py`)
- Fully asynchronous: a slow reply never holds up other requests.
- Replies are cut into sentences while the chat model is still writing. The first piece is
  short so the face starts talking sooner; up to three sentences are voiced at once and
  played in order, with no fixed waits. A period followed by a lowercase word (as in
  "5 p.m. today") does not end a sentence, so the voice does not pause mid-sentence.
- Early speech-to-text: when you pause briefly, the server already transcribes what you said,
  so the text is usually ready the moment your turn ends.
- Silence is trimmed from each voice clip, keeping 50 ms before the first loud sound (soft first
  sounds such as "h", "f" and "s" start below the loudness test) and 110 ms after the last, with
  8 ms fades at the cut ends so they cannot click. The audio is then resampled to the 16 kHz the
  face engine wants.
- The page remembers the conversation and sends recent turns with each question.
- The 4.6 MB WebAssembly file and the scripts are sent gzip-compressed and revalidated, so
  reloads are instant and updates still show up.
- HTTPS with a local certificate authority (browsers only allow the microphone on HTTPS),
  plus optional plain HTTP on 127.0.0.1 only. Runs on uvloop when it is installed.

Browser (`web_demo/static/js/`)
- Each video frame goes to the graphics chip once. Upstream copied every frame through two
  canvases and read it back from the graphics chip, which is slow on phones and small PCs.
- The face engine's two input pictures (the face area and the face mesh) and the frame-number
  marker are drawn in one pass and read back from the graphics chip together: one wait per
  frame where the browser reports frame times, two otherwise, instead of three. On an Intel
  UHD 630 test machine the work per frame went from about 15.9 ms to 14.0 ms; about 8.6 ms
  of what is left is the face engine's own WebAssembly math.
- `requestVideoFrameCallback` gives the exact video frame, so the mouth stays in step with
  the body. If a browser lacks it or it misbehaves, the page falls back to a timer, and after
  repeated errors to the original CPU path.
- Fixed a lip-sync slip where the video loops back on itself (forward, then backward).
- Per-frame matrices and shader settings are cached instead of rebuilt 25 times a second.
- The character video and face data start downloading while the face engine is still
  loading, and the page preloads the engine, so start-up is shorter.
- Switching characters during start-up no longer breaks the page, and a failed switch goes
  back to the previous character.
- The microphone is read in an AudioWorklet at 16 kHz (the old ScriptProcessor is gone),
  with pause detection, an optional barge-in (talk over the avatar to stop it) and typed
  questions.
- Your turn ends by what you said, not only by silence. After a short pause the server
  transcribes what you said so far; if it ends a sentence or a question the avatar answers
  at once, and if it stops on a word people rarely finish on ("and", "the", "because", "um",
  a comma) the page waits up to 1.5 s for you to go on instead of cutting you off at 0.7 s.
  On a test with recorded speech and the speech-to-text's usual 0.3 s answer time, a
  one-second thinking pause after "going to the" no longer ended the turn, and questions were
  answered about 60 ms sooner. Soft word endings right
  after speech count as talking (the Silero voice detector's own start and keep levels, 0.5
  and 0.35), so the quiet time is measured from where the words really stop.
- Going on after a pause: if you talk again while the avatar is still preparing its answer (it
  is silent then), the answer is dropped and what you said before and after the pause goes out
  as one message, in one chat bubble. A cough does no harm: with no new words, the first part is
  simply asked again. With `bargein=1`, talking while it prepares carries on in the same way
  instead of interrupting; talking while it speaks still interrupts.
- The last 320 ms before your speech starts are always sent along, also when you answer right as
  the avatar stops talking, so your first syllable is not cut off. The browser's echo
  cancellation keeps the avatar's own voice out of it.
- The lip engine starts every sentence fresh. Clearing its sound never cleared its memory of the
  sentence before, which changed how the next sentence started by up to 12 on its own scale
  (about a quarter of the jaw's range), even after six seconds of silence. The page now wipes
  that memory before each sentence, which gives exactly what a freshly loaded engine gives
  (checked bit for bit). The engine also gets only the sound now, not the WAV file's header,
  which it read as sound and which moved the lips by about 10. Sound at other rates (22, 24 or
  48 kHz, stereo, 24-bit or floating point) is converted to 16 kHz in the page with a filter
  shaped like the server's (soxr), which keeps the top of the speech band that the engine relies
  on.
- A sharper face: the face engine redraws the whole face box, but outside the mouth and the
  parts the jaw moves it only gives back a slightly blurred copy of the video (for a smaller face
  box, scaled up and back down). The page now pastes only what the engine really changes,
  following the engine's own movement map with a soft edge, so the nose, eyes, skin and hair keep
  the video's full detail while the chin and jaw still move freely. The MatesX mark is drawn
  exactly as before. Pasted parts fade back to the video over 20 frames after they stop moving,
  so the edge does not flicker. It costs under 1 ms per frame; `paste=box` goes back to pasting
  the whole box.
- Reply audio is parsed directly instead of through `decodeAudioData`, which is slow on
  some phones.
- Green-screen removal made for the pure green the character tool lays the person over: it
  works out how much of each edge pixel is person and how much is screen and takes the
  screen's share away. Near the outline it also removes the green tint the screen throws on
  skin and hair and borrows colour from just inside, so there is no green or olive rim and
  loose hair strands blend into the room. It costs about 2 ms per frame on an Intel UHD 630.
- The room behind the character fills the whole window, slightly out of focus like a camera,
  and the character stands on the bottom edge at full height. Where a character's video cuts
  them off at the side (wide shoulders, a long robe), they fade out softly instead of ending in
  a hard straight line.

## Quick start (Linux with systemd)

```bash
git clone -b optimized <this repository's URL> DH_live
cd DH_live
deploy/install.sh
nano ~/.config/dh-live/config.env      # API address, key file, models and voices
systemctl --user restart dh-live
```

`install.sh` makes a Python environment with the few packages in `requirements_fast.txt`,
copies `config.example.env` to `~/.config/dh-live/config.env`, makes an HTTPS certificate for
this machine's addresses, and installs a user service called `dh-live` that keeps the server
running. To start it at boot without anyone logging in, run once:
`sudo loginctl enable-linger $USER`. If a firewall is on, open the port (8888) for your home
network only.

Open `https://<this machine's address>:8888/` on a phone or laptop on the same network, tap
the bar at the bottom and talk.

Useful commands:

```bash
systemctl --user status dh-live        # is it running?
journalctl --user -u dh-live -f        # live log, with timings for every turn
systemctl --user restart dh-live       # after changing settings or updating the code
```

Without systemd, run it by hand from the repository root:
`python web_demo/server_fast.py --port 8888 --cert server.crt --key server.key`
(with the settings exported as environment variables).

## Trusting the certificate

The certificate comes from your own small certificate authority (CA), so a device warns about
it until it trusts that CA. Either tap through the warning once (the microphone still works,
but some browsers ask again each visit), or install the CA once per device:

- Open `https://<address>:8888/ca.crt` and download the file. Check that its SHA-256
  fingerprint matches the one `make_cert.sh` printed.
- iPhone and iPad: open the downloaded profile in Settings, install it, then switch it on in
  Settings > General > About > Certificate Trust Settings.
- Android: Settings > Security > Encryption & credentials > Install a certificate >
  CA certificate (the menu names differ a little between phones).
- Windows: open the file > Install Certificate > Current User > place it in "Trusted Root
  Certification Authorities".
- macOS: open the file in Keychain Access, then set it to "Always Trust".

The server certificate lasts 820 days. Run `deploy/make_cert.sh ~/.config/dh-live/tls <your
addresses>` again before then (or when the machine gets a new address) and restart the
service; devices keep trusting the same CA.

## Page options

Add them to the address, for example `https://<address>:8888/?fps=1&silence=900`.

| Option | What it does |
|---|---|
| `fps=1` | shows frames per second, the work time per frame and the drawing mode |
| `silence=700` | quiet time in milliseconds that ends your turn (300 to 3000) |
| `hold=1500` | quiet time that ends your turn when you stop mid-sentence (the silence time to 4000; 0 switches it off) |
| `early=0` | switches off early speech-to-text during short pauses, and with it the mid-sentence hold |
| `bargein=1` | lets you interrupt the avatar by talking (use headphones) |
| `rvfc=0` | uses a timer instead of `requestVideoFrameCallback` |
| `gpu=0` | uses the original CPU drawing path |
| `onepass=0` | makes the face engine's two input pictures in separate steps, as upstream does |
| `paste=box` | pastes the face engine's whole face box over the video, as upstream does, instead of only the parts it changes |
| `mouth=engine` | the original lip movement: one engine step per drawn frame, no shaping |
| `mouthgain=1.25` | how much livelier the lips move than the engine's own numbers (0.5 to 2.5) |
| `mouthjaw=1.6` | the same for how far the jaw opens (0.5 to 3) |
| `mouthsmooth=0.1` | smoothing between 40 ms mouth steps (0 to 0.33) |
| `mouthlead=0` | extra milliseconds to show the mouth before the sound, on top of its own timing (-300 to 300) |
| `mouthguard=0` | switches off the soft limits on lip pressing and very wide openings |
| `key=classic` | uses the original green-screen removal |
| `bgblur=3` | how soft the room behind the character looks, in pixels (0 = sharp, up to 12) |
| `sidefade=0.05` | how far a character cut off by the video's side fades out, as a share of its width (0 = hard edge, up to 0.2) |

How the lips work: each sentence's whole mouth track is worked out as soon as its sound arrives
(a few milliseconds), smoothed lightly without delay, made livelier around the engine's
closed-mouth shape, and then shown according to the sound the visitor actually hears (the sound
card's own clock, including its delay). Each video frame gets the shape for the moment it is on
screen, read from a smooth curve through the 40 ms steps, so quick lip moves are not blunted.
Soft limits stop the lips pressing together harder than at rest (the engine does that after every
sentence) and stop yawn-like openings. The mouth therefore stays in step on slow devices and when
frames are dropped, which the original one-step-per-frame method could not do.

What the engine tests showed (two recorded replies, the engine run outside the browser):
loudness barely changes its output (the same sentence 12 dB quieter gives almost the same mouth
movement, correlation 0.99), its steps are smooth (almost all movement is below 6 Hz), and on real speech it moves
the mouth 20 to 30 ms before the sound, which is natural. Its memory of the last sentence does
not fade on its own (it was still there after six seconds of silence), so the page wipes it
before every sentence and then gives the engine a one-second silent lead-in to settle from, the
same way each time. It relies on the top of the speech band: cutting everything above 7.4 kHz
moves the mouth by up to 5 on its scale. Its built-in lip guard is simple: whenever the raw
shape is a closed or nearly closed mouth, it shows the average of that shape and the last open
one instead. That softens closures such as "p", "b" and "m", and switching it on and off makes
the biggest single-step jumps (about 45 on the engine's scale, against 25 to 32 without it). A
gradual version did not clearly help, so it is left as the engine does it.

## Settings

All settings are environment variables, read from `~/.config/dh-live/config.env` by the
service. `deploy/config.example.env` explains each one. The main ones:

| Variable | Meaning |
|---|---|
| `DH_API_BASE` | base address of the OpenAI-compatible API, including `/v1` |
| `DH_API_KEY_FILE` | a file holding only the API key (or `DH_API_KEY` for the key itself) |
| `DH_LLM_MODEL` | chat model (`DH_LLM_FALLBACK`: a backup model for when it fails) |
| `DH_STT_MODEL` | speech-to-text model (`DH_STT_LANGUAGE` adds a language hint) |
| `DH_TTS_MODEL` | voice model |
| `DH_TTS_VOICES` | voices in the page's Voice menu: `Label\|voice` or `Label\|model\|voice`, comma separated; a label with (male) or (female) is picked automatically for a fitting character |
| `DH_TTS_FALLBACK` | a backup voice, same format, for when a voice request fails |
| `DH_SYSTEM_PROMPT_FILE` | a text file with the avatar's personality |

## Your own character

1. Record a short video of the person (the upstream README explains what works best), then
   prepare it on a computer with the full upstream environment (`requirements.txt`; a CPU
   build of PyTorch is enough):
   ```bash
   python data_preparation_mini.py video_data/me/video.mp4 video_data/me --matting
   python data_preparation_web.py video_data/me
   ```
2. Copy the result, `video_data/me/assets`, to a new folder such as
   `web_demo/static/assets6` on the server.
3. Add it to the Character menu in `web_demo/static/MiniLive_RealTime.html`:
   `<option value="assets6">Me</option>`
4. Reload the page.

The MatesX logo stays on the video unless you get an authorization from matesx.com; see the
upstream README.
