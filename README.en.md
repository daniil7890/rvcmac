# RVCMac

[Русский](README.md) | **English**

[![Build](https://github.com/daniil7890/rvcmac/actions/workflows/build.yml/badge.svg)](https://github.com/daniil7890/rvcmac/actions/workflows/build.yml)
[![Release](https://img.shields.io/github/v/release/daniil7890/rvcmac)](https://github.com/daniil7890/rvcmac/releases)

A native RVC voice changer for Apple Silicon Macs. Your voice is converted in real time, locally: the models run through Core ML on the Neural Engine and GPU. No PyTorch, browser or server is involved while it runs.

<p align="center"><img src="app/Resources/AppIcon.png" width="128" alt="RVCMac"></p>

## Features

- RVC v1/v2 with pitch (f0), 32/40/48 kHz, `.index` and Protect. Models without pitch (nono) are not supported yet.
- Output to any device: speakers, headphones, [BlackHole](https://github.com/ExistentialAudio/BlackHole) for Discord and OBS.
- Voice profiles and live voice switching without stopping audio.
- Mute, push-to-talk and global hotkeys; control from the menu bar.
- Stop without blocking the UI: the processing thread and the device stop in the background, and the session report is written after the teardown completes.
- A Diagnostics window: total latency with a breakdown, per-stage timing, underruns, device buffers and latency, CPU and memory, plus a benchmark and report comparison.
- English and Russian interface.
- One download: the app sets up its model converter by itself on the first import. Python and the FCPE weights are pinned by SHA-256.

### What's new in 0.3.0

- **Stop no longer blocks the UI.** The button, ⌥⌘R and the menu item return immediately; joining the processing thread and stopping the device move to the background. A new start waits for the teardown, and "Quit" in the menu bar waits for it too, so the session report gets written.
- **Input no longer lags behind.** When the engine cannot keep up, the oldest input is dropped instead of piling up. The ~1 GB/min memory leak is closed.
- **One engine.** A repeated start or a device change no longer creates a second engine. Stop cancels a model load in progress.
- **Profiles survive.** An unreadable profiles file is moved aside as `profiles.corrupt-<date>.json` instead of being overwritten.
- **Clicks.** Underrun and trim splices, bypass and gain now ramp.
- **Diagnostics.** The session report carries the input and output buffer sizes, the device input latency separately, dropped telemetry rows and a callback counter.
- **Converter.** The FCPE weights download in the standalone Python is fixed (TLS); the weights and Python are pinned by SHA-256.
- **Tools.** An offline harness, a queue model with live-session replay, quality metric scripts and a blind A/B kit.

### Latency in practice

Live sessions on 2026-12-17 with 0.3.0 ([docs/BENCHMARKS.md](docs/BENCHMARKS.md), Russian): MacBook Air M2, macOS 27.2.1, CPU compute, block / context / crossfade 50 / 550 / 30 ms.

| Session | Input | Total latency (p50) | Block processing (p50 / p99) | Underruns |
|---|---|---|---|---|
| 631 s, 12625 blocks | virtual cable (VB-Cable) | 196 ms | 22.1 / 27.1 ms | 0 |
| 5391 blocks | built-in microphone | 252 ms | 30.9 / 46.1 ms | 43 events |

Total latency is the path from sound at the microphone to sound at the output: the algorithm (block + crossfade), processing, the output queue and device latency. In the second session 51 ms of the 252 ms is the microphone's own input latency (the virtual cable reports none), and that session ran with Low Power Mode on.

These are not the defaults: the app starts with 250 / 500 / 100 ms and "Neural Engine + GPU". In a 30-minute run on the M2 (100 / 500 / 50 ms) the block p50 was 35.0 ms on CPU against 68.2 ms on ANE+GPU ([docs/AUDIT_030.md](docs/AUDIT_030.md), 10.6). Diagnostics shows the numbers for your Mac.

### Known limitations

- **Pitch quality is not closed.** The "Quality" batch target (F0 median error ≤ 50 cents, frames off by more than 100 cents ≤ 10%, octave errors ≤ 5%) was not reached: on the reference runs at pitch +12 the median is 70–100 cents and 39–49% of the frames are off by more than 100 cents. The cause is still open ([docs/PLAN_CONTEXT.md](docs/PLAN_CONTEXT.md), §8).
- **Microphone start.** In the 2026-12-17 measurement 1.4 s of input was skipped at session start.

## Install

1. Download `RVCMac-…-arm64.zip` from [Releases](https://github.com/daniil7890/rvcmac/releases), unzip it and move `RVCMac.app` to Applications.
2. The build is ad-hoc signed, without an Apple Developer ID, so macOS will refuse to open it. Remove the quarantine flag once:
   ```bash
   xattr -dr com.apple.quarantine /Applications/RVCMac.app
   ```
3. Open RVCMac and press **Import…**. On the first import the app offers to download its converter: Python and libraries, about 1 GB, once. The first conversion also fetches the ContentVec and FCPE weights, about 400 MB.

No Homebrew, Python or repository clone is needed.

**Requirements:** Apple Silicon Mac, macOS 14 or later. Discord and OBS need [BlackHole](https://github.com/ExistentialAudio/BlackHole) (`brew install blackhole-2ch`).

### If the converter cannot download the weights

Symptom: `SSL: CERTIFICATE_VERIFY_FAILED` in the conversion log even though Python and the libraries installed fine. Cause: the standalone Python (python-build-standalone) ships no certificate store, so plain `urllib` cannot verify TLS. `pip` and `requests` carry their own CA set (certifi) — that is why they work and bare `urllib` does not. The converter uses certifi and falls back to the system `curl`; an explicit `SSL_CERT_FILE` is respected.

If the download still fails (locked-down network, proxy), place the file manually:

1. Download [fcpe_c_v001.pt](https://github.com/CNChTu/FCPE/raw/819765c8db719c457f53aaee3238879ab98ed0cd/torchfcpe/assets/fcpe_c_v001.pt) (~41 MB).
2. Put it at `~/Library/Application Support/RVCMac/cache/fcpe.pt` (for a source build: `cache/fcpe.pt` inside the repository).
3. Run the conversion again — the file is taken from the cache.

The weights' SHA-256 is pinned in the converter and checked both after download and when reading the cache. On a mismatch the file is NOT deleted: the cache is renamed to `fcpe.pt.unverified-<sha8>`, the conversion stops and both hashes are logged — the decision is yours (it may be a different checkpoint that earlier benchmarks were built with). Expected value: `b9aeaeb673436eeda50ceafd632aa681aa63417e52eae4207503d180c9b10015`. Every conversion logs the weights' source (okada/cache/download/pip) and actual SHA-256; when a built fcpe is reused, they are read from `fcpe.json`.

## Quick start

1. **Import…** → choose a `.pth` or `.safetensors`. A `.index` in the same folder is picked up automatically; otherwise attach it with **Index…**.
2. **Latency:** keep the defaults — 250 / 500 / 100 ms. If the model is not built for these settings yet, press **Build**.
3. **Audio:** input is your microphone, output is BlackHole 2ch. In Discord or OBS pick BlackHole as the microphone.
4. **Start.** A cold start on CPU takes about 0.1 s (measured 2026-12-17: models 60–119 ms, first block 28–39 ms). The very first run of a model can take longer while the Neural Engine compiles it; after that it comes from the cache.

## Usage

- **Sound** — pitch, silence gate, volume, Index and Protect. Everything changes on the fly.
- **Tuning latency.** The bottom line shows the processing time per block. Lower the block size while the line stays green and the underrun counter in Diagnostics does not grow. Context is the window length ContentVec and FCPE see: a longer one is more stable but takes longer to process. The pickers offer blocks from 50 to 500 ms; the 50 / 60 / 70 ms steps are designed for the Neural Engine grid (F = 64 frames) with 530 / 540 / 550 ms of context and a 30 ms crossfade.
- **Bypass** passes audio straight through so you can check the routing. **Mute** and **Push-to-talk** silence the output with a short ramp, without clicks.
- **Profiles** store the voice, latency, compute units and sound parameters. Between voices with the same latency settings the switch happens without stopping: the new voice is prepared in the background and crossfaded in. An unreadable profiles file is never overwritten — it is moved aside and the log says where.
- **Stop** (button, ⌥⌘R, menu) returns immediately: the processing thread and the device stop in the background. Stop also cancels a model load in progress.
- **Hotkeys** work system-wide and are set in Settings (⌘,). Defaults: start/stop ⌥⌘R, mute ⌥⌘M, bypass ⌥⌘B. Push-to-talk and "next profile" are assigned there too.
- **Menu bar** — status, mute, bypass and profiles. The app can stay there after the window is closed.
- **Language** follows the system, or set it in Settings.

### Diagnostics and benchmark

The **Diagnostics** button at the bottom of the main window:

- **Live** — total latency p50/p95/p99 and its parts: capture-to-playback pipeline, algorithmic, devices (input and output separately), output queue. Per-stage timing: ContentVec, FCPE, index, NSF, synthesizer, SOLA. Underruns, overflows, skipped input, trimmed output, dropped telemetry rows, CPU, memory, thermal state and a chart. "Save session report" writes JSON and CSV; the report of the last session can also be saved after stopping.
- **Benchmark** — a repeatable test on an audio file or a built-in signal. Cold start is measured separately, then a warm-up and several real-time-paced runs. The output can be saved as WAV for listening.
- **Compare** — two reports side by side with deltas. The window warns when their settings differ.

The measurement method and the audio path audit are in [docs/AUDIT.md](docs/AUDIT.md) (Russian); the measurements are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md) (Russian).

## How it works

```
mic ─► Core Audio ─► 16 kHz ─► ContentVec (Core ML, GPU) ─► index (Accelerate) ─┐
                          └──► FCPE (Core ML, GPU, fp32) ─► f0 / NSF sine ──────┤
                                          RVC synthesizer (Core ML, ANE) ◄──────┘
                                          └─► resampling ─► SOLA crossfade ─► output
```

- **Converter** (`converter/convert.py`, Python) turns an RVC model, ContentVec and FCPE into `.mlpackage` files. Shapes are fixed for the chosen latency (static tensor shapes). Before saving, the converter checks the Core ML output against PyTorch.
- **App** (`app/`, Swift) captures and plays audio through HAL IOProcs. The audio callbacks take no locks and allocate nothing: data goes through lock-free rings on C11 atomics (`RVCMacRT`). Inference runs on its own thread. The `.index` search is exact, via `cblas_sgemm`. Blocks are joined with SOLA, as in RVC WebUI and w-okada.
- **Compute units** are chosen in Settings: "Neural Engine + GPU" (default), "Neural Engine", "GPU", "CPU".
- **Input queue.** When the engine cannot keep up, the oldest input is dropped, so latency does not grow with the queue.
- **Teardown.** Joining the processing thread and stopping the device happen on a background queue: the UI does not wait, and the session report is assembled once the teardown has completed.
- **First run.** The converter scripts ship inside `RVCMac.app`. Python is downloaded from [python-build-standalone](https://github.com/astral-sh/python-build-standalone); its SHA-256 is pinned in the build and checked after download. The FCPE weights' SHA-256 is pinned in the converter. The libraries go into a separate environment in the data folder.

## Privacy and security

- Audio is processed locally only. No audio goes into logs or reports; a WAV is saved only when you enable it in the benchmark.
- Device names and file paths are left out of reports by default.
- A `.pth` file is a pickle and can execute code when loaded, so models are opened in safe mode (`weights_only=True`). If a file holds more than plain weights, the app asks whether you trust its source. Prefer `.safetensors` when available.
- The network is used only for the one-time converter setup and the ContentVec/FCPE weights. Voice models are never downloaded automatically.

## Where data lives

Voices, profiles, reports, the log and the converter environment are kept in `~/Library/Application Support/RVCMac`. To open it: Settings → Model converter → Open data folder.

To remove everything, delete `RVCMac.app` and that folder. If voices from version 0.1 live in `~/projects/rvcmac` and the new folder does not exist yet, the app keeps using them from there.

## Building from source

Command Line Tools are enough (`xcode-select --install`); full Xcode is not needed.

```bash
git clone https://github.com/daniil7890/rvcmac.git
cd rvcmac
bash scripts/build_app.sh            # local build: data lives in the repository folder
open RVCMac.app

bash scripts/build_app.sh --release 0.3.0   # like a release: data in Application Support + dist/*.zip
```

Converter from the Terminal (needs Homebrew `python@3.12`):

```bash
bash scripts/setup_converter.sh ~/Downloads/voice/model.pth   # environment + first model
venv/bin/python converter/convert.py import --model model.pth [--index added_x.index]
venv/bin/python converter/convert.py config --name model --block-ms 250 --extra-ms 500 --crossfade-ms 100
venv/bin/python converter/convert.py index  --name model --index added_x.index
```

The offline harness is the same pipeline without an audio device, on a file or on a synthetic signal:

```bash
cd app
swift run -c release rvcmac-harness --synthetic 10 --voice NAME --block 50 --extra 550 --crossfade 30 --compute cpu
```

Pass `--input FILE` instead of `--synthetic` to use your own audio. The test WAVs in `TestAudio/` are not part of the repository.

The 0.4.0 development branch supports [local SwiftF0 evaluation](docs/SWIFTF0.md). New profiles still use FCPE by default pending quality validation.

To [check the upper range of a voice](docs/VOICE_RANGE.md), stop live processing and open **Diagnostics → Range → Check range**. The test compares five tones without using the microphone, saving audio or changing the pitch setting.

To [check Core Audio stream formats](docs/HAL_MONITOR.md) after building, run `app/.build/release/rvcmac-harness --check-audio-devices` from the repository root. This command does not start the microphone or change device settings.

The unit tests (`cd app && swift test`, 182 tests) need XCTest, which only full Xcode provides, so they run in GitHub Actions on every push. The release archive is built only after the tests pass on the same commit.

### Layout

| Path | What is there |
|---|---|
| `app/Sources/RVCMac` | the app: UI, state, hotkeys, diagnostics, converter setup |
| `app/Sources/RVCMacEngine` | the engine without UI: audio I/O, pipeline, models, resampler, teardown |
| `app/Sources/RVCMacCore` | platform-independent logic: statistics, telemetry, reports, profiles, queue model, localization |
| `app/Sources/RVCMacRT` | real-time primitives in C: ring buffer, seqlock, atomics |
| `app/Sources/RVCMacHarness` | the offline harness (CLI) |
| `app/Tests` | unit tests |
| `converter/` | model converter to Core ML |
| `scripts/` | build, converter setup, quality metric scripts, CI |
| `docs/` | `AUDIT.md` — audio path audit; `BENCHMARKS.md` — measurements; `SPEC_030.md`, `AUDIT_030.md`, `PLAN_CONTEXT.md` — the 0.3.0 plan and audit |

## Credits and licenses

- The RVC model code in `converter/rvc_infer/` comes from [w-okada/voice-changer](https://github.com/w-okada/voice-changer) ([deiteris](https://github.com/deiteris/voice-changer) fork), MIT, see `converter/rvc_infer/LICENSE-voice-changer`. It originally derives from [RVC-Project](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI).
- [ContentVec](https://github.com/auspicious3000/contentvec) and [FCPE](https://github.com/CNChTu/FCPE) weights are downloaded during conversion and are not part of this repository.
- Python builds come from [python-build-standalone](https://github.com/astral-sh/python-build-standalone).
- All other code is MIT (see `LICENSE`). Written together with Claude (Anthropic).

Only use voice models you have the rights to, and don't impersonate real people.
