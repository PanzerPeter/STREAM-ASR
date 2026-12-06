# Demo

## Purpose
The user-facing app for the released model: a local web UI to upload an audio file, or speak into
the microphone and watch partial transcripts stream in. A fresh clone runs it with no flags.

## Entry Point
- Type: CLI (`serve_demo.py`) → `DemoServer_Handler.build_app` (FastAPI/uvicorn)
- Input: CLI flags `--checkpoint`, `--tokenizer`, `--host`, `--port`, `--lm-weight` (alpha),
  `--ilm-weight` (beta, the ILME subtraction), `--length-bonus`, `--lm-checkpoint`,
  `--lm-tokenizer`, `--beam-size`, `--no-lm`, `--no-browser`
- Output: an HTTP/WebSocket service on `http://127.0.0.1:8000`, opened in the default browser

| Route | Method | Flow |
|---|---|---|
| `/` | GET | serves `static/index.html` (self-contained UI, inline CSS/JS) |
| `/config` | GET | the resolved decode settings → `{version, device, checkpoint, beam_size, lm, chunk_ms, offline_max_s}` (`lm` is `null` when no LM is attached); read-only |
| `/transcribe?mode=auto\|offline\|streaming&lm=1` | POST (multipart) | uploaded WAV/FLAC/OGG/MP3 → `load_audio_bytes` → `StreamingDecoder_Handler.decode_waveform` → `{text, rtf, seconds, decode_s, mode}`; uploads over 64 MiB are rejected 413 on the read, since a file is held whole in memory before it can be decoded |
| `/stream?lm=1` | WebSocket | binary 16 kHz mono float32 PCM frames → `StreamingSession.accept_audio` → `{partial}`; a text `__eof__` frame → `decode_waveform` of the session buffer (mode `auto`) → `{final, rtf, seconds, mode}` |

## Data Ownership
- Consumes artifacts: `data/checkpoints/transducer_avg.pt` and `lm_best.pt` when they exist (the
  training workflow), else `release/stream-asr-vX.Y/{model,lm}.safetensors`; the tokenizers always
  come from the release folder (tracked, identical to `data/tokenizer/`).
- Produces: the release `.safetensors` files, downloaded from the GitHub release matching
  `src.__version__` on first run when absent, verified against the folder's tracked `SHA256SUMS`
  (a mismatch is deleted, an interrupted download stays a `.part`).

## Shared Kernel
- `Config_Adapter.get_config().decode`: defaults for the beam and rescoring weights.
- `AudioIO_Adapter.load_audio_bytes`: decoding an uploaded file held in memory.

## Notes
The slice is pure transport and composition, and owns no ASR logic. It loads the model once and
drives the Decode slice's public entry points, exactly as Evaluate does (the model definitions and
checkpoints are the artifact contract; no trainer or decode internals are imported).

Every transcript leaving the server passes through `TranscriptFormat.format_transcript`: the
tokenizer is trained on LibriSpeech's upper-case unpunctuated text, so a raw decode reads
`MISTER QUILTER IS THE APOSTLE`. The pass lower-cases, restores the leading capital and the pronoun
"I", and stops there, because proper nouns and sentence boundaries are unrecoverable from
unpunctuated output and guessing them would misreport what the model said. It is display-only: the
Decode slice still emits corpus-cased text, so Evaluate's WER stays comparable.

Live partials come from the causal streaming encoder (bounded `decode.left_context` cache) plus
label-looping greedy RNN-T decoding (`StreamingSession`), so they appear mid-utterance. On endpoint
the partials are replaced by the beam-search result over the whole recording: the "revise on
endpoint" policy (`MODEL_ARCHITECTURE.md` §7.4), a demo choice that is never part of a reported
streaming WER.

Mode `auto` (files and the microphone's final) decodes offline up to `OFFLINE_MAX_S` (30 s) and
streaming beyond. Training utterances stop at ~35 s, so full context over minutes of audio is out
of distribution and quadratic in attention memory; the streaming pass's bounded left context
handles any length. The LM switch picks between two handlers that share one model: one with the
LM attached, one acoustic-only, so both can be compared on the same audio without a restart.
`chunk_ms` is `decode.chunk_size` 25 Hz frames x 40 ms. The browser captures at a 16 kHz
`AudioContext`, which keeps resampling off the live server path. The capture graph ends in a **muted** gain node:
a `ScriptProcessor` only fires while something downstream pulls it, but pulling through
`ctx.destination` plays the microphone back through the speakers, which the model then transcribes
alongside the speaker (and howls without headphones). A level meter reads the same stream through an
`AnalyserNode`, because otherwise an empty transcript cannot be told apart from a dead microphone.

The page opens with `/config` and renders it as a strip of chips above the cards. `serve_demo`
prints the same line at startup, which is invisible to whoever is looking at the browser: a run that
fell back to the `alpha = 0` regression lock, or to `transducer_best.pt` instead of the averaged
checkpoint, only sounds slightly worse. The strip is display-only, and the weights stay CLI flags,
so what the page reports is always what the process was started with.

The weight flags default to the model card's shipped setting `0.8 / 0.3 / 0.75`, not to
`config/decode.yaml`, whose zeros are the evaluation's regression lock. Startup prints the resolved beam/LM settings, which makes a silent fallback to acoustic-only visible. Binds
`127.0.0.1` only, with no auth. Runs on GPU if available, else CPU, and the model is held resident
for the process lifetime.
