# STREAM ASR

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11%20%2B%20CUDA%2012.8-ee4c2c.svg)](https://pytorch.org/)

**S**treaming **T**ransducer with **R**esidual-bounded **E**ncoder-**A**coustic **M**odeling: a
from-scratch streaming speech recognizer for English, trained end to end on LibriSpeech 960 h and
Common Voice English on a single 12 GB consumer GPU.

* **One model, two modes.** The same weights decode offline and streaming (320 ms chunks).
* **Small and fast.** 64.9 M parameters; streaming real-time factor 0.05 with beam search and LM
  rescoring, 11 to 14 ms to a first partial after each 320 ms chunk, and a constant 6.9 MB streaming state
  for any stream length.
* **Cheap to train.** 37.8 h from scratch on one RTX 5070, with no pretrained weights: the acoustic
  model sees only LibriSpeech and Common Voice.
* **Pure PyTorch.** No k2, icefall or external decoder: the banded RNN-T loss, Muon optimizer,
  label-looping decoder and beam search are all in this repository.

## Results

Test WER (%, offline / streaming) of STREAM ASR v3.0, `transducer_avg.pt` + STREAM-LM. Rescoring
weights are tuned on the matching dev set, never on test; Common Voice is the hard, accent-rich
condition.

| Decoding | LibriSpeech test-clean | LibriSpeech test-other | Common Voice test |
|---|---|---|---|
| greedy | 2.49 / 3.31 | 5.67 / 7.87 | 14.00 / 17.95 |
| beam 10 | 2.49 / 3.26 | 5.54 / 7.75 | 13.59 / 17.39 |
| beam 10 + LM + ILME | **2.17 / 2.59** | **4.90 / 6.42** | **12.30 / 15.20** |

Streaming is 320 ms chunks with 5.12 s of left context. On one RTX 5070: RTF 0.017 to 0.018 offline
and 0.045 to 0.049 streaming with the LM, 11 to 14 ms to first partial, about 0.1 s to finalize.
Full tables and the tuned weights are in
[MODEL_ARCHITECTURE.md §14.1](MODEL_ARCHITECTURE.md#141-results-measured-2026-12-0506).

### Against other models

![STREAM ASR v3.0 against published English ASR models](docs/benchmarks.png)

Every other figure is the authors' own: [icefall LibriSpeech results](https://github.com/k2-fsa/icefall/blob/master/egs/librispeech/ASR/RESULTS.md)
(Zipformer-M and the causal Zipformer at 320 ms, both trained on the same 960 h),
[NVIDIA FastConformer streaming](https://huggingface.co/nvidia/stt_en_fastconformer_hybrid_large_streaming_multi),
[Parakeet TDT 0.6B v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2),
[Moonshine](https://arxiv.org/abs/2410.15608) and the
[Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) for Whisper
large-v3. STREAM ASR's headline uses its own LM, the others do not; without it (small grey line in
each cell) it is within 0.25 points of the same-size Zipformer streaming on test-clean and level on
test-other. The large models win offline accuracy with 9 to 24× the parameters and 40× to 1,700×
the labelled audio; none of them streams.

### Version history

Test WER (%, offline / streaming), beam + LM + ILME, each release measured with its own weights.

| Version | Date | Params | Training | test-clean | test-other | Common Voice | What changed |
|---|---|---|---|---|---|---|---|
| **v3.0** | 2026-12 | 64.9 M | 37.8 h | **2.17 / 2.59** | **4.90 / 6.42** | **12.30 / 15.20** | lower LR, NorMuon, BPE-1024, self-conditioned CTC, MUSAN noise |
| v2.5 | 2026-11 | 63.1 M | 35.7 h | 2.29 / 2.88 | 5.46 / 7.19 | 13.42 / 16.80 | Common Voice data, wider stacks, reworked LM |
| v2.0 | 2026-11 | 36.7 M | 15.1 h | 2.64 / 3.18 | 6.51 / 8.87 | – | S2 encoder, banded RNN-T: v1.5's accuracy in under half the GPU time |
| v1.5 | 2026-10 | 55.3 M | ~33 h | 2.57 / 3.43 | 6.57 / 9.01 | – | amplitude bounds, 600k batches |
| v1.0 | 2026-08 | 55.3 M | ~11 h | 3.43 / 4.45 | 9.17 / 12.24 | – | first full 960 h release |

Training is acoustic-model GPU time on one RTX 5070 (v1.5 includes a 6.3 h BEST-RQ pretrain).
Each tag holds the code its weights need.

## Quickstart: the local app

```bash
git clone --branch v3.0 https://github.com/PanzerPeter/STREAM-ASR.git && cd STREAM-ASR
uv venv .venv --python 3.12 && uv pip install -r requirements.txt
.venv/bin/python -m src.slices.Demo.serve_demo
```

The first run downloads the weights from the v3.0 release (470 MB, checked against
`SHA256SUMS`) and opens `http://localhost:8000`: drop an audio file (WAV, FLAC, OGG or MP3, any
sample rate) or talk into the microphone and watch the transcript stream in. The page switches the
language model on and off and picks offline, streaming or automatic decoding per file; Space starts
and stops the microphone. It runs on a CUDA GPU when there is one, else on the CPU. `--no-lm` skips
the 210 MB LM, `--port` and `--no-browser` do what they say.

## Command line

```bash
V=release/stream-asr-v3.0
gh release download v3.0 -D $V -p '*.safetensors'
(cd $V && sha256sum -c SHA256SUMS)

.venv/bin/python -m src.slices.Decode.streaming_decode AUDIO.flac \
    --checkpoint $V/model.safetensors --tokenizer $V/bpe1024.model             # streaming
.venv/bin/python -m src.slices.Decode.streaming_decode AUDIO.flac --offline \
    --checkpoint $V/model.safetensors --tokenizer $V/bpe1024.model             # offline
```

The first command fetches the weights without the app. Input is 16 kHz mono speech. [release/stream-asr-v3.0/README.md](release/stream-asr-v3.0/README.md)
is the model card: files, LM rescoring (`--lm-weight` and the LM's own files)
and limitations.

## Train from scratch

Needs the LibriSpeech corpus under `data/{Train,Val,Test}` and Common Voice Scripted Speech 27.0
English extracted into `data/CommonVoice/`, about 350 GB of disk (both corpora, ~210 GB of feature
cache, the LM corpus) plus 95 GB for the Common Voice archive until it is extracted, network access
for the LM text (FineWeb-Edu), and a CUDA GPU. The recipe was built on an RTX 5070 (12 GB, Blackwell
sm_120, CUDA 12.8 wheels); `verify_env.py` checks for exactly that card, so edit its expected
capability on other hardware and re-run `scripts/profile_transducer_step.py` before trusting the
batch budgets.

```bash
uv venv .venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
python scripts/verify_env.py

# data: LibriSpeech + Common Voice manifests, BPE tokenizer, 2x speed-perturbed manifest,
# MUSAN noise manifest, CMVN, fp16 mel cache
PYTHONPATH=. python scripts/build_manifests.py
PYTHONPATH=. python scripts/build_cv_manifests.py
PYTHONPATH=. python scripts/train_tokenizer.py
PYTHONPATH=. python scripts/build_speed_perturb_manifest.py
PYTHONPATH=. python scripts/build_noise_manifest.py data/musan   # MUSAN, openslr.org/17
PYTHONPATH=. python scripts/compute_cmvn.py
PYTHONPATH=. python scripts/precompute_features.py

# transducer: 1.2M batches, ~38 h on an RTX 5070, then average the last five snapshots
python -m src.slices.TrainAcousticModel.train_transducer
PYTHONPATH=. python scripts/average_checkpoints.py --last-n 5

# STREAM-LM for rescoring (~7 h), then evaluate (tunes the LM weights on dev, reports on test)
python scripts/download_lm_text.py
PYTHONPATH=. python scripts/build_lm_corpus.py && PYTHONPATH=. python scripts/train_lm_tokenizer.py
PYTHONPATH=. python scripts/prepare_lm_data.py
python -m src.slices.TrainLanguageModel.train_lm
python -m src.slices.Evaluate.evaluate --clean
python -m src.slices.Evaluate.evaluate --other
python -m src.slices.Evaluate.evaluate --cv
```

[COMMANDS.md](COMMANDS.md) has every command and flag, the LM data preparation, and the failure
modes worth knowing first.

## How it works

![STREAM ASR architecture: S2 encoder, banded RNN-T heads and STREAM-LM rescoring](docs/architecture.png)

* **Encoder.** A three-rate U-Net with 20 blocks. Each block is gated QK-norm RoPE attention, then a
  conv-gated MLP on its result, each a residual step `x + β ⊙ rms_norm(y)` with a per-channel gate
  `β = 0.05 + 0.95 σ(b)`.
* **Amplitude bounded by construction.** Every stack entry and the output are weightless RMSNorms and
  the floored gates are the only learnable residual-path scale, so no activation can grow without
  bound and no parameter is ever projected or clamped.
* **Banded RNN-T.** After a 10k-batch warmup the joiner and loss run on 17 lattice cells per frame
  around the CTC head's cumulative token count, repaired so both lattice terminals stay inside.
  The band's loss gap to the full lattice measured 0.0 throughout training.
* **Dynamic-chunk training.** Each batch samples a chunk size (full, 320 ms, 640 ms) and a left
  context (2.56 s, 5.12 s, unlimited), so one model serves both modes. Streaming decode is equal to
  the batched forward to fp32 round-off.
* **Decoding.** Exact label-looping greedy, a time-synchronous beam with recombination, and n-best
  rescoring with STREAM-LM minus an internal-LM estimate.

[MODEL_ARCHITECTURE.md](MODEL_ARCHITECTURE.md) covers every operator, the training recipe, the
invariants and how the recipe was chosen.

## Repository layout

```
config/                 pydantic-validated YAML, one file per section (authoritative values)
src/shared_kernel/      pure transforms + infra adapters (banded RNN-T loss, Muon, RoPE, IO, ...)
src/slices/
  BuildManifest/        manifests, 2x speed-perturbed manifest, BPE tokenizer, noise manifest
  ComputeCmvn/          global mean/std over a train sample
  ExtractFeatures/      fp16 mel cache, dataset, frame-bucket sampler, SpecAugment (GPU)
  TrainAcousticModel/   S2 encoder, predictor, joiner, banded RNN-T + CTC trainer
  TrainLanguageModel/   STREAM-LM, the n-best rescorer
  Decode/               streaming / offline search + LM rescoring
  Evaluate/             WER/CER/RTF, edge errors, emission latency, dev-tuned weights
  Demo/                 local FastAPI upload + live-microphone UI
scripts/                data prep, checkpoint averaging, safetensors export, step profiler
tests/                  CPU suite (pytest), GPU gates under -m slow
release/                model cards, tokenizer and checksums per released version
docs/                   the README figures and the script that draws them
```

The code follows Vertical Slice Architecture ([VSA.md](VSA.md)): slices talk only through artifact
files and frozen command DTOs, and each slice's `CONTEXT.md` is its contract.

## License and attribution

STREAM ASR is open source under the [Apache License 2.0](LICENSE). Use it, modify it and ship it,
personally, academically or commercially, in open- or closed-source products, with no permission
needed and no royalty owed.

One thing is asked in return, and the license makes it binding (§4(d)): carry the [NOTICE](NOTICE)
file into anything you distribute that is built on this work, and credit it where you list your
other open-source components:

> Based on STREAM ASR (https://github.com/PanzerPeter/STREAM-ASR), Copyright 2026 PanzerPeter,
> licensed under Apache-2.0.

That covers the code, the trained checkpoints and the derived data artifacts alike. LibriSpeech is
distributed by its own authors under CC BY 4.0, Common Voice by Mozilla under CC0 1.0, and the
FineWeb-Edu text used for the language model under ODC-By 1.0; none of them is part of this
repository ([NOTICE](NOTICE) has the details).
