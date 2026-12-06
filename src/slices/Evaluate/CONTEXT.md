# Evaluate

## Purpose
Produce the project's final quality and latency numbers: corpus WER/CER plus RTF, first-partial
latency and finalize cost, across an ablation of the single-pass transducer decoder; plus where the
errors sit (first-2 / middle / last-2 word error and deletion rates) and, in streaming mode, per-word
emission latency against a CTC forced alignment of the reference (`MODEL_ARCHITECTURE.md` §8.3).

## Entry Point
- Type: CLI (`evaluate.py`; GPU, user-run): `--clean` / `--other` / `--cv` and the
  caps/grid/weight overrides. The quality pass runs `DecodePass.run_shard(ShardJob) ->
  list[UttDecode]` in worker processes; the serial timing pass runs `EvaluateCorpus_Handler`.
- Input: `EvaluateCorpus_Command` (one timing configuration: rows, mode, stage)
- Output: `EvaluateCorpus_Response` (one table row); side effect: `runs/eval/report-{split}.json`

## Data Ownership
- Consumes artifacts: `data/manifests/*.jsonl`, `data/checkpoints/transducer_avg.pt`,
  `data/checkpoints/lm_best.pt`, `data/tokenizer/bpe1024.model`, `data/tokenizer/lm8k.model`.
- Produces artifact: `runs/eval/report-{split}.json` (`EvalConfig.report_path`), one row per
  stage × mode, each carrying the raw `num_word_errors`/`num_ref_words` counts behind its rate so two
  runs can be compared for significance without re-decoding, plus full provenance (split,
  checkpoint, both tokenizers and the LM by path and SHA-256, beam size, per-mode weights, the whole
  dev sweep, and how timing was measured), the parity mismatches (none on a sound run) and the
  wall clock per phase. The digests matter because every run writes the same file names: a path in
  an old report can point at a newer model.

## Shared Kernel
- `Config_Adapter.get_config().eval`: ablation stages, report path, workers, RTF probe size.
- `Tokenizer_Adapter`, `AudioIO_Adapter`: manifest reading and waveform prefetch.

## Notes
The slice reuses the Decode slice's `StreamingDecoder_Handler`: `nbest_terms(memory, streaming)` in
the quality pass, `decode_waveform` in the timing pass. The model definitions are the artifact
contract (`TransducerModel.decode_window` included), and no trainer internals are imported.
`Metrics.word_errors/char_errors` return raw counts (the summed-counts identity with
`corpus_wer`/`corpus_cer` is test-locked), `Tally` sums them per stage × mode, and only the parent
process logs (`Progress.py`, through the project's loguru format), so lines never interleave.

**Edges and emission latency** (`WordTiming.py`). `EdgeCounts` reads jiwer's word alignment per
utterance. Emission latency is, per correctly recognised word, the audio time its first token was
shown (the end of the chunk its emission frame belongs to, from `StreamingDecode_Response
.token_emit_s`) minus that word's end in `torchaudio.functional.forced_align` over the model's own
offline CTC posteriors. The reference is the scored model's own alignment, so the number is the
transducer's lag behind its own CTC head: it compares decode settings of one model, never two
models. The alignment reads the offline memory the quality pass already computed, once per
utterance, and never runs in the serial timing pass, whose RTF must be the decoder's alone.

**Split selection.** `--clean` / `--other` / `--cv`, exactly one, with no default. A split is an acoustic
condition rather than a file, so each one binds all three paths together:

| Flag | Scored | Tuned on | Report |
|---|---|---|---|
| `--clean` | `data/manifests/test.jsonl` (test-clean, n=2,620) | `dev.jsonl` (dev-clean) | `runs/eval/report-clean.json` |
| `--other` | `test-other.jsonl` (n=2,939) | `dev-other.jsonl` | `runs/eval/report-other.json` |
| `--cv` | `cv-test.jsonl` (Common Voice test, n=16,402) | `cv-dev2k.jsonl` (strided 2,000 of cv-dev) | `runs/eval/report-cv.json` |

Binding them removes three ways to publish a wrong number: weights tuned on the wrong acoustic
condition, a test-other table overwriting the test-clean report, and a WER whose split you have to
reconstruct from a filename.

**Ablation.** Stages are cumulative and each runs offline and streaming:

| Stage | Decode features |
|---|---|
| `greedy_transducer` | beam_size 1, no LM |
| `beam` | full beam search, no LM (length bonus only) |
| `beam_lm` | + LM n-best rescoring: re-rank the acoustic beam by `acoustic + alpha·lm - beta·ilm + lb·len` |

**Phases: tune, quality, timing.** *Tune* and *quality* share one pool of worker processes
(`eval.workers`, default 4) that keep their model and LM between the two. Utterances, not
configurations, are split across the workers, in 16-utterance shards, so every worker stays busy
until the last shard whatever the stage list. Each utterance is decoded ONCE per mode: one encoder
pass, the greedy search, and one beam search whose n-best keeps its acoustic, LM and internal-LM
terms apart (`StreamingDecoder_Handler.nbest_terms`). Every stage's row is then picked from that
decode by `_pick_index`, the one ranking rule the dev sweep also uses, so a stage costs a ranking
rather than a pass. `beam` and `beam_lm` used to run the same beam search twice.

Streaming memory in the quality pass is `TransducerModel.decode_window`: one batched forward under the
streaming chunk mask, with the final chunk completed and the tail kept. It equals the chunk loop to
fp32 round-off (`test_streaming_decode_equals_the_batched_decode_window`) at a fraction of its kernel
launches; the chunk loop made streaming greedy ~10x slower than offline (RTF 0.030 vs 0.003).

A single decode leaves the GPU ~70 % idle, and the idle is Python: the beam's recombination and
per-symbol host sync are what it waits on, and the GIL serialises exactly that. Measured over 6
passes × 40 utterances on the 5070:

| Workers | Threads | Processes |
|---|---|---|
| 1 | 100.7 s | 96.0 s |
| 6 | 89.5 s (1.1×, GPU ~30 %) | 53.5 s (1.8×, GPU 85 %, 5.3 GB) |

Threads buy nothing here, processes do, and the gain flattens past 3 or 4 workers because the GPU is
already at ~85 %. Each worker rebuilds its own model from the checkpoint and shares nothing but the
read-only file, which is why the ceiling is VRAM rather than cores. The parent process holds no
model until the timing pass, and the pool closes before it.

*Timing* then re-runs every stage × mode alone and serially through the LIVE decoder (real chunk
loop, real rescorer) over `eval.rtf_probe_utts` (200) evenly strided test utterances, after one
untimed warm-up decode per configuration (CUDA loads kernels lazily, and that second would land on
whichever configuration is timed first). RTF, first-partial latency and finalize cost mean nothing
under contention, so they are measured only here and are `null` when the probe is off
(`--rtf-probe 0`).

**Parity.** The timing pass's error counts on its 200 utterances are compared with the quality
pass's on the same utterances, per configuration. Offline runs identical code on both sides, so any
gap there is a bug; streaming compares the batched window against the chunk loop, where fp32
round-off can at most flip a rare near-tie. A mismatch prints a warning and lands in the report's
`timing.parity_mismatches`.

Reported timing is deliberately literal:

- `rtf` is `sum(decode_s) / sum(audio_s)` rather than the mean of per-utterance ratios, because
  LibriSpeech utterances run 1.3 s to 35 s and a mean of ratios lets the short ones outvote the long
  ones.
- `latency_s` is `null` offline: an offline pass emits no partials, and 0.0 would read as "instant".
- `finalize_s` is everything after the encoder consumed the last chunk (search + n-best rescoring),
  meaning what a live session still owes once the audio stops. The LM's rescoring cost shows up here.
- Audio IO is excluded from all of it (the harness prefetches waveforms on a separate thread), so
  the numbers are the model's rather than libsndfile's.

Caps (`--limit`, `--tune-limit`, `--rtf-probe`) take an evenly strided subsample, never a head
slice: manifests are sorted by uttid, so `rows[:n]` is a couple of speakers reading a couple of
chapters.

**Rescoring weights.** Tuning runs automatically whenever a stage uses the LM, unless `--no-tune` or
an explicit `--lm-weight`/`--ilm-weight`/`--length-bonus` is given (unset ones fall back to
`decode.yaml`). Dev is decoded once per mode. Each
utterance's n-best is cached with its `(acoustic, LM-sequence, internal-LM-sequence)` terms kept
apart, and the whole `--lm-grid` × `--ilm-grid` × `--lb-grid` is then swept over that cache for free, since
neither weight moves the acoustic beam and so no grid point costs another decode. Alignment is done
once per hypothesis too, so a grid point is an argmax plus a table lookup.

Offline and streaming get their own (α, β): streaming's acoustic scores are weaker, and the weight
that best offsets them is not the offline one. The ranking (`_pick_index`) must match the live
decoder's (`StreamingDecoder_Handler._search_rescore`) so the weights chosen here are the weights used
there: `test_quality_pass_pick_equals_the_live_rescorer` locks it, and the parity check re-proves it
on every run.

Tuning also prints the n-best oracle WER: the corpus WER you would get by picking, per utterance,
the lowest-error hypothesis the beam produced. It is the floor any rescoring can reach. A tuned WER
close to it means the acoustic beam's coverage is the bottleneck (widen `beam_size`), while a large
gap means the rescoring terms still have room.
