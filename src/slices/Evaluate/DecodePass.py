# The quality pass's worker side: decode a shard of utterances in both modes, and the stage ->
# decode-feature table the whole slice is configured from.
#
# Lives apart from evaluate.py because a shard is what gets shipped to a worker PROCESS, and spawn
# has to import the entry point by name.
#
# One decode per utterance and mode serves every ablation stage. The stages differ only in which
# search runs and how its n-best is ranked, so a shard returns, per mode, the greedy hypothesis and
# the beam n-best with its acoustic, LM and internal-LM terms kept apart; the parent picks each
# stage's row from those by the same ranking it tunes the weights with. Per mode that is one encoder
# pass instead of one per stage, and one beam search where `beam` and `beam_lm` used to run two.
#
# Streaming memory comes from TransducerModel.decode_window: the batched forward under the
# streaming chunk mask with the completed final chunk and the kept tail, which equals the chunk
# loop (test_streaming_decode_equals_the_batched_decode_window) at a fraction of its launches. The
# serial timing pass still runs the real chunk loop, and the driver checks its hypotheses against
# these on the same utterances.
#
# Why processes and not threads: a decode is bounded by the Python bookkeeping of the RNN-T beam
# (recombination, candidate tuples, per-symbol host sync), not by the GPU, and the GIL serialises
# exactly that. Measured on the RTX 5070 over 6 passes x 40 test-clean utterances:
#
#   threads   1 -> 6 workers:  100.7 s -> 89.5 s  (1.1x), GPU pinned at ~30 %
#   processes 1 -> 6 workers:   96.0 s -> 53.5 s  (1.8x), GPU 31 % -> 85 %, VRAM 2.4 -> 5.3 GB
#
# Threads buy nothing; a process has its own interpreter, so the decodes genuinely overlap. Returns
# flatten past 3-4 workers (GPU already ~85 %), and the price is a CUDA context plus a model copy
# per worker, which is why the worker count is bounded by VRAM, not by cores.
import signal
from dataclasses import dataclass
from typing import Any

import torch

from src.shared_kernel.Checkpoint_Adapter import load_checkpoint
from src.shared_kernel.Config_Adapter import get_config
from src.shared_kernel.LogMel_Transform import compute_log_mel
from src.shared_kernel.Tokenizer_Adapter import SentencePieceTokenizer
from src.slices.Decode.StreamingDecode_Response import NbestEntry
from src.slices.Decode.StreamingDecoder_Handler import StreamingDecoder_Handler
from src.slices.Evaluate.EvaluateCorpus_Handler import prefetch_audio
from src.slices.Evaluate.WordTiming import reference_word_ends
from src.slices.TrainAcousticModel.TransducerModel import TransducerModel

MODES = ("offline", "streaming")


@dataclass(frozen=True)
class StageFlags:
    beam_size: int | None
    fuse_lm: bool


# Cumulative ablation for the single-pass transducer: greedy (beam_size=1, no LM) -> beam (full
# beam_size, no LM) -> beam+LM (full beam, LM n-best rescoring). The lm stage needs lm_weight > 0
# for the scorer to be built at all.
STAGES: dict[str, StageFlags] = {
    "greedy_transducer": StageFlags(1, False),
    "beam": StageFlags(None, False),
    "beam_lm": StageFlags(None, True),
}


def stage_uses_lm(stage: str) -> bool:
    return STAGES[stage].fuse_lm


def stage_search(stage: str) -> str:
    # Which of a shard's two searches a stage reads its hypothesis from.
    return "greedy" if STAGES[stage].beam_size == 1 else "beam"


@dataclass(frozen=True)
class ShardJob:
    # Everything a worker process needs to decode its rows from nothing: models are rebuilt in the
    # child, never pickled across.
    checkpoint: str
    tokenizer: str
    rows: list[dict[str, Any]]
    greedy: bool  # run the greedy search (the greedy_transducer stage)
    beam: bool  # run the full beam (the beam and beam_lm stages, and weight tuning)
    lm: bool  # attach raw external-LM and internal-LM terms to the beam n-best
    latency: bool  # forced-align the reference for the emission-latency probe


@dataclass(frozen=True)
class UttDecode:
    ref: str
    audio_filepath: str
    audio_s: float
    # (search, mode) -> n-best, best acoustic first; search is "greedy" (one entry) or "beam".
    hyps: dict[tuple[str, str], list[NbestEntry]]
    # Reference word ends from a CTC forced alignment over the offline memory; None when not
    # probed or infeasible.
    ref_ends: list[float] | None


def worker_init() -> None:
    # Ctrl-C reaches the whole process group. The parent cancels the pool; workers that also raised
    # would only bury its one traceback under one per process.
    signal.signal(signal.SIGINT, signal.SIG_IGN)


# Per-process caches: a worker decodes many shards and must not reload a 250 MB checkpoint or the
# LM for each, and the parent reuses the model for its serial timing pass.
_MODELS: dict[tuple[str, str], tuple[TransducerModel, SentencePieceTokenizer]] = {}
_SEARCHERS: dict[tuple[str, str, bool], dict[str, StreamingDecoder_Handler]] = {}


def model_and_tok(
    checkpoint: str, tokenizer: str
) -> tuple[TransducerModel, SentencePieceTokenizer]:
    key = (checkpoint, tokenizer)
    if key not in _MODELS:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = TransducerModel()
        load_checkpoint(checkpoint, model)
        _MODELS[key] = (model.to(device).eval(), SentencePieceTokenizer(tokenizer))
    return _MODELS[key]


def build_decoder(
    model: TransducerModel,
    tok: SentencePieceTokenizer,
    stage: str,
    lm_weight: float,
    ilm_weight: float,
    length_bonus: float,
) -> StreamingDecoder_Handler:
    # The live decoder of one stage, for the timing pass. It loads the LM only when the stage's
    # fuse_lm gate is set AND lm_weight > 0, so non-LM stages (and alpha == 0) pay no LM cost; that
    # same gate zeroes beta, keeping the acoustic-only stages identical to a run without ILME.
    f = STAGES[stage]
    return StreamingDecoder_Handler(
        model,
        tok,
        beam_size=f.beam_size,
        fuse_lm=f.fuse_lm,
        lm_weight=lm_weight,
        ilm_weight=ilm_weight,
        length_bonus=length_bonus,
    )


def _searchers(job: ShardJob) -> dict[str, StreamingDecoder_Handler]:
    key = (job.checkpoint, job.tokenizer, job.lm)
    if key not in _SEARCHERS:
        model, tok = model_and_tok(job.checkpoint, job.tokenizer)
        # lm_weight=1.0 only makes the beam decoder BUILD its LM: nbest_terms returns raw,
        # unweighted terms, so this weight never enters a score.
        _SEARCHERS[key] = {
            "greedy": StreamingDecoder_Handler(model, tok, beam_size=1, fuse_lm=False),
            "beam": StreamingDecoder_Handler(
                model, tok, fuse_lm=job.lm, lm_weight=1.0 if job.lm else 0.0
            ),
        }
    return _SEARCHERS[key]


def _memory(model: TransducerModel, feats: torch.Tensor, streaming: bool) -> torch.Tensor:
    d = get_config().decode
    lengths = torch.tensor([feats.shape[1]], device=feats.device)
    chunk = d.chunk_size if streaming else 0
    memory, keep = model.decode_window(feats, lengths, chunk, d.left_context, d.tail_chunks)
    return memory[:, : int(keep[0])]


def run_shard(job: ShardJob) -> list[UttDecode]:
    # Process entry point. no_grad is thread-local, so it is entered here rather than by the caller.
    with torch.no_grad():
        model, tok = model_and_tok(job.checkpoint, job.tokenizer)
        searchers = _searchers(job)
        wanted = [s for s, on in (("greedy", job.greedy), ("beam", job.beam)) if on]
        device = model.ctc_head.weight.device
        sr = get_config().audio.sample_rate
        out: list[UttDecode] = []
        for row, wave in prefetch_audio(job.rows):
            feats = compute_log_mel(wave).unsqueeze(0).to(device)
            hyps: dict[tuple[str, str], list[NbestEntry]] = {}
            ref_ends = None
            for mode in MODES:
                streaming = mode == "streaming"
                memory = _memory(model, feats, streaming)
                if job.latency and not streaming:
                    # The emission-latency reference is the model's own offline CTC alignment.
                    frame_s = searchers["greedy"].frame_s
                    ref_ends = reference_word_ends(model, tok, memory, row["text"], frame_s)
                for search in wanted:
                    hyps[(search, mode)] = searchers[search].nbest_terms(memory, streaming)
            out.append(
                UttDecode(row["text"], row["audio_filepath"], wave.shape[0] / sr, hyps, ref_ends)
            )
        return out
