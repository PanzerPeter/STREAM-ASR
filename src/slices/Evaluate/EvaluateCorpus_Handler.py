# Corpus aggregation (Tally) and the serial timing pass (EvaluateCorpus_Handler).
#
# Quality numbers come from the fused quality pass in evaluate.py, which tallies hypotheses picked
# from worker n-bests. The handler here is the other half: one stage x mode decoded through the
# LIVE decode path (real chunk loop, real rescorer) with the GPU to itself, so its RTF, latency and
# finalize cost are the decoder's alone. It tallies its own WER too, which the driver checks against
# the quality pass on the same utterances.
import statistics
import time
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Protocol

import torch

from src.shared_kernel.AudioIO_Adapter import load_audio
from src.slices.Evaluate.EvaluateCorpus_Command import EvaluateCorpus_Command
from src.slices.Evaluate.EvaluateCorpus_Response import EvaluateCorpus_Response
from src.slices.Evaluate.Metrics import char_errors, word_errors
from src.slices.Evaluate.Progress import hms, log
from src.slices.Evaluate.WordTiming import EdgeCounts

# How many utterances' audio to decode from FLAC/MP3 ahead of the model. Loading is libsndfile +
# resample on the CPU and the GPU has nothing to do during it, so one thread running ahead takes it
# off the critical path entirely; more than that only buys queue depth we never use.
_PREFETCH = 2
_P90 = 9  # index of the 90th percentile in statistics.quantiles(n=10)


class _Decoder(Protocol):
    # Structural type: this pass needs a waveform-in decode and nothing else, so it type-checks
    # against a test stub as readily as against StreamingDecoder_Handler.
    def decode_waveform(self, wave: torch.Tensor, streaming: bool) -> Any: ...


def subsample(rows: list[dict[str, Any]], limit: int | None) -> list[dict[str, Any]]:
    # An evenly strided subsample, NOT rows[:limit]. Manifests are sorted by uttid, so a head slice
    # is a few speakers reading a few chapters -- a capped run would report that pair's WER, not the
    # split's. Striding keeps the speaker/duration mix of the full manifest and stays deterministic.
    if limit is None or limit >= len(rows) or limit <= 0:
        return rows
    stride = len(rows) / limit
    return [rows[min(len(rows) - 1, int(i * stride))] for i in range(limit)]


def prefetch_audio(rows: list[dict[str, Any]]) -> Iterator[tuple[dict[str, Any], torch.Tensor]]:
    # (row, waveform) in order, with audio IO running _PREFETCH utterances ahead on its own thread.
    # Decode timings start after the waveform is in hand, so prefetching cannot flatter them.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="eval-io") as io:
        queued: deque[Future[torch.Tensor]] = deque(
            io.submit(load_audio, r["audio_filepath"]) for r in rows[:_PREFETCH]
        )
        for i, r in enumerate(rows):
            wave = queued.popleft().result()
            if i + _PREFETCH < len(rows):
                queued.append(io.submit(load_audio, rows[i + _PREFETCH]["audio_filepath"]))
            yield r, wave


class Tally:
    """Running corpus totals of one stage x mode: summed counts, never a mean of rates."""

    def __init__(self) -> None:
        self.w_err = self.w_ref = self.c_err = self.c_ref = self.n = 0
        self.audio_s = 0.0
        self.edges = EdgeCounts()
        self.word_lats: list[float] = []

    def add(self, ref: str, hyp: str, audio_s: float, word_lats: Iterable[float] = ()) -> None:
        we, wn = word_errors(ref, hyp)
        ce, cn = char_errors(ref, hyp)
        self.w_err, self.w_ref = self.w_err + we, self.w_ref + wn
        self.c_err, self.c_ref = self.c_err + ce, self.c_ref + cn
        self.n += 1
        self.audio_s += audio_s
        self.edges.add(ref, hyp)
        self.word_lats.extend(word_lats)

    @property
    def wer(self) -> float:
        return self.w_err / max(1, self.w_ref)

    def response(
        self,
        stage: str,
        mode: str,
        rtf: float | None = None,
        latency_s: float | None = None,
        finalize_s: float | None = None,
    ) -> EvaluateCorpus_Response:
        lats = self.word_lats
        return EvaluateCorpus_Response(
            stage=stage,
            mode=mode,
            wer=self.wer,
            cer=self.c_err / max(1, self.c_ref),
            num_utts=self.n,
            num_word_errors=self.w_err,
            num_ref_words=self.w_ref,
            num_char_errors=self.c_err,
            num_ref_chars=self.c_ref,
            audio_s=self.audio_s,
            rtf=rtf,
            latency_s=latency_s,
            finalize_s=finalize_s,
            **self.edges.rates(),
            emission_latency_median_s=statistics.median(lats) if lats else None,
            emission_latency_p90_s=(
                statistics.quantiles(lats, n=10)[_P90 - 1] if len(lats) > 1 else None
            ),
        )


class EvaluateCorpus_Handler:
    def __init__(self, decoder: _Decoder) -> None:
        self.decoder = decoder

    def run(self, cmd: EvaluateCorpus_Command) -> EvaluateCorpus_Response:
        streaming = cmd.mode == "streaming"
        start = time.perf_counter()
        # One untimed decode first: CUDA loads kernels lazily and the LM's first forward pays for
        # its own, and that one-off second would land on whichever configuration is timed first.
        if cmd.rows:
            self.decoder.decode_waveform(load_audio(cmd.rows[0]["audio_filepath"]), streaming)
        tally = Tally()
        decode_s = finalize_s = 0.0
        partials: list[float] = []
        for r, wave in prefetch_audio(cmd.rows):
            resp = self.decoder.decode_waveform(wave, streaming)
            tally.add(r["text"], resp.text, resp.audio_s)
            decode_s += resp.decode_s
            finalize_s += resp.finalize_s
            if resp.first_partial_latency_s is not None:
                partials.append(resp.first_partial_latency_s)
        # Duration-weighted RTF: the only definition that survives LibriSpeech's 1.3-35 s spread.
        out = tally.response(
            cmd.ablation_stage,
            cmd.mode,
            rtf=decode_s / max(tally.audio_s, 1e-6),
            latency_s=sum(partials) / len(partials) if partials else None,
            finalize_s=finalize_s / tally.n if tally.n else None,
        )
        log.info(
            f"timing    {cmd.ablation_stage + '/' + cmd.mode:<28}{tally.n:>5} utts in "
            f"{hms(time.perf_counter() - start)}  │ RTF {out.rtf:.4f}  "
            f"finalize {1000 * (out.finalize_s or 0.0):.0f}ms"
            + (f"  first partial {1000 * out.latency_s:.0f}ms" if out.latency_s is not None else "")
        )
        return out
