# Corpus WER/CER/RTF/latency + ablation table (GPU; user-run).
#
# `--clean` / `--other` / `--cv` (exactly one, no default) name an acoustic condition, not a file:
# each binds BOTH the test manifest that is scored and the dev manifest the rescoring weights are
# tuned on, so a test-other table can never be reported against weights tuned on dev-clean, and the
# reports cannot land on the same path.
#
# The run has three phases over ONE pool of worker processes (see DecodePass), then a serial one:
#   tune     -- the split's dev manifest decoded once per mode (acoustic beam with its LM and
#               internal-LM terms kept apart), then the rescoring grid swept over that cache.
#   quality  -- every test utterance decoded once per mode; every ablation stage's row is picked
#               from that one decode, so a stage costs a ranking, not a pass. WER/CER do not care
#               who else is on the card, so this phase is free to buy wall clock with contention.
#   timing   -- each stage x mode re-run ALONE and serially through the live decode path over a
#               strided subsample. RTF, first-partial latency and finalize cost are only meaningful
#               without contention, so they are measured here and nowhere else; the same utterances
#               also check the quality pass's hypotheses against the live decoder's (parity).
# Utterances, not configurations, are split across the workers, in small shards: every worker stays
# busy until the last shard, whatever the stage list.
#
# LM evaluation: the LM contributes at alpha (lm_weight) > 0 by rescoring the acoustic n-best. To
# evaluate it *honestly* the weights are tuned on the split's dev manifest and frozen for the test
# run -- automatic unless --no-tune or an explicit --lm-weight/--ilm-weight is given. Neither weight
# moves the acoustic beam, so no grid point costs another decode. Offline and streaming get their
# own (alpha, beta) -- streaming's acoustic scores are weaker, and the weight that best offsets them
# is not the offline one.
import argparse
import hashlib
import json
import multiprocessing as mp
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Protocol

import torch

from src.shared_kernel.AudioIO_Adapter import load_manifest
from src.shared_kernel.Config_Adapter import get_config
from src.shared_kernel.Tokenizer_Adapter import SentencePieceTokenizer
from src.slices.Decode.StreamingDecode_Response import NbestEntry
from src.slices.Evaluate.DecodePass import (
    MODES,
    STAGES,
    ShardJob,
    UttDecode,
    build_decoder,
    model_and_tok,
    run_shard,
    stage_search,
    stage_uses_lm,
    worker_init,
)
from src.slices.Evaluate.EvaluateCorpus_Command import EvaluateCorpus_Command
from src.slices.Evaluate.EvaluateCorpus_Handler import EvaluateCorpus_Handler, Tally, subsample
from src.slices.Evaluate.EvaluateCorpus_Response import EvaluateCorpus_Response
from src.slices.Evaluate.Metrics import word_errors
from src.slices.Evaluate.Progress import Progress, hms, log
from src.slices.Evaluate.WordTiming import emission_latencies

# Utterances per worker task. Small enough that the last shards finish within seconds of each
# other (no long tail with one busy worker) and the progress line moves; large enough that the
# per-task pickling is noise next to a decode.
_SHARD = 16

# Per utterance: (reference, the beam n-best with its separate scoring terms).
RescoreCache = list[tuple[str, list[NbestEntry]]]


@dataclass(frozen=True)
class _Split:
    # An acoustic condition: the test manifest to score and the dev manifest to tune on.
    # They must move together -- dev-clean weights applied to test-other is tuning on the wrong
    # acoustics, and one shared report path lets the second run silently overwrite the first.
    name: str
    test_manifest: str
    dev_manifest: str


_SPLITS = {
    "clean": _Split("clean", "data/manifests/test.jsonl", "data/manifests/dev.jsonl"),
    "other": _Split("other", "data/manifests/test-other.jsonl", "data/manifests/dev-other.jsonl"),
    # Tuned on the strided 2,000-clip slice of cv-dev: the full 16k-clip dev would cost more decode
    # time than the test pass it tunes, for weights that the slice already pins.
    "cv": _Split("cv", "data/manifests/cv-test.jsonl", "data/manifests/cv-dev2k.jsonl"),
}


def _run_shards(
    pool: ProcessPoolExecutor | None,
    job: ShardJob,
    rows: list[dict[str, Any]],
    tag: str,
    take: Callable[[UttDecode], None],
    status: Callable[[], str] = lambda: "",
) -> None:
    # Feeds `rows` to the pool in shards and hands every decoded utterance to `take` as its shard
    # completes, in completion order (callers only sum). No pool runs the shards inline, in order.
    shards = [replace(job, rows=rows[i : i + _SHARD]) for i in range(0, len(rows), _SHARD)]
    results: Iterable[list[UttDecode]] = (
        map(run_shard, shards)
        if pool is None
        else (f.result() for f in as_completed([pool.submit(run_shard, s) for s in shards]))
    )
    prog = Progress(tag, len(rows))
    done = 0
    for utts in results:
        for u in utts:
            take(u)
        done += len(utts)
        prog.tick(done, status())
    prog.done(status())


def _pick_index(nb: list[NbestEntry], alpha: float, beta: float, bonus: float) -> int:
    # THE ranking rule, shared by the dev sweep and the quality pass, and mirrored by the live
    # rescorer (StreamingDecoder_Handler._search_rescore), which the timing pass checks:
    #     acoustic + alpha*lm - beta*ilm + bonus*len
    # First max wins ties, as the live rescorer's stable sort keeps the acoustic order among ties.
    best_i, best_score = 0, float("-inf")
    for i, h in enumerate(nb):
        score = h.acoustic + alpha * h.lm - beta * h.ilm + bonus * len(h.ids)
        if score > best_score:
            best_i, best_score = i, score
    return best_i


# Per utterance: the n-best, each entry's word-error count against the reference, and the reference
# word count. Alignment happens ONCE here; a grid point is then an argmax plus a table lookup.
_Prepared = list[tuple[list[NbestEntry], list[int], int]]


class _Tok(Protocol):
    # Structural stand-in for the tokenizer: the sweep only needs `.decode(ids) -> str`.
    def decode(self, ids: list[int]) -> str: ...


def _prepare(cache: RescoreCache, tok: _Tok) -> _Prepared:
    out: _Prepared = []
    for ref, nb in cache:
        # An empty n-best still has a cost -- the whole reference is deleted -- so it gets a
        # single synthetic entry rather than being dropped from the corpus divisor.
        texts = [tok.decode(h.ids) for h in nb] or [""]
        stats = [word_errors(ref, t) for t in texts]
        out.append((nb, [s[0] for s in stats], stats[0][1]))
    return out


def _sweep(
    prepared: _Prepared,
    alpha_grid: list[float],
    beta_grid: list[float],
    lb_grid: list[float],
) -> dict[tuple[float, float, float], float]:
    # Pure (alpha, beta, length_bonus) sweep over cached scores -- no decoding, no re-alignment.
    # For each point, each utterance emits the n-best hypothesis maximising
    #     acoustic + alpha*lm - beta*ilm + length_bonus*len
    # and the corpus WER over those picks scores the point, by the same _pick_index the quality
    # pass ranks with. _prepare already aligned every hypothesis, so a point costs one argmax per
    # utterance -- a 13x7x8 grid is seconds of CPU inside a pass that costs GPU hours.
    total_words = max(1, sum(p[2] for p in prepared))
    wer_by_point: dict[tuple[float, float, float], float] = {}
    for alpha in alpha_grid:
        for beta in beta_grid:
            for bonus in lb_grid:
                errors = sum(errs[_pick_index(nb, alpha, beta, bonus)] for nb, errs, _ in prepared)
                wer_by_point[(alpha, beta, bonus)] = errors / total_words
    return wer_by_point


def _oracle_from(prepared: _Prepared) -> float:
    # Lower bound on what ANY rescorer can reach: pick, per utterance, the n-best entry with the
    # fewest word errors against its own reference. If the tuned WER already sits near this, the
    # bottleneck is the acoustic beam's coverage (widen it), not the rescoring weights or the LM.
    total_words = max(1, sum(p[2] for p in prepared))
    return sum(min(errs) for _, errs, _ in prepared) / total_words


def _pick_best_weights(
    cache: RescoreCache,
    alpha_grid: list[float],
    beta_grid: list[float],
    lb_grid: list[float],
    tok: _Tok,
) -> tuple[tuple[float, float, float], dict[tuple[float, float, float], float]]:
    wer_by_point = _sweep(_prepare(cache, tok), alpha_grid, beta_grid, lb_grid)
    return min(wer_by_point, key=lambda p: wer_by_point[p]), wer_by_point


def _oracle_wer(cache: RescoreCache, tok: _Tok) -> float:
    return _oracle_from(_prepare(cache, tok))


def _tune_rescore_weights(
    pool: ProcessPoolExecutor | None,
    tok: _Tok,
    job: ShardJob,
    dev_rows: list[dict[str, Any]],
    alpha_grid: list[float],
    beta_grid: list[float],
    lb_grid: list[float],
) -> dict[str, dict[str, float | None]]:
    # Rescore-mode tuning, per mode: decode dev ONCE (acoustic beam, LM and internal-LM terms kept
    # apart), then sweep the whole (alpha, beta, length_bonus) grid over that cache for free.
    caches: dict[str, RescoreCache] = {m: [] for m in MODES}

    def take(u: UttDecode) -> None:
        for m in MODES:
            caches[m].append((u.ref, u.hyps[("beam", m)]))

    _run_shards(pool, job, dev_rows, "tune", take)

    tuned: dict[str, dict[str, float | None]] = {}
    for mode in MODES:
        prepared = _prepare(caches[mode], tok)
        wer_by_point = _sweep(prepared, alpha_grid, beta_grid, lb_grid)
        best = min(wer_by_point, key=lambda p: wer_by_point[p])
        acoustic = wer_by_point.get((0.0, 0.0, 0.0))
        oracle = _oracle_from(prepared)
        log.info(
            f"tune      {mode:<9} alpha={best[0]} beta={best[1]} lb={best[2]}  "
            f"dev WER {100 * wer_by_point[best]:.2f}%"
            + (f"  (acoustic {100 * acoustic:.2f}%)" if acoustic is not None else "")
            + f"  n-best oracle {100 * oracle:.2f}%"
        )
        # The runners-up show how flat the optimum is: a near-tie means the choice is noise.
        for point in sorted(wer_by_point, key=lambda p: wer_by_point[p])[1:5]:
            log.info(
                f"{'':<20}alpha={point[0]} beta={point[1]} lb={point[2]}  "
                f"dev WER {100 * wer_by_point[point]:.2f}%"
            )
        # A weight sitting on its own ceiling means the grid, not the data, chose it.
        for name, value, grid in (
            ("alpha", best[0], alpha_grid),
            ("beta", best[1], beta_grid),
            ("length_bonus", best[2], lb_grid),
        ):
            if len(grid) > 1 and value == max(grid):
                log.warning(
                    f"tune      {mode}: {name}={value} is the TOP of its grid; widen it, the "
                    f"optimum may lie beyond"
                )
        tuned[mode] = {
            "lm_weight": best[0],
            "ilm_weight": best[1],
            "length_bonus": best[2],
            "dev_wer": wer_by_point[best],
            "dev_wer_acoustic": acoustic,  # None unless (0, 0, 0) was on the grid
            "dev_oracle_wer": oracle,
            "dev_utts": float(len(dev_rows)),
        }
    return tuned


def _quality_pass(
    pool: ProcessPoolExecutor | None,
    tok: SentencePieceTokenizer,
    job: ShardJob,
    stages: list[str],
    weights: dict[str, tuple[float, float, float]],
    probe_paths: set[str],
) -> tuple[dict[tuple[str, str], Tally], dict[tuple[str, str], Tally]]:
    # Every stage x mode row from one decode per utterance and mode. `probe` re-tallies the timing
    # pass's utterances alone, for the parity check against the live decode path.
    keys = [(s, m) for s in stages for m in MODES]
    tallies = {k: Tally() for k in keys}
    probe = {k: Tally() for k in keys}

    def take(u: UttDecode) -> None:
        for stage, mode in keys:
            nb = u.hyps[(stage_search(stage), mode)]
            # beam applies only the length bonus; its live decoder has no LM and zeroes beta.
            a, b, lb = weights[mode] if stage_uses_lm(stage) else (0.0, 0.0, weights[mode][2])
            h = nb[_pick_index(nb, a, b, lb)] if nb else None
            ids, emit_s = (h.ids, h.emit_s) if h is not None else ([], [])
            text = tok.decode(ids)
            lats: list[float] = []
            if mode == "streaming" and u.ref_ends is not None:
                lats = emission_latencies(u.ref, text, u.ref_ends, ids, emit_s, tok)
            tallies[(stage, mode)].add(u.ref, text, u.audio_s, lats)
            if u.audio_filepath in probe_paths:
                probe[(stage, mode)].add(u.ref, text, u.audio_s)

    def status() -> str:
        return "  ".join(
            f"{m[:3]} " + "/".join(f"{100 * tallies[(s, m)].wer:.2f}" for s in stages)
            for m in MODES
        )

    log.info(f"quality   running WER % per mode: {' / '.join(stages)}")
    _run_shards(pool, job, job.rows, "quality", take, status)
    return tallies, probe


def _timing_pass(
    checkpoint: str,
    tokenizer: str,
    plan: list[tuple[str, str]],
    weights: dict[str, tuple[float, float, float]],
    rows: list[dict[str, Any]],
) -> list[EvaluateCorpus_Response]:
    # In THIS process, one configuration after another, through the live decoder of each stage:
    # whatever these numbers are, they are one decoder's alone.
    model, tok = model_and_tok(checkpoint, tokenizer)
    out = []
    with torch.no_grad():
        for stage, mode in plan:
            dec = build_decoder(model, tok, stage, *weights[mode])
            out.append(
                EvaluateCorpus_Handler(dec).run(
                    EvaluateCorpus_Command(rows=rows, mode=mode, ablation_stage=stage)
                )
            )
    return out


def _parity(
    plan: list[tuple[str, str]],
    probe: dict[tuple[str, str], Tally],
    timed: list[EvaluateCorpus_Response],
) -> list[str]:
    # The quality pass ranks cached n-bests and builds streaming memory in one batched window; the
    # timing pass runs the live chunk loop and rescorer. On the same utterances their error counts
    # must agree, or one of the two paths is not computing what the report says it does.
    mismatched = []
    for (stage, mode), t in zip(plan, timed):
        q = probe[(stage, mode)]
        if (q.n, q.w_err, q.c_err) != (t.num_utts, t.num_word_errors, t.num_char_errors):
            mismatched.append(f"{stage}/{mode}")
            log.warning(
                f"parity    {stage}/{mode}: live decode {t.num_word_errors} word / "
                f"{t.num_char_errors} char errors, quality pass {q.w_err} / {q.c_err} "
                f"over the same {q.n} utts"
                + (
                    "  (streaming: fp round-off between the batched window and the chunk loop "
                    "can flip a near-tie; a large gap is a bug)"
                    if mode == "streaming"
                    else "  (offline runs identical code: any gap is a bug)"
                )
            )
    if not mismatched:
        log.info(
            f"parity    live decode path == quality pass on all {len(plan)} configurations "
            f"({probe[plan[0]].n} utts)"
        )
    return mismatched


def _section(title: str) -> None:
    log.info(f"── {title} " + "─" * max(0, 74 - len(title)))


def _print_table(rows: list[EvaluateCorpus_Response]) -> None:
    # "-" wherever a number was not measured: an unmeasured latency must not read as a fast one.
    def cell(value: float | None, fmt: str, unit: str = "", scale: float = 1.0) -> str:
        return ("-" if value is None else f"{value * scale:{fmt}}{unit}").rjust(10)

    log.info(
        f"{'stage':<18}{'mode':<10}{'WER':>8}{'CER':>8}{'RTF':>10}{'finalize':>10}"
        f"{'partial':>10}{'n':>7}   word errors"
    )
    log.info("-" * 95)
    for r in rows:
        log.info(
            f"{r.stage:<18}{r.mode:<10}{100 * r.wer:>7.2f}%{100 * r.cer:>7.2f}%"
            f"{cell(r.rtf, '.3f')}{cell(r.finalize_s, '.3f', 's')}"
            f"{cell(r.latency_s, '.0f', 'ms', 1000.0)}"
            f"{r.num_utts:>7}   {r.num_word_errors}/{r.num_ref_words}"
        )
    # Where the errors sit (first 2 / middle / last 2 words, deletions in brackets) and how late a
    # correct word is shown after it ends, in audio seconds (streaming only).
    log.info(
        f"{'stage':<18}{'mode':<10}{'first-2':>14}{'middle':>14}{'last-2':>14}{'emit p50/p90':>16}"
    )
    log.info("-" * 86)
    for r in rows:

        def edge(err: float, dele: float) -> str:
            return f"{100 * err:.1f} ({100 * dele:.1f})".rjust(14)

        emit = (
            "-"
            if r.emission_latency_median_s is None
            else f"{r.emission_latency_median_s:.2f}/{r.emission_latency_p90_s or 0.0:.2f}s"
        )
        log.info(
            f"{r.stage:<18}{r.mode:<10}{edge(r.first_err, r.first_del)}"
            f"{edge(r.middle_err, r.middle_del)}{edge(r.last_err, r.last_del)}{emit:>16}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Corpus WER/CER/RTF ablation for the streaming transducer."
    )
    split = ap.add_mutually_exclusive_group(required=True)
    # No default on purpose: which acoustic condition a WER belongs to is the single most
    # load-bearing fact about it, and it decides the dev manifest and the report path too.
    split.add_argument(
        "--clean",
        dest="split",
        action="store_const",
        const="clean",
        help="test-clean, tuned on dev-clean",
    )
    split.add_argument(
        "--other",
        dest="split",
        action="store_const",
        const="other",
        help="test-other, tuned on dev-other",
    )
    split.add_argument(
        "--cv",
        dest="split",
        action="store_const",
        const="cv",
        help="Common Voice test, tuned on the cv-dev 2,000-clip slice",
    )
    # The averaged tail, not transducer_best.pt: `_best` is one validation's minimum, so part of
    # its lead over its neighbours is noise. Run scripts/average_checkpoints.py after training.
    ap.add_argument("--checkpoint", default="data/checkpoints/transducer_avg.pt")
    ap.add_argument("--tokenizer", default=get_config().model.tokenizer)
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="cap test utterances (evenly strided, not a head slice) -- smoke runs only",
    )
    ap.add_argument(
        "--lm-weight",
        type=float,
        default=None,
        help="fixed alpha for both modes; giving it skips the dev sweep",
    )
    ap.add_argument(
        "--ilm-weight",
        type=float,
        default=None,
        help="fixed beta (ILME subtraction) for both modes; giving it skips the dev sweep",
    )
    ap.add_argument(
        "--no-tune",
        action="store_true",
        help="skip the dev sweep entirely and use --lm-weight/--ilm-weight (or decode.yaml)",
    )
    ap.add_argument(
        "--lm-grid",
        default="0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.2",
        help="alpha grid for the dev sweep",
    )
    ap.add_argument(
        "--ilm-grid", default="0.0,0.1,0.2,0.3,0.4,0.5,0.6", help="beta grid for the dev sweep"
    )
    ap.add_argument(
        "--length-bonus",
        type=float,
        default=None,
        help="fixed length bonus for both modes; giving it skips the dev sweep",
    )
    # Past 1.0 because the 1.2M-batch model's dev sweeps chose 1.0, the old ceiling, on clean and
    # cv offline: a weight on the edge of its grid is a bound, not an optimum.
    ap.add_argument(
        "--lb-grid",
        default="0.0,0.25,0.5,0.75,1.0,1.25,1.5,2.0",
        help="length_bonus grid for the dev sweep (per-token bonus offsetting RNN-T deletions)",
    )
    ap.add_argument(
        "--tune-limit",
        type=int,
        default=None,
        help="cap dev utterances during tuning (strided); default is the WHOLE dev split",
    )
    ap.add_argument(
        "--stages",
        default=None,
        help="comma-separated ablation stages, overriding eval.ablation_stages; "
        "'greedy_transducer,beam' skips the LM stage (which without an LM only repeats the beam)",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=None,
        help="concurrent decode passes in the quality pass (default eval.workers). Timing is "
        "measured in a separate serial pass, so this trades nothing but VRAM for wall clock",
    )
    ap.add_argument(
        "--rtf-probe",
        type=int,
        default=None,
        help="utterances in the serial timing probe (default eval.rtf_probe_utts; 0 skips it and "
        "reports null RTF/latency)",
    )
    ap.add_argument("--report", default=None, help="report path; default eval.report_path")
    ap.add_argument(
        "--on-dev",
        action="store_true",
        help="score the split's DEV manifest instead of its test set, with fixed weights "
        "(tuning on the set you score is circular); for comparing decode settings",
    )
    args = ap.parse_args()

    cfg = get_config()
    sp = _SPLITS[args.split]
    if args.on_dev:
        sp = replace(sp, name=f"{sp.name}-dev", test_manifest=sp.dev_manifest)
    workers = args.workers if args.workers is not None else cfg.eval.workers
    probe_n = args.rtf_probe if args.rtf_probe is not None else cfg.eval.rtf_probe_utts
    stages = args.stages.split(",") if args.stages else list(cfg.eval.ablation_stages)
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        raise SystemExit(f"unknown stage(s) {unknown}; known: {sorted(STAGES)}")
    uses_lm = any(stage_uses_lm(s) for s in stages)

    # The parent never loads the model before the timing pass: every decode runs in a worker that
    # builds its own. Only the tokenizer is needed here, to turn n-best ids back into text.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = SentencePieceTokenizer(args.tokenizer)
    test_rows = subsample(load_manifest(sp.test_manifest), args.limit)
    probe_rows = subsample(test_rows, probe_n) if probe_n > 0 else []

    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    _section(f"evaluate {sp.name}")
    log.info(f"  test      {sp.test_manifest}  (n={len(test_rows)})")
    log.info(f"  dev       {sp.dev_manifest}")
    log.info(f"  model     {args.checkpoint}  |  tokenizer {args.tokenizer}")
    log.info(f"  device    {device} ({gpu})")
    log.info(
        f"  decode    beam={cfg.decode.beam_size} chunk={cfg.decode.chunk_size} "
        f"left={cfg.decode.left_context} tail={cfg.decode.tail_chunks} "
        f"max_symbols={cfg.decode.max_symbols}"
    )
    log.info(f"  stages    {', '.join(stages)} x {', '.join(MODES)}")
    log.info(
        f"  passes    quality: {workers} worker process(es), {_SHARD}-utt shards | "
        f"timing: serial, n={len(probe_rows)}"
    )

    t_start = time.perf_counter()
    phase_s: dict[str, float] = {}
    fixed_weight = any(w is not None for w in (args.lm_weight, args.ilm_weight, args.length_bonus))
    fixed = args.on_dev or args.no_tune or fixed_weight
    tuning: dict[str, dict[str, float | None]] = {}
    job = ShardJob(
        checkpoint=args.checkpoint,
        tokenizer=args.tokenizer,
        rows=[],
        greedy=any(stage_search(s) == "greedy" for s in stages),
        beam=any(stage_search(s) == "beam" for s in stages),
        lm=uses_lm,
        latency=True,
    )
    # One pool for tuning and the quality pass: workers keep their model and LM between them. It
    # closes before the timing pass, which must have the GPU to itself.
    pool = (
        ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=worker_init)
        if workers > 1
        else None
    )
    try:
        if uses_lm and not fixed:
            dev_rows = subsample(load_manifest(sp.dev_manifest), args.tune_limit)
            _section("tune")
            log.info(
                f"tune      {sp.dev_manifest} (n={len(dev_rows)}): one decode per mode, "
                f"{len(args.lm_grid.split(','))}x{len(args.ilm_grid.split(','))}"
                f"x{len(args.lb_grid.split(','))} (alpha, beta, length_bonus) grid swept over it"
            )
            t0 = time.perf_counter()
            tuning = _tune_rescore_weights(
                pool,
                tok,
                replace(job, greedy=False, beam=True, lm=True, latency=False),
                dev_rows,
                [float(x) for x in args.lm_grid.split(",")],
                [float(x) for x in args.ilm_grid.split(",")],
                [float(x) for x in args.lb_grid.split(",")],
            )
            phase_s["tune"] = time.perf_counter() - t0
            weights = {
                m: (
                    float(tuning[m]["lm_weight"] or 0.0),
                    float(tuning[m]["ilm_weight"] or 0.0),
                    float(tuning[m]["length_bonus"] or 0.0),
                )
                for m in MODES
            }
        else:
            # CLI override wins, else the configured value. The authoritative decode.yaml keeps
            # lm_weight=0.0 (the alpha=0 regression lock), so sweeps never mutate it.
            a = args.lm_weight if args.lm_weight is not None else cfg.decode.lm_weight
            b = args.ilm_weight if args.ilm_weight is not None else cfg.decode.ilm_weight
            lb = args.length_bonus if args.length_bonus is not None else cfg.decode.length_bonus
            weights = {m: (a, b, lb) for m in MODES}
            _section("weights")
            log.info("weights   fixed (no dev sweep)")
        for m in MODES:
            log.info(
                f"weights   {m:<9} alpha={weights[m][0]} beta={weights[m][1]} lb={weights[m][2]}"
            )
        if uses_lm and max(weights[m][0] for m in MODES) <= 0:
            # Otherwise the LM stage silently equals the pure-acoustic beam and the report misleads.
            log.warning(
                "weights   an LM stage is requested but alpha=0, so the LM is inactive; drop "
                "--no-tune or pass --lm-weight > 0 to evaluate it"
            )

        _section("quality")
        log.info(f"quality   {sp.test_manifest} (n={len(test_rows)})")
        t0 = time.perf_counter()
        tallies, probe = _quality_pass(
            pool,
            tok,
            replace(job, rows=test_rows),
            stages,
            weights,
            {r["audio_filepath"] for r in probe_rows},
        )
        phase_s["quality"] = time.perf_counter() - t0
    except BaseException:
        # Interrupted or failed: without this, shutdown waits for every running shard, whose
        # results nothing will read. ponytail: private attribute; Python 3.14 has terminate_workers.
        for proc in list(getattr(pool, "_processes", {}).values()):
            proc.terminate()
        raise
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)

    plan = [(stage, mode) for stage in stages for mode in MODES]
    rows = [tallies[p].response(*p) for p in plan]
    mismatched: list[str] = []
    if probe_rows:
        _section("timing")
        log.info(
            f"timing    serial, n={len(probe_rows)} strided utts per configuration "
            f"(RTF/latency only mean something with the GPU to themselves)"
        )
        t0 = time.perf_counter()
        timed = _timing_pass(args.checkpoint, args.tokenizer, plan, weights, probe_rows)
        phase_s["timing"] = time.perf_counter() - t0
        rows = [
            replace(row, rtf=t.rtf, latency_s=t.latency_s, finalize_s=t.finalize_s)
            for row, t in zip(rows, timed)
        ]
        mismatched = _parity(plan, probe, timed)

    _section("result")
    _print_table(rows)
    wall_s = time.perf_counter() - t_start
    log.info(
        "wall      "
        + "  ".join(f"{k} {hms(v)}" for k, v in phase_s.items())
        + f"  | total {hms(wall_s)}"
    )
    out = Path(args.report or cfg.eval.report_path.format(split=sp.name))
    out.parent.mkdir(parents=True, exist_ok=True)
    # Artifact paths are reused across versions (every run writes transducer_avg.pt, and the
    # previous one is moved aside), so a path alone does not say which model scored; a digest does.
    lm_checkpoint, lm_tokenizer = (
        (cfg.decode.lm_checkpoint, cfg.lm.tokenizer) if uses_lm else (None, None)
    )
    sha256 = {}
    for path in filter(None, (args.checkpoint, args.tokenizer, lm_checkpoint, lm_tokenizer)):
        with open(path, "rb") as f:
            sha256[path] = hashlib.file_digest(f, "sha256").hexdigest()
    # Which split produced these numbers, and where the weights came from, is part of the result --
    # a test-other table is not comparable to a test-clean one, and neither is comparable to a run
    # whose alpha was fixed by hand.
    out.write_text(
        json.dumps(
            {
                "split": sp.name,
                "manifest": sp.test_manifest,
                "tune_manifest": sp.dev_manifest if tuning else None,
                "checkpoint": args.checkpoint,
                "tokenizer": args.tokenizer,
                "lm_checkpoint": lm_checkpoint,
                "lm_tokenizer": lm_tokenizer,
                "sha256": sha256,
                "beam_size": cfg.decode.beam_size,
                "chunk_size": cfg.decode.chunk_size,
                "left_context": cfg.decode.left_context,
                "tail_chunks": cfg.decode.tail_chunks,
                "weights": {
                    m: {
                        "lm_weight": weights[m][0],
                        "ilm_weight": weights[m][1],
                        "length_bonus": weights[m][2],
                    }
                    for m in MODES
                },
                "tuning": tuning,
                "timing": {
                    "measured": "serial, contention-free" if probe_rows else "not measured",
                    "probe_utts": len(probe_rows),
                    "quality_pass_workers": workers,
                    # The quality pass's streaming memory is the batched decode_window; the timing
                    # pass ran the live chunk loop. Configurations whose error counts disagreed:
                    "parity_mismatches": mismatched,
                },
                "phase_s": phase_s,
                "wall_s": wall_s,
                "rows": [asdict(r) for r in rows],
            },
            indent=2,
        )
    )
    log.info(f"wrote     {out}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log.warning("interrupted, no report written")
        raise SystemExit(130)
