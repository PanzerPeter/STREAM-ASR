# Entry point for the local app: the one command a user of the released model runs.
# Loads the transducer once (and the LM when available), builds the Decode handlers, serves the
# browser UI on 127.0.0.1 and opens it.
#
# Run: .venv/bin/python -m src.slices.Demo.serve_demo
# Weights resolve without flags: a locally trained `data/checkpoints/*` first (the training
# workflow), else the release folder, downloading the release assets into it on first run and
# checking them against its SHA256SUMS. So a fresh clone needs only the venv.
import argparse
import hashlib
import threading
import urllib.request
import webbrowser
from pathlib import Path

import torch
import uvicorn

from src import __version__
from src.shared_kernel.Checkpoint_Adapter import load_checkpoint
from src.shared_kernel.Tokenizer_Adapter import SentencePieceTokenizer
from src.slices.TrainAcousticModel.TransducerModel import TransducerModel
from src.slices.Decode.StreamingDecoder_Handler import StreamingDecoder_Handler
from src.slices.Demo.DemoServer_Handler import build_app

_TAG = "v" + ".".join(__version__.split(".")[:2])  # 3.0.0 -> v3.0, the release this code matches
_RELEASE = Path("release") / f"stream-asr-{_TAG}"
_ASSET_URL = f"https://github.com/PanzerPeter/STREAM-ASR/releases/download/{_TAG}/"
_LOCAL_MODEL = Path("data/checkpoints/transducer_avg.pt")
_LOCAL_LM = Path("data/checkpoints/lm_best.pt")
# The model card's one shipped rescoring setting (alpha, beta, length bonus), tuned on dev-other
# for streaming; within noise of the per-split tuned weights everywhere (MODEL_ARCHITECTURE.md §12).
_LM_DEFAULTS = (0.8, 0.3, 0.75)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _release_asset(name: str) -> Path:
    # The tracked SHA256SUMS is the trust anchor: a truncated or tampered download is deleted
    # instead of loaded. Downloads land in a .part file, so an interrupt never leaves a file that
    # the next run would mistake for a finished one.
    path = _RELEASE / name
    if path.exists():
        return path
    lines = (_RELEASE / "SHA256SUMS").read_text().split("\n")
    sums = {fname: digest for digest, fname in (line.split() for line in lines if line)}
    part = path.with_suffix(path.suffix + ".part")
    print(f"downloading {name} from the {_TAG} release (once) ...")

    def progress(blocks: int, block_size: int, total: int) -> None:
        if total > 0:
            pct = min(100.0, 100.0 * blocks * block_size / total)
            print(f"\r  {pct:5.1f} % of {total / 1e6:.0f} MB", end="", flush=True)

    urllib.request.urlretrieve(_ASSET_URL + name, part, progress)
    print()
    if _sha256(part) != sums[name]:
        part.unlink()
        raise SystemExit(f"{name}: checksum mismatch against {_RELEASE}/SHA256SUMS, deleted")
    part.rename(path)
    return path


def _resolve(flag: str | None, local: Path, asset: str) -> str:
    if flag:
        return flag
    return str(local if local.exists() else _release_asset(asset))


def main() -> None:
    ap = argparse.ArgumentParser(description="STREAM ASR local app (file upload + live microphone)")
    ap.add_argument("--checkpoint", default=None, help="transducer .pt/.safetensors (auto)")
    ap.add_argument("--tokenizer", default=str(_RELEASE / "bpe1024.model"))
    ap.add_argument("--host", default="127.0.0.1")  # local-only; no auth on this server
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-lm", action="store_true", help="acoustic only: skip the 210 MB LM")
    ap.add_argument("--no-browser", action="store_true", help="do not open the page")
    ap.add_argument("--lm-weight", type=float, default=_LM_DEFAULTS[0], help="alpha")
    ap.add_argument("--ilm-weight", type=float, default=_LM_DEFAULTS[1], help="beta (ILME)")
    ap.add_argument("--length-bonus", type=float, default=_LM_DEFAULTS[2])
    ap.add_argument("--lm-checkpoint", default=None, help="LM .pt/.safetensors (auto)")
    ap.add_argument("--lm-tokenizer", default=str(_RELEASE / "lm8k.model"))
    ap.add_argument(
        "--beam-size",
        type=int,
        default=None,
        help="beam width; 1 = label-looping greedy (faster). Default: decode.beam_size",
    )
    args = ap.parse_args()

    checkpoint = _resolve(args.checkpoint, _LOCAL_MODEL, "model.safetensors")
    use_lm = not args.no_lm and args.lm_weight > 0
    lm_checkpoint = _resolve(args.lm_checkpoint, _LOCAL_LM, "lm.safetensors") if use_lm else None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TransducerModel()
    load_checkpoint(checkpoint, model)
    model = model.to(device).eval()
    tok = SentencePieceTokenizer(args.tokenizer)
    # The acoustic-only handler shares the model; the page's LM switch picks between the two per
    # request, so both are comparable on the same audio without a restart.
    acoustic = StreamingDecoder_Handler(model, tok, beam_size=args.beam_size, fuse_lm=False)
    handler = acoustic
    if use_lm:
        handler = StreamingDecoder_Handler(
            model,
            tok,
            beam_size=args.beam_size,
            lm_weight=args.lm_weight,
            ilm_weight=args.ilm_weight,
            length_bonus=args.length_bonus,
            lm_checkpoint=lm_checkpoint,
            lm_tokenizer=args.lm_tokenizer,
        )
    # Echo the resolved configuration: a run that fell back to acoustic-only, or to a different
    # checkpoint, is otherwise only audible as slightly worse transcripts.
    lm = (
        f"alpha={handler.lm_weight} beta={handler.ilm_weight} lb={handler.length_bonus}"
        if handler.lm_scorer
        else "off"
    )
    url = f"http://{'localhost' if args.host == '127.0.0.1' else args.host}:{args.port}"
    print(
        f"STREAM ASR {__version__} on {url}\n"
        f"  model {checkpoint}  device={device}  beam={handler.beam_size}  LM {lm}"
    )
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, (url,)).start()
    uvicorn.run(
        build_app(handler, checkpoint, acoustic),
        host=args.host,
        port=args.port,
        log_level="warning",
    )


if __name__ == "__main__":
    main()
