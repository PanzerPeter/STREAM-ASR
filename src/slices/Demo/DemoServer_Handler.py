# FastAPI app for the local demo.
# Pure transport + composition: it owns no ASR logic, only wiring HTTP/WebSocket I/O to the Decode
# slice's public handler (file upload -> single-pass RNN-T beam search) and StreamingSession (live
# mic -> partials then a final). Decoded text is sentence-cased on the way out (TranscriptFormat),
# a display concern, so it stays out of the scored Decode path.
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse

from src import __version__
from src.shared_kernel.AudioIO_Adapter import load_audio_bytes
from src.slices.Decode.StreamingDecode_Response import StreamingDecode_Response
from src.slices.Decode.StreamingDecoder_Handler import StreamingDecoder_Handler
from src.slices.Decode.StreamingSession import StreamingSession
from src.slices.Demo.TranscriptFormat import format_transcript

_STATIC = Path(__file__).parent / "static"
_EOF = "__eof__"  # client marks end-of-utterance so the server runs the final decode
# An upload is held whole in memory before decoding, so an accidental drop of something that is not
# a recording (a video, a dataset tarball) would be read in full before it could be rejected.
# 64 MiB is ~35 min of 16 kHz mono WAV.
_MAX_UPLOAD_BYTES = 64 * 1024 * 1024
_CHUNK_FRAME_RATE = 25.0  # decode.chunk_size is counted in 25 Hz encoder frames
# Training utterances are at most ~35 s, so a full-context pass over minutes of audio is both out
# of distribution and quadratic in attention memory. Past this length "auto" decodes in streaming
# mode, whose bounded left context makes any length safe.
OFFLINE_MAX_S = 30.0
_MODES = ("auto", "offline", "streaming")


def _decode(
    handler: StreamingDecoder_Handler, wave: torch.Tensor, mode: str
) -> tuple[StreamingDecode_Response, str]:
    if mode == "auto":
        seconds = wave.shape[0] / handler.cfg.audio.sample_rate
        mode = "offline" if seconds <= OFFLINE_MAX_S else "streaming"
    with torch.no_grad():
        return handler.decode_waveform(wave, streaming=mode == "streaming"), mode


def build_app(
    handler: StreamingDecoder_Handler,
    checkpoint: str,
    acoustic: StreamingDecoder_Handler | None = None,
) -> FastAPI:
    # `handler` carries the LM when one is attached; `acoustic` is the same model without it, which
    # the page's LM switch selects per request.
    acoustic = acoustic or handler
    app = FastAPI(title="STREAM ASR", version=__version__)

    def pick(lm: bool) -> StreamingDecoder_Handler:
        return handler if lm else acoustic

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(_STATIC / "index.html")

    @app.get("/config")
    def config() -> JSONResponse:
        # The settings the process was actually started with, shown next to every transcript: a
        # run that fell back to acoustic-only or a non-averaged checkpoint only sounds worse.
        lm = (
            {"alpha": handler.lm_weight, "beta": handler.ilm_weight}
            if handler.lm_scorer is not None
            else None
        )
        return JSONResponse(
            {
                "version": __version__,
                "device": str(next(handler.model.parameters()).device),
                "checkpoint": Path(checkpoint).name,
                "beam_size": handler.beam_size,
                "lm": lm,
                "chunk_ms": round(1000.0 * handler.cfg.decode.chunk_size / _CHUNK_FRAME_RATE),
                "offline_max_s": OFFLINE_MAX_S,
            }
        )

    @app.post("/transcribe")
    async def transcribe(file: UploadFile, mode: str = "auto", lm: bool = True) -> JSONResponse:
        if mode not in _MODES:
            return JSONResponse({"error": f"mode must be one of {_MODES}"}, status_code=400)
        raw = await file.read(_MAX_UPLOAD_BYTES + 1)  # +1 byte is what makes "too large" detectable
        if len(raw) > _MAX_UPLOAD_BYTES:
            mib = _MAX_UPLOAD_BYTES // (1024 * 1024)
            return JSONResponse({"error": f"file larger than {mib} MiB"}, status_code=413)
        try:
            wave = load_audio_bytes(raw)
        except Exception as exc:  # a non-audio / unsupported upload must not 500 the whole server
            return JSONResponse({"error": f"could not decode audio: {exc}"}, status_code=400)
        resp, used = _decode(pick(lm), wave, mode)
        return JSONResponse(
            {
                "text": format_transcript(resp.text),
                "rtf": resp.rtf,
                "seconds": resp.audio_s,
                "decode_s": resp.decode_s,
                "mode": used,
            }
        )

    @app.websocket("/stream")
    async def stream(ws: WebSocket, lm: bool = True) -> None:
        # Binary frames = 16 kHz mono float32 PCM; a text `__eof__` frame ends the utterance.
        await ws.accept()
        h = pick(lm)
        session = StreamingSession(h)
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    return
                if (data := msg.get("bytes")) is not None:
                    pcm = torch.from_numpy(np.frombuffer(data, dtype=np.float32).copy())
                    partial = session.accept_audio(pcm)
                    await ws.send_json({"partial": format_transcript(partial)})
                elif msg.get("text") == _EOF:
                    # The "revise on endpoint" final: full context for a short utterance, the
                    # streaming pass for a long one (same rule as an uploaded file).
                    resp, used = _decode(h, session.buffer, "auto")
                    await ws.send_json(
                        {
                            "final": format_transcript(resp.text),
                            "rtf": resp.rtf,
                            "seconds": resp.audio_s,
                            "mode": used,
                        }
                    )
                    session.reset()  # ready for another utterance on the same socket
        except WebSocketDisconnect:
            return

    return app
