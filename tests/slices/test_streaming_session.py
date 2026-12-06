import numpy as np
import torch

from src.slices.Decode.StreamingDecoder_Handler import StreamingDecoder_Handler
from src.slices.Decode.StreamingSession import StreamingSession
from src.slices.TrainAcousticModel.TransducerModel import TransducerModel


class _StubTok:
    def decode(self, ids):
        return " ".join(str(i) for i in ids)


def test_session_partials_are_strings_and_buffer_every_sample():
    # Feeding audio to a StreamingSession in chunks must yield string partials without error and
    # keep the whole waveform, which the caller re-decodes at endpoint.
    torch.manual_seed(0)
    model = TransducerModel(cmvn_path=None).eval()
    handler = StreamingDecoder_Handler(model, _StubTok(), fuse_lm=False)
    session = StreamingSession(handler)

    wave = torch.from_numpy((np.random.randn(16000) * 0.01).astype("float32"))  # 1 s @ 16 kHz
    with torch.no_grad():
        for s in range(0, wave.numel(), 4000):  # 0.25 s chunks
            partial = session.accept_audio(wave[s : s + 4000])
            assert isinstance(partial, str)
    assert session.buffer.numel() == wave.numel()  # every sample was buffered


def test_session_reset_clears_state():
    torch.manual_seed(0)
    model = TransducerModel(cmvn_path=None).eval()
    session = StreamingSession(StreamingDecoder_Handler(model, _StubTok(), fuse_lm=False))
    with torch.no_grad():
        session.accept_audio(torch.zeros(8000, dtype=torch.float32))
    assert session.buffer.numel() == 8000
    session.reset()
    assert session.buffer.numel() == 0 and session.fed == 0
