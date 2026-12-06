import math

import numpy as np
import soundfile as sf
import torch

from src.shared_kernel.Config_Adapter import get_config
from src.shared_kernel.LogMel_Transform import compute_log_mel
from src.slices.Decode.StreamingDecode_Command import StreamingDecode_Command
from src.slices.Decode.StreamingDecoder_Handler import StreamingDecoder_Handler
from src.slices.Decode.TransducerBeamSearch import TransducerBeamSearch
from src.slices.TrainAcousticModel.TransducerModel import TransducerModel


class _StubTok:
    def decode(self, ids):
        return " ".join(str(i) for i in ids)


def _write_wav(tmp_path):
    sr = 16000
    wav = (np.random.randn(sr) * 0.01).astype("float32")  # 1 s
    p = tmp_path / "u.flac"
    sf.write(p, wav, sr)
    return str(p)


def test_streaming_and_offline_paths_run(tmp_path):
    torch.manual_seed(0)
    model = TransducerModel(cmvn_path=None).eval()
    handler = StreamingDecoder_Handler(model, _StubTok(), fuse_lm=False)
    path = _write_wav(tmp_path)
    with torch.no_grad():
        s = handler.decode(StreamingDecode_Command(audio_path=path, streaming=True))
        o = handler.decode(StreamingDecode_Command(audio_path=path, streaming=False))
    assert isinstance(s.text, str) and isinstance(o.text, str)
    assert s.rtf > 0 and math.isfinite(o.rtf)
    # Offline has no partials, so its latency is None -- 0.0 would read as "instant", not "n/a".
    assert s.first_partial_latency_s is not None and s.first_partial_latency_s >= 0
    assert o.first_partial_latency_s is None
    # rtf is exactly the ratio of the two terms reported alongside it (corpus RTF sums them).
    assert abs(o.rtf - o.decode_s / o.audio_s) < 1e-9
    assert 0.0 <= o.finalize_s <= o.decode_s
    assert len(s.segments) >= 1 and len(o.segments) >= 1
    # One emission time per token, non-decreasing, and a streaming token is shown at a chunk end.
    for r in (s, o):
        assert len(r.token_emit_s) == len(r.token_ids)
        assert r.token_emit_s == sorted(r.token_emit_s)
    chunk_s = handler.cfg.decode.chunk_size * 0.04
    assert all(abs(t / chunk_s - round(t / chunk_s)) < 1e-6 for t in s.token_emit_s)


def test_lm_weight_zero_skips_lm_load():
    # lm_weight == 0 must keep lm_scorer None without ever touching the LM checkpoint on disk --
    # the alpha=0 regression lock (the pure acoustic transducer stays byte-identical).
    torch.manual_seed(0)
    model = TransducerModel(cmvn_path=None).eval()
    handler = StreamingDecoder_Handler(model, _StubTok(), lm_weight=0.0)
    assert handler.lm_scorer is None


def test_fuse_lm_gate_loads_only_when_requested(monkeypatch):
    # fuse_lm=True with lm_weight>0 must build the scorer; fuse_lm=False must not, even with the
    # same positive lm_weight. Checkpoint-free: _load_lm is stubbed to a sentinel.
    torch.manual_seed(0)
    model = TransducerModel(cmvn_path=None).eval()
    loaded: list[float] = []

    def _fake_load_lm(self):
        loaded.append(self.lm_weight)
        return object()  # sentinel scorer; never invoked during construction

    monkeypatch.setattr(StreamingDecoder_Handler, "_load_lm", _fake_load_lm)

    on = StreamingDecoder_Handler(model, _StubTok(), fuse_lm=True, lm_weight=0.3)
    assert on.lm_weight == 0.3 and on.lm_scorer is not None and loaded == [0.3]

    off = StreamingDecoder_Handler(model, _StubTok(), fuse_lm=False, lm_weight=0.3)
    assert off.lm_scorer is None and loaded == [0.3]  # gate off -> _load_lm not called again


def test_nbest_terms_separate_acoustic_lm_and_emission(monkeypatch):
    # Rescore-mode contract: nbest_terms runs the beam LM-OFF (so the hypothesis set + acoustic
    # scores are alpha-independent, identical to a plain acoustic search over the same memory) and
    # attaches the *unweighted* LM and internal-LM sequence logprobs per hypothesis. A stub scorer
    # (raw logprob = -words in the decoded text, one word per id) proves the wiring without an LM.
    torch.manual_seed(0)
    model = TransducerModel(cmvn_path=None).eval()

    class _StubScorer:
        def raw_sequence_logprobs(self, texts: list[str]) -> list[float]:
            return [-float(len(t.split())) for t in texts]

    monkeypatch.setattr(StreamingDecoder_Handler, "_load_lm", lambda self: _StubScorer())
    handler = StreamingDecoder_Handler(model, _StubTok(), beam_size=4, fuse_lm=True, lm_weight=1.0)
    mem = torch.randn(1, 10, model.encoder.output_dim)
    with torch.no_grad():
        nb = handler.nbest_terms(mem, streaming=True)
        ref = TransducerBeamSearch(model, 4, handler.cfg.decode.max_symbols).search(mem)
    assert [(e.ids, e.acoustic) for e in nb] == [(i, a) for i, a, _ in ref]
    assert all(e.lm == -float(len(e.ids)) for e in nb)  # unweighted LM score attached
    # The internal-LM term is attached unweighted too, so one decode serves the whole beta grid.
    assert all(e.ilm <= 0.0 for e in nb)
    # Emission times are the live decoder's: one per token, at the end of its streaming chunk.
    assert all(e.emit_s == handler._emit_times(f, True) for e, (_, _, f) in zip(nb, ref))


def test_nbest_terms_without_lm_are_acoustic_only():
    torch.manual_seed(0)
    model = TransducerModel(cmvn_path=None).eval()
    handler = StreamingDecoder_Handler(model, _StubTok(), beam_size=1, fuse_lm=False)
    with torch.no_grad():
        nb = handler.nbest_terms(torch.randn(1, 10, model.encoder.output_dim), streaming=False)
    assert len(nb) == 1 and nb[0].lm == 0.0 and nb[0].ilm == 0.0


def test_length_bonus_reorders_toward_longer_hypotheses():
    # length_bonus adds length_bonus*len(ids) at n-best re-ranking. With no LM, a large enough bonus
    # must promote a longer hypothesis over a shorter one that led on pure acoustic score; a bonus
    # of 0.0 must leave the acoustic order byte-identical (the regression lock).
    torch.manual_seed(0)
    model = TransducerModel(cmvn_path=None).eval()
    handler = StreamingDecoder_Handler(model, _StubTok(), fuse_lm=False)

    # Stub the searcher: a short hyp leads acoustically by 0.5 over a hyp two tokens longer.
    class _StubSearch:
        def search(self, memory):
            return [([7], -1.0, [0]), ([7, 8, 9], -1.5, [0, 1, 2])]

    handler.searcher = _StubSearch()  # type: ignore[assignment]

    handler.length_bonus = 0.0
    assert handler._search_rescore(torch.zeros(1, 1, 1))[0][0] == [7]  # acoustic order kept

    handler.length_bonus = 1.0  # +2.0 for the longer hyp -> it wins (-1.5+3 > -1.0+1)
    assert handler._search_rescore(torch.zeros(1, 1, 1))[0][0] == [7, 8, 9]


def test_streaming_decode_equals_the_batched_decode_window():
    # The streaming path (bounded cache, completed final chunk, kept tail chunk) reproduces greedy
    # over the batched decode_window memory exactly: test_streaming_forward_equivalence lifted to
    # the decode layer.
    torch.manual_seed(0)
    model = TransducerModel(cmvn_path=None).eval()
    handler = StreamingDecoder_Handler(model, _StubTok(), beam_size=1, fuse_lm=False)
    d = handler.cfg.decode
    wave = (torch.randn(int(1.37 * 16000)) * 0.01).float()  # not chunk-aligned on purpose
    feats = compute_log_mel(wave).unsqueeze(0)
    with torch.no_grad():
        s = handler.decode_waveform(wave, streaming=True)
        mem, keep = model.decode_window(
            feats, torch.tensor([feats.shape[1]]), d.chunk_size, d.left_context, d.tail_chunks
        )
        ids, _ = model.greedy_decode(mem, keep, d.max_symbols)
    assert s.token_ids == ids[0]


def test_length_bonus_override_beats_config():
    # The eval tuner picks length_bonus on dev; it must reach the live rescorer, not be silently
    # overridden by the decode.yaml value (which stays 0.0 as the regression lock).

    model = TransducerModel(cmvn_path=None).eval()
    assert get_config().decode.length_bonus == 0.0
    assert StreamingDecoder_Handler(model, _StubTok()).length_bonus == 0.0
    assert StreamingDecoder_Handler(model, _StubTok(), length_bonus=0.75).length_bonus == 0.75
