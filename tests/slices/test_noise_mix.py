import json

import numpy as np
import soundfile as sf
import torch

from src.shared_kernel.Config_Adapter import get_config
from src.slices.BuildManifest.NoiseManifest_Command import NoiseManifestCommand
from src.slices.BuildManifest.NoiseManifest_Handler import build_noise_manifest
from src.slices.ExtractFeatures import NoiseMixBatch
from src.slices.ExtractFeatures.FeatureCache import manifest_fingerprint, write_feature_cache
from src.slices.ExtractFeatures.NoiseBank import NoiseBank
from src.slices.ExtractFeatures.NoiseMixBatch import mix_noise_batch


def _with_augment(monkeypatch, **values) -> None:
    cfg = get_config()
    patched = cfg.model_copy(update={"augment": cfg.augment.model_copy(update=values)})
    monkeypatch.setattr(NoiseMixBatch, "get_config", lambda: patched)


def test_mix_adds_mel_power_at_the_drawn_snr_and_leaves_padding(monkeypatch):
    _with_augment(monkeypatch, noise_prob=1.0, noise_snr_db=(15.0, 15.0))
    torch.manual_seed(0)
    x, n = torch.randn(2, 50, 80) * 2, torch.randn(2, 50, 80) * 2 - 3
    lengths = torch.tensor([50, 30])
    out = mix_noise_batch(x, lengths, n)
    for b, length in enumerate(lengths.tolist()):
        xs, ns = x[b, :length].double(), n[b, :length].double()
        # One gain per row, chosen so mean speech power / mean added noise power is 15 dB.
        gain = xs.exp().mean() / (ns.exp().mean() * 10 ** (15.0 / 10))
        expected = torch.log(xs.exp() + gain * ns.exp())
        assert torch.allclose(out[b, :length].double(), expected, atol=1e-5)
    assert torch.equal(out[1, 30:], x[1, 30:])


def test_mix_off_is_the_identity(monkeypatch):
    _with_augment(monkeypatch, noise_prob=0.0)
    x = torch.randn(3, 20, 80)
    assert torch.equal(mix_noise_batch(x, torch.tensor([20, 10, 5]), torch.randn(3, 20, 80)), x)


def _wav(path, seconds: float, sr: int = 8000) -> None:
    sf.write(str(path), np.zeros(int(seconds * sr), dtype="float32") + 0.01, sr)


def test_noise_manifest_is_sorted_filtered_and_at_the_config_rate(tmp_path):
    (tmp_path / "m" / "b").mkdir(parents=True)
    _wav(tmp_path / "m" / "b" / "z.wav", 6.0)
    _wav(tmp_path / "m" / "a.wav", 7.5)
    _wav(tmp_path / "m" / "short.wav", 2.0)
    out = tmp_path / "musan.jsonl"
    assert build_noise_manifest(NoiseManifestCommand(str(tmp_path / "m"), str(out))) == 2
    rows = [json.loads(line) for line in open(out)]
    assert [r["uttid"] for r in rows] == ["a", "b/z"]
    assert rows[0]["num_samples"] == int(7.5 * get_config().audio.sample_rate)


def test_noise_bank_tiles_a_short_recording(tmp_path):
    manifest = tmp_path / "musan.jsonl"
    manifest.write_text(json.dumps({"uttid": "n", "audio_filepath": "x", "num_samples": 1}) + "\n")
    mel = np.arange(7 * 80, dtype=np.float32).reshape(7, 80)
    write_feature_cache(str(tmp_path), "musan", [mel], manifest_fingerprint(str(manifest)))
    crops = NoiseBank(str(tmp_path), "musan", str(manifest)).crops([17, 3])
    assert crops.shape == (2, 17, 80) and torch.equal(crops[1, 3:], torch.zeros(14, 80))
    first = int(crops[0, 0, 0]) // 80
    expected = torch.from_numpy(mel[[(first + i) % 7 for i in range(17)]])
    assert torch.equal(crops[0], expected)
