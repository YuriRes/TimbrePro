import json

import numpy as np
import pytest

from timbrepro.dataset import CLIP_S, normalize_peak
from timbrepro.features import log_mel
from timbrepro.match import pick_windows, predict_params, write_preset
from timbrepro.params import PARAM_NAMES, SAMPLE_RATE, load_preset

WIN = CLIP_S * SAMPLE_RATE


def test_pick_windows_takes_loudest_in_time_order():
    rng = np.random.default_rng(0)
    audio = np.zeros(20 * SAMPLE_RATE)
    for start in (3, 12):
        audio[start * SAMPLE_RATE:(start + 3) * SAMPLE_RATE] = rng.normal(0, 0.3, WIN)
    windows = pick_windows(audio, n=2)
    assert len(windows) == 2
    np.testing.assert_array_equal(windows[0], audio[3 * SAMPLE_RATE:6 * SAMPLE_RATE])
    np.testing.assert_array_equal(windows[1], audio[12 * SAMPLE_RATE:15 * SAMPLE_RATE])


def test_pick_windows_pads_short_audio():
    windows = pick_windows(np.ones(SAMPLE_RATE))
    assert len(windows) == 1 and len(windows[0]) == WIN
    assert windows[0][:SAMPLE_RATE].all() and not windows[0][SAMPLE_RATE:].any()


def test_write_preset_clips_and_loads(tmp_path):
    params = np.full(len(PARAM_NAMES), 0.5)
    params[0] = 1.0000001
    params[1] = -0.0000001
    path = tmp_path / "p.json"
    write_preset(params, path, "teste")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["name"] == "teste" and data["params"]["drive_gain"] == 1.0
    assert data["params"]["drive_tone"] == 0.0
    assert load_preset(path)[0] == 1.0


def test_predict_params_is_median_of_model_rows():
    rows = np.tile(np.array([0.1, 0.9, 0.5]), (11, 1)).T.astype(np.float32)
    rows[:, 0] = [0.1, 0.9, 0.5]
    seen = {}

    def fake_model(mels):
        seen["shape"] = mels.shape
        seen["dtype"] = mels.dtype
        return rows

    stats = {"mean": 0.0, "std": 1.0}
    out = predict_params(fake_model, stats, [np.zeros(WIN)] * 3)
    assert seen["shape"] == (3, 1, 128, 282) and seen["dtype"] == np.float32
    assert out.shape == (11,)
    assert out[0] == 0.5


def test_predict_params_ignores_window_level():
    w = np.random.default_rng(0).normal(0, 0.3, WIN)

    def fake_model(mels):
        return np.full((len(mels), 11), 0.5) + 0.001 * mels.mean(axis=(1, 2, 3))[:, None]

    stats = {"mean": 0.0, "std": 1.0}
    loud = predict_params(fake_model, stats, [w])
    quiet = predict_params(fake_model, stats, [0.1 * w])
    np.testing.assert_allclose(loud, quiet, atol=1e-5)


def test_predict_params_standardizes_normalized_windows():
    w = np.random.default_rng(1).normal(0, 0.05, WIN)
    seen = {}

    def fake_model(mels):
        seen["mels"] = mels
        return np.zeros((len(mels), 11))

    predict_params(fake_model, {"mean": 1.0, "std": 2.0}, [w])
    esperado = (log_mel(normalize_peak(w)) - 1.0) / 2.0
    np.testing.assert_allclose(seen["mels"][0, 0], esperado, atol=1e-4)


def test_predict_params_com_chaves_desliga_o_reverb():
    from timbrepro.saidas import SAIDAS

    s = {n: i for i, n in enumerate(SAIDAS)}

    def fake(mels):
        return np.zeros((len(mels), 11))

    def saidas(mels):
        out = np.full((len(mels), 12), 0.6)
        out[:, s["reverb_on"]] = [0.2, 0.3, 0.9][: len(mels)]
        return out

    fake.saidas = saidas
    w = np.random.default_rng(0).normal(0, 0.1, WIN)
    params, chaves = predict_params(fake, {"mean": 0.0, "std": 1.0}, [w] * 3, detalhes=True)
    assert params[PARAM_NAMES.index("reverb_mix")] == 0.0
    assert params[PARAM_NAMES.index("delay_mix")] == pytest.approx(0.6)
    assert chaves == {"delay_on": pytest.approx(0.6), "reverb_on": pytest.approx(0.3)}


def test_separate_guitar_reaproveita_stem(tmp_path):
    import soundfile as sf

    from timbrepro.match import DEMUCS_MODEL, separate_guitar

    stem = tmp_path / DEMUCS_MODEL / "musica" / "guitar.wav"
    stem.parent.mkdir(parents=True)
    sf.write(stem, np.zeros(SAMPLE_RATE), SAMPLE_RATE)
    assert len(separate_guitar(tmp_path / "musica.mp3", tmp_path)) == SAMPLE_RATE
