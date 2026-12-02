import json

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import welch

from timbrepro.dataset import (CLIP_S, PREROLL_S, ambiencia, corte_graves, degrada,
                               generate_partitions, render_example, ruido)
from timbrepro.params import SAMPLE_RATE as SR


def _ruido(segundos, seed=0):
    return 0.1 * np.random.default_rng(seed).uniform(-1, 1, int(segundos * SR))


def _energia(x, f_min, f_max):
    f, p = welch(x, SR, nperseg=8192)
    return p[(f >= f_min) & (f < f_max)].sum()


def test_corte_graves_tira_grave_e_mantem_agudo():
    x = _ruido(2)
    y = corte_graves(x, np.random.default_rng(0))
    assert _energia(y, 20, 50) < 0.1 * _energia(x, 20, 50)
    assert _energia(y, 2000, 4000) == pytest.approx(_energia(x, 2000, 4000), rel=0.05)


def test_ambiencia_deixa_cauda_depois_do_som():
    x = np.zeros(SR)
    x[:2400] = _ruido(0.05)
    y = ambiencia(x, np.random.default_rng(1))
    assert np.abs(y[4000:8000]).max() > 1e-4  # cauda da sala
    assert np.abs(y[: len(x) // 2]).max() < 1.5 * np.abs(x).max()


def test_ruido_respeita_a_relacao_sinal_ruido():
    x = np.sin(2 * np.pi * 440 * np.arange(SR) / SR)
    y = ruido(x, np.random.default_rng(2))
    snr = 10 * np.log10(np.mean(x ** 2) / np.mean((y - x) ** 2))
    assert 25 <= snr <= 50


def test_degrada_com_probabilidade_zero_nao_muda_nada():
    x = _ruido(1)
    np.testing.assert_array_equal(degrada(x, np.random.default_rng(0), {}), x)


def test_render_sem_degradacao_continua_igual_ao_cp2():
    dry, params = _ruido(PREROLL_S + CLIP_S), np.full(11, 0.5)
    np.testing.assert_array_equal(render_example(dry, params),
                                  render_example(dry, params, rng=np.random.default_rng(0),
                                                 degradacao=None))


def test_render_degradado_muda_o_som_e_mantem_o_formato():
    dry, params = _ruido(PREROLL_S + CLIP_S), np.full(11, 0.5)
    limpo = render_example(dry, params)
    sujo = render_example(dry, params, rng=np.random.default_rng(0),
                          degradacao={"ambiencia": 1, "corte_graves": 1, "ruido": 1})
    assert sujo.shape == limpo.shape and np.abs(sujo).max() == pytest.approx(0.9)
    assert not np.allclose(sujo, limpo)


def test_particoes_com_degradacao_geram_test_degradado(tmp_path):
    linhas = []
    for i, particao in enumerate(("train", "val", "test_in")):
        (tmp_path / "di" / "f").mkdir(parents=True, exist_ok=True)
        sf.write(tmp_path / "di" / "f" / f"a{i}.flac", _ruido(10, i), SR, subtype="PCM_24")
        linhas.append({"id": f"a{i}", "fonte": "f", "conteudo": "musica", "particao": particao})
    deg = {"ambiencia": 0.5, "corte_graves": 0.5}
    meta = generate_partitions(linhas, tmp_path / "di", tmp_path / "ds", train_count=4,
                               eval_count=2, workers=1, shard_size=2, degradacao=deg)
    assert meta["degradacao"] == deg
    assert "test_degradado" in meta["particoes"]
    ids = np.load(tmp_path / "ds" / "test_degradado" / "shard_0000.npz")["clip_ids"]
    assert all(str(i).startswith("a2@") for i in ids)  # trechos do test_in
    assert json.loads((tmp_path / "ds" / "meta.json").read_text(encoding="utf-8")) == meta
