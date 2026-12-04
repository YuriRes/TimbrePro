"""Auditoria do caminho ao vivo: cada ponto revisado tem um teste aqui."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import resample_poly

from timbrepro.chain import FxChain
from timbrepro.effects import Delay, Reverb
from timbrepro.live import (NIVEL_ALVO_DB, StreamStats, ganho_nivelado, make_callback, monta_processo,
                            referencia_nivel)
from timbrepro.onda import ltas
from timbrepro.params import BLOCK_SIZE, PARAM_NAMES, load_preset
from timbrepro.prepare import active_rms_db, normalize_level
from timbrepro.synth import synth_di

RAIZ = Path(__file__).parent.parent
LIMITADOS = sorted((RAIZ / "results/cp3/presets/cp3_delay_limitado").glob("*.json"))
DI = RAIZ / "data/di/idmt/idmt_d4_careersg_fast_classical_1_80BPM.flac"
rng = np.random.default_rng(0)
GRADE = [np.full(11, 0.5), np.zeros(11), np.ones(11), rng.uniform(size=11), rng.uniform(size=11)]


def _di(sr):
    return normalize_level(synth_di(sr=sr))[0]


# ------------------------------------------------------------------ cadeia DSP

@pytest.mark.parametrize("sr", [44100, 48000])
def test_reverb_em_blocos_igual_amostra_a_amostra(sr):
    """A 44,1 kHz o último passa-tudo (236) é menor que o bloco (256): não pode virar ruído."""
    x = np.random.default_rng(1).standard_normal(sr // 4) * 0.1
    a, b = Reverb(sr), Reverb(sr)
    em_blocos = np.concatenate([a.process(x[i:i + 256], 0.5, 0.5) for i in range(0, len(x), 256)])
    de_um_em_um = np.concatenate([b.process(x[i:i + 1], 0.5, 0.5) for i in range(len(x))])
    assert np.allclose(em_blocos, de_um_em_um, atol=1e-9)


@pytest.mark.parametrize("sr", [44100, 48000])
def test_delay_minimo_maior_que_o_bloco(sr):
    """O delay é vetorizado por bloco: o menor atraso tem de ser maior que o bloco."""
    assert Delay.TIME_S[0] * sr > BLOCK_SIZE


@pytest.mark.parametrize("i", range(len(GRADE)))
def test_44k_soa_como_48k(i):
    """A mesma cadeia nas duas taxas: o espectro médio não pode mudar."""
    p = GRADE[i]
    di48 = _di(48000)  # o mesmo sinal nas duas taxas (o synth_di sorteia ruído por taxa)
    y48 = FxChain(p, 48000).process(di48)
    y44 = resample_poly(FxChain(p, 44100).process(resample_poly(di48, 147, 160)), 160, 147)
    n = min(len(y48), len(y44))
    # Nos presets do CP3 a diferença fica em 0,05 a 0,2 dB; com o drive no máximo o aliasing (sem
    # sobreamostragem) e o amortecimento do reverb, que é por amostra, mudam um pouco com a taxa.
    assert np.sqrt(np.mean((ltas(y48[:n]) - ltas(y44[:n])) ** 2)) < 1.0


def test_estavel_com_tudo_no_maximo():
    x = 0.3 * np.random.default_rng(2).uniform(-1, 1, 30 * 44100)
    y = FxChain(np.ones(11), 44100).process(x)
    assert np.isfinite(y).all()
    rms = [np.sqrt(np.mean(y[i:i + 44100] ** 2)) for i in range(0, len(y), 44100)]
    assert max(rms[-5:]) < 1.05 * max(rms[:10])  # não cresce com o tempo


def test_silencio_continua_silencio():
    """Sem entrada, nada de ruído próprio (denormais, DC do bias do drive)."""
    for p in GRADE:
        y = FxChain(p, 44100).process(np.zeros(3 * 44100))
        assert np.abs(y).max() < 1e-12


def test_troca_de_preset_sem_degrau():
    """Trocar de preset no meio não pode dar salto maior que o próprio sinal varia."""
    x = 0.2 * np.sin(2 * np.pi * 110 * np.arange(2 * 44100) / 44100)
    c = FxChain(GRADE[3], 44100)
    a = c.process(x[:44100])
    c.set_params(GRADE[4])
    b = c.process(x[44100:])
    y = np.concatenate([a, b])
    salto = np.abs(np.diff(y))
    assert salto[44100 - 5:44100 + 5].max() < 3 * np.percentile(salto, 99.9)


# ------------------------------------------------------------------ live

@pytest.mark.parametrize("gate_db", [None, (-45.0, -51.0)])
def test_live_simulado_igual_ao_offline_amostra_a_amostra(gate_db):
    """O DI pela cadeia offline e pelo callback do live, bloco a bloco em float32: idênticos."""
    sr, n = 44100, 256
    params = GRADE[3]
    x = (_di(sr) * 10 ** (-18.8 / 20)).astype(np.float32)  # nível cru da Blackbox
    x = x[: len(x) // n * n]

    offline, *_ = monta_processo(params, sr, 18.8, gate_db)
    esperado = offline(x.astype(np.float64)).astype(np.float32)

    process, *_ = monta_processo(params, sr, 18.8, gate_db)
    cb = make_callback(process, StreamStats())
    saida = []
    for i in range(0, len(x), n):
        out = np.zeros((n, 2), dtype=np.float32)
        cb(x[i:i + n, None], out, n, None, None)
        assert np.array_equal(out[:, 0], out[:, 1])  # os dois lados do fone
        saida.append(out[:, 0].copy())
    assert np.array_equal(np.concatenate(saida), esperado)


def test_callback_cabe_no_bloco():
    """O pior bloco do caminho inteiro (gate + cadeia + nível) cabe com folga em 5,8 ms."""
    import time
    process, *_ = monta_processo(np.ones(11), 44100, 18.8, (-45.0, -51.0))
    x = 0.01 * np.random.default_rng(3).standard_normal(256)
    tempos = []
    for _ in range(400):
        t = time.perf_counter()
        process(x)
        tempos.append(time.perf_counter() - t)
    assert np.percentile(tempos, 99) * 1000 < 0.5 * 256 / 44100 * 1000


def test_nivel_iguala_os_presets():
    """Com o nivelamento, o mesmo DI sai no mesmo volume em qualquer preset da grade."""
    for p in GRADE:
        g = ganho_nivelado(p, 44100)
        rms = active_rms_db(np.clip(g * FxChain(p, 44100).process(referencia_nivel(44100)), -1, 1), 44100)
        if not np.isfinite(rms):  # volume do drive em 0: não há o que nivelar
            assert g == 1.0
            continue
        assert abs(rms - NIVEL_ALVO_DB) < 1.0 or g in (10 ** (12 / 20), 10 ** (-12 / 20))


@pytest.mark.skipif(not (LIMITADOS and DI.exists()), reason="presets ou DI do IDMT ausentes")
def test_nivel_com_di_real_nos_presets_do_cp3():
    """Com um DI de verdade os presets ficam a poucos dB um do outro (antes: 17 dB de diferença)."""
    from timbrepro.audio import read_mono
    di = normalize_level(resample_poly(read_mono(DI)[:20 * 48000], 147, 160))[0]
    niveis = []
    for p in LIMITADOS:
        params = load_preset(p)
        y = np.clip(ganho_nivelado(params, 44100) * FxChain(params, 44100).process(di), -1, 1)
        niveis.append(active_rms_db(y, 44100))
    assert max(niveis) - min(niveis) < 4.0


# ------------------------------------------------------------------ presets

@pytest.mark.skipif(not LIMITADOS, reason="presets do CP3 ausentes")
def test_presets_limitados_respeitam_o_teto_do_delay():
    from timbrepro.saidas import DELAY_FEEDBACK_MAX, DELAY_MIX_MAX
    for p in LIMITADOS:
        params = dict(zip(PARAM_NAMES, load_preset(p)))
        assert params["delay_mix"] <= DELAY_MIX_MAX + 1e-9, p.stem
        assert params["delay_feedback"] <= DELAY_FEEDBACK_MAX + 1e-9, p.stem
        assert all(0 <= v <= 1 for v in params.values()), p.stem


@pytest.mark.skipif(not LIMITADOS, reason="presets do CP3 ausentes")
def test_presets_sao_independentes_da_taxa():
    """O preset guarda valores de 0 a 1, sem nada em amostras: serve a 44,1 e a 48 kHz."""
    for p in LIMITADOS:
        dados = json.loads(p.read_text(encoding="utf-8"))
        assert not any(k for k in dados if "sample" in k.lower() or k.lower() in ("sr", "samplerate"))
