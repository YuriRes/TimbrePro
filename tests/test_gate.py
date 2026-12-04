from pathlib import Path

import numpy as np
import pytest

from timbrepro.gate import NoiseGate, envelope_pico_db, limiares_do_chiado

SR = 44100
CHIADO_DB = -62.0  # o chiado medido na Blackbox, em RMS, entrada crua


def _blocos(x, gate, detect=None, n=256):
    detect = x if detect is None else detect
    return np.concatenate([gate.process(x[i:i + n], detect[i:i + n]) for i in range(0, len(x), n)])


def _ganho(x, y):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(x) > 1e-9, y / x, np.nan)


def _palhetada(dur_s, pico_db=-20.0, f=196.0, decaimento_s=1.2, seed=0):
    """Nota de guitarra sintética: ataque rápido e decaimento longo, como uma corda solta."""
    t = np.arange(int(dur_s * SR)) / SR
    env = np.exp(-t / decaimento_s) * np.minimum(1, t / 0.002)
    som = sum(np.sin(2 * np.pi * f * k * t) / k for k in (1, 2, 3, 4))
    return 10 ** (pico_db / 20) * env * som / np.abs(som).max()


def _chiado(n, seed=1):
    return 10 ** (CHIADO_DB / 20) * np.random.default_rng(seed).standard_normal(n)


def _gate_calibrado():
    abre, fecha = limiares_do_chiado(envelope_pico_db(_chiado(SR, seed=9), SR))
    return NoiseGate(abre, fecha, sr=SR)


def test_limiares_ficam_acima_do_chiado():
    abre, fecha = limiares_do_chiado(envelope_pico_db(_chiado(SR), SR))
    assert CHIADO_DB + 6 < fecha < abre - 5
    assert abre < -36  # longe dos picos da guitarra (~−20 dBFS crus)


def test_so_chiado_nunca_abre():
    gate = _gate_calibrado()
    x = _chiado(10 * SR, seed=2)
    y = _blocos(x, gate)
    assert gate.transitions == 0
    assert np.allclose(np.abs(y[SR:]), np.abs(x[SR:]) * 10 ** (-30 / 20), rtol=1e-6)  # atenua 30 dB, não zera


def test_nota_sustentando_passa_inteira_e_sem_chattering():
    gate = _gate_calibrado()
    silencio, nota = _chiado(SR // 2, 3), _palhetada(4.0)
    x = np.concatenate([silencio, nota + _chiado(len(nota), 4), _chiado(2 * SR, 5)])
    y = _blocos(x, gate)
    g = _ganho(x, y)
    assert gate.transitions == 2  # abre uma vez e fecha uma vez
    ini = len(silencio)
    # do ataque (passados 8 ms, 8 constantes de tempo) até a nota cair a 10 dB do fechamento, o ganho é 1: nada corta
    env_nota = np.abs(nota)
    ate = ini + np.nonzero(env_nota > 10 ** ((gate.close_db + 10) / 20))[0].max()
    assert np.nanmin(g[ini + int(0.008 * SR):ate]) > 0.999
    # fecha devagar: entre amostras o ganho muda pouco, então não há clique
    passo = np.abs(np.diff(np.nan_to_num(g[ate:], nan=0)))
    assert np.max(passo[np.isfinite(passo)]) < 0.01
    # e no fim está atenuado
    assert np.nanmax(g[-SR // 2:]) < 10 ** (-29 / 20)


def test_ataque_rapido():
    gate = _gate_calibrado()
    x = np.concatenate([_chiado(SR // 4), _palhetada(0.5)])
    y = _blocos(x, gate)
    g = _ganho(x, y)
    ini = SR // 4
    assert np.nanmin(g[ini + int(0.006 * SR):ini + int(0.1 * SR)]) > 0.99  # constante de 1 ms: 99% em ~5 ms


def test_notas_rapidas_seguidas_nao_tremem():
    gate = _gate_calibrado()
    notas = [np.concatenate([_palhetada(0.25, -24, f), np.zeros(int(0.02 * SR))])
             for f in (196, 220, 247, 262) * 4]
    x = np.concatenate(notas)
    x = x + _chiado(len(x), 6)
    _blocos(x, gate)
    assert gate.transitions <= 1  # fica aberto na frase inteira


def test_blocos_iguais_ao_sinal_inteiro():
    x = np.concatenate([_chiado(SR // 2), _palhetada(2.0), _chiado(SR)])
    a, b = _gate_calibrado(), _gate_calibrado()
    assert np.array_equal(_blocos(x, a, n=256), b.process(x))


def test_detecta_pela_entrada_crua():
    """O limiar é da entrada crua: o ganho de entrada não muda quando o gate abre."""
    x = np.concatenate([_chiado(SR // 2), _palhetada(1.0)])
    a, b = _gate_calibrado(), _gate_calibrado()
    ganho = 10 ** (18.8 / 20)
    ya = _blocos(x * ganho, a, detect=x)
    yb = _blocos(x, b)
    assert np.allclose(ya, yb * ganho)
    assert a.transitions == b.transitions == 1


DI = Path("data/di/idmt/idmt_d4_careersg_fast_classical_1_80BPM.flac")


@pytest.mark.skipif(not DI.exists(), reason="DI do IDMT não está nesta máquina")
def test_di_real_com_chiado():
    """Um DI de verdade, no nível cru da Blackbox, com o chiado medido: notas intactas, poucas trocas."""
    from scipy.signal import resample_poly

    from timbrepro.audio import read_mono
    di = resample_poly(read_mono(DI)[:20 * 48000], 147, 160)
    di = di * (10 ** (-20 / 20) / np.abs(di).max())  # picos em −20 dBFS, como a guitarra na Blackbox
    x = di + _chiado(len(di), 7)
    gate = _gate_calibrado()
    y = _blocos(x, gate)
    alto = np.abs(di) > 10 ** (-40 / 20)  # trechos claramente tocando
    perda_db = 10 * np.log10(np.sum(y[alto] ** 2) / np.sum(x[alto] ** 2))
    assert perda_db > -0.2
    assert gate.transitions < 2 * 40  # bem menos que uma troca por bloco
