import numpy as np

from timbrepro.gate import NoiseGate


def _blocos(x, gate, n=256):
    return np.concatenate([gate.process(x[i:i + n]) for i in range(0, len(x), n)])


def test_corta_ruido_e_deixa_nota_passar():
    rng = np.random.default_rng(0)
    sr = 44100
    ruido = 10 ** (-65 / 20) * rng.standard_normal(sr // 2)
    t = np.arange(sr // 2) / sr
    nota = 0.1 * np.sin(2 * np.pi * 220 * t) + ruido
    gate = NoiseGate(threshold_db=-50, sr=sr)
    y = _blocos(np.concatenate([ruido, nota, ruido]), gate)
    rms = lambda v: 20 * np.log10(np.sqrt(np.mean(v ** 2)))
    assert rms(y[:sr // 2 - 256]) < rms(ruido) - 40    # silêncio inicial cortado
    meio = y[sr // 2 + 2048: sr - 2048]
    assert abs(rms(meio) - rms(nota[2048:-2048])) < 0.5   # nota intacta
    assert rms(y[-sr // 4:]) < rms(ruido) - 30         # depois do release, cortado de novo
    assert gate.blocks_closed > 0


def test_reverb_a_44k_igual_amostra_a_amostra_e_em_blocos():
    """A 44,1 kHz o último passa-tudo (236) é menor que o bloco (256): não pode virar ruído."""
    from timbrepro.effects import Reverb
    rng = np.random.default_rng(1)
    x = rng.standard_normal(44100 // 4) * 0.1
    a, b = Reverb(44100), Reverb(44100)
    em_blocos = np.concatenate([a.process(x[i:i + 256], 0.5, 0.5) for i in range(0, len(x), 256)])
    de_um_em_um = np.concatenate([b.process(x[i:i + 1], 0.5, 0.5) for i in range(len(x))])
    assert np.allclose(em_blocos, de_um_em_um, atol=1e-9)
