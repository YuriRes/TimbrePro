import numpy as np

from timbrepro.onda import dist_ltas, dist_ltas_eq, match_eq, mrstft_db
from timbrepro.params import SAMPLE_RATE as SR
from scipy.signal import butter, sosfilt


def _ruido(s=1.0, seed=0):
    return np.random.default_rng(seed).normal(0, 0.1, int(s * SR))


def test_mesmo_sinal_tem_distancia_zero():
    x = _ruido()
    assert mrstft_db(x, 3 * x) < 1e-6 and dist_ltas(x, 3 * x) < 1e-6


def test_match_eq_desconta_um_filtro_largo():
    seco = _ruido()
    alvo = sosfilt(butter(2, [150, 4000], "bandpass", fs=SR, output="sos"), _ruido(seed=1))
    sem = dist_ltas(seco, alvo)
    com = dist_ltas_eq(seco, alvo, match_eq(seco, alvo))
    assert com < sem / 2
