import numpy as np
import pytest

from timbrepro.calibracao import ganho_salvo, salva, sugere_ganho
from timbrepro.params import SAMPLE_RATE as SR


def _seno(rms_db, segundos=2):
    t = np.arange(int(segundos * SR)) / SR
    return np.sqrt(2) * 10 ** (rms_db / 20) * np.sin(2 * np.pi * 220 * t)


def test_seno_a_menos_35_sugere_mais_15():
    ganho, rms, _ = sugere_ganho(_seno(-35))
    assert rms == pytest.approx(-35, abs=0.1)
    assert ganho == pytest.approx(15, abs=0.1)


def test_ganho_limitado_pelo_pico():
    x = _seno(-35)
    x[100] = 0.5  # um pico isolado a −6 dBFS
    ganho, _, pico = sugere_ganho(x)
    assert ganho == pytest.approx(-1 - pico, abs=0.01)


def test_silencio_da_erro_claro():
    with pytest.raises(ValueError, match="gate"):
        sugere_ganho(np.zeros(SR))


def test_salva_e_le_o_ganho(tmp_path):
    caminho = tmp_path / "c.json"
    assert ganho_salvo(caminho) == 0.0
    salva(12.345, caminho, rms_ativo_db=-32.3)
    assert ganho_salvo(caminho) == pytest.approx(12.35)
