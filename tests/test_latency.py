import numpy as np
import pytest

from timbrepro.latency import estimate_delay, make_click
from timbrepro.params import SAMPLE_RATE

DELAY = 480  # 10 ms a 48 kHz


def delayed(sent, n=DELAY):
    return np.concatenate([np.zeros(n), sent])[:len(sent)]


def test_click_tem_duracao_esperada():
    assert len(make_click()) == int(1.51 * SAMPLE_RATE)


def test_atraso_conhecido():
    sent = make_click()
    assert estimate_delay(sent, delayed(sent)) == pytest.approx(10.0, abs=0.05)


def test_atraso_com_ruido():
    sent = make_click()
    noise = np.random.default_rng(0).normal(0, 0.05, len(sent))
    assert estimate_delay(sent, delayed(sent) + noise) == pytest.approx(10.0, abs=0.05)


def test_sem_clique_levanta_erro():
    sent = make_click()
    with pytest.raises(ValueError, match="nenhum clique detectado"):
        estimate_delay(sent, np.zeros_like(sent))
