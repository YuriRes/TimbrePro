import numpy as np

from timbrepro.params import PARAM_NAMES
from timbrepro.saidas import limita_delay

I = {nome: i for i, nome in enumerate(PARAM_NAMES)}


def test_reescala_so_mix_e_feedback_do_delay():
    p = np.full(len(PARAM_NAMES), 0.8)
    q = limita_delay(p)
    assert np.isclose(q[I["delay_mix"]], 0.28)
    assert np.isclose(q[I["delay_feedback"]], 0.4)
    outros = [i for n, i in I.items() if n not in ("delay_mix", "delay_feedback")]
    assert np.allclose(q[outros], 0.8)
    assert np.allclose(p, 0.8)  # não altera a entrada


def test_delay_desligado_continua_desligado():
    p = np.zeros((2, len(PARAM_NAMES)))
    assert np.all(limita_delay(p) == 0)
