import numpy as np
import pytest

from timbrepro.params import PARAM_NAMES
from timbrepro.saidas import (CHAVES, DRIVE_LEVEL_PADRAO, N_SAIDAS, SAIDAS, alvos, para_params,
                              pesos)

P = {n: i for i, n in enumerate(PARAM_NAMES)}
S = {n: i for i, n in enumerate(SAIDAS)}


def test_saidas_sem_drive_level_e_com_chaves():
    assert "drive_level" not in SAIDAS
    assert SAIDAS[-2:] == CHAVES and N_SAIDAS == 12


def test_alvos_marcam_efeito_ligado_pelo_mix():
    params = np.full((3, 11), 0.5)
    params[:, P["delay_mix"]] = [0.0, 0.03, 0.4]
    params[:, P["reverb_mix"]] = [0.9, 0.0, 0.06]
    a = alvos(params)
    assert a.shape == (3, 12)
    np.testing.assert_array_equal(a[:, S["delay_on"]], [0, 0, 1])
    np.testing.assert_array_equal(a[:, S["reverb_on"]], [1, 0, 1])
    np.testing.assert_allclose(a[:, S["delay_mix"]], [0.0, 0.03, 0.4])


def test_pesos_zeram_parametros_do_efeito_desligado():
    params = np.full((2, 11), 0.5)
    params[0, P["delay_mix"]] = 0.0
    w = pesos(alvos(params))
    assert w[0, S["delay_mix"]] == 0 and w[0, S["delay_time"]] == 0
    assert w[1, S["delay_mix"]] == 1 and w[1, S["delay_time"]] == pytest.approx(0.5)
    assert w[0, S["drive_gain"]] == 1 and w[0, S["delay_on"]] == 1


def test_para_params_com_gate_desliga_abaixo_de_meio():
    out = np.full((2, 12), 0.6)
    out[0, S["reverb_on"]] = 0.3
    p = para_params(out)
    assert p.shape == (2, 11)
    assert p[0, P["reverb_mix"]] == 0 and p[1, P["reverb_mix"]] == pytest.approx(0.6)
    assert (p[:, P["drive_level"]] == DRIVE_LEVEL_PADRAO).all()


def test_para_params_sem_gate_multiplica_pela_probabilidade():
    out = np.full((1, 12), 0.5)
    out[0, S["delay_on"]] = 0.2
    p = para_params(out, gate=False)
    assert p[0, P["delay_mix"]] == pytest.approx(0.1)


def test_ida_e_volta_preserva_os_parametros_audiveis():
    params = np.random.default_rng(0).uniform(0.1, 1, (5, 11))
    volta = para_params(alvos(params), drive_level=0.7)
    keep = [i for n, i in P.items() if n != "drive_level"]
    np.testing.assert_allclose(volta[:, keep], params[:, keep], rtol=1e-6)
