import pytest

torch = pytest.importorskip("torch")

from timbrepro.model import TimbreCNN, make_resnet18, weighted_mse
from timbrepro.params import PARAM_NAMES

I = {n: PARAM_NAMES.index(n) for n in PARAM_NAMES}


def test_cnn_saida_em_zero_um():
    y = TimbreCNN().eval()(torch.randn(4, 1, 128, 282))
    assert y.shape == (4, 11)
    assert y.min() >= 0 and y.max() <= 1


def test_resnet18_saida_em_zero_um():
    y = make_resnet18().eval()(torch.randn(2, 1, 128, 282))
    assert y.shape == (2, 11)
    assert y.min() >= 0 and y.max() <= 1


def test_perda_zero_quando_igual():
    t = torch.rand(4, 11)
    assert weighted_mse(t, t).item() == 0.0


def test_delay_mix_zero_ignora_delay_time():
    t = torch.rand(4, 11)
    t[:, I["delay_mix"]] = 0.0
    p = t.clone()
    base = weighted_mse(p, t)
    p[:, I["delay_time"]] += 0.5
    assert weighted_mse(p, t).item() == pytest.approx(base.item())
    p[:, I["drive_gain"]] += 0.5
    assert weighted_mse(p, t).item() > base.item()
