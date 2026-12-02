import numpy as np
import pytest

torch = pytest.importorskip("torch")

from timbrepro.model import TimbreCNN, load_predictor, make_resnet18, perda
from timbrepro.saidas import N_SAIDAS, SAIDAS, alvos

S = {n: i for i, n in enumerate(SAIDAS)}


def _alvo(n=4):
    params = np.random.default_rng(0).uniform(0.2, 1, (n, 11))
    return torch.from_numpy(alvos(params))


def _logits(alvo):
    """Logits que reproduzem o alvo (chaves com logits grandes)."""
    t = alvo.clamp(1e-4, 1 - 1e-4)
    return torch.log(t / (1 - t))


def test_cnn_devolve_logits_das_12_saidas():
    y = TimbreCNN().eval()(torch.randn(4, 1, 128, 282))
    assert y.shape == (4, N_SAIDAS)


def test_resnet18_devolve_logits_das_12_saidas():
    y = make_resnet18().eval()(torch.randn(2, 1, 128, 282))
    assert y.shape == (2, N_SAIDAS)


def test_perda_quase_zero_quando_acerta():
    t = _alvo()
    assert perda(_logits(t), t).item() < 1e-3


def test_delay_desligado_ignora_tempo_mix_e_feedback():
    t = _alvo()
    t[:, S["delay_on"]] = 0.0
    lg = _logits(t)
    base = perda(lg, t).item()
    for nome in ("delay_time", "delay_feedback", "delay_mix"):
        lg2 = lg.clone()
        lg2[:, S[nome]] += 3
        assert perda(lg2, t).item() == pytest.approx(base)
    lg2 = lg.clone()
    lg2[:, S["drive_gain"]] -= 3
    assert perda(lg2, t).item() > base


def test_chave_errada_aumenta_a_perda():
    t = _alvo()
    lg = _logits(t)
    lg2 = lg.clone()
    lg2[:, S["reverb_on"]] = -lg2[:, S["reverb_on"]]
    assert perda(lg2, t).item() > perda(lg, t).item() + 0.1


def test_carrega_checkpoint_do_cp2(tmp_path):
    """Checkpoints antigos (11 saídas, sem "saidas") continuam servindo para comparar."""
    net = TimbreCNN(11)
    torch.save({"state_dict": net.state_dict(), "stats": {"mean": 0.0, "std": 1.0},
                "arch": "cnn"}, tmp_path / "cp2.pt")
    predict, _ = load_predictor(tmp_path / "cp2.pt")
    assert predict.legado and predict.saidas is None
    y = predict(np.zeros((2, 1, 128, 282), np.float32))
    assert y.shape == (2, 11) and y.min() >= 0 and y.max() <= 1


def test_carrega_resnet_do_cp2(tmp_path):
    from torch import nn
    from torchvision.models import resnet18

    antigo = resnet18(weights=None)
    antigo.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    antigo.fc = nn.Sequential(nn.Linear(antigo.fc.in_features, 11), nn.Sigmoid())
    torch.save({"state_dict": antigo.state_dict(), "stats": {"mean": 0.0, "std": 1.0},
                "arch": "resnet"}, tmp_path / "cp2.pt")
    predict, _ = load_predictor(tmp_path / "cp2.pt")
    assert predict(np.zeros((1, 1, 128, 282), np.float32)).shape == (1, 11)


def test_modelo_novo_devolve_preset_e_saidas(tmp_path):
    torch.save({"state_dict": TimbreCNN().state_dict(), "stats": {"mean": 0.0, "std": 1.0},
                "arch": "cnn", "saidas": list(SAIDAS)}, tmp_path / "cp3.pt")
    predict, _ = load_predictor(tmp_path / "cp3.pt")
    mels = np.zeros((2, 1, 128, 282), np.float32)
    assert predict(mels).shape == (2, 11)
    assert predict.saidas(mels).shape == (2, N_SAIDAS)


def test_checkpoint_com_saidas_diferentes_da_erro(tmp_path):
    torch.save({"state_dict": TimbreCNN().state_dict(), "stats": {}, "arch": "cnn",
                "saidas": ["a"] * N_SAIDAS}, tmp_path / "x.pt")
    with pytest.raises(ValueError, match="saídas"):
        load_predictor(tmp_path / "x.pt")
