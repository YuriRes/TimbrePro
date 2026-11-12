"""CNN que lê o espectrograma mel e prevê os 11 parâmetros normalizados.

A perda é ponderada: se o mix do delay (ou do reverb) é zero no alvo, o tempo e o
feedback (ou o tamanho) não deixam marca no áudio, então errar neles não deve ser punido.
"""

import torch
from torch import nn

from timbrepro.params import PARAM_NAMES

_CANAIS = (32, 64, 128, 256, 256)
_DELAY_MIX = PARAM_NAMES.index("delay_mix")
_REVERB_MIX = PARAM_NAMES.index("reverb_mix")
_DEPENDE_DELAY = [PARAM_NAMES.index("delay_time"), PARAM_NAMES.index("delay_feedback")]
_DEPENDE_REVERB = [PARAM_NAMES.index("reverb_size")]
_DEPENDENCIAS = ((_DELAY_MIX, _DEPENDE_DELAY), (_REVERB_MIX, _DEPENDE_REVERB))  # (mix, params que dependem dele)


class TimbreCNN(nn.Module):
    """Entrada (B, 1, 128, 282); saída (B, n_params) em [0, 1]."""

    def __init__(self, n_params: int = 11):
        super().__init__()
        blocos, entrada = [], 1
        for saida in _CANAIS:
            blocos += [
                nn.Conv2d(entrada, saida, 3, padding=1),
                nn.BatchNorm2d(saida),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ]
            entrada = saida
        self.features = nn.Sequential(*blocos, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Linear(_CANAIS[-1], n_params)

    def forward(self, x):
        return torch.sigmoid(self.head(self.features(x)))


def weighted_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """MSE médio em lote e parâmetros, com delay/reverb pesados pelo mix do alvo."""
    peso = torch.ones_like(target)
    for mix, depende in _DEPENDENCIAS:
        peso[:, depende] = target[:, mix : mix + 1]
    return (peso * (pred - target) ** 2).mean()


def make_resnet18(n_params: int = 11) -> nn.Module:
    """Baseline: ResNet-18 sem pesos pré-treinados, 1 canal de entrada e sigmoide na saída."""
    from torchvision.models import resnet18

    m = resnet18(weights=None)
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    m.fc = nn.Sequential(nn.Linear(m.fc.in_features, n_params), nn.Sigmoid())
    return m


def load_predictor(path):
    """Carrega um checkpoint e devolve (predict, stats).

    `predict` recebe mels float32 (B, 1, 128, 282) já padronizados com `stats` e devolve
    um array numpy (B, 11); assim quem chama (match.py) não precisa importar torch.
    """
    ck = torch.load(path, map_location="cpu")
    net = TimbreCNN() if ck["arch"] == "cnn" else make_resnet18()
    net.load_state_dict(ck["state_dict"])
    net.eval()

    def predict(mels):
        with torch.no_grad():
            return net(torch.from_numpy(mels)).numpy()

    return predict, ck["stats"]
