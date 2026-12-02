"""CNN que lê o espectrograma mel e prevê as 12 saídas de `saidas.SAIDAS`.

A rede devolve logits. A perda junta um MSE ponderado nos 10 parâmetros contínuos (com o efeito
desligado, o mix e os parâmetros dele não soam e não são punidos) e uma entropia cruzada
binária nas chaves liga/desliga do delay e do reverb.

Checkpoints do Checkpoint 2 (11 saídas com sigmoide, sem a chave "saidas") continuam
carregando em `load_predictor`, para comparar o modelo antigo com o novo nas mesmas músicas.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from timbrepro.saidas import EFEITOS, IDX_CHAVES, N_SAIDAS, SAIDAS, para_params

_CANAIS = (32, 64, 128, 256, 256)
PESO_CHAVES = 0.1  # BCE começa em ~0,69 e o MSE em ~0,08: isto deixa os dois na mesma escala
_N_CONT = N_SAIDAS - len(IDX_CHAVES)


class TimbreCNN(nn.Module):
    """Entrada (B, 1, 128, 282); saída (B, n_saidas) em logits."""

    def __init__(self, n_saidas: int = N_SAIDAS):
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
        self.head = nn.Linear(_CANAIS[-1], n_saidas)

    def forward(self, x):
        return self.head(self.features(x))


def make_resnet18(n_saidas: int = N_SAIDAS) -> nn.Module:
    """Baseline: ResNet-18 sem pesos pré-treinados, 1 canal de entrada, saída em logits."""
    from torchvision.models import resnet18

    m = resnet18(weights=None)
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    # Sequential para as chaves do state_dict (fc.0.*) baterem com os checkpoints antigos
    m.fc = nn.Sequential(nn.Linear(m.fc.in_features, n_saidas))
    return m


def pesos_torch(alvo: torch.Tensor) -> torch.Tensor:
    """Mesmo que `saidas.pesos`, em torch."""
    peso = torch.ones_like(alvo)
    for chave, mix, depende in EFEITOS:
        peso[:, mix] = alvo[:, chave]
        peso[:, depende] = alvo[:, mix:mix + 1] * alvo[:, chave:chave + 1]
    return peso


def perda(logits: torch.Tensor, alvo: torch.Tensor) -> torch.Tensor:
    """MSE ponderado nos contínuos + PESO_CHAVES × BCE nas chaves."""
    peso = pesos_torch(alvo)[:, :_N_CONT]
    mse = (peso * (torch.sigmoid(logits[:, :_N_CONT]) - alvo[:, :_N_CONT]) ** 2).mean()
    bce = F.binary_cross_entropy_with_logits(logits[:, IDX_CHAVES], alvo[:, IDX_CHAVES])
    return mse + PESO_CHAVES * bce


def make_net(arch, n_saidas=N_SAIDAS):
    return TimbreCNN(n_saidas) if arch == "cnn" else make_resnet18(n_saidas)


def load_predictor(path):
    """Carrega um checkpoint e devolve (predict, stats).

    `predict(mels)` recebe mels float32 (B, 1, 128, 282) já padronizados com `stats` e devolve
    um array numpy (B, 11) de presets, com o mix de delay e reverb multiplicado pela
    probabilidade de ligado (um valor contínuo, bom para comparar previsões). Em modelos novos,
    `predict.saidas(mels)` devolve as 12 saídas em [0, 1]; em checkpoints do CP2, `predict.saidas`
    é None. Quem chama (match.py) não precisa importar torch.
    """
    ck = torch.load(path, map_location="cpu")
    nomes = ck.get("saidas")
    legado = nomes is None
    if not legado and tuple(nomes) != SAIDAS:
        raise ValueError(f"{path}: saídas {nomes} diferentes das deste código {SAIDAS}")
    net = make_net(ck["arch"], 11 if legado else N_SAIDAS)
    net.load_state_dict(ck["state_dict"])
    net.eval()

    def saidas(mels):
        with torch.no_grad():
            return torch.sigmoid(net(torch.from_numpy(mels))).numpy()

    def predict(mels):
        out = saidas(mels)
        return out if legado else para_params(out, gate=False).astype(np.float32)

    predict.saidas = None if legado else saidas
    predict.legado = legado
    return predict, ck["stats"]
