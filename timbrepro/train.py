"""Treino da CNN a partir dos shards em disco, com linhas de base para comparar o erro.

O MAE por parâmetro só diz algo se houver régua: a média do treino (o que um modelo
que não ouve nada acertaria) e o sorteio uniforme (o piso). A CNN precisa ficar abaixo dos dois.
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from timbrepro.model import make_net, perda
from timbrepro.saidas import IDX_CHAVES, LIMIAR, SAIDAS, alvos, pesos

MAX_SHIFT = 32  # quadros de deslocamento circular no tempo
MAX_FREQ_MASK = 16  # bandas mel
MAX_TIME_MASK = 24  # quadros
SEED = 0
EPS = 1e-8
TESTES = ("test_in", "test_out", "test_degradado")


def split_shards(paths):
    """Divide por shard (nunca no meio de um): ordena; 10% validação e 10% teste do fim, resto treino."""
    paths = sorted(paths)
    if len(paths) < 3:
        raise ValueError(f"são necessários ao menos 3 shards (treino, validação e teste); há {len(paths)}")
    n_val = n_test = max(1, round(0.1 * len(paths)))
    n_train = len(paths) - n_val - n_test
    return paths[:n_train], paths[n_train:n_train + n_val], paths[n_train + n_val:]


class ShardDataset(Dataset):
    """Carrega todos os shards na memória (float16) e padroniza cada mel ao ser lido.

    Os shards guardam os 11 parâmetros usados no render; `params` aqui já são os 12 alvos da
    rede (`saidas.alvos`). Por isso shards gerados no Checkpoint 2 continuam servindo.
    """

    def __init__(self, paths, stats, augment: bool):
        mels, params = [], []
        for p in paths:
            with np.load(p) as d:
                mels.append(d["mels"])
                params.append(d["params"])
        self.mels = np.concatenate(mels)
        self.params = alvos(np.concatenate(params))
        self.stats = stats
        self.augment = augment
        self.rng = np.random.default_rng(SEED)

    def __len__(self):
        return len(self.mels)

    def __getitem__(self, i):
        mel = self.mels[i].astype(np.float32)
        if self.augment:
            mel = self._aumenta(mel)
        mel = (mel - self.stats["mean"]) / self.stats["std"]
        return torch.from_numpy(mel[None].astype(np.float32)), torch.from_numpy(self.params[i])

    def _aumenta(self, mel):
        """Desloca no tempo e mascara faixas com o mínimo do próprio mel (o "silêncio" dele)."""
        mel = np.roll(mel, int(self.rng.integers(-MAX_SHIFT, MAX_SHIFT + 1)), axis=1)
        piso = mel.min()
        n_freq, n_tempo = mel.shape
        w = int(self.rng.integers(0, MAX_FREQ_MASK + 1))
        f0 = int(self.rng.integers(0, n_freq - w + 1))
        mel[f0:f0 + w, :] = piso
        w = int(self.rng.integers(0, MAX_TIME_MASK + 1))
        t0 = int(self.rng.integers(0, n_tempo - w + 1))
        mel[:, t0:t0 + w] = piso
        return mel


def mae_ponderado(pred, target):
    """Erro por saída (12), com os pesos de `saidas.pesos`.

    Nos contínuos é o MAE: com o efeito desligado, mix, tempo, feedback e tamanho não deixam
    marca no áudio e não contam. Nas chaves, a previsão passa pelo limiar de 0,5 antes, então o
    valor é a taxa de erro (1 − acurácia) do liga/desliga.
    """
    pred, target = np.array(pred, dtype=np.float64), np.asarray(target, dtype=np.float64)
    pred[:, IDX_CHAVES] = pred[:, IDX_CHAVES] >= LIMIAR
    peso = pesos(target)
    return (peso * np.abs(pred - target)).sum(axis=0) / np.maximum(peso.sum(axis=0), EPS)


def baseline_mae(train_params, test_params):
    """Erro por saída de `media` (média do treino; nas chaves, a classe mais comum) e
    `aleatorio` (uniforme, semente 0)."""
    test_params = np.asarray(test_params)
    media = mae_ponderado(np.mean(train_params, axis=0, keepdims=True), test_params)
    sorteio = np.random.default_rng(0).random(test_params.shape)
    return {"media": media, "aleatorio": mae_ponderado(sorteio, test_params)}


def _perda_media(net, loader, device):
    net.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            total += perda(net(x), y).item() * len(x)
            n += len(x)
    return total / n


def _mae_teste(net, loader, device):
    net.eval()
    previsoes, alvos = [], []
    with torch.no_grad():
        for x, y in loader:
            previsoes.append(torch.sigmoid(net(x.to(device))).cpu())
            alvos.append(y)
    return mae_ponderado(torch.cat(previsoes).numpy(), torch.cat(alvos).numpy())


def is_partitioned(data_dir):
    """Dataset gerado do manifesto: uma pasta por partição (train, val, test_in e, às vezes,
    test_out e test_degradado)."""
    return all((Path(data_dir) / p).is_dir() for p in ("train", "val", "test_in"))


def _shards(pasta):
    return sorted(Path(pasta).glob("shard_*.npz"))


def main(data_dir, out_dir, arch="cnn", epochs=30, batch=64, lr=1e-3, loader_workers=0):
    """Treina e grava `<arch>.pt` e `<arch>_mae.json` em `out_dir`.

    `loader_workers` > 0 prepara os lotes em processos paralelos (útil com GPU). No Windows cada
    processo recebe uma cópia do dataset na memória, então comece com 2 a 4.
    """
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    particionado = is_partitioned(data_dir)
    with np.load(data_dir / ("train" if particionado else "") / "stats.npz") as s:
        stats = {"mean": float(s["mean"]), "std": float(s["std"])}
    if particionado:
        treino, val = _shards(data_dir / "train"), _shards(data_dir / "val")
        testes = {nome: _shards(data_dir / nome) for nome in TESTES
                  if (data_dir / nome).is_dir()}
    else:  # modo antigo: uma pasta só, dividida por shard
        treino, val, teste = split_shards(data_dir.glob("shard_*.npz"))
        testes = {"teste": teste}
    ds_treino = ShardDataset(treino, stats, augment=True)
    ds_val = ShardDataset(val, stats, augment=False)
    ds_testes = {nome: ShardDataset(s, stats, augment=False) for nome, s in testes.items()}
    tamanhos = ", ".join(f"{len(d)} {n}" for n, d in ds_testes.items())
    print(f"{len(ds_treino)} treino, {len(ds_val)} validação, {tamanhos}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"dispositivo: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))
    torch.manual_seed(SEED)
    net = make_net(arch).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def carrega(ds, embaralha):
        return DataLoader(ds, batch_size=batch, shuffle=embaralha, num_workers=loader_workers,
                          persistent_workers=loader_workers > 0, pin_memory=device == "cuda")

    l_treino, l_val = carrega(ds_treino, True), carrega(ds_val, False)

    out_dir.mkdir(parents=True, exist_ok=True)
    melhor, melhor_estado = float("inf"), None
    for epoca in range(1, epochs + 1):
        net.train()
        for x, y in l_treino:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            perda(net(x), y).backward()
            opt.step()
        sched.step()
        perda_val = _perda_media(net, l_val, device)
        print(f"época {epoca}/{epochs}: perda de validação {perda_val:.5f}")
        if perda_val < melhor:
            melhor = perda_val
            melhor_estado = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            # grava a cada melhora: uma desconexão (Colab) não perde o treino todo
            torch.save({"state_dict": melhor_estado, "stats": stats, "arch": arch,
                        "saidas": list(SAIDAS)},
                       out_dir / f"{arch}.pt")

    if melhor_estado is None:
        raise RuntimeError("nenhuma época terminou com perda de validação finita "
                           "(epochs=0 ou perda NaN); nada para salvar")
    net.load_state_dict(melhor_estado)

    def por_parametro(ds_teste):
        valores = {"modelo": _mae_teste(net, carrega(ds_teste, False), device),
                   **baseline_mae(ds_treino.params, ds_teste.params)}
        return {k: {n: float(v) for n, v in zip(SAIDAS, vals)} for k, vals in valores.items()}

    mae = {nome: por_parametro(ds) for nome, ds in ds_testes.items()}
    if not particionado:  # mantém o formato antigo do json: {modelo, media, aleatorio}
        mae = mae["teste"]
    (out_dir / f"{arch}_mae.json").write_text(json.dumps(mae, indent=2), encoding="utf-8")
    print(json.dumps(mae, indent=2))
    return mae
