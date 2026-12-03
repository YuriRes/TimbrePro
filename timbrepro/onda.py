"""Avaliação pela própria onda: tocar o preset previsto e comparar o som com o original.

O erro por parâmetro mede se a rede acerta os números da cadeia sintética; aqui medimos se o
som que sai da cadeia com o preset previsto se parece com o som de verdade.

- EGFxSet: cada nota existe limpa e com um pedal real. A rede prevê o preset a partir da nota
  com pedal, a nota limpa passa pela cadeia com esse preset e o resultado é comparado com a
  nota com pedal (a mesma execução, então dá para comparar quadro a quadro).
- Músicas (com match EQ): uma curva larga (~1 oitava) leva o DI seco ao stem e entra igual em
  todos os presets, no lugar do amp e da caixa que não conhecemos (`ltas_matcheq_db`).
- Músicas: não há DI da mesma execução. Um DI do test_out passa pela cadeia com o preset da
  música e comparamos só o timbre médio (espectro médio de longo prazo e centroide) com o stem
  de guitarra do Demucs, que não depende das notas tocadas.

Linhas de base, para dar escala: "seco" (o DI sem efeito nenhum) e "medio" (o preset médio do
treino). Um modelo útil precisa ficar abaixo das duas.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import stft

from timbrepro.audio import read_mono
from timbrepro.features import mel_filterbank
from timbrepro.params import SAMPLE_RATE

RESOLUCOES = (512, 1024, 2048)
PISO_DB = 80.0  # abaixo disso (em relação ao pico da referência) é ruído
LAG_MAX = 2400  # 50 ms: atraso máximo procurado entre a nota limpa e a nota com pedal
_MEL = mel_filterbank(n_fft=2048, n_mels=64)


def _rms_unit(x):
    r = np.sqrt(np.mean(x ** 2))
    return x / r if r > 1e-9 else x


def _db_mag(x, n_fft):
    _, _, z = stft(x, nperseg=n_fft, noverlap=n_fft * 3 // 4)
    return 20 * np.log10(np.abs(z) + 1e-9)


def mrstft_db(saida, alvo):
    """Diferença média em dB entre espectrogramas em 3 resoluções (mesmo RMS, piso de 80 dB)."""
    n = min(len(saida), len(alvo))
    a, b = _rms_unit(saida[:n]), _rms_unit(alvo[:n])
    dist = []
    for n_fft in RESOLUCOES:
        da, db = _db_mag(a, n_fft), _db_mag(b, n_fft)
        piso = db.max() - PISO_DB
        dist.append(np.mean(np.abs(np.maximum(da, piso) - np.maximum(db, piso))))
    return float(np.mean(dist))


def ltas(x):
    """Espectro médio de longo prazo em 64 bandas mel (dB), só dos quadros com som, média zero."""
    _, _, z = stft(x, nperseg=2048, noverlap=1536)
    pot = np.abs(z) ** 2
    energia = pot.sum(axis=0)
    ativos = energia >= energia.max() * 10 ** (-40 / 10)
    db = 10 * np.log10(_MEL @ pot[:, ativos].mean(axis=1) + 1e-12)
    return db - db.mean()


def centroide(x):
    _, _, z = stft(x, nperseg=2048, noverlap=1536)
    pot = (np.abs(z) ** 2).mean(axis=1)
    f = np.linspace(0, SAMPLE_RATE / 2, len(pot))
    return float((f * pot).sum() / max(pot.sum(), 1e-12))


def dist_ltas(saida, alvo):
    return float(np.mean(np.abs(ltas(saida) - ltas(alvo))))


SUAVIZA_BANDAS = 9  # ~1 oitava em 64 bandas mel: só a "cor" larga do amp e da caixa


def suaviza(curva, n=SUAVIZA_BANDAS):
    pad = np.pad(curva, n // 2, mode="edge")
    return np.convolve(pad, np.ones(n) / n, mode="valid")


def match_eq(seco, alvo):
    """Curva de correção (dB por banda mel) que leva o DI seco ao alvo, suavizada em ~1 oitava.

    É o substituto do amp e da caixa desconhecidos da gravação: a mesma curva entra em todos os
    presets da música, então o que sobra de diferença é o que o preset faz além da cor larga.
    """
    return suaviza(ltas(alvo) - ltas(seco))


def dist_ltas_eq(saida, alvo, correcao):
    d = ltas(saida) + correcao
    return float(np.mean(np.abs((d - d.mean()) - ltas(alvo))))


def atraso(limpo, pedal, n=SAMPLE_RATE // 2):
    """Atraso (amostras) do pedal em relação à nota limpa, pela correlação do primeiro meio segundo."""
    a, b = limpo[:n], pedal[:n + LAG_MAX]
    corr = [np.dot(a, b[k:k + len(a)]) for k in range(LAG_MAX)]
    return int(np.argmax(np.abs(corr)))


def toca(params, seco, cauda_s=0.0):
    from timbrepro.chain import FxChain

    if params is None:
        return seco.copy()
    x = np.concatenate([seco, np.zeros(int(cauda_s * SAMPLE_RATE))])
    return FxChain(params).process(x)


# ---------- EGFxSet ----------

def _nota(tarefa):
    """Uma nota: toca a limpa com cada preset e mede contra a nota com pedal."""
    from timbrepro.prepare import normalize_level

    limpo_p, pedal_p, presets = tarefa
    limpo, pedal = read_mono(limpo_p), read_mono(pedal_p)
    k = atraso(limpo, pedal)
    pedal = pedal[k:]
    seco, _ = normalize_level(limpo)  # o nível do DI no treino
    linha = {}
    for nome, params in presets.items():
        som = toca(params, seco)
        linha[nome] = {"mrstft_db": mrstft_db(som, pedal), "ltas_db": dist_ltas(som, pedal)}
    return linha


def avalia_egfx(modelos, raiz, extras, por_pedal=60, workers=8, semente=0):
    """{pedal: {preset: {métrica: média}}}; `modelos` = {nome: (predict, stats)}."""
    from timbrepro.match import predict_params
    from timbrepro.validate_real import PEDAIS, pares

    rng = np.random.default_rng(semente)
    tarefas, donos = [], []
    for pedal in PEDAIS:
        ps = pares(raiz, pedal)
        if not ps:
            continue
        escolha = sorted(rng.choice(len(ps), min(por_pedal, len(ps)), replace=False))
        for i in escolha:
            limpo_p, pedal_p = ps[i]
            janela = read_mono(pedal_p)[:3 * SAMPLE_RATE]
            presets = {"seco": None, **extras}
            for nome, (predict, stats) in modelos.items():
                presets[nome] = predict_params(predict, stats, [janela])
            tarefas.append((limpo_p, pedal_p, presets))
            donos.append(pedal)
    with ProcessPoolExecutor(workers) as ex:
        linhas = list(ex.map(_nota, tarefas, chunksize=4))
    resultado = {}
    for pedal, linha in zip(donos, linhas):
        for nome, met in linha.items():
            for m, v in met.items():
                resultado.setdefault(pedal, {}).setdefault(nome, {}).setdefault(m, []).append(v)
    return {p: {n: {m: float(np.mean(v)) for m, v in ms.items()} | {"notas": len(next(iter(ms.values())))}
                for n, ms in por.items()} for p, por in resultado.items()}


# ---------- músicas ----------

def _musica(tarefa):
    from timbrepro.prepare import normalize_level

    alvo, dis, presets = tarefa
    secos = [normalize_level(read_mono(d)[:20 * SAMPLE_RATE])[0] for d in dis]
    c_alvo = centroide(alvo)
    linha = {}
    correcoes = [match_eq(toca(None, seco), alvo) for seco in secos]
    for nome, params in presets.items():
        ds, cs, eqs = [], [], []
        for seco, corr in zip(secos, correcoes):
            som = toca(params, seco, cauda_s=1.0)
            ds.append(dist_ltas(som, alvo))
            cs.append(abs(np.log2(centroide(som) / c_alvo)))
            eqs.append(dist_ltas_eq(som, alvo, corr))
        linha[nome] = {"ltas_db": float(np.mean(ds)), "centroide_oitavas": float(np.mean(cs)),
                       "ltas_matcheq_db": float(np.mean(eqs))}
    return linha


def avalia_musicas(modelos, pasta_musicas, dis, extras, workers=5):
    from timbrepro.cp3 import musicas
    from timbrepro.match import pick_windows, predict_params, separate_guitar

    tarefas, nomes = [], []
    for caminho in musicas(pasta_musicas):
        stem = separate_guitar(caminho, Path("data/separado"))
        janelas = pick_windows(stem)
        presets = {"seco": None, **extras}
        for nome, (predict, stats) in modelos.items():
            presets[nome] = predict_params(predict, stats, janelas)
        tarefas.append((np.concatenate(janelas), dis, presets))
        nomes.append(caminho.stem)
    with ProcessPoolExecutor(workers) as ex:
        return dict(zip(nomes, ex.map(_musica, tarefas)))


def avalia_onda(modelos, out, egfx=None, pasta_musicas=None, dis=(), data_dir=None,
                por_pedal=60, workers=8):
    from timbrepro.cp3 import preset_medio
    from timbrepro.model import load_predictor

    carregados = {nome: load_predictor(p) for nome, p in modelos.items()}
    extras = {"medio": preset_medio(data_dir)} if data_dir else {}
    resultado = {"modelos": {n: str(p) for n, p in modelos.items()},
                 "linhas_de_base": ["seco"] + list(extras)}
    if egfx:
        resultado["egfxset"] = avalia_egfx(carregados, egfx, extras, por_pedal, workers)
    if pasta_musicas and dis:
        resultado["dis_musicas"] = [str(d) for d in dis]
        resultado["musicas"] = avalia_musicas(carregados, pasta_musicas, dis, extras,
                                              min(workers, 5))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")
    return resultado
