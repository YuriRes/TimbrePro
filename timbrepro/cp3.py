"""Avaliação do Checkpoint 3 num comando só: junta tudo o que já temos num `results/cp3.json`.

- o erro por saída do `train` (test_in, test_out e, se houver, test_degradado);
- a validação com os pedais reais do EGFxSet, para o modelo novo e o do CP2;
- o preset de cada música real, com o modelo novo e o do CP2, lado a lado;
- os áudios do teste de escuta: um DI tocado com cada preset, com nomes cegos (A, B, C) e a
  chave guardada à parte.

O JSON é pequeno e vai para o repositório: os números de cada checkpoint deixam de ficar só na
máquina local.
"""

import json
from pathlib import Path

import numpy as np

from timbrepro.audio import read_mono
from timbrepro.params import PARAM_NAMES, SAMPLE_RATE

EXTENSOES = (".wav", ".flac", ".mp3", ".ogg", ".m4a")
ESCUTA_S = 20  # duração do trecho de DI tocado com cada preset


def musicas(pasta):
    return sorted(p for p in Path(pasta).iterdir() if p.suffix.lower() in EXTENSOES)


def preset_medio(data_dir):
    """Média dos parâmetros do treino (a linha de base "preset médio")."""
    shards = sorted((Path(data_dir) / "train").glob("shard_*.npz"))
    if not shards:
        raise FileNotFoundError(f"nenhum shard em {Path(data_dir) / 'train'}")
    return np.concatenate([np.load(s)["params"] for s in shards]).astype(np.float64).mean(axis=0)


def _arred(params):
    return {n: round(float(v), 3) for n, v in zip(PARAM_NAMES, np.clip(params, 0, 1))}


def presets_das_musicas(modelos, pastas_musicas, separa=True, work_dir="data/separado",
                        pasta_presets=None):
    """{música: {modelo: {"params": {...}, "chaves": {...}}}} e grava cada preset em JSON."""
    from timbrepro.match import pick_windows, predict_params, separate_guitar, write_preset

    resultado = {}
    for caminho in pastas_musicas:
        audio = separate_guitar(caminho, Path(work_dir)) if separa else read_mono(caminho)
        janelas = pick_windows(audio)
        resultado[caminho.stem] = {}
        for nome, (predict, stats) in modelos.items():
            params, chaves = predict_params(predict, stats, janelas, detalhes=True)
            resultado[caminho.stem][nome] = {"params": _arred(params),
                                             "chaves": {k: round(v, 3) for k, v in chaves.items()}}
            if pasta_presets:
                write_preset(params, Path(pasta_presets) / nome / f"{caminho.stem}.json",
                             f"{caminho.stem} ({nome})")
    return resultado


def audios_de_escuta(presets, di, pasta, extras=None, semente=0):
    """Toca o mesmo DI com cada preset de cada música, com nomes cegos.

    `presets` é a saída de `presets_das_musicas`; `extras` ({nome: vetor de 11}) entra em todas
    as músicas (o preset médio, por exemplo). Grava `<música>_<letra>.wav` e `chave.json`.
    """
    import soundfile as sf

    from timbrepro.chain import FxChain
    from timbrepro.params import params_from_dict
    from timbrepro.prepare import normalize_level

    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    seco, _ = normalize_level(read_mono(di)[:ESCUTA_S * SAMPLE_RATE])
    rng = np.random.default_rng(semente)
    chave = {}
    for musica, por_modelo in presets.items():
        opcoes = {nome: params_from_dict(r["params"]) for nome, r in por_modelo.items()}
        opcoes.update(extras or {})
        nomes = list(opcoes)
        rng.shuffle(nomes)
        chave[musica] = {}
        for letra, nome in zip("ABCDEFGH", nomes):
            som = FxChain(opcoes[nome]).process(np.concatenate([seco, np.zeros(2 * SAMPLE_RATE)]))
            som = som * (0.5 / max(np.abs(som).max(), 1e-9))  # mesmo pico: compara timbre, não volume
            sf.write(pasta / f"{musica}_{letra}.wav", som, SAMPLE_RATE, subtype="PCM_24")
            chave[musica][letra] = nome
    (pasta / "chave.json").write_text(json.dumps(chave, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    return chave


def avalia(modelo, out, modelo_cp2=None, mae=None, egfx=None, pasta_musicas=None, separa=True,
           di_escuta=None, data_dir=None, limite_egfx=None):
    """Roda o que estiver disponível e grava `out` (JSON). Devolve o dicionário gravado."""
    from timbrepro.model import load_predictor

    out = Path(out)
    pasta = out.with_suffix("")  # results/cp3.json → results/cp3/
    modelos = {"cp3": load_predictor(modelo)}
    if modelo_cp2:
        modelos["cp2"] = load_predictor(modelo_cp2)
    resultado = {"modelos": {"cp3": str(modelo), **({"cp2": str(modelo_cp2)} if modelo_cp2 else {})}}

    if mae and Path(mae).exists():
        resultado["erro_por_saida"] = json.loads(Path(mae).read_text(encoding="utf-8"))
    if egfx and Path(egfx).is_dir():
        from timbrepro.validate_real import valida

        resultado["egfxset"] = {nome: valida(p, s, Path(egfx), limite=limite_egfx)
                                for nome, (p, s) in modelos.items()}
    if pasta_musicas:
        presets = presets_das_musicas(modelos, musicas(pasta_musicas), separa,
                                      pasta_presets=pasta / "presets")
        resultado["musicas"] = presets
        if di_escuta:
            extras = {"medio": preset_medio(data_dir)} if data_dir else None
            resultado["escuta"] = {
                "di": str(di_escuta),
                "pasta": str(pasta / "escuta"),
                "chave": audios_de_escuta(presets, di_escuta, pasta / "escuta", extras),
            }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")
    return resultado
