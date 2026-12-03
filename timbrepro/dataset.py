"""Geração do dataset: DI + parâmetros sorteados → som, pela mesma FxChain do tempo real.

A CNN aprende o caminho inverso (som → parâmetros), então cada exemplo é um trecho de DI
processado com um vetor de parâmetros conhecido. Não há rotulagem manual.
"""

import os
from contextlib import contextmanager
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

from timbrepro.audio import read_mono
from timbrepro.chain import FxChain
from timbrepro.features import log_mel
from timbrepro.params import PARAM_NAMES, SAMPLE_RATE

CLIP_S = 3  # duração do trecho que vira exemplo
PREROLL_S = 1  # áudio anterior ao trecho, para delay e reverb já estarem "cheios"
MIX_OFF_PROB = 0.3  # presets reais muitas vezes não usam delay ou reverb
PEAK = 0.9  # o volume da referência não diz nada sobre o timbre, então normalizamos

_DELAY_MIX = PARAM_NAMES.index("delay_mix")
_REVERB_MIX = PARAM_NAMES.index("reverb_mix")


def sample_params(rng):
    """Sorteia um vetor de parâmetros uniforme em [0, 1], às vezes sem delay ou reverb."""
    params = rng.uniform(0, 1, len(PARAM_NAMES))
    if rng.random() < MIX_OFF_PROB:
        params[_DELAY_MIX] = 0.0
    if rng.random() < MIX_OFF_PROB:
        params[_REVERB_MIX] = 0.0
    return params


def clip_starts(audio, sr=SAMPLE_RATE, min_rms_db=-40.0):
    """Inícios (em amostras) das janelas de pré-rolagem + trecho cujo trecho útil tem som."""
    window, hop = (PREROLL_S + CLIP_S) * sr, CLIP_S * sr
    starts = []
    for start in range(0, len(audio) - window + 1, hop):
        rms = np.sqrt(np.mean(audio[start + window - hop:start + window] ** 2))
        if 20 * np.log10(max(rms, 1e-12)) >= min_rms_db:
            starts.append(start)
    return starts


def split_clips(audio, sr=SAMPLE_RATE, min_rms_db=-40.0):
    """Corta o DI em janelas de pré-rolagem + trecho, pulando trechos em silêncio."""
    window = (PREROLL_S + CLIP_S) * sr
    return [audio[s:s + window] for s in clip_starts(audio, sr, min_rms_db)]


def normalize_peak(audio, peak=PEAK):
    """Leva o pico a `peak`; silêncio fica zero. Treino e inferência usam o mesmo nível."""
    top = np.abs(audio).max()
    return audio * (peak / top) if top >= 1e-9 else np.zeros_like(audio)


def render_example(dry, params, sr=SAMPLE_RATE, rng=None, degradacao=None):
    """Processa a janela inteira e devolve só o trecho final, com pico normalizado.

    Com `degradacao` (e um `rng`), o som processado passa por `degrada` antes do corte: a
    pré-rolagem faz a ambiência já estar "cheia" no começo do trecho.
    """
    wet = FxChain(params, sr).process(dry)
    if degradacao:
        wet = degrada(wet, rng, degradacao, sr)
    return normalize_peak(wet[-CLIP_S * sr:])


# ---- degradação: o que a música real tem e a cadeia não produz ----
#
# No Checkpoint 2, o `match` em músicas reais via reverb onde só havia a sala ou a mixagem, e o
# stem do Demucs chega sem graves e com resíduo dos outros instrumentos. O treino só tinha DI
# seco passado pela nossa cadeia. Estas degradações entram no áudio SEM mudar os rótulos: a
# rede aprende que ambiência curta não é o nosso reverb e que falta de grave não é o eq_low.

DEGRADACAO_PADRAO = {"ambiencia": 0.3, "corte_graves": 0.3, "ruido": 0.2}
AMBIENCIA_RT60_S = (0.08, 0.4)  # sala, não hall: mais longo que isso já é o nosso reverb
AMBIENCIA_DB = (-24.0, -8.0)  # energia da ambiência em relação ao som direto
CORTE_HZ = (60.0, 250.0)  # o stem de guitarra do htdemucs_6s perde grave nesta região
RUIDO_SNR_DB = (25.0, 50.0)


def ambiencia(x, rng, sr=SAMPLE_RATE):
    """Soma uma sala curta: ruído com decaimento exponencial e agudos amortecidos."""
    rt60 = rng.uniform(*AMBIENCIA_RT60_S)
    n = int(rt60 * sr)
    t = np.arange(n) / sr
    ir = rng.normal(0, 1, n) * 10 ** (-3 * t / rt60)  # −60 dB em rt60
    ir = sosfilt(butter(1, rng.uniform(3000, 8000), "lowpass", fs=sr, output="sos"), ir)
    ir[: int(rng.uniform(0.002, 0.012) * sr)] = 0  # pré-atraso das primeiras reflexões
    sala = fftconvolve(x, ir)[: len(x)]
    ganho = np.sqrt(np.sum(x ** 2) / max(np.sum(sala ** 2), 1e-12))
    return x + sala * ganho * 10 ** (rng.uniform(*AMBIENCIA_DB) / 20)


def corte_graves(x, rng, sr=SAMPLE_RATE):
    """Passa-altas Butterworth de ordem 2 ou 4, como o grave que some na separação."""
    ordem = int(rng.choice([2, 4]))
    return sosfilt(butter(ordem, rng.uniform(*CORTE_HZ), "highpass", fs=sr, output="sos"), x)


def ruido(x, rng):
    """Ruído rosa fraco, no lugar do resíduo da mix que o Demucs deixa."""
    branco = rng.normal(0, 1, len(x))
    espectro = np.fft.rfft(branco)
    espectro[1:] /= np.sqrt(np.arange(1, len(espectro)))
    rosa = np.fft.irfft(espectro, len(x))
    alvo = np.sqrt(np.mean(x ** 2)) * 10 ** (-rng.uniform(*RUIDO_SNR_DB) / 20)
    return x + rosa * alvo / max(np.sqrt(np.mean(rosa ** 2)), 1e-12)


# Do diagnóstico das chaves (03/12): DI com drive + caixa de amp + compressão já leva o
# delay_on de 0,04 a 0,73; a rede confunde o sustain e o filtro da caixa com eco. A música real
# sempre tem caixa e compressão, e o stem do Demucs traz resíduo da bateria.
CAIXA_HP_HZ = (70.0, 140.0)
CAIXA_LP_HZ = (3000.0, 7000.0)
COMP_LIMIAR_DB = (-30.0, -12.0)  # em relação ao pico
COMP_RAZAO = (3.0, 12.0)
RESIDUO_DB = (-30.0, -14.0)  # energia da bateria fantasma em relação à guitarra


def caixa(x, rng, sr=SAMPLE_RATE):
    """Caixa de amp aproximada: passa-altas, passa-baixas íngreme e 1 a 3 ressonâncias."""
    x = sosfilt(butter(2, rng.uniform(*CAIXA_HP_HZ), "highpass", fs=sr, output="sos"), x)
    ordem = int(rng.choice([4, 6, 8]))
    x = sosfilt(butter(ordem, rng.uniform(*CAIXA_LP_HZ), "lowpass", fs=sr, output="sos"), x)
    for _ in range(int(rng.integers(1, 4))):
        fc = np.exp(rng.uniform(np.log(300), np.log(4000)))
        banda = sosfilt(butter(2, [fc / 1.25, fc * 1.25], "bandpass", fs=sr, output="sos"), x)
        x = x + rng.uniform(-0.5, 1.0) * banda
    return x


def compressao(x, rng, sr=SAMPLE_RATE):
    """Compressor de envelope (ataque ~5 ms, soltura ~80 ms): o sustain da mixagem."""
    env = np.abs(x)
    ataque = sosfilt(butter(1, 30, "lowpass", fs=sr, output="sos"), env)
    soltura = sosfilt(butter(1, 2, "lowpass", fs=sr, output="sos"), env)
    env = np.maximum(ataque, soltura)
    limiar = env.max() * 10 ** (rng.uniform(*COMP_LIMIAR_DB) / 20)
    razao = rng.uniform(*COMP_RAZAO)
    acima = np.maximum(env, 1e-12) > limiar
    ganho = np.ones_like(x)
    ganho[acima] = (limiar * (env[acima] / limiar) ** (1 / razao)) / env[acima]
    return x * ganho


def residuo(x, rng, sr=SAMPLE_RATE):
    """Bateria fantasma fraca: bumbo, caixa e chimbal num andamento qualquer, como o vazamento do Demucs."""
    n = len(x)
    bpm = rng.uniform(70, 160)
    passo = int(60 / bpm / 2 * sr)  # colcheias
    som = np.zeros(n)
    t = np.arange(int(0.25 * sr)) / sr
    bumbo = np.sin(2 * np.pi * (50 + 80 * np.exp(-t * 30)) * t) * np.exp(-t * 18)
    caixa_ = rng.normal(0, 1, len(t)) * np.exp(-t * 25)
    caixa_ = sosfilt(butter(2, [200, 6000], "bandpass", fs=sr, output="sos"), caixa_)
    chimbal = sosfilt(butter(4, 7000, "highpass", fs=sr, output="sos"),
                      rng.normal(0, 1, len(t))) * np.exp(-t * 60)
    inicio = int(rng.integers(passo))
    for k, pos in enumerate(range(inicio, n, passo)):
        fim = min(n, pos + len(t))
        som[pos:fim] += 0.4 * chimbal[: fim - pos]
        if k % 4 == 0:
            som[pos:fim] += bumbo[: fim - pos]
        elif k % 4 == 2:
            som[pos:fim] += 0.7 * caixa_[: fim - pos]
    alvo = np.sqrt(np.mean(x ** 2)) * 10 ** (rng.uniform(*RESIDUO_DB) / 20)
    return x + som * alvo / max(np.sqrt(np.mean(som ** 2)), 1e-12)


def degrada(x, rng, probs, sr=SAMPLE_RATE):
    """Aplica cada degradação com a probabilidade dada em `probs` ({nome: prob})."""
    if rng.random() < probs.get("caixa", 0):
        x = caixa(x, rng, sr)
    if rng.random() < probs.get("compressao", 0):
        x = compressao(x, rng, sr)
    if rng.random() < probs.get("residuo", 0):
        x = residuo(x, rng, sr)
    if rng.random() < probs.get("ambiencia", 0):
        x = ambiencia(x, rng, sr)
    if rng.random() < probs.get("corte_graves", 0):
        x = corte_graves(x, rng, sr)
    if rng.random() < probs.get("ruido", 0):
        x = ruido(x, rng)
    return x


def load_di_clips(di_dir):
    """Lê todo .wav/.flac da pasta (recursivo) e junta os trechos de cada arquivo."""
    files = sorted(p for p in Path(di_dir).rglob("*") if p.suffix.lower() in (".wav", ".flac"))
    return [clip for path in files for clip in split_clips(read_mono(path))]


# ---- trechos lidos do disco (dataset por partição) ----

MUSICAL = ("musica", "lick")  # o resto do manifesto (acorde, escala, técnica, nota) é exercício
PARTITIONS = ("train", "val", "test_in", "test_out")


def read_window(path, start, sr=SAMPLE_RATE):
    """Lê só a janela de pré-rolagem + trecho a partir de `start`, sem carregar o arquivo todo."""
    import soundfile as sf

    audio, _ = sf.read(path, start=start, frames=(PREROLL_S + CLIP_S) * sr, dtype="float64",
                       always_2d=True)
    return audio[:, 0]


def load_partition(manifest_rows, di_root, particao):
    """Referências (caminho, início), ids "id@início" e se é musical, para cada trecho da partição.

    Os workers leem cada janela do FLAC na hora: horas de DI não cabem na memória de cada processo.
    """
    refs, ids, musical = [], [], []
    for linha in manifest_rows:
        if linha["particao"] != particao:
            continue
        path = Path(di_root) / linha["fonte"] / f"{linha['id']}.flac"
        for start in clip_starts(read_mono(path)):
            refs.append((str(path), start))
            ids.append(f"{linha['id']}@{start}")
            musical.append(linha["conteudo"] in MUSICAL)
    return refs, ids, np.array(musical, dtype=bool)


_clips = []
_por_tipo = None  # (índices musicais, índices de exercício)
_musical_share = None
_degradacao = None


def _init_worker(clips, musical=None, musical_share=None, degradacao=None):
    global _clips, _por_tipo, _musical_share, _degradacao
    _clips = clips
    _musical_share = musical_share
    _degradacao = degradacao
    if musical_share is not None:
        musical = np.asarray(musical, dtype=bool)
        _por_tipo = (np.flatnonzero(musical), np.flatnonzero(~musical))


def _pick(rng):
    """Uniforme entre os trechos ou, com `musical_share`, primeiro sorteia música × exercício."""
    if _musical_share is None:
        return int(rng.integers(len(_clips)))
    mus, exe = _por_tipo
    pool = mus if rng.random() < _musical_share else exe
    if pool.size == 0:
        pool = mus if exe.size == 0 else exe
    return int(pool[rng.integers(pool.size)])


def _get_clip(i):
    clip = _clips[i]
    return read_window(*clip) if isinstance(clip, tuple) else clip


def _example(task):
    """Exemplo i: o clipe e os parâmetros saem só de (seed..., i), em qualquer processo."""
    seed, i, keep_audio = task
    rng = np.random.default_rng([*seed, i])
    idx = _pick(rng)
    params = sample_params(rng)
    wet = render_example(_get_clip(idx), params, rng=rng, degradacao=_degradacao)
    return (log_mel(wet).astype(np.float16), params.astype(np.float32),
            wet if keep_audio else None, idx)


_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


@contextmanager
def _single_thread_children():
    """Processos criados aqui usam 1 thread de BLAS cada.

    Sem isso, cada worker abre uma thread por núcleo nas multiplicações do mel e os processos
    disputam a CPU: medido num notebook de 14 threads, 4 workers caíram de 8,8 para 1,8 exemplo/s.
    """
    antigos = {v: os.environ.get(v) for v in _THREAD_VARS}
    os.environ.update({v: "1" for v in _THREAD_VARS})
    try:
        yield
    finally:
        for v, valor in antigos.items():
            if valor is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = valor


def generate(clips, count, out_dir, seed=0, workers=4, shard_size=1000, save_audio=0,
             overwrite=False, clip_ids=None, musical=None, musical_share=None, stream=None,
             degradacao=None):
    """Grava shard_XXXX.npz (mels, params e, com `clip_ids`, a origem) e stats.npz.

    `clips` são arrays ou referências (caminho, início) lidas do disco. Com `musical_share`, cada
    exemplo sorteia primeiro música (com essa probabilidade) ou exercício. `stream` separa as
    sementes de cada partição. `degradacao` ({nome: prob}, ver `degrada`) suja o áudio sem mudar
    os rótulos. Sobras de uma geração anterior entrariam na validação e no teste,
    então recusa a pasta com shards ou stats, a menos que `overwrite` apague só esses arquivos.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    antigos = [*out_dir.glob("shard_*.npz"), *out_dir.glob("stats.npz")]
    if antigos and not overwrite:
        raise FileExistsError(f"{out_dir} já tem shards ou stats de outra geração; "
                              "use --overwrite para apagá-los e gerar de novo")
    for arquivo in antigos:
        arquivo.unlink()
    if not clips:
        raise ValueError(f"nenhum trecho de DI para gerar {out_dir}")
    prefixo = (seed,) if stream is None else (seed, stream)
    tasks = [(prefixo, i, i < save_audio) for i in range(count)]
    init_args = (clips, musical, musical_share, degradacao)
    pool = None
    if workers == 1:
        _init_worker(*init_args)
        results = map(_example, tasks)
    else:
        with _single_thread_children():
            pool = Pool(workers, _init_worker, init_args)
        results = pool.imap(_example, tasks, chunksize=4)

    if save_audio:
        import soundfile as sf

        (out_dir / "audio").mkdir(exist_ok=True)
    total = total_sq = 0.0
    n_values = n_shards = 0
    mels, params, origens = [], [], []

    def write_shard():
        nonlocal total, total_sq, n_values, n_shards
        shard = np.stack(mels)
        extra = {"clip_ids": np.array(origens)} if clip_ids is not None else {}
        np.savez(out_dir / f"shard_{n_shards:04d}.npz", mels=shard, params=np.stack(params),
                 **extra)
        n_shards += 1
        values = shard.astype(np.float64)
        total += values.sum()
        total_sq += (values ** 2).sum()
        n_values += values.size
        mels.clear()
        params.clear()
        origens.clear()

    try:
        for i, (mel, p, wet, idx) in enumerate(results):
            if wet is not None:
                sf.write(out_dir / "audio" / f"exemplo_{i:04d}.wav", wet, SAMPLE_RATE,
                         subtype="PCM_24")
            mels.append(mel)
            params.append(p)
            if clip_ids is not None:
                origens.append(clip_ids[idx])
            if len(mels) == shard_size:
                write_shard()
        if mels:
            write_shard()
    finally:
        if pool is not None:
            pool.terminate()  # também em erro ou Ctrl+C, para não deixar processos órfãos
            pool.join()
    mean = total / n_values
    np.savez(out_dir / "stats.npz", mean=mean, std=np.sqrt(total_sq / n_values - mean ** 2))


def generate_partitions(manifest_rows, di_root, out_dir, train_count, eval_count, seed=0,
                        workers=4, shard_size=1000, musical_share=0.5, save_audio=0,
                        overwrite=False, degradacao=None):
    """Uma pasta por partição em `out_dir`, stats do treino copiado para as outras e meta.json.

    Só o treino usa `musical_share` e `degradacao`: validação e testes sorteiam uniforme e ficam
    limpos, para medir a distribuição real de cada partição e continuar comparáveis com o CP2.
    Com `degradacao`, sai também `test_degradado`: os trechos do `test_in` com as mesmas
    degradações do treino, para medir o efeito delas. Devolve o conteúdo do meta.json.
    """
    import json
    import shutil

    out_dir = Path(out_dir)
    meta = {"seed": seed, "musical_share": musical_share, "degradacao": degradacao or {},
            "particoes": {}}
    saidas = [(stream, p, p) for stream, p in enumerate(PARTITIONS, start=1)]
    if degradacao:
        saidas.append((len(PARTITIONS) + 1, "test_degradado", "test_in"))
    for stream, particao, origem in saidas:
        refs, ids, musical = load_partition(manifest_rows, di_root, origem)
        if not refs:
            if origem == "test_out":  # opcional: sem guitarras novas, não há test_out
                continue
            raise ValueError(f"a partição {particao} não tem nenhum trecho; rode o split antes")
        count = train_count if particao == "train" else eval_count
        share = musical_share if particao == "train" else None
        sujo = degradacao if particao in ("train", "test_degradado") else None
        generate(refs, count, out_dir / particao, seed, workers, shard_size, save_audio,
                 overwrite, clip_ids=ids, musical=musical, musical_share=share, stream=stream,
                 degradacao=sujo)
        if particao != "train":
            shutil.copy(out_dir / "train" / "stats.npz", out_dir / particao / "stats.npz")
        meta["particoes"][particao] = {"exemplos": count, "trechos": len(refs),
                                       "trechos_musicais": int(musical.sum())}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
    return meta
