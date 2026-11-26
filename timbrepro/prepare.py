"""Preparação do DI: das fontes públicas a data/di/<fonte>/<id>.flac e ao manifest.csv.

Cada fonte tem um adaptador que acha os arquivos DI limpos e preenche os metadados. Depois
todos passam pelo mesmo tratamento: mono (canal 0), 48 kHz, corte de silêncio nas pontas e
nível normalizado. O nível importa porque o overdrive aplica o pré-ganho sobre a amplitude de
entrada: sem normalizar, o mesmo drive_gain soaria diferente conforme o nível de gravação.
"""

import csv
import hashlib
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from timbrepro.dataset import CLIP_S, split_clips
from timbrepro.params import SAMPLE_RATE

TARGET_DB = -20.0  # RMS ativo do DI normalizado; o modo ao vivo deve calibrar a entrada para isto
CEILING_DB = -1.0  # pico máximo depois do ganho
GATE_DB = -50.0  # abaixo disto, um quadro conta como silêncio
FRAME_S = 0.05

MANIFEST_COLUMNS = (
    "id", "fonte", "original", "guitarrista", "guitarra", "captador", "conteudo", "grupo",
    "particao", "inicio_s", "duracao_s", "duracao_util_s", "rms_ativo_db", "ganho_db",
    "pico_db", "licenca", "sha1",
)


# ---- tratamento comum ----

def read_di(path, sr=SAMPLE_RATE):
    """Lê um DI: canal 0 (vários arquivos são dual-mono) e reamostrado para `sr`."""
    import soundfile as sf

    audio, file_sr = sf.read(path, dtype="float64", always_2d=True)
    audio = audio[:, 0]
    return audio if file_sr == sr else resample_poly(audio, sr, file_sr)


def _frame_db(audio, sr):
    n = int(FRAME_S * sr)
    frames = audio[: len(audio) // n * n].reshape(-1, n)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    return 20 * np.log10(np.maximum(rms, 1e-12)), frames


def active_rms_db(audio, sr=SAMPLE_RATE, gate_db=GATE_DB):
    """RMS em dBFS só dos quadros com som; -inf se não houver nenhum."""
    db, frames = _frame_db(audio, sr)
    active = frames[db >= gate_db]
    if active.size == 0:
        return -np.inf
    return float(10 * np.log10(np.mean(active ** 2)))


def normalize_level(audio, target_db=TARGET_DB, ceiling_db=CEILING_DB):
    """Leva o RMS ativo a `target_db` sem passar o pico de `ceiling_db`. Devolve (áudio, ganho em dB)."""
    rms = active_rms_db(audio)
    if not np.isfinite(rms):
        return np.zeros_like(audio), 0.0
    gain_db = target_db - rms
    peak_db = 20 * np.log10(np.abs(audio).max())
    gain_db = min(gain_db, ceiling_db - peak_db)
    return audio * 10 ** (gain_db / 20), float(gain_db)


def trim_edges(audio, sr=SAMPLE_RATE, gate_db=GATE_DB):
    """Corta o silêncio do começo e do fim, em quadros de FRAME_S."""
    db, _ = _frame_db(audio, sr)
    loud = np.flatnonzero(db >= gate_db)
    if loud.size == 0:
        return audio[:0]
    n = int(FRAME_S * sr)
    return audio[loud[0] * n:(loud[-1] + 1) * n]


# ---- adaptadores: cada um devolve registros com os metadados de um arquivo DI ----

def _registro(path, raiz, **campos):
    return {"original": Path(path).relative_to(raiz).as_posix(), "inicio_s": "0", **campos,
            "_path": str(path)}


def _wavs(raiz, padrao="*.wav"):
    """WAVs não vazios, sem o lixo de macOS."""
    return sorted(p for p in Path(raiz).rglob(padrao)
                  if "__MACOSX" not in p.parts and not p.name.startswith("._")
                  and p.stat().st_size > 0)


_GT_GUITARRAS = {
    "P1": ("Ibanez PF300", "ponte"),
    "P2": ("EVH Wolfgang", "braço"),
    "P3": ("Sire T7", "meio"),
}
_GT_CONTEUDO = {"chords": "acorde", "scales": "escala", "singlenotes": "nota",
                "techniques": "tecnica", "music": "musica"}


def adapter_guitar_techs(raiz):
    """Só `audio/directinput/`; o resto (micamp, ego, exo) é o mesmo take por outro caminho."""
    regs = []
    for p in _wavs(raiz, "directinput_*.wav"):
        if p.parent.name != "directinput":
            continue
        pasta = p.parents[2].name  # ex.: P1_chords
        jogador, conteudo = pasta.split("_", 1)
        guitarra, captador = _GT_GUITARRAS[jogador]
        nome = p.stem.removeprefix("directinput_")
        rid = f"gt_{pasta}_{nome}"
        regs.append(_registro(p, raiz, id=rid, fonte="guitar-techs", guitarrista=f"gt_{jogador}",
                              guitarra=guitarra, captador=captador,
                              conteudo=_GT_CONTEUDO[conteudo], grupo=rid, licenca="CC BY 4.0"))
    return regs


_IDMT_D2_GUITARRAS = {"AR": "Aristides 010", "FS": "Fender Stratocaster", "LP": "Gibson Les Paul"}
_IDMT_D2_LICK = re.compile(r"^(AR|FS|LP)_Lick(\d+)_")
_IDMT_D4_NOME = re.compile(r"^(.+)_(\d+)_(\d+)BPM$")
_IDMT_D4_TEMPOS_INICIAIS = 12  # 1 compasso de silêncio + 2 de dead notes, em 4/4


def _slug(texto):
    return re.sub(r"[^a-z0-9]+", "", texto.lower())


def adapter_idmt(raiz):
    """d2 (licks), d3 (peças) e d4 elétrico (peças). d1 (notas de 2,5 s) e o violão ficam de fora."""
    lic = "CC BY-NC-ND 4.0"
    regs = []
    for d2 in (d for d in Path(raiz).rglob("dataset2") if d.is_dir()):
        for p in _wavs(d2):
            m = _IDMT_D2_LICK.match(p.name)
            if not m:  # arquivos de inicialização: escalas, harmônicos, abafadas
                continue
            regs.append(_registro(p, raiz, id=f"idmt_d2_{p.stem}", fonte="idmt",
                                  guitarrista="idmt_kehling", guitarra=_IDMT_D2_GUITARRAS[m[1]],
                                  captador="", conteudo="lick", grupo=f"idmt_d2_lick{int(m[2])}",
                                  licenca=lic))
    for d3 in (d for d in Path(raiz).rglob("dataset3") if d.is_dir()):
        for p in _wavs(d3):
            rid = f"idmt_d3_{p.stem}"
            regs.append(_registro(p, raiz, id=rid, fonte="idmt", guitarrista="idmt_eppler",
                                  guitarra="Ibanez RG2820", captador="meio", conteudo="musica",
                                  grupo=rid, licenca=lic))
    for d4 in (d for d in Path(raiz).rglob("dataset4") if d.is_dir()):
        for p in _wavs(d4):
            guitarra, tempo = p.relative_to(d4).parts[:2]
            m = _IDMT_D4_NOME.match(p.stem)
            if guitarra.startswith("acoustic") or not m:
                continue
            genero, peca, bpm = m[1], int(m[2]), int(m[3])
            g = _slug(guitarra)
            regs.append(_registro(p, raiz, id=f"idmt_d4_{g}_{tempo}_{p.stem}", fonte="idmt",
                                  guitarrista="idmt_d4", guitarra=guitarra, captador="",
                                  conteudo="musica", grupo=f"idmt_d4_{g}_{genero}_{peca}",
                                  inicio_s=f"{_IDMT_D4_TEMPOS_INICIAIS * 60 / bpm:.4f}",
                                  licenca=lic))
    return regs


def adapter_egdb(raiz):
    """Só `audio_DI/`, em ordem numérica (1, 2, …, 240); as pastas de amp são o mesmo take."""
    arquivos = [p for p in _wavs(raiz) if p.parent.name == "audio_DI" and p.stem.isdigit()]
    regs = []
    for p in sorted(arquivos, key=lambda p: int(p.stem)):
        rid = f"egdb_{int(p.stem):03d}"
        regs.append(_registro(p, raiz, id=rid, fonte="egdb", guitarrista="egdb_1",
                              guitarra="Strat-type (hexafônica somada)", captador="hexafônico",
                              conteudo="musica", grupo=rid,
                              licenca="sem licença (aguardando autorização)"))
    return regs


ADAPTERS = {"guitar-techs": adapter_guitar_techs, "idmt": adapter_idmt, "egdb": adapter_egdb}


# ---- processamento e manifesto ----

def _processa(tarefa):
    reg, di_dir = tarefa
    import soundfile as sf

    audio = read_di(reg["_path"])
    audio = trim_edges(audio[int(float(reg["inicio_s"]) * SAMPLE_RATE):])
    rms = active_rms_db(audio)
    if not np.isfinite(rms):
        return None
    norm, ganho = normalize_level(audio)
    out = Path(di_dir) / reg["fonte"] / f"{reg['id']}.flac"
    sf.write(out, norm, SAMPLE_RATE, subtype="PCM_24")
    sha1 = hashlib.sha1(Path(reg["_path"]).read_bytes()).hexdigest()
    linha = {c: reg.get(c, "") for c in MANIFEST_COLUMNS}
    linha.update(
        particao="",
        duracao_s=f"{len(norm) / SAMPLE_RATE:.3f}",
        duracao_util_s=f"{len(split_clips(norm)) * CLIP_S:.3f}",
        rms_ativo_db=f"{rms:.2f}",
        ganho_db=f"{ganho:.2f}",
        pico_db=f"{20 * np.log10(np.abs(norm).max()):.2f}",
        sha1=sha1,
    )
    return linha


def read_manifest(path):
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_manifest(path, linhas):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, MANIFEST_COLUMNS)
        w.writeheader()
        w.writerows(sorted(linhas, key=lambda l: l["id"]))


def prepare(fonte, raw_dir, di_dir, manifest_path, workers=1):
    """Gera data/di/<fonte>/*.flac e troca, no manifesto, as linhas desta fonte pelas novas.

    Devolve (gravados, descartados por silêncio).
    """
    regs = ADAPTERS[fonte](Path(raw_dir))
    if not regs:
        raise FileNotFoundError(f"nenhum arquivo DI de {fonte} encontrado em {raw_dir}")
    saida = Path(di_dir) / fonte
    saida.mkdir(parents=True, exist_ok=True)
    for velho in saida.glob("*.flac"):  # um arquivo que saiu da fonte não pode sobrar
        velho.unlink()
    tarefas = [(r, str(di_dir)) for r in regs]
    if workers == 1:
        linhas = list(map(_processa, tarefas))
    else:
        with Pool(workers) as pool:
            linhas = list(pool.imap(_processa, tarefas, chunksize=1))
    novas = [l for l in linhas if l is not None]
    mantidas = [l for l in read_manifest(manifest_path) if l["fonte"] != fonte]
    write_manifest(manifest_path, mantidas + novas)
    return len(novas), len(linhas) - len(novas)
