import csv

import numpy as np
import pytest
import soundfile as sf

from timbrepro.params import SAMPLE_RATE as SR
from timbrepro.prepare import (MANIFEST_COLUMNS, active_rms_db, adapter_egdb,
                               adapter_guitar_techs, adapter_idmt, normalize_level, prepare,
                               read_di, trim_edges)


def seno(segundos, db, sr=SR, freq=220.0):
    """Seno com RMS de `db` dBFS."""
    t = np.arange(int(segundos * sr)) / sr
    return np.sqrt(2) * 10 ** (db / 20) * np.sin(2 * np.pi * freq * t)


def escreve(path, audio, sr=SR, subtype="PCM_24"):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio, sr, subtype=subtype)
    return path


# ---- funções comuns ----

def test_read_di_estereo_usa_o_canal_0(tmp_path):
    esquerdo, direito = seno(1, -20), seno(1, -30, freq=330.0)
    path = escreve(tmp_path / "a.wav", np.stack([esquerdo, direito], axis=1))
    np.testing.assert_allclose(read_di(path), esquerdo, atol=1e-6)


def test_read_di_reamostra_44100_para_48000(tmp_path):
    path = escreve(tmp_path / "a.wav", seno(2, -20, sr=44_100), sr=44_100)
    assert abs(len(read_di(path)) - 2 * SR) <= 2


def test_active_rms_ignora_silencio():
    audio = np.concatenate([np.zeros(SR), seno(1, -30), np.zeros(SR)])
    assert active_rms_db(audio) == pytest.approx(-30, abs=0.2)


def test_active_rms_de_silencio_e_menos_infinito():
    assert active_rms_db(np.zeros(SR)) == -np.inf


def test_normalize_level_leva_ao_alvo():
    saida, ganho = normalize_level(seno(1, -40), target_db=-20.0)
    assert active_rms_db(saida) == pytest.approx(-20, abs=0.2)
    assert ganho == pytest.approx(20, abs=0.2)


def test_normalize_level_respeita_o_teto():
    # pico do seno fica 3 dB acima do RMS; com crest alto, o teto manda
    audio = seno(1, -40)
    audio[1000] = 0.5  # um transiente isolado
    saida, ganho = normalize_level(audio, target_db=-20.0, ceiling_db=-1.0)
    assert 20 * np.log10(np.abs(saida).max()) == pytest.approx(-1.0, abs=0.01)
    np.testing.assert_allclose(saida, audio * 10 ** (ganho / 20))


def test_normalize_level_de_silencio_devolve_zeros():
    saida, ganho = normalize_level(np.zeros(SR))
    assert not saida.any() and ganho == 0.0


def test_trim_edges_remove_silencio_das_pontas():
    audio = np.concatenate([np.zeros(2 * SR), seno(1, -30), np.zeros(SR)])
    aparado = trim_edges(audio)
    assert abs(len(aparado) - SR) <= int(0.05 * SR)


# ---- adaptadores ----

def test_adapter_guitar_techs_pega_so_directinput(tmp_path):
    raiz = tmp_path / "guitar-techs"
    for pasta in ("micamp", "directinput"):
        escreve(raiz / "P1_chords" / "audio" / pasta / f"{pasta}_Set1_maj.wav", seno(1, -30))
    escreve(raiz / "P3_music" / "audio" / "directinput" / "directinput_01.wav", seno(1, -30))
    escreve(raiz / "__MACOSX" / "P1_chords" / "audio" / "directinput" / "._directinput_x.wav",
            seno(1, -30))
    regs = {r["id"]: r for r in adapter_guitar_techs(raiz)}
    assert set(regs) == {"gt_P1_chords_Set1_maj", "gt_P3_music_01"}
    assert regs["gt_P1_chords_Set1_maj"]["conteudo"] == "acorde"
    assert regs["gt_P1_chords_Set1_maj"]["guitarrista"] == "gt_P1"
    assert regs["gt_P3_music_01"]["conteudo"] == "musica"
    assert regs["gt_P3_music_01"]["licenca"] == "CC BY 4.0"


def test_adapter_idmt_agrupa_licks_e_corta_o_d4(tmp_path):
    raiz = tmp_path / "idmt" / "IDMT-SMT-GUITAR_V2"
    for prefixo in ("AR", "FS", "LP"):
        escreve(raiz / "dataset2" / "audio" / f"{prefixo}_Lick3_FN.wav", seno(1, -30))
    escreve(raiz / "dataset2" / "audio" / "LP_A_fret_0-20.wav", seno(1, -30))  # inicialização
    escreve(raiz / "dataset3" / "audio" / "nocturneNr2.wav", seno(1, -30))
    d4 = raiz / "dataset4"
    escreve(d4 / "Ibanez 2820" / "slow" / "metal" / "audio" / "metal_1_120BPM.wav", seno(1, -30))
    escreve(d4 / "Career SG" / "fast" / "metal" / "audio" / "metal_1_180BPM.wav", seno(1, -30))
    escreve(d4 / "acoustic_mic" / "slow" / "metal" / "audio" / "metal_1_120BPM.wav", seno(1, -30))
    escreve(raiz / "dataset1" / "Fender Strat Clean Neck SC" / "audio" / "G53-40100-1111-00001.wav",
            seno(1, -30))

    regs = adapter_idmt(tmp_path / "idmt")
    ids = {r["id"] for r in regs}
    assert not any("acoustic" in i or "fret" in i or "_d1_" in i for i in ids)
    licks = [r for r in regs if r["id"].startswith("idmt_d2_")]
    assert len(licks) == 3 and len({r["grupo"] for r in licks}) == 1
    ibanez = next(r for r in regs if r["guitarra"] == "Ibanez 2820")
    assert float(ibanez["inicio_s"]) == pytest.approx(6.0)  # 12 tempos a 120 BPM
    sg = next(r for r in regs if r["guitarra"] == "Career SG")
    assert sg["grupo"] != ibanez["grupo"]
    assert all(r["licenca"] == "CC BY-NC-ND 4.0" for r in regs)


def test_adapter_egdb_ordem_numerica_e_so_di(tmp_path):
    raiz = tmp_path / "egdb"
    for n in (1, 10, 2):
        escreve(raiz / "audio_DI" / f"{n}.wav", seno(1, -30))
    escreve(raiz / "audio_Marshall" / "1.wav", seno(1, -30))
    assert [r["id"] for r in adapter_egdb(raiz)] == ["egdb_001", "egdb_002", "egdb_010"]


# ---- prepare de ponta a ponta ----

def test_prepare_grava_flac_normalizado_e_manifesto(tmp_path):
    raiz = tmp_path / "raw" / "egdb"
    escreve(raiz / "audio_DI" / "1.wav", np.concatenate([np.zeros(SR), seno(6, -35)]))
    escreve(raiz / "audio_DI" / "2.wav", np.zeros(SR))  # silêncio: fica de fora
    manifest = tmp_path / "manifest.csv"
    prepare("egdb", raiz, tmp_path / "di", manifest)

    with open(manifest, newline="", encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    assert list(linhas[0]) == list(MANIFEST_COLUMNS)
    assert [l["id"] for l in linhas] == ["egdb_001"]
    linha = linhas[0]
    audio, sr = sf.read(tmp_path / "di" / "egdb" / "egdb_001.flac")
    assert sr == SR and audio.ndim == 1
    assert active_rms_db(audio) == pytest.approx(-20, abs=0.3)
    assert float(linha["ganho_db"]) == pytest.approx(15, abs=0.3)
    assert float(linha["duracao_s"]) == pytest.approx(6, abs=0.1)  # silêncio inicial aparado
    assert float(linha["duracao_util_s"]) == pytest.approx(3, abs=0.01)  # 1 janela de 3 s úteis
    assert linha["particao"] == ""


def test_prepare_substitui_so_as_linhas_da_fonte(tmp_path):
    manifest = tmp_path / "manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, MANIFEST_COLUMNS)
        w.writeheader()
        w.writerow({c: "" for c in MANIFEST_COLUMNS} | {"id": "gt_x", "fonte": "guitar-techs"})
        w.writerow({c: "" for c in MANIFEST_COLUMNS} | {"id": "egdb_009", "fonte": "egdb"})
    raiz = tmp_path / "raw" / "egdb"
    escreve(raiz / "audio_DI" / "1.wav", seno(5, -30))
    prepare("egdb", raiz, tmp_path / "di", manifest)
    with open(manifest, newline="", encoding="utf-8") as f:
        ids = [l["id"] for l in csv.DictReader(f)]
    assert ids == ["egdb_001", "gt_x"]
