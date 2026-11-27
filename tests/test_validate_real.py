import numpy as np
import pytest
import soundfile as sf

from timbrepro.params import PARAM_NAMES, SAMPLE_RATE as SR
from timbrepro.validate_real import chave, pares, prepara, valida

DRIVE = PARAM_NAMES.index("drive_gain")


def _nota(segundos=5.0, distorcida=False, freq=220.0):
    t = np.arange(int(segundos * SR)) / SR
    x = 0.3 * np.sin(2 * np.pi * freq * t) * np.exp(-t)
    return np.clip(x * 20, -0.3, 0.3) if distorcida else x


def _egfx(raiz):
    for captador in ("Neck", "Bridge"):
        (raiz / "Clean" / captador).mkdir(parents=True)
        (raiz / "RAT" / captador).mkdir(parents=True)
        for nota in ("6-22", "3-0"):
            sf.write(raiz / "Clean" / captador / f"{nota}.wav", _nota(), SR, subtype="PCM_24")
            nome = nota.replace("-", ".") if captador == "Bridge" else nota  # o caso do "3.0"
            sf.write(raiz / "RAT" / captador / f"{nome}.wav", _nota(distorcida=True), SR,
                     subtype="PCM_24")
    (raiz / "Hall Reverb" / "Neck").mkdir(parents=True)
    sf.write(raiz / "Hall Reverb" / "Neck" / "6-22.wav", _nota(), SR, subtype="PCM_24")


def test_chave_aceita_ponto_no_lugar_do_hifen(tmp_path):
    assert chave(tmp_path / "Flanger" / "Bridge-Middle" / "3.0.wav") == "Bridge-Middle/3-0"
    assert chave(tmp_path / "Clean" / "Bridge-Middle" / "3-0.wav") == "Bridge-Middle/3-0"


def test_pares_casam_pelo_captador_e_nota(tmp_path):
    _egfx(tmp_path)
    ps = pares(tmp_path, "RAT")
    assert len(ps) == 4
    assert all(chave(a) == chave(b) for a, b in ps)
    assert len(pares(tmp_path, "Hall Reverb")) == 1  # pasta com espaço no nome


def test_prepara_da_o_formato_do_treino(tmp_path):
    sf.write(tmp_path / "curta.wav", _nota(segundos=1.0), SR)
    mel = prepara(tmp_path / "curta.wav")
    assert mel.shape == (128, 282) and np.isfinite(mel).all()


def test_valida_mede_a_direcao_com_um_modelo_falso(tmp_path):
    _egfx(tmp_path)

    def predict(mels):  # "drive_gain" = energia nas bandas altas: sobe com a distorção
        saida = np.full((len(mels), len(PARAM_NAMES)), 0.5, dtype=np.float32)
        saida[:, DRIVE] = mels[:, 0, 64:, :].mean(axis=(1, 2))
        return saida

    r = valida(predict, {"mean": -40.0, "std": 20.0}, tmp_path, {"RAT": ("distorção", "drive_gain")})
    assert r["RAT"]["notas"] == 4
    assert r["RAT"]["fracao_subiu"] == pytest.approx(1.0)
    assert r["RAT"]["mediana_delta"] > 0
