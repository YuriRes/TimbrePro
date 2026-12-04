import numpy as np
import soundfile as sf

from timbrepro.junto import TocarJunto
from timbrepro.live import StreamStats, make_callback


def test_gravacao_alinhada_com_o_trecho(tmp_path):
    """Simula o laço da interface: o que sai volta para a entrada `lat` amostras depois."""
    sr, bloco, lat = 44100, 256, 1700  # ~38,5 ms de ida e volta
    rng = np.random.default_rng(0)
    acomp = rng.standard_normal(sr) * 0.1
    junto = TocarJunto(acomp, sr, tmp_path / "g", latencia_ms=lat / sr * 1000)
    cb = make_callback(lambda x: x * 0.5, StreamStats(), {"j": junto})
    # o "músico" toca exatamente o trecho: a entrada é a trilha atrasada pela latência
    trilha = np.concatenate([np.zeros(lat), junto.trilha / junto.ganho, np.zeros(sr)])
    pos = 0
    while not junto.pronto.is_set():
        entrada = trilha[pos:pos + bloco][:, None].astype(np.float32)
        saida = np.zeros((bloco, 1), dtype=np.float32)
        cb(entrada, saida, bloco, None, None)
        pos += bloco
    x, y = junto.alinhado()
    assert len(x) == len(acomp)
    assert np.allclose(x, acomp, atol=1e-6)          # alinhado amostra a amostra
    assert np.allclose(y, 0.5 * acomp, atol=1e-6)
    pasta = junto.salvar()
    for nome in ("entrada.wav", "saida.wav", "acompanhamento.wav", "mix.wav", "info.json"):
        assert (pasta / nome).exists()
    assert sf.info(pasta / "saida.wav").frames == len(acomp)


def test_trilha_tem_contagem_e_trecho():
    sr = 44100
    j = TocarJunto(np.ones(1000) * 0.2, sr, "x", latencia_ms=40, acomp_db=0)
    assert len(j.trilha) == len(j.contagem) + 1000
    assert np.abs(j.contagem).max() > 0.3 and len(j.contagem) == 4 * sr // 2
