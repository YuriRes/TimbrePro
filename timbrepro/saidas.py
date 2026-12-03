"""O que a rede prevê, e como isso vira um preset de 11 parâmetros.

Desde o Checkpoint 3 a rede não prevê o vetor de 11 parâmetros diretamente:

- `drive_level` saiu. Cada trecho é normalizado para o mesmo pico antes do mel, então o volume
  de saída do overdrive não deixa marca no que a rede vê; prever esse valor era chutar. No
  preset ele fica fixo em `DRIVE_LEVEL_PADRAO`, e o guitarrista ajusta o volume ao vivo.
- Delay e reverb ganharam uma saída liga/desliga cada (`delay_on`, `reverb_on`). Antes a rede
  só tinha o mix contínuo e, em música real, quase sempre deixava "um pouco" de reverb ligado.
  Agora o mix só vale quando o efeito está ligado.

Ordem das saídas: os 10 parâmetros contínuos (os de PARAM_NAMES sem `drive_level`) e depois as
2 chaves. Tudo em [0, 1] depois da sigmoide; as chaves são probabilidades.
"""

import numpy as np

from timbrepro.params import PARAM_NAMES

CONTINUOS = tuple(n for n in PARAM_NAMES if n != "drive_level")
CHAVES = ("delay_on", "reverb_on")
SAIDAS = CONTINUOS + CHAVES
N_SAIDAS = len(SAIDAS)

DRIVE_LEVEL_PADRAO = 0.5
MIX_LIGADO = 0.05  # mix abaixo disto é inaudível: conta como efeito desligado
LIMIAR = 0.5  # probabilidade a partir da qual o efeito é considerado ligado

_P = {n: i for i, n in enumerate(PARAM_NAMES)}
_S = {n: i for i, n in enumerate(SAIDAS)}
_IDX_CONTINUOS = [_P[n] for n in CONTINUOS]
IDX_CHAVES = [_S[n] for n in CHAVES]
# (efeito: chave, mix, parâmetros que só soam com o efeito ligado), em índices de SAIDAS
EFEITOS = (
    (_S["delay_on"], _S["delay_mix"], [_S["delay_time"], _S["delay_feedback"]]),
    (_S["reverb_on"], _S["reverb_mix"], [_S["reverb_size"]]),
)


def alvos(params):
    """Vetores de 11 parâmetros (N, 11) → alvos da rede (N, 12)."""
    params = np.asarray(params, dtype=np.float32)
    chaves = np.stack([params[:, _P["delay_mix"]] > MIX_LIGADO,
                       params[:, _P["reverb_mix"]] > MIX_LIGADO], axis=1)
    return np.concatenate([params[:, _IDX_CONTINUOS], chaves.astype(np.float32)], axis=1)


def pesos(alvo):
    """Peso de cada saída no erro, (N, 12).

    Com o efeito desligado, o mix e os parâmetros dele não soam, então não contam. Tempo,
    feedback e tamanho pesam pelo mix do alvo, como no Checkpoint 2: com pouco mix, mal se ouvem.
    """
    alvo = np.asarray(alvo)
    peso = np.ones_like(alvo)
    for chave, mix, depende in EFEITOS:
        peso[:, mix] = alvo[:, chave]
        peso[:, depende] = alvo[:, mix:mix + 1] * alvo[:, chave:chave + 1]
    return peso


def para_params(saidas, gate=True, drive_level=DRIVE_LEVEL_PADRAO):
    """Saídas da rede (N, 12) em [0, 1] → presets (N, 11).

    Com `gate`, o mix vira 0 quando a probabilidade de ligado fica abaixo de LIMIAR (é o que o
    `match` grava). Sem `gate`, o mix sai multiplicado pela probabilidade: um valor contínuo,
    útil para comparar previsões (validação com o EGFxSet).
    """
    saidas = np.asarray(saidas, dtype=np.float64)
    params = np.empty((len(saidas), len(PARAM_NAMES)))
    params[:, _IDX_CONTINUOS] = saidas[:, :len(CONTINUOS)]
    params[:, _P["drive_level"]] = drive_level
    for chave, nome in ((_S["delay_on"], "delay_mix"), (_S["reverb_on"], "reverb_mix")):
        prob = saidas[:, chave]
        mix = params[:, _P[nome]]
        params[:, _P[nome]] = np.where(prob >= LIMIAR, mix, 0.0) if gate else mix * prob
    return params


# Pós-processamento, não é melhora do modelo: no CP3 a rede acerta o tempo do delay, mas põe o mix
# entre 0,62 e 0,80 em todas as músicas. Nesse ponto da mistura linear, o eco chega até 12 dB acima
# da nota e o ouvido toma o eco como o ataque. A escala abaixo leva mix 0,80 a 0,28 e feedback
# 0,61 a 0,31, perto do preset que soou bem ao vivo (0,25 e 0,30). Tempo e chave não mudam.
DELAY_MIX_MAX = 0.35
DELAY_FEEDBACK_MAX = 0.5


def limita_delay(params, mix_max=DELAY_MIX_MAX, feedback_max=DELAY_FEEDBACK_MAX):
    """Presets (N, 11) ou (11,) → cópia com delay_mix e delay_feedback reescalados para [0, max]."""
    params = np.array(params, dtype=np.float64)
    params[..., _P["delay_mix"]] *= mix_max
    params[..., _P["delay_feedback"]] *= feedback_max
    return params
