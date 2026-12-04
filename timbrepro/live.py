"""Stream em tempo real: guitarra → cadeia de efeitos → saída."""

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from timbrepro.chain import FxChain
from timbrepro.params import SAMPLE_RATE, load_preset


@dataclass
class StreamStats:
    blocks: int = 0
    xruns: int = 0
    worst_s: float = 0.0


def make_callback(process, stats, junto=None):
    """Monta o callback de áudio em torno de `process`, um bloco mono por chamada.

    Com `junto` ({"j": TocarJunto ou None}), a trilha da música sai misturada e a gravação fica
    alinhada a ela. É um dicionário porque o TocarJunto só nasce depois do stream aberto, quando a
    latência informada pelo driver já é conhecida.
    """

    def callback(indata, outdata, frames, time_info, status):
        start = time.perf_counter()
        if status:
            stats.xruns += 1
        x = indata[:, 0].astype(np.float64)
        y = process(x)
        j = junto["j"] if junto else None
        if j is not None:
            y = np.clip(y + j.bloco(x, y), -1, 1)
        outdata[:] = y[:, np.newaxis]
        stats.blocks += 1
        stats.worst_s = max(stats.worst_s, time.perf_counter() - start)

    return callback


def resolve_device(device, devices, hostapis, api=None):
    """Troca nomes de dispositivo pelos números, (entrada, saída), na host API `api` se dada.

    Os números mudam quando um fone ou headset é ligado, então o painel passa o nome
    ("USB-Audio") e o número certo é procurado aqui. Números passam direto, mas com `api` dada
    um número de outra host API vira erro claro em vez do -9984 do PortAudio.
    """
    if device is None:
        return None
    partes = device if isinstance(device, tuple) else (device, device)
    canais = ("max_input_channels", "max_output_channels")
    nome_api = lambda d: hostapis[d["hostapi"]]["name"]
    saida = []
    for parte, canal in zip(partes, canais):
        lado = "entrada" if canal == canais[0] else "saída"
        if isinstance(parte, int):
            d = devices[parte]
            if (api and api not in nome_api(d)) or d[canal] == 0:
                raise ValueError(f"dispositivo {parte} ({d['name']}, {nome_api(d)}) não serve de {lado}"
                                 + (f" em {api}" if api else "")
                                 + "; os números mudam quando outro fone é ligado, use o nome: USB-Audio")
            saida.append(parte)
            continue
        achados = [i for i, d in enumerate(devices)
                   if parte.lower() in d["name"].lower() and d[canal] > 0
                   and (api is None or api in nome_api(d))]
        if not achados:
            raise ValueError(f"nenhum dispositivo de {lado} com '{parte}'" + (f" em {api}" if api else ""))
        saida.append(achados[0])
    return tuple(saida)


NIVEL_ALVO_DB = -18.0  # RMS ativo da saída com o DI de referência, para todo preset soar no mesmo volume
NIVEL_LIMITE_DB = 12.0


DI_REFERENCIA = Path("data/di/idmt/idmt_d4_careersg_fast_classical_1_80BPM.flac")
_REFERENCIAS = {}


def referencia_nivel(sr=SAMPLE_RATE):
    """10 s de DI de verdade no nível do treino (o sintético, se o arquivo não estiver aqui)."""
    if sr not in _REFERENCIAS:
        from timbrepro.prepare import normalize_level
        if DI_REFERENCIA.exists():
            from math import gcd

            from scipy.signal import resample_poly

            from timbrepro.audio import read_mono
            x = read_mono(DI_REFERENCIA)[:10 * SAMPLE_RATE]
            g = gcd(int(sr), SAMPLE_RATE)
            x = resample_poly(x, int(sr) // g, SAMPLE_RATE // g) if sr != SAMPLE_RATE else x
        else:
            from timbrepro.synth import synth_di
            x = synth_di(sr=sr)
        _REFERENCIAS[sr] = normalize_level(x)[0]
    return _REFERENCIAS[sr]


def ganho_nivelado(params, sr=SAMPLE_RATE):
    """Ganho de saída que leva o preset a NIVEL_ALVO_DB com um DI no nível do treino.

    Sem isto, a saída dos presets do CP3 ia de pico 0,14 (Meu Erro) a 1,04 (Paranoid) com a mesma
    guitarra: 17 dB de diferença ao trocar de música.
    """
    from timbrepro.prepare import active_rms_db

    rms = active_rms_db(FxChain(params, sr).process(referencia_nivel(sr)), sr)
    if not np.isfinite(rms):
        return 1.0
    return float(10 ** (np.clip(NIVEL_ALVO_DB - rms, -NIVEL_LIMITE_DB, NIVEL_LIMITE_DB) / 20))


CACHE_NIVEIS = Path("results/painel/niveis.json")


def ganho_do_preset(caminho, sr=SAMPLE_RATE):
    """ganho_nivelado com cache em disco, chave caminho + data do arquivo + taxa.

    Renderizar 10 s leva meio segundo de CPU: no meio do live isso disputaria o GIL com o callback
    de áudio na troca de preset. O painel preenche o cache ao subir; o live quase sempre só lê.
    """
    caminho = Path(caminho)
    chave = f"{caminho.resolve()}|{caminho.stat().st_mtime_ns}|{int(sr)}"
    try:
        cache = json.loads(CACHE_NIVEIS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cache = {}
    if chave not in cache:
        cache[chave] = ganho_nivelado(load_preset(caminho), sr)
        CACHE_NIVEIS.parent.mkdir(parents=True, exist_ok=True)
        CACHE_NIVEIS.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    return float(cache[chave])


class Nivel:
    """Ganho de saída que anda em rampa até `alvo` a cada bloco, para a troca não estalar."""

    def __init__(self, ganho):
        self.alvo = self._atual = float(ganho)

    def process(self, y):
        inicio, self._atual = self._atual, self.alvo
        if inicio == self.alvo:
            return y * self.alvo
        return y * (inicio + (self.alvo - inicio) * np.arange(1, len(y) + 1) / len(y))


def monta_processo(params, sr=SAMPLE_RATE, input_gain_db=0.0, gate_db=-48.0, nivelar=True, bypass=False):
    """O processamento do live, bloco a bloco: ganho → gate → cadeia → nível → limite em ±1.

    Fica fora de `run` para o teste rodar exatamente o mesmo caminho offline.
    Devolve (process, chain, nivel, gate).
    """
    from timbrepro.gate import NoiseGate

    chain = FxChain(params, sr)
    # nivelar: True calcula aqui, False desliga, um número é o ganho já calculado (do cache).
    nivel = Nivel(ganho_nivelado(params, sr) if nivelar is True
                  else 1.0 if nivelar is False else float(nivelar))
    ganho = 10 ** (input_gain_db / 20)
    abre, fecha = (gate_db if isinstance(gate_db, (tuple, list)) else (gate_db, None))
    gate = NoiseGate(abre, fecha, sr=sr) if gate_db is not None else None
    # O gate decide pela entrada crua e atenua o sinal já com ganho.
    entrada = (lambda x: gate.process(x * ganho, detect=x)) if gate else (lambda x: x * ganho)
    if bypass:
        return entrada, chain, nivel, gate
    return (lambda x: np.clip(nivel.process(chain.process(entrada(x))), -1, 1)), chain, nivel, gate


def run(preset, block_size, device=None, bypass=False, input_gain_db=0.0, sr=SAMPLE_RATE,
        gate_db=-48.0, grava=None, junto=None, latencia_ms=None, acomp_db=-6.0, info=None,
        nivelar=True):
    """Abre o stream e aceita trocas de preset pelo terminal até receber Enter vazio.

    `input_gain_db` multiplica a entrada antes da cadeia (ver calibracao.py). `gate_db` é o limiar
    de abertura do noise gate em dBFS da entrada crua, antes do ganho (fecha 6 dB abaixo, ou em
    gate_db[1] se vier um par); atua antes do drive. None desliga o gate. Com `grava`
    (uma pasta), a entrada crua e a saída processada vão para entrada.wav e saida.wav no fim.

    Com `junto` (o WAV de um trecho de música), toca uma contagem e o trecho no fone e grava em
    `grava` a guitarra alinhada com ele, descontando `latencia_ms` (ida e volta; padrão: a que o
    driver informa). Os arquivos saem assim que o trecho termina, sem precisar parar o live.

    `nivelar` iguala o volume de saída entre presets (ver ganho_nivelado).
    """
    # Importado aqui para o resto do pacote funcionar sem PortAudio.
    import sounddevice as sd

    extra = sd.default.extra_settings  # par (entrada, saída) do sounddevice: indexa, não itera
    wasapi = any(isinstance(extra[i], sd.WasapiSettings) for i in (0, 1))
    device = resolve_device(device, sd.query_devices(), sd.query_hostapis(),
                            "WASAPI" if wasapi else None)
    if device is not None:
        nomes = sd.query_devices()
        print(f"Entrada {device[0]}: {nomes[device[0]]['name']} | saída {device[1]}: {nomes[device[1]]['name']}")
    process, chain, nivel, gate = monta_processo(load_preset(preset), sr, input_gain_db, gate_db,
                                                  ganho_do_preset(preset, sr) if nivelar else False, bypass)
    stats = StreamStats()
    tocar_junto = None
    if junto:
        from timbrepro.junto import TocarJunto, carrega_trecho
        if not grava:
            raise ValueError("tocar junto precisa de --grava PASTA")
        acomp = carrega_trecho(junto, sr)
    elif grava:
        blocos_in, blocos_out, sem_gravar = [], [], process

        def process(x):
            y = sem_gravar(x)
            blocos_in.append(x.copy())
            blocos_out.append(np.array(y, dtype=np.float64))
            return y

    caixa = {"j": None}
    callback = make_callback(process, stats, caixa if junto else None)

    with sd.Stream(samplerate=sr, blocksize=block_size, device=device,
                   channels=(1, 2), dtype="float32", latency="low",
                   callback=callback) as stream:
        latency_ms = sum(stream.latency) * 1000
        if junto:
            lat = latency_ms if latencia_ms is None else latencia_ms
            pedido = Path(grava) / "pedido.json"
            do_painel = json.loads(pedido.read_text(encoding="utf-8")) if pedido.exists() else {}
            tocar_junto = TocarJunto(acomp, sr, grava, lat, acomp_db,
                                     info=dict(info or {}, **do_painel, preset=str(preset), trecho=str(junto)))
            tocar_junto.salvar_quando_pronto()
            caixa["j"] = tocar_junto
            print(f"Tocar junto: contagem de 4 e {len(acomp) / sr:.0f} s de música; latência descontada {lat:.1f} ms")
        print(f"Rodando: {sr} Hz, bloco de {block_size} amostras, latência reportada {latency_ms:.1f} ms, "
              f"ganho de entrada {input_gain_db:+.1f} dB, "
              + (f"noise gate abre em {gate.open_db:.0f} e fecha em {gate.close_db:.0f} dBFS da entrada crua"
                 if gate else "sem noise gate"))
        print("Digite o caminho de um preset para trocar, ou Enter para sair.")
        while path := input("preset> ").strip():
            try:
                novo = load_preset(path)
                alvo = ganho_do_preset(path, sr) if nivelar else 1.0  # do cache que o painel preenche
                chain.set_params(novo)
                nivel.alvo = alvo
            except (OSError, ValueError, KeyError) as error:
                print(f"Preset não carregado: {error}")

    budget_ms = block_size / sr * 1000
    print(f"{stats.blocks} blocos, {stats.xruns} xruns, "
          f"pior bloco {stats.worst_s * 1000:.2f} ms (limite {budget_ms:.2f} ms)")
    if tocar_junto is not None and tocar_junto._in:
        if tocar_junto.pronto.is_set():  # a thread já está gravando: espera ela terminar
            for _ in range(100):
                if tocar_junto.salvo:
                    break
                time.sleep(0.1)
        else:
            tocar_junto.salvar()  # parou antes do fim do trecho: grava o que deu
            print(f"gravação (incompleta) salva em {tocar_junto.pasta}")
    if grava and not junto and blocos_in:
        import soundfile as sf
        pasta = Path(grava)
        pasta.mkdir(parents=True, exist_ok=True)
        sf.write(pasta / "entrada.wav", np.concatenate(blocos_in), sr, subtype="FLOAT")
        sf.write(pasta / "saida.wav", np.concatenate(blocos_out), sr, subtype="FLOAT")
        print(f"gravado em {pasta}: entrada.wav (crua) e saida.wav (processada)")
    if gate and gate.samples:
        print(f"noise gate aberto em {100 * gate.samples_open / gate.samples:.0f}% do tempo, "
              f"{gate.transitions} aberturas e fechamentos")
