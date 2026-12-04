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


def run(preset, block_size, device=None, bypass=False, input_gain_db=0.0, sr=SAMPLE_RATE,
        gate_db=-50.0, grava=None, junto=None, latencia_ms=None, acomp_db=-6.0, info=None):
    """Abre o stream e aceita trocas de preset pelo terminal até receber Enter vazio.

    `input_gain_db` multiplica a entrada antes da cadeia (ver calibracao.py). `gate_db` é o limiar
    do noise gate, aplicado depois do ganho e antes do drive; None desliga o gate. Com `grava`
    (uma pasta), a entrada crua e a saída processada vão para entrada.wav e saida.wav no fim.

    Com `junto` (o WAV de um trecho de música), toca uma contagem e o trecho no fone e grava em
    `grava` a guitarra alinhada com ele, descontando `latencia_ms` (ida e volta; padrão: a que o
    driver informa). Os arquivos saem assim que o trecho termina, sem precisar parar o live.
    """
    from timbrepro.gate import NoiseGate

    # Importado aqui para o resto do pacote funcionar sem PortAudio.
    import sounddevice as sd

    extra = sd.default.extra_settings  # par (entrada, saída) do sounddevice: indexa, não itera
    wasapi = any(isinstance(extra[i], sd.WasapiSettings) for i in (0, 1))
    device = resolve_device(device, sd.query_devices(), sd.query_hostapis(),
                            "WASAPI" if wasapi else None)
    if device is not None:
        nomes = sd.query_devices()
        print(f"Entrada {device[0]}: {nomes[device[0]]['name']} | saída {device[1]}: {nomes[device[1]]['name']}")
    chain = FxChain(load_preset(preset), sr)
    stats = StreamStats()
    ganho = 10 ** (input_gain_db / 20)
    gate = NoiseGate(gate_db, sr=sr) if gate_db is not None else None
    entrada = (lambda x: gate.process(x * ganho)) if gate else (lambda x: x * ganho)
    process = entrada if bypass else (lambda x: chain.process(entrada(x)))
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
            extra = json.loads(pedido.read_text(encoding="utf-8")) if pedido.exists() else {}
            tocar_junto = TocarJunto(acomp, sr, grava, lat, acomp_db,
                                     info=dict(info or {}, **extra, preset=str(preset), trecho=str(junto)))
            tocar_junto.salvar_quando_pronto()
            caixa["j"] = tocar_junto
            print(f"Tocar junto: contagem de 4 e {len(acomp) / sr:.0f} s de música; latência descontada {lat:.1f} ms")
        print(f"Rodando: {sr} Hz, bloco de {block_size} amostras, latência reportada {latency_ms:.1f} ms, "
              f"ganho de entrada {input_gain_db:+.1f} dB, "
              + (f"noise gate em {gate_db:.0f} dBFS" if gate else "sem noise gate"))
        print("Digite o caminho de um preset para trocar, ou Enter para sair.")
        while path := input("preset> ").strip():
            try:
                chain.set_params(load_preset(path))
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
        from pathlib import Path
        pasta = Path(grava)
        pasta.mkdir(parents=True, exist_ok=True)
        sf.write(pasta / "entrada.wav", np.concatenate(blocos_in), sr, subtype="FLOAT")
        sf.write(pasta / "saida.wav", np.concatenate(blocos_out), sr, subtype="FLOAT")
        print(f"gravado em {pasta}: entrada.wav (crua) e saida.wav (processada)")
    if gate and gate.blocks:
        print(f"noise gate fechado em {100 * gate.blocks_closed / gate.blocks:.0f}% dos blocos")
