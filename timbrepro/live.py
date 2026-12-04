"""Stream em tempo real: guitarra → cadeia de efeitos → saída."""

import time
from dataclasses import dataclass

import numpy as np

from timbrepro.chain import FxChain
from timbrepro.params import SAMPLE_RATE, load_preset


@dataclass
class StreamStats:
    blocks: int = 0
    xruns: int = 0
    worst_s: float = 0.0


def make_callback(process, stats):
    """Monta o callback de áudio em torno de `process`, um bloco mono por chamada."""

    def callback(indata, outdata, frames, time_info, status):
        start = time.perf_counter()
        if status:
            stats.xruns += 1
        outdata[:] = process(indata[:, 0].astype(np.float64))[:, np.newaxis]
        stats.blocks += 1
        stats.worst_s = max(stats.worst_s, time.perf_counter() - start)

    return callback


def run(preset, block_size, device=None, bypass=False, input_gain_db=0.0, sr=SAMPLE_RATE,
        gate_db=-50.0, grava=None):
    """Abre o stream e aceita trocas de preset pelo terminal até receber Enter vazio.

    `input_gain_db` multiplica a entrada antes da cadeia (ver calibracao.py). `gate_db` é o limiar
    do noise gate, aplicado depois do ganho e antes do drive; None desliga o gate. Com `grava`
    (uma pasta), a entrada crua e a saída processada vão para entrada.wav e saida.wav no fim.
    """
    from timbrepro.gate import NoiseGate

    # Importado aqui para o resto do pacote funcionar sem PortAudio.
    import sounddevice as sd

    chain = FxChain(load_preset(preset), sr)
    stats = StreamStats()
    ganho = 10 ** (input_gain_db / 20)
    gate = NoiseGate(gate_db, sr=sr) if gate_db is not None else None
    entrada = (lambda x: gate.process(x * ganho)) if gate else (lambda x: x * ganho)
    process = entrada if bypass else (lambda x: chain.process(entrada(x)))
    if grava:
        blocos_in, blocos_out, sem_gravar = [], [], process

        def process(x):
            y = sem_gravar(x)
            blocos_in.append(x.copy())
            blocos_out.append(np.array(y, dtype=np.float64))
            return y

    with sd.Stream(samplerate=sr, blocksize=block_size, device=device,
                   channels=(1, 2), dtype="float32", latency="low",
                   callback=make_callback(process, stats)) as stream:
        latency_ms = sum(stream.latency) * 1000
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
    if grava and blocos_in:
        import soundfile as sf
        from pathlib import Path
        pasta = Path(grava)
        pasta.mkdir(parents=True, exist_ok=True)
        sf.write(pasta / "entrada.wav", np.concatenate(blocos_in), sr, subtype="FLOAT")
        sf.write(pasta / "saida.wav", np.concatenate(blocos_out), sr, subtype="FLOAT")
        print(f"gravado em {pasta}: entrada.wav (crua) e saida.wav (processada)")
    if gate and gate.blocks:
        print(f"noise gate fechado em {100 * gate.blocks_closed / gate.blocks:.0f}% dos blocos")
