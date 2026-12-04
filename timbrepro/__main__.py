"""Linha de comando: python -m timbrepro {render,live,painel,calibrate,bench,prepare,split,dataset,latency,train,match,evaluate,validate-real,avalia-cp3}."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from timbrepro.audio import read_mono
from timbrepro.chain import FxChain
from timbrepro.params import BLOCK_SIZE, PARAM_NAMES, SAMPLE_RATE, load_preset
from timbrepro.dataset import split_clips
from timbrepro.synth import synth_di

DEFAULT_PRESET = "presets/crunch.json"
BAR_WIDTH = 16  # largura das barras de texto do match
SYNTH_WARNING = "aviso: --di-dir omitido, usando o riff sintético: só serve para teste"
TAIL_S = 3  # silêncio no fim do render, para ouvir a cauda do delay e do reverb


def cmd_render(args):
    import soundfile as sf

    dry = read_mono(args.input) if args.input else synth_di()
    wet = FxChain(load_preset(args.preset)).process(
        np.concatenate([dry, np.zeros(TAIL_S * SAMPLE_RATE)]))
    sf.write(args.output, wet, SAMPLE_RATE, subtype="PCM_24")
    print(f"{args.output}: {len(wet) / SAMPLE_RATE:.1f} s, pico {np.abs(wet).max():.2f}")


def _ganho_entrada(args):
    """--input-gain-db, ou o ganho gravado pelo último `calibrate`."""
    from timbrepro.calibracao import ganho_salvo

    return args.input_gain_db if args.input_gain_db is not None else ganho_salvo()


def cmd_live(args):
    from timbrepro.live import run

    run(args.preset, args.block, args.device, args.bypass, _ganho_entrada(args), args.samplerate,
        gate_db=None if args.no_gate else _gate(args), grava=args.grava, junto=args.junto,
        latencia_ms=args.latencia_ms, acomp_db=args.acomp_db, nivelar=not args.sem_nivelar)


def _gate(args):
    """--gate-db, ou (abre, fecha) ajustados pelo último `verifica` a partir do chiado, ou -48.

    Os limiares são em dBFS da entrada crua, antes do ganho de entrada.
    """
    if args.gate_db is not None:
        return args.gate_db
    from timbrepro.calibracao import ARQUIVO
    if ARQUIVO.exists():
        dados = json.loads(ARQUIVO.read_text(encoding="utf-8"))
        if "gate_abre_db" in dados:
            return (float(dados["gate_abre_db"]), float(dados["gate_fecha_db"]))
    return -48.0


def cmd_verifica(args):
    from timbrepro.verifica import main as verifica

    sys.exit(verifica(args))


def cmd_painel(args):
    from timbrepro.painel import servir

    servir(args.porta, not args.sem_navegador)


def cmd_calibrate(args):
    from timbrepro.calibracao import ARQUIVO, grava, salva, sugere_ganho

    print(f"Toque por {args.seconds} s como vai tocar ao vivo (acordes e notas soltas)...")
    audio = grava(args.device, args.seconds)
    ganho, rms, pico = sugere_ganho(audio)
    print(f"RMS ativo {rms:.1f} dBFS, pico {pico:.1f} dBFS → ganho sugerido {ganho:+.1f} dB")
    if ganho > 30:
        print("aviso: ganho muito alto; suba o ganho da interface e calibre de novo")
    if pico > -1:
        print("aviso: a entrada chegou perto de clipar; baixe o ganho da interface")
    if not args.no_save:
        salva(ganho, rms_ativo_db=round(rms, 2), pico_db=round(pico, 2))
        print(f"gravado em {ARQUIVO}; o live usa este ganho quando --input-gain-db é omitido")


def cmd_bench(args):
    chain = FxChain(load_preset(args.preset))
    audio = synth_di()
    blocks = [audio[i:i + args.block] for i in range(0, len(audio) - args.block, args.block)]
    times_ms = []
    for block in blocks:
        start = time.perf_counter()
        chain.process(block)
        times_ms.append((time.perf_counter() - start) * 1000)
    budget_ms = args.block / SAMPLE_RATE * 1000
    print(f"{len(blocks)} blocos de {args.block} amostras (limite {budget_ms:.2f} ms por bloco)")
    print(f"média {np.mean(times_ms):.3f} ms, p99 {np.percentile(times_ms, 99):.3f} ms, "
          f"pior {np.max(times_ms):.3f} ms")


def cmd_prepare(args):
    from timbrepro.prepare import prepare

    start = time.perf_counter()
    gravados, silenciosos = prepare(args.source, Path(args.raw), Path(args.di_dir),
                                    Path(args.manifest), args.workers)
    print(f"{gravados} arquivos DI em {Path(args.di_dir) / args.source} "
          f"({silenciosos} descartados por silêncio) em {time.perf_counter() - start:.1f} s")
    print(f"manifesto atualizado: {args.manifest}")


def cmd_split(args):
    from timbrepro.prepare import read_manifest, write_manifest
    from timbrepro.splits import assign_splits, resumo

    linhas = assign_splits(read_manifest(args.manifest), args.seed)
    write_manifest(args.manifest, linhas)
    print(f"partições gravadas em {args.manifest} (semente {args.seed}); minutos úteis:")
    for (particao, fonte), minutos in resumo(linhas).items():
        print(f"  {particao:<9} {fonte:<14} {minutos:7.1f}")


def cmd_dataset(args):
    from timbrepro.dataset import generate, generate_partitions, load_di_clips

    if args.manifest:
        from timbrepro.prepare import read_manifest

        start = time.perf_counter()
        degradacao = {"ambiencia": args.ambience, "corte_graves": args.lowcut,
                      "ruido": args.noise, "caixa": args.cab, "compressao": args.comp,
                      "residuo": args.drums}
        degradacao = {k: v for k, v in degradacao.items() if v > 0} or None
        meta = generate_partitions(read_manifest(args.manifest), Path(args.di_root),
                                   Path(args.out), args.count, args.eval_count, args.seed,
                                   args.workers, args.shard_size, args.musical_share,
                                   args.save_audio, args.overwrite, degradacao)
        total = sum(p["exemplos"] for p in meta["particoes"].values())
        elapsed = time.perf_counter() - start
        for particao, p in meta["particoes"].items():
            print(f"  {particao:<9} {p['exemplos']:6d} exemplos de {p['trechos']} trechos "
                  f"({p['trechos_musicais']} musicais)")
        print(f"{total} exemplos em {elapsed:.1f} s ({total / elapsed:.2f} exemplos/s)")
        return
    if args.di_dir:
        clips = load_di_clips(Path(args.di_dir))
    else:
        print(SYNTH_WARNING)
        clips = split_clips(synth_di())
    print(f"{len(clips)} clipes de DI")
    start = time.perf_counter()
    generate(clips, args.count, Path(args.out), args.seed, args.workers, args.shard_size,
             args.save_audio, args.overwrite)
    elapsed = time.perf_counter() - start
    print(f"{args.count} exemplos em {elapsed:.1f} s ({args.count / elapsed:.2f} exemplos/s)")


def cmd_latency(args):
    from timbrepro.latency import measure

    delays = measure(args.device, args.block, args.repeats, args.samplerate)
    print(f"{len(delays)} medições com bloco de {args.block} amostras a {args.samplerate} Hz")
    print(f"média {np.mean(delays):.1f} ms, pior {np.max(delays):.1f} ms")


def cmd_train(args):
    from timbrepro.train import main as train_main

    train_main(args.data, args.out, args.arch, args.epochs, args.batch, args.lr, args.loader_workers)


def cmd_match(args):
    from timbrepro.match import pick_windows, predict_params, separate_guitar, write_preset
    from timbrepro.model import load_predictor

    path = Path(args.input)
    audio = read_mono(path) if args.no_separate else separate_guitar(path, Path("data/separado"))
    model, stats = load_predictor(args.model)
    params, chaves = predict_params(model, stats, pick_windows(audio), detalhes=True)
    if not model.legado:  # o modelo não prevê o volume; vale o que o guitarrista pedir
        params[PARAM_NAMES.index("drive_level")] = args.drive_level
    output = Path(args.output) if args.output else Path("presets") / f"{path.stem}.json"
    write_preset(params, output, path.stem)
    for name, value in zip(PARAM_NAMES, np.round(np.clip(params, 0, 1), 3)):
        filled = int(round(value * BAR_WIDTH))
        print(f"{name:<15} {'█' * filled}{'░' * (BAR_WIDTH - filled)} {value:.2f}")
    for name, prob in chaves.items():
        print(f"{name:<15} {'ligado' if prob >= 0.5 else 'desligado'} (probabilidade {prob:.2f})")
    print(f"preset gravado em {output}")
    if args.live:
        from timbrepro.live import run

        run(output, args.block, args.device, False, _ganho_entrada(args))


def cmd_validate_real(args):
    import json

    from timbrepro.model import load_predictor
    from timbrepro.validate_real import valida

    predict, stats = load_predictor(args.model)
    resultado = valida(predict, stats, Path(args.egfx), limite=args.limit)
    print(f"{'pedal':<14} {'parâmetro':<11} {'notas':>5} {'subiu':>6} {'mediana Δ':>10}")
    for pedal, r in resultado.items():
        print(f"{pedal:<14} {r['parametro']:<11} {r['notas']:>5} {r['fracao_subiu']:>6.0%} "
              f"{r['mediana_delta']:>+10.3f}")
    if args.out:
        Path(args.out).write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"resultado gravado em {args.out}")


def cmd_evaluate(args):
    from timbrepro.evaluate import evaluate
    from timbrepro.train import is_partitioned

    if not args.di_dir and not is_partitioned(args.data):
        print(SYNTH_WARNING)
    result = evaluate(args.model, Path(args.data), args.di_dir, args.n)
    print(f"{'método':<10} {'mel_l1 (dB)':>12} {'mrstft':>10}")
    for method, m in result.items():
        print(f"{method:<10} {m['mel_l1']:>12.3f} {m['mrstft']:>10.3f}")


def cmd_avalia_cp3(args):
    from timbrepro.cp3 import avalia

    r = avalia(args.model, args.out, args.model_cp2, args.mae, args.egfx, args.musicas,
               not args.no_separate, args.di_escuta, args.data, args.limit)
    print(f"gravado em {args.out}: " + ", ".join(k for k in r if k != "modelos"))
    for musica, por_modelo in r.get("musicas", {}).items():
        print(musica)
        for nome, p in por_modelo.items():
            v = p["params"]
            print(f"  {nome}: drive {v['drive_gain']:.2f}, delay_mix {v['delay_mix']:.2f}, "
                  f"reverb_mix {v['reverb_mix']:.2f} {p['chaves'] or ''}")


def cmd_avalia_onda(args):
    import json

    from timbrepro.onda import avalia_onda

    modelos = dict(m.split("=", 1) for m in args.model)
    r = avalia_onda(modelos, args.out, args.egfx, args.musicas, args.di or (), args.data,
                    args.por_pedal, args.workers)
    print(json.dumps({k: v for k, v in r.items() if k in ("egfxset", "musicas")}, indent=1))


def device_id(value):
    """Número ou nome do dispositivo; "12,10" separa entrada e saída."""
    ids = [int(v) if v.isdigit() else v for v in value.split(",")]
    return ids[0] if len(ids) == 1 else tuple(ids)


def use_utf8(stream):
    """Saída redirecionada no Windows usa cp1252, que não tem os caracteres das barras do match."""
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")


def main():
    use_utf8(sys.stdout)
    use_utf8(sys.stderr)
    parser = argparse.ArgumentParser(prog="timbrepro", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    render = commands.add_parser("render", help="aplica um preset a um arquivo de áudio")
    render.add_argument("--input", help="áudio de entrada; sem isto, usa um riff sintético")
    render.add_argument("--output", default="out.wav")
    render.add_argument("--preset", default=DEFAULT_PRESET)
    render.set_defaults(func=cmd_render)

    live = commands.add_parser("live", help="toca em tempo real pela interface de áudio")
    live.add_argument("--preset", default=DEFAULT_PRESET)
    live.add_argument("--block", type=int, default=BLOCK_SIZE, help="amostras por bloco")
    live.add_argument("--device", type=device_id,
                      help='número ou nome do dispositivo; "12,10" separa entrada e saída')
    live.add_argument("--bypass", action="store_true", help="passthrough, sem efeitos")
    live.add_argument("--samplerate", type=int, default=SAMPLE_RATE,
                      help="taxa do stream; 44100 para a WASAPI exclusiva de interfaces presas em 44,1 kHz")
    live.add_argument("--input-gain-db", type=float,
                      help="ganho na entrada, antes da cadeia; padrão: o do último calibrate")
    live.add_argument("--gate-db", type=float, default=None,
                      help="limiar do noise gate em dBFS, depois do ganho de entrada "
                           "(padrão: o ajustado pelo verifica, ou -50)")
    live.add_argument("--no-gate", action="store_true", help="desliga o noise gate")
    live.add_argument("--sem-nivelar", action="store_true",
                      help="não iguala o volume de saída entre presets (padrão: iguala a -18 dBFS)")
    live.add_argument("--grava", help="pasta onde salvar entrada.wav e saida.wav ao sair")
    live.add_argument("--junto", help="WAV de um trecho de música: contagem, o trecho no fone e gravação alinhada (com --grava)")
    live.add_argument("--latencia-ms", type=float,
                      help="latência de ida e volta descontada no --junto; padrão: a informada pelo driver")
    live.add_argument("--acomp-db", type=float, default=-6.0, help="volume do trecho no fone, em dB")
    live.set_defaults(func=cmd_live)

    painel = commands.add_parser("painel", help="painel no navegador: músicas, presets, live e música nova")
    painel.add_argument("--porta", type=int, default=8765)
    painel.add_argument("--sem-navegador", action="store_true", help="não abre o navegador sozinho")
    painel.set_defaults(func=cmd_painel)

    verif = commands.add_parser("verifica", help="confere a Blackbox antes de tocar: conexão, modo exclusivo, chiado, sinal e latência")
    verif.add_argument("--sem-bipe", action="store_true", help="não toca o bipe de teste no fone")
    verif.add_argument("--liberar", action="store_true", help="encerra lives esquecidos que seguram a interface")
    verif.add_argument("--json", action="store_true", help="um evento JSON por linha (o painel usa)")
    verif.set_defaults(func=cmd_verifica)

    calib = commands.add_parser("calibrate",
                                help="mede o nível da guitarra e sugere o ganho de entrada do live")
    calib.add_argument("--device", type=device_id,
                       help='número ou nome do dispositivo de entrada')
    calib.add_argument("--seconds", type=float, default=10)
    calib.add_argument("--no-save", action="store_true", help="só mostra, sem gravar o ganho")
    calib.set_defaults(func=cmd_calibrate)

    bench = commands.add_parser("bench", help="mede o tempo por bloco, sem precisar de áudio")
    bench.add_argument("--preset", default=DEFAULT_PRESET)
    bench.add_argument("--block", type=int, default=BLOCK_SIZE, help="amostras por bloco")
    bench.set_defaults(func=cmd_bench)

    prep = commands.add_parser("prepare", help="normaliza o DI de uma fonte e atualiza o manifesto")
    prep.add_argument("--source", required=True, choices=("guitar-techs", "idmt", "egdb"))
    prep.add_argument("--raw", required=True, help="pasta com a fonte baixada e extraída")
    prep.add_argument("--di-dir", default="data/di")
    prep.add_argument("--manifest", default="data/manifest.csv")
    prep.add_argument("--workers", type=int, default=4)
    prep.set_defaults(func=cmd_prepare)

    split = commands.add_parser("split", help="divide o manifesto em train, val, test_in e test_out")
    split.add_argument("--manifest", default="data/manifest.csv")
    split.add_argument("--seed", type=int, default=0)
    split.set_defaults(func=cmd_split)

    dataset = commands.add_parser("dataset", help="gera o dataset de treino (mel + parâmetros)")
    dataset.add_argument("--manifest",
                         help="gera uma pasta por partição a partir do manifesto (rode split antes)")
    dataset.add_argument("--di-root", default="data/di", help="DI preparado, com --manifest")
    dataset.add_argument("--eval-count", type=int, default=2000,
                         help="exemplos de val, test_in e test_out, com --manifest")
    dataset.add_argument("--musical-share", type=float, default=0.5,
                         help="fração do treino sorteada de música e licks, com --manifest")
    dataset.add_argument("--di-dir", help="pasta com DI (wav/flac); sem isto, usa um riff sintético")
    dataset.add_argument("--out", default="data/dataset")
    dataset.add_argument("--count", type=int, default=20000,
                         help="exemplos (com --manifest, só os de treino)")
    dataset.add_argument("--workers", type=int, default=4)
    dataset.add_argument("--seed", type=int, default=0)
    dataset.add_argument("--shard-size", type=int, default=1000,
                         help="exemplos por shard; o treino precisa de ao menos 3 shards")
    dataset.add_argument("--overwrite", action="store_true",
                         help="apaga shards e stats existentes na pasta de saída")
    dataset.add_argument("--save-audio", type=int, default=0, metavar="N",
                         help="grava os N primeiros exemplos em wav, para ouvir")
    dataset.add_argument("--ambience", type=float, default=0.0, metavar="P",
                         help="probabilidade de somar uma sala curta ao treino, com --manifest")
    dataset.add_argument("--lowcut", type=float, default=0.0, metavar="P",
                         help="probabilidade de cortar graves como o Demucs, com --manifest")
    dataset.add_argument("--noise", type=float, default=0.0, metavar="P",
                         help="probabilidade de somar ruído fraco (resíduo da mix), com --manifest")
    dataset.add_argument("--cab", type=float, default=0.0, metavar="P",
                         help="probabilidade de passar por uma caixa de amp aproximada")
    dataset.add_argument("--comp", type=float, default=0.0, metavar="P",
                         help="probabilidade de comprimir (sustain de mixagem)")
    dataset.add_argument("--drums", type=float, default=0.0, metavar="P",
                         help="probabilidade de somar bateria fantasma fraca (vazamento do Demucs)")
    dataset.set_defaults(func=cmd_dataset)

    latency = commands.add_parser("latency", help="mede a latência de ida e volta com um cabo de loopback")
    latency.add_argument("--block", type=int, default=BLOCK_SIZE, help="amostras por bloco")
    latency.add_argument("--device", type=device_id,
                         help='número ou nome do dispositivo; "12,10" separa entrada e saída')
    latency.add_argument("--repeats", type=int, default=5)
    latency.add_argument("--samplerate", type=int, default=SAMPLE_RATE)
    latency.set_defaults(func=cmd_latency)

    train = commands.add_parser("train", help="treina a rede e mede o MAE contra as linhas de base")
    train.add_argument("--data", default="data/dataset")
    train.add_argument("--out", default="checkpoints")
    train.add_argument("--arch", choices=("cnn", "resnet"), default="cnn")
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--batch", type=int, default=64)
    train.add_argument("--lr", type=float, default=1e-3)
    train.add_argument("--loader-workers", type=int, default=0,
                       help="processos que preparam os lotes; com GPU, experimente 2 a 4")
    train.set_defaults(func=cmd_train)

    match = commands.add_parser("match", help="prevê o preset de uma música e grava em JSON")
    match.add_argument("input", help="música (wav/flac/mp3)")
    match.add_argument("--output", help="preset de saída; padrão presets/<nome da música>.json")
    match.add_argument("--model", default="checkpoints/cnn.pt")
    match.add_argument("--no-separate", action="store_true",
                       help="usa o áudio como está, sem isolar a guitarra com o Demucs")
    match.add_argument("--live", action="store_true", help="toca ao vivo com o preset gravado")
    match.add_argument("--block", type=int, default=BLOCK_SIZE, help="amostras por bloco")
    match.add_argument("--device", type=device_id,
                       help='número ou nome do dispositivo; "12,10" separa entrada e saída')
    match.add_argument("--drive-level", type=float, default=0.5,
                       help="volume do overdrive no preset (o modelo não prevê o volume)")
    match.add_argument("--input-gain-db", type=float,
                       help="com --live: ganho na entrada; padrão: o do último calibrate")
    match.set_defaults(func=cmd_match)

    evaluate = commands.add_parser("evaluate", help="compara o som do preset previsto com as linhas de base")
    evaluate.add_argument("--model", default="checkpoints/cnn.pt")
    evaluate.add_argument("--data", default="data/dataset")
    evaluate.add_argument("--di-dir", help="pasta com DI; sem isto, usa um riff sintético")
    evaluate.add_argument("--n", type=int, default=200, help="exemplos do teste")
    evaluate.set_defaults(func=cmd_evaluate)

    real = commands.add_parser("validate-real",
                               help="validação externa: limpo × pedais reais do EGFxSet")
    real.add_argument("--egfx", default="data/raw/egfxset", help="pasta do EGFxSet extraído")
    real.add_argument("--model", default="checkpoints/cnn.pt")
    real.add_argument("--limit", type=int, help="usa só as N primeiras notas de cada pedal")
    real.add_argument("--out", help="grava o resultado em JSON")
    real.set_defaults(func=cmd_validate_real)

    cp3 = commands.add_parser("avalia-cp3",
                              help="junta erro, EGFxSet, músicas e escuta em results/cp3.json")
    cp3.add_argument("--model", default="checkpoints/cnn.pt")
    cp3.add_argument("--model-cp2", help="checkpoint do Checkpoint 2, para comparar")
    cp3.add_argument("--mae", default="checkpoints/cnn_mae.json")
    cp3.add_argument("--egfx", default="data/raw/egfxset")
    cp3.add_argument("--limit", type=int, help="só as N primeiras notas de cada pedal")
    cp3.add_argument("--musicas", help="pasta com as músicas reais")
    cp3.add_argument("--no-separate", action="store_true", help="músicas já são a guitarra isolada")
    cp3.add_argument("--di-escuta", help="DI tocado com cada preset para o teste de escuta")
    cp3.add_argument("--data", help="dataset, para o preset médio no teste de escuta")
    cp3.add_argument("--out", default="results/cp3.json")
    cp3.set_defaults(func=cmd_avalia_cp3)

    onda = commands.add_parser("avalia-onda",
                               help="toca o preset previsto e compara o som com o original")
    onda.add_argument("--model", action="append", required=True, help="nome=checkpoint (repetível)")
    onda.add_argument("--egfx", help="pasta do EGFxSet extraído")
    onda.add_argument("--por-pedal", type=int, default=60, help="notas sorteadas por pedal")
    onda.add_argument("--musicas", help="pasta com as músicas (stems do Demucs em data/separado)")
    onda.add_argument("--di", action="append", help="DI tocado com o preset de cada música (repetível)")
    onda.add_argument("--data", help="dataset, para a linha de base do preset médio")
    onda.add_argument("--workers", type=int, default=8)
    onda.add_argument("--out", default="results/cp3_onda.json")
    onda.set_defaults(func=cmd_avalia_onda)

    args = parser.parse_args()
    modo = os.environ.get("TIMBREPRO_WASAPI")
    if modo in ("1", "exclusivo"):
        # Interface sem driver ASIO. "1": WASAPI compartilhado com conversão de taxa do Windows
        # (abre a 48 kHz com a saída presa em 44,1 kHz). "exclusivo": WASAPI exclusivo, sem o
        # mixer do Windows e com menos atraso, mas na taxa do dispositivo (--samplerate 44100).
        import sounddevice as sd

        sd.default.extra_settings = (sd.WasapiSettings(exclusive=True) if modo == "exclusivo"
                                     else sd.WasapiSettings(auto_convert=True))
    args.func(args)


if __name__ == "__main__":
    main()
