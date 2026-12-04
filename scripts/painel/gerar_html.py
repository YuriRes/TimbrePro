"""Gera data/resultados/painel/index.html (local) e artifact.html (para publicar).

Uso: python scripts/painel/gerar_html.py data/resultados
"""
import json
import sys
from pathlib import Path

res = Path(sys.argv[1])
painel = res / "painel"


def le(p):
    return json.loads(p.read_text(encoding="utf-8"))


cnn = le(res / "cnn_mae.json")
dados = {
    "exemplos": le(res / "analise" / "audio" / "exemplos.json"),
    "musicas": le(res / "musica" / "resultado.json"),
    "egfx": le(res / "egfx_cnn.json"),
    "som": le(res / "avaliacao_cnn.json"),
    "mae": {t: {k: sum(v.values()) / len(v) for k, v in cnn[t].items()} for t in ("test_in", "test_out")},
}

HTML = r"""<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TimbrePro · Resultados parciais</title>
<style>
  /* pedaleira: fundo neutro levemente quente, pedais escuros como gabinetes de metal, azul como LED */
  :root { --bg:#f6f5f1; --card:#ffffff; --ink:#1f1e1c; --muted:#6b6a65; --line:#e2e0d8; --head:#faf9f6;
          --azul:#185FA5; --azul2:#378ADD; --trilho:#ecebe5; }
  @media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --bg:#171715; --card:#22211e; --ink:#ecebe5;
          --muted:#a3a198; --line:#3a3934; --head:#2a2925; --azul:#7fb6f0; --azul2:#5a9ee6; --trilho:#34332e; color-scheme:dark; } }
  :root[data-theme="dark"] { --bg:#171715; --card:#22211e; --ink:#ecebe5; --muted:#a3a198; --line:#3a3934; --head:#2a2925;
          --azul:#7fb6f0; --azul2:#5a9ee6; --trilho:#34332e; color-scheme:dark; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--ink); font:16px/1.5 system-ui, "Segoe UI", sans-serif; }
  main { max-width:1180px; margin:0 auto; padding-block:32px 64px; padding-left:max(16px, env(safe-area-inset-left, 0px)); padding-right:max(16px, env(safe-area-inset-right, 0px)); }
  h1, h2 { text-wrap:balance; } h1 { font-size:30px; margin:0; font-weight:600; letter-spacing:-.01em; }
  h2 { font-size:21px; margin:44px 0 6px; font-weight:600; }
  .sub { color:var(--muted); margin:4px 0 0; }
  .lead { color:var(--muted); margin:0 0 16px; max-width:820px; }
  .kpis { display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin-top:24px; }
  .kpi { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px 18px; }
  .kpi b { display:block; font-size:30px; font-weight:600; color:var(--azul); line-height:1.15; }
  .kpi span { color:var(--muted); font-size:14px; }
  .abas { display:flex; gap:8px; flex-wrap:wrap; margin:6px 0 16px; }
  .abas button { font:inherit; font-size:14px; border:1px solid var(--line); background:var(--card); color:var(--ink);
                 border-radius:999px; padding:7px 14px; cursor:pointer; }
  .abas button[aria-selected="true"] { background:var(--azul); border-color:var(--azul); color:var(--card); }
  .abas button:focus-visible { outline:2px solid var(--azul); outline-offset:2px; }
  .versoes { display:grid; grid-template-columns:repeat(4,1fr); gap:12px; }
  .versao { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:12px; }
  .versao.cnn { border-color:var(--azul2); box-shadow:0 0 0 1px var(--azul2) inset; }
  .versao h3 { margin:0; font-size:15px; font-weight:600; }
  .versao p { margin:2px 0 8px; font-size:13px; color:var(--muted); min-height:20px; }
  .versao img { width:100%; height:92px; object-fit:fill; border-radius:6px; display:block; }
  .versao audio { width:100%; margin-top:8px; height:36px; }
  .pedais { display:grid; grid-template-columns:3fr 3fr 3fr 2fr; gap:12px; margin-top:14px; }
  .pedal { background:#2b2a27; color:#f2f0ea; border-radius:14px; padding:12px 12px 10px; }
  .pedal h4 { margin:0 0 6px; font-size:13px; font-weight:600; letter-spacing:.06em; text-transform:uppercase; color:#d9d6cc; }
  .kpis > *, .versoes > *, .pedais > * { min-width:0; }
  .knobs { display:flex; justify-content:space-around; gap:4px; }
  .knob { text-align:center; flex:1 1 0; min-width:0; }
  .knob svg { width:100%; max-width:78px; height:auto; aspect-ratio:78/72; display:block; margin:0 auto; }
  .knob .nome { font-size:12.5px; color:#e8e5dc; }
  .knob .vals { font-size:12px; color:#b8b5ab; font-variant-numeric:tabular-nums; }
  .knob .vals em { color:#7fb6f0; font-style:normal; display:block; }
  .legenda { display:flex; gap:18px; font-size:13px; color:var(--muted); margin-top:10px; align-items:center; }
  .legenda i { display:inline-block; width:14px; height:4px; border-radius:2px; margin-right:6px; vertical-align:middle; }
  table { width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--line); border-radius:12px; overflow:hidden; font-size:15px; }
  th, td { padding:9px 12px; text-align:left; border-bottom:1px solid var(--line); }
  th { font-size:13px; color:var(--muted); font-weight:600; background:var(--head); }
  .rolagem { overflow-x:auto; }
  td.num { font-variant-numeric:tabular-nums; white-space:nowrap; }
  .barra { position:relative; height:10px; background:var(--trilho); border-radius:5px; min-width:90px; }
  .barra > div { position:absolute; inset:0 auto 0 0; border-radius:5px; }
  .tipo { font-size:12px; color:var(--muted); }
  .graficos { display:grid; grid-template-columns:1fr; gap:14px; }
  .graficos img { width:100%; background:#fff; border:1px solid var(--line); border-radius:12px; padding:10px; }
  .drives { display:grid; gap:8px; background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px 16px; }
  .drive { display:grid; grid-template-columns:minmax(0, 220px) minmax(0, 1fr); gap:12px; align-items:center; }
  .drive .rot { font-size:14px; } .drive .rot span { display:block; font-size:12px; color:var(--muted); }
  .drive .linhas { display:grid; gap:4px; }
  .drive .linha { display:grid; grid-template-columns:62px minmax(0, 1fr) 40px; gap:8px; align-items:center; font-size:12px; color:var(--muted); }
  .drive .linha b { font-weight:600; color:var(--ink); font-variant-numeric:tabular-nums; text-align:right; }
  .nota { font-size:13px; color:var(--muted); margin:10px 0 0; max-width:820px; }
  footer { margin-top:40px; color:var(--muted); font-size:13px; }
  @media (max-width:900px) { .kpis,.versoes { grid-template-columns:repeat(2,1fr); } .pedais { grid-template-columns:1fr 1fr; } }
  @media (max-width:560px) { .kpis,.versoes,.pedais { grid-template-columns:1fr; } }
</style>
</head>
<body>
<main>
  <h1>TimbrePro · Resultados parciais</h1>
  <p class="sub">Checkpoint 2 · uma CNN que ouve 3 s de guitarra e estima os 11 parâmetros da pedaleira (overdrive, EQ, delay e reverb)</p>

  <div class="kpis" id="kpis"></div>

  <h2>Ouça: guitarra que a rede nunca viu</h2>
  <p class="lead">Trechos da Career SG, ausente do treino. A referência foi gerada com parâmetros sorteados; a rede ouve só a
    referência e estima os parâmetros. Compare com o preset médio, que é o que um modelo que não ouve nada acertaria.</p>
  <div class="abas" id="abas" role="tablist"></div>
  <div class="versoes" id="versoes"></div>
  <div class="pedais" id="pedais"></div>
  <div class="legenda"><span><i style="background:#7fb6f0"></i>previsto pela CNN</span>
    <span><i style="background:#f2f0ea"></i>valor real</span></div>

  <h2>Pedais de verdade (EGFxSet)</h2>
  <p class="lead">690 notas de Stratocaster gravadas limpas e passadas por pedais reais. Para cada nota, a rede estima o preset
    da versão limpa e da versão com pedal: o parâmetro do efeito deveria subir.</p>
  <div class="rolagem"><table id="egfx"></table></div>

  <h2>Músicas reais</h2>
  <p class="lead">Cinco gravações reais. O Demucs separa a guitarra, a rede analisa as 8 janelas de 3 s em que ela está mais
    forte e a mediana vira o preset. Aqui não há gabarito: o teste é se a resposta faz sentido para o timbre de cada música.</p>
  <div class="drives" id="drives"></div>
  <div class="abas" id="abas-musica" role="tablist" style="margin-top:16px"></div>
  <div class="versoes" id="versoes-musica"></div>
  <div class="pedais" id="pedais-musica"></div>
  <div class="legenda"><span><i style="background:#7fb6f0"></i>previsto pela CNN</span>
    <span><i style="background:#85B7EB;opacity:.55"></i>previsto pela ResNet-18 (valor abaixo)</span></div>
  <p class="nota">O nível de distorção segue o timbre das gravações nos extremos (Meu Erro limpo, Paranoid pesado), e só Do I Wanna
    Know? recebe reverb destacado. Em todas, a rede prevê delay e reverb maiores do que existem e quase nenhum grave: ela lê a
    ambiência da gravação e os artefatos da separação como efeitos da pedaleira, e o Demucs retira os graves da guitarra.</p>

  <h2>Erro por parâmetro</h2>
  <p class="lead">Erro médio absoluto (parâmetros de 0 a 1) e valor real × previsto em quatro parâmetros. O volume do overdrive
    quase some do som porque cada exemplo tem o pico normalizado, e por isso a rede não consegue estimá-lo.</p>
  <div class="graficos"><img src="img/grafico_mae.png" alt="Erro por parâmetro"><img src="img/grafico_dispersao.png" alt="Real × previsto"></div>

  <footer>Dados: Guitar-TECHS e IDMT-SMT-Guitar (DI), EGFxSet (pedais); demonstrações com o DI da Sire T7 do Guitar-TECHS (CC BY 4.0). Treino: 16.000 exemplos, RTX 4060. Distância entre sons:
    L1 entre espectrogramas mel, em dB.</footer>
</main>
<script>
const D = __DADOS__;
const f = (v, n = 2) => v.toFixed(n).replace(".", ",");
const PEDAIS = [
  ["Overdrive", [["drive_gain", "Ganho"], ["drive_tone", "Tom"], ["drive_level", "Volume"]]],
  ["Equalizador", [["eq_low", "Graves"], ["eq_mid", "Médios"], ["eq_high", "Agudos"]]],
  ["Delay", [["delay_time", "Tempo"], ["delay_feedback", "Repetições"], ["delay_mix", "Mix"]]],
  ["Reverb", [["reverb_size", "Tamanho"], ["reverb_mix", "Mix"]]],
];

// ---- números de destaque ----
const mIn = D.mae.test_in, som = D.som;
const dist = ["BluesDriver", "TubeScreamer", "RAT"].map(p => D.egfx[p].fracao_subiu);
const dly = ["Digital Delay", "TapeEcho", "Sweep Echo"].map(p => D.egfx[p].fracao_subiu);
const pct = v => Math.round(v * 100) + "%";
document.getElementById("kpis").innerHTML = [
  [`−${Math.round(100 * (1 - mIn.modelo / mIn.media))}%`, `erro nos parâmetros: ${f(mIn.modelo, 3)} contra ${f(mIn.media, 3)} do preset médio`],
  [`${Math.round(100 * (1 - som.previsto.mel_l1 / som.media.mel_l1))}%`, `mais perto no som: ${f(som.previsto.mel_l1)} contra ${f(som.media.mel_l1)} dB`],
  [pct(Math.min(...dist)), "das notas: distorção real reconhecida (3 pedais)"],
  [`${pct(Math.min(...dly))}–${pct(Math.max(...dly))}`, "das notas: delay real reconhecido (3 pedais)"],
].map(([b, s]) => `<div class="kpi"><b>${b}</b><span>${s}</span></div>`).join("");

// ---- botão de pedal: arco de 270°, azul até o previsto, traço claro no real ----
function ponto(cx, cy, r, v) {
  const a = (135 + 270 * v) * Math.PI / 180;
  return [cx + r * Math.cos(a), cy + r * Math.sin(a)];
}
function arco(v0, v1, r) {
  const [x0, y0] = ponto(39, 38, r, v0), [x1, y1] = ponto(39, 38, r, v1);
  const grande = (v1 - v0) * 270 > 180 ? 1 : 0;
  return `M${x0.toFixed(2)} ${y0.toFixed(2)} A${r} ${r} 0 ${grande} 1 ${x1.toFixed(2)} ${y1.toFixed(2)}`;
}
function knob(real, prev) {
  const [ra, rb] = real === null ? [[0, 0], [0, 0]] : [ponto(39, 38, 22, real), ponto(39, 38, 33, real)];
  const [pa, pb] = [ponto(39, 38, 0, prev), ponto(39, 38, 17, prev)];
  return `<svg viewBox="0 0 78 72" aria-hidden="true">
    <path d="${arco(0, 1, 28)}" stroke="#4a4844" stroke-width="6" fill="none" stroke-linecap="round"/>
    ${prev > 0.002 ? `<path d="${arco(0, Math.min(prev, 0.999), 28)}" stroke="#7fb6f0" stroke-width="6" fill="none" stroke-linecap="round"/>` : ""}
    <circle cx="39" cy="38" r="18" fill="#1b1a18" stroke="#5a5852"/>
    <line x1="${pa[0]}" y1="${pa[1]}" x2="${pb[0]}" y2="${pb[1]}" stroke="#7fb6f0" stroke-width="2.5" stroke-linecap="round"/>
    ${real === null ? "" : `<line x1="${ra[0]}" y1="${ra[1]}" x2="${rb[0]}" y2="${rb[1]}" stroke="#f2f0ea" stroke-width="2.5" stroke-linecap="round"/>`}
  </svg>`;
}

// ---- exemplos ----
const VERSOES = [["0_di_limpo", "DI limpo", "guitarra sem efeitos"], ["1_referencia", "Referência", "preset sorteado"],
                 ["2_cnn", "Preset da CNN", ""], ["3_preset_medio", "Preset médio", ""]];
function mostra(i) {
  const e = D.exemplos[i], n = e.exemplo;
  document.querySelectorAll("#abas button").forEach((b, k) => b.setAttribute("aria-selected", k === i));
  document.getElementById("versoes").innerHTML = VERSOES.map(([s, t, d]) => {
    const det = s === "2_cnn" ? `${f(e.mel_l1_cnn, 1)} dB da referência` : s === "3_preset_medio" ? `${f(e.mel_l1_media, 1)} dB da referência` : d;
    return `<div class="versao ${s === "2_cnn" ? "cnn" : ""}"><h3>${t}</h3><p>${det}</p>
      <img src="img/exemplo${n}_${s}.png" alt="Espectrograma: ${t}"><audio controls preload="none" src="audio/exemplo${n}_${s}.wav"></audio></div>`;
  }).join("");
  document.getElementById("pedais").innerHTML = PEDAIS.map(([nome, ks]) => `<div class="pedal"><h4>${nome}</h4><div class="knobs">${
    ks.map(([k, rot]) => `<div class="knob">${knob(e.real[k], e.cnn[k])}<div class="nome">${rot}</div>
      <div class="vals">real ${f(e.real[k])}<em>CNN ${f(e.cnn[k])}</em></div></div>`).join("")}</div></div>`).join("");
  document.querySelectorAll("audio").forEach(a => a.addEventListener("play", () =>
    document.querySelectorAll("audio").forEach(o => { if (o !== a) o.pause(); })));
}
document.getElementById("abas").innerHTML = D.exemplos.map((e, i) => {
  const peca = e.origem.split("_").slice(3, 5).join(" ").replace(/\d+BPM.*/, "");
  return `<button role="tab" onclick="mostra(${i})">Exemplo ${e.exemplo} · ${peca}</button>`;
}).join("");
mostra(0);

// ---- músicas reais ----
const LOCAL = __LOCAL__;
const MUS = {
  meu_erro: ["Meu Erro", "Os Paralamas do Sucesso", "limpo e brilhante"],
  back_in_black: ["Back in Black", "AC/DC", "crunch de amplificador, duas guitarras"],
  pride_and_joy: ["Pride and Joy", "Stevie Ray Vaughan", "crunch de blues"],
  do_i_wanna_know: ["Do I Wanna Know?", "Arctic Monkeys", "fuzz grave, gravação espaçosa"],
  paranoid: ["Paranoid", "Black Sabbath", "distorção pesada"],
};
const ordem = Object.keys(MUS).filter(k => D.musicas[k]).sort((a, b) =>
  D.musicas[a].cnn.preset.drive_gain - D.musicas[b].cnn.preset.drive_gain);
const linhaDrive = (rot, v, cor) => `<div class="linha">${rot}<div class="barra"><div style="width:${100 * v}%;background:${cor}"></div></div><b>${f(v)}</b></div>`;
document.getElementById("drives").innerHTML = `<div class="tipo">Ganho do overdrive previsto (drive_gain), da música mais limpa para a mais distorcida</div>` +
  ordem.map(k => `<div class="drive"><div class="rot">${MUS[k][0]}<span>${MUS[k][1]} · ${MUS[k][2]}</span></div><div class="linhas">
    ${linhaDrive("CNN", D.musicas[k].cnn.preset.drive_gain, "#185FA5")}${linhaDrive("ResNet", D.musicas[k].resnet.preset.drive_gain, "#85B7EB")}</div></div>`).join("");
function mostraMusica(i) {
  const k = ordem[i], m = D.musicas[k], cnn = m.cnn.preset, res = m.resnet.preset;
  document.querySelectorAll("#abas-musica button").forEach((b, j) => b.setAttribute("aria-selected", j === i));
  const cartoes = [];
  if (LOCAL) cartoes.push(["Guitarra da gravação", "separada pelo Demucs, 8 janelas", `audio/musica_local/${k}_guitarra_janelas.wav`, ""]);
  cartoes.push(["Sire T7 sem efeito", "DI limpo, guitarra fora do treino", "audio/musica/demo_di_limpo.wav", ""],
               ["Sire T7 com o preset", `previsto para ${MUS[k][0]}`, `audio/musica/demo_preset_${k}.wav`, "cnn"],
               ["Sire T7, preset médio", "o que a rede diria sem ouvir", "audio/musica/demo_preset_medio.wav", ""]);
  if (!LOCAL) cartoes.unshift(["Guitarra da gravação", "só na versão local do painel, por direitos autorais", "", ""]);
  document.getElementById("versoes-musica").innerHTML = cartoes.map(([t, d, src, cls]) =>
    `<div class="versao ${cls}"><h3>${t}</h3><p>${d}</p>${src ? `<audio controls preload="none" src="${src}"></audio>` : ""}</div>`).join("");
  document.getElementById("pedais-musica").innerHTML = PEDAIS.map(([nome, ks]) => `<div class="pedal"><h4>${nome}</h4><div class="knobs">${
    ks.map(([p, rot]) => `<div class="knob">${knob(null, cnn[p])}<div class="nome">${rot}</div>
      <div class="vals">CNN ${f(cnn[p])}<em style="color:#85B7EB">ResNet ${f(res[p])}</em></div></div>`).join("")}</div></div>`).join("");
  document.querySelectorAll("audio").forEach(a => a.addEventListener("play", () =>
    document.querySelectorAll("audio").forEach(o => { if (o !== a) o.pause(); })));
}
document.getElementById("abas-musica").innerHTML = ordem.map((k, i) =>
  `<button role="tab" onclick="mostraMusica(${i})">${MUS[k][0]}</button>`).join("");
mostraMusica(0);

// ---- pedais reais ----
const COR = { "distorção": "#185FA5", "delay": "#378ADD", "reverb": "#85B7EB" };
document.getElementById("egfx").innerHTML = `<tr><th>Pedal</th><th>Parâmetro esperado</th><th>Notas em que subiu</th>
  <th></th><th>Mediana: limpo → pedal</th></tr>` + Object.entries(D.egfx).map(([p, r]) => `<tr>
  <td>${p}<div class="tipo">${r.tipo}</div></td><td>${r.parametro}</td><td class="num">${pct(r.fracao_subiu)}</td>
  <td><div class="barra"><div style="width:${100 * r.fracao_subiu}%;background:${COR[r.tipo]}"></div></div></td>
  <td class="num">${f(r.mediana_limpo)} → <b>${f(r.mediana_pedal)}</b></td></tr>`).join("");
</script>
</body>
</html>
"""

base = HTML.replace("__DADOS__", json.dumps(dados, ensure_ascii=False))
(painel / "index.html").write_text(base.replace("__LOCAL__", "true"), encoding="utf-8")
pagina = base.replace("__LOCAL__", "false")  # versão publicada: sem trechos das gravações
corpo = pagina.split("<body>", 1)[1].split("</body>", 1)[0]
estilo = pagina[pagina.index("<style>"):pagina.index("</style>") + len("</style>")]
fragmento = ("<title>TimbrePro · Resultados parciais</title>" + chr(10)
             + '<meta name="claude:viewport-fit-sides" content="cover">' + chr(10) + estilo + corpo)
(painel / "artifact.html").write_text(fragmento, encoding="utf-8")
print("ok", painel / "index.html")
