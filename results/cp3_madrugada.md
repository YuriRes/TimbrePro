# CP3: comparação das variantes (madrugada de 03/12/2026)

Fontes: `results/cp3_comparacao.json` (código da branch `cp3-var3-matcheq`) e
`results/cp3_comparacao_var1.json` (código da branch `cp3-var1-amp`, em `../TimbrePro-var1`).
Todos são CNN, exceto as linhas "ResNet".

| Modelo | MAE 8 (test_out) | Acerto delay_on / reverb_on | EGFx onda (média) | Distorção / delay / reverb | Músicas LTAS | Reverb no EGFx (pior pedal) | delay_on BiB / Paranoid | reverb_on BiB / Paranoid |
|---|---|---|---|---|---|---|---|---|
| CP2 | 0,144 | – | 3,64 | 6,86 / 1,93 / 2,14 | 7,65 | 0,59 | – | – |
| ResNet CP2 | 0,141 | – | 3,92 | 7,37 / 1,94 / 2,45 | 6,43 | 0,90 | – | – |
| Plano B | 0,147 | 77,5% / 90,7% | 4,06 | 7,92 / 2,10 / 2,17 | 7,90 | 0,87 | 0,97 / 0,98 | 0,73 / 0,96 |
| CP3 | 0,149 | 77,4% / 91,0% | 3,99 | 8,08 / 1,69 / 2,21 | 9,05 | 0,99 | 0,98 / 0,95 | 0,86 / 0,93 |
| ResNet CP3 | 0,169 | 70,1% / 89,3% | 4,18 | 8,42 / 1,75 / 2,36 | 8,30 | 1,00 | 0,99 / 0,97 | **0,35 / 0,55** |
| Var. 2 (caixa, compressão, bateria no treino) | 0,154 | 77,2% / 90,4% | 4,06 | 7,78 / 1,99 / 2,41 | **6,41** | 0,97 | 0,98 / 0,97 | 0,74 / 0,88 |
| Var. 1 (amp genérico na cadeia) | 0,174* | 76,7% / 89,8% | **3,33** | **6,39 / 1,37** / 2,22 | 6,73 | 0,91 | 0,93 / 0,98 | 1,00 / 0,96 |
| Linha de base: seco | – | – | 5,04 | 12,15 / 0,81 / 2,15 | 9,51 | – | – | – |
| Linha de base: preset médio | – | – | 5,10 | 11,63 / 1,39 / 2,29 | 9,33 | – | – | – |

\* A var. 1 tem um dataset próprio, com 3 parâmetros a mais, então o MAE não é comparável 1:1.
Nos 3 parâmetros novos: amp_gain 0,166, amp_mid 0,125 e amp_cab 0,154.

Como ler: as distâncias de onda e de LTAS estão em dB (menor é melhor). "Reverb no EGFx" é a
fração de notas em que o reverb_mix sobe com o pedal (o pior dos 3 reverbs). As chaves são a
probabilidade de "ligado" nas músicas, e Back in Black e Paranoid quase não têm delay.

## Conclusões

- **Var. 1 (amp na cadeia)** é a melhor no som de verdade: a distância no EGFxSet cai de
  3,99 (CP3) para 3,33, abaixo até do CP2 (3,64), e é a melhor nos pedais de distorção e de
  delay. Nas músicas fica perto da melhor (6,73).
- **Var. 2** é a melhor nas músicas (6,41), empatada com a ResNet do CP2.
- **ResNet do CP3** é a única que começa a desligar o reverb onde ele não está:
  Back in Black 0,35, Paranoid 0,55.
- **O delay_on continua ligado em tudo.** Diagnóstico: guitarra sintética sem delay passa de
  0,38 para 0,89–0,92 quando é misturada com o acompanhamento de Back in Black ou Paranoid e
  separada de novo pelo Demucs, enquanto o reverb_on fica em 0,00. O que engana a chave do delay
  é o vazamento rítmico da mixagem no stem; a caixa e a compressão simuladas não bastam.
  Próximo passo: treinar com trechos misturados a um acompanhamento sintético e passados pelo
  Demucs de verdade.
- **Var. 3 (match EQ)**, como métrica, favorece o "seco" (2,34), porque a curva sai do próprio
  DI seco. Ela não serve para ranquear os presets e fica só como registro.
- **drive_level**: travar o do CP2 em 0,5 piora as distorções em ~1 dB. O corte em ±1 da cadeia
  antiga transformava o volume em timbre. A var. 1 troca esse corte por um limitador suave.

## Variante 4: separação de verdade no treino (03/12/2026, tarde)

Branch `cp3-var4-separado` (clone `TimbrePro-var1`), a partir da var. 1. Em 60% dos trechos do
treino, a guitarra é misturada com um acompanhamento sintético (bateria, baixo e às vezes
teclado, de `timbrepro/acomp.py`) e passa pelo htdemucs_6s na GPU antes do mel. As 5 músicas
ficam só na avaliação. Resultados em `results/cp3_comparacao_var4.json`.

| Modelo | MAE 8 (test_out) | Acerto delay_on / reverb_on | EGFx onda (média) | Distorção / delay / reverb | Músicas LTAS | Reverb no EGFx (pior pedal) | delay_on BiB / Paranoid | reverb_on BiB / Paranoid |
|---|---|---|---|---|---|---|---|---|
| Var. 1 (amp) | 0,174 | 76,7% / 89,8% | 3,33 | 6,39 / 1,37 / 2,22 | 6,73 | 0,91 | 0,93 / 0,98 | 1,00 / 0,96 |
| **Var. 4 (amp + separação real)** | 0,184 | 75,4% / 88,1% | 3,65 | 7,38 / **1,27** / 2,30 | **5,92** | 0,97 | **0,66 / 0,86** | 0,99 / 0,89 |

Teste de vazamento: guitarra sintética **sem delay** misturada e separada pelo htdemucs_6s.

| Mistura | delay_on var. 1 | delay_on var. 4 |
|---|---|---|
| Guitarra sozinha | 0,36 | 0,16 |
| + acompanhamento sintético (2 sorteios) | 0,73 / 0,68 | **0,12 / 0,14** |
| + acompanhamento real de Back in Black | 0,93 | **0,23** |
| + acompanhamento real de Paranoid | 0,90 | **0,31** |

Separadores (modelo cp3b): htdemucs_ft e htdemucs (stem "other") não ajudam; o delay_on nas
músicas fica em 0,74–0,99, contra 0,82–1,00 do htdemucs_6s.

Leitura: a var. 4 resolve o vazamento, inclusive com o acompanhamento **real** das músicas, que
ela nunca viu (0,9 → 0,2–0,3). Nas músicas inteiras o delay_on cai (BiB 0,93 → 0,66), mas ainda
passa do limiar 0,5; o que sobra vem da própria gravação (sala, dobras, ecos de mixagem), e não
do separador. O custo é um erro maior no dataset sintético (MAE 0,184) e na distorção do EGFx.

## Guitarra real e latência (03/12/2026, noite)

Interface: M-Vave Blackbox, que o Windows vê como "USB-Audio", sem driver ASIO. A saída fica
presa em 44,1 kHz e a entrada em 48 kHz. Entrada 20 e saída 19 (WASAPI).

| Medida | Resultado |
|---|---|
| `calibrate` | RMS ativo −43,1 dBFS, pico −19,8 dBFS → ganho sugerido **+18,8 dB** |
| `live`, WASAPI compartilhada com conversão para 48 kHz, bloco 256, preset Paranoid (CP3) | 11 549 blocos (~62 s), **0 xruns**, pior bloco 5,18 ms (limite 5,33 ms); latência informada 50,8 ms; **estalos audíveis** |
| `live`, WASAPI exclusiva a 44,1 kHz, bloco 256, Paranoid | 6 387 blocos (~37 s), **0 xruns**, pior bloco 4,24 ms (limite 5,80 ms); latência informada 50,4 ms; sem estalos, mas com chiado |
| `latency`, WASAPI compartilhada a 48 kHz, bloco 256 | média **97,9 ms**, pior 99,8 ms (10 medições) |
| `latency`, WASAPI compartilhada a 48 kHz, bloco 128 | média **95,6 ms**, pior 97,6 ms |
| `latency`, **WASAPI exclusiva a 44,1 kHz**, bloco 256 | média **38,5 ms**, pior 39,7 ms |
| `latency`, WASAPI exclusiva a 44,1 kHz, bloco 128 | instável: média 261 ms, pior 812 ms |
| `bench`, bloco 128 (só a cadeia, sem áudio) | média 0,252 ms, p99 0,722 ms, pior 2,079 ms (limite 2,67 ms) |

Leitura: o processamento usa ~10% do tempo de cada bloco, e quase toda a latência vem do driver.
Na WASAPI compartilhada, o mixer e a conversão de taxa do Windows somam ~60 ms. No modo
exclusivo, na taxa nativa, a latência cai para menos da metade.

Testes de escuta ao vivo (WASAPI exclusiva):
- Bypass, com e sem o ganho de +18,8 dB: som ok.
- Paranoid (drive 0,80): chiado. O drive amplifica o ruído de fundo da entrada, como num pedal
  de distorção real. Próximo passo: noise gate na entrada.
- Meu Erro: o som "demora a sair". O preset do CP3 tem delay_mix 0,80, tempo de ~190 ms e
  feedback 0,61, então o direto cai para 20% e domina o eco. É o problema do delay_on sempre
  ligado em música real, agora audível. **Confirmado:** com o mesmo preset sem delay
  (`results/cp3/presets/teste/meu_erro_sem_delay.json`), a resposta ficou "bem melhor".
  Sem delay, porém, a música "perdeu a alma". Com uma terceira cópia, de mesmo tempo mas mix 0,25
  e feedback 0,30 (`meu_erro_delay_leve.json`), o som sai na hora e o eco continua lá.
- Conferência na cadeia (`Delay` em `timbrepro/effects.py`): a mistura é um crossfade linear,
  `(1 − mix)·seco + mix·eco`, e a rampa de parâmetros dura só um bloco (5,8 ms). Não é bug.
  Com um impulso, mix 0,80 e feedback 0,61 dão o direto a −14,0 dB e a 1ª repetição a −2,2 dB,
  191 ms depois: o eco chega **12 dB mais alto** que a nota, e o ouvido toma o eco como o ataque.
  Com mix 0,25 e feedback 0,30, o direto fica a −2,5 dB e o eco a −12,3 dB.
  Achado: o modelo acerta o tempo do delay e exagera no mix, o mesmo viés do delay_on.

### Pós-processamento do delay (não é melhora do modelo)

Os 5 presets do CP3 têm delay_mix entre 0,62 e 0,80 e feedback entre 0,43 e 0,62. Como não há
tempo de retreinar, `limita_delay` (em `timbrepro/saidas.py`) reescala só esses dois valores na
saída: mix × 0,35 e feedback × 0,5. O tempo do delay, a chave delay_on e os outros parâmetros
ficam como o modelo previu. Os presets novos estão em `results/cp3/presets/cp3_delay_limitado/`
(script `analise/scripts_cp3/limita_delay_presets.py`), e os originais continuam em
`results/cp3/presets/cp3/`.

| Música | delay_mix original → limitado | feedback original → limitado |
|---|---|---|
| Back in Black | 0,717 → 0,251 | 0,610 → 0,305 |
| Do I Wanna Know | 0,638 → 0,223 | 0,499 → 0,250 |
| Meu Erro | 0,799 → 0,280 | 0,611 → 0,306 |
| Paranoid | 0,619 → 0,217 | 0,425 → 0,212 |
| Pride and Joy | 0,675 → 0,236 | 0,624 → 0,312 |

É uma regra fixa, ajustada a partir de um teste de escuta numa música só (Meu Erro, mix 0,25 e
feedback 0,30, "ficou bom"). As métricas de onda e de LTAS das tabelas acima são do modelo sem esse
ajuste. A correção de verdade é retreinar o mix do delay junto com a separação real (var. 4).

### Ruído estranho a 44,1 kHz: bug no reverb (corrigido)

Depois do delay limitado, o resultado ficou "mais ou menos" e um ruído estranho continuou, pior que
chiado amplificado. A causa é um bug na cadeia que só aparece a 44,1 kHz, justamente a taxa da
WASAPI exclusiva. O último passa-tudo do reverb tem 236 amostras a 44,1 kHz (257 a 48 kHz), menos
que o bloco de 256. Com o bloco processado de uma vez, ele lia amostras que ainda ia escrever. Num
trecho de teste, os saltos na fronteira dos blocos eram 3,9× maiores que dentro deles (0,98× depois
da correção). O erro do reverb ficava entre −21 dB (reverb_mix 0,33) e −13 dB (0,70) em relação ao
sinal, um ruído na taxa dos blocos (~172 Hz) em toda cauda de reverb.

A correção divide o trecho quando ele é maior que o buffer (`_Allpass` e `_Comb` em
`timbrepro/effects.py`), com um teste que compara o processamento em blocos com o de amostra a
amostra. A 48 kHz nada muda, então o dataset, o treino e as métricas acima continuam valendo. Os
testes de escuta ao vivo em modo exclusivo, feitos antes dessa correção, têm de ser refeitos.

Também entraram no `live`: um noise gate antes do drive (`--gate-db`, padrão −50 dBFS depois do
ganho, `--no-gate` para desligar) e `--grava PASTA`, que salva a entrada crua e a saída. Com elas,
`analise/scripts_cp3/analisa_gravacao.py` confere NaN, corte em ±1 e saltos entre blocos, e refaz a
mesma cadeia offline: se o offline e o live forem iguais e só o live soar mal, o problema é o driver.

Trabalho futuro: calibrar o limiar do noise gate com uma gravação real e driver ASIO (ASIO4ALL ou
do fabricante), para tentar ficar abaixo dos 38,5 ms da WASAPI exclusiva.
