# TimbrePro: plano do dataset final (fontes, separação e organização)

> **Para agentes:** os passos usam checkbox (`- [ ]`). As decisões da seção 2 precisam de resposta do grupo antes das Tasks 1 e 2.

**Objetivo:** trocar o riff sintético por DI real de fontes públicas, com uma separação entre treino, validação e teste que meça generalização de verdade, e gerar o dataset do Checkpoint 2.

**O que muda em relação ao MVP:**
- O dataset passa a sair de um **manifesto**: cada arquivo DI tem origem, guitarra, guitarrista, licença e partição.
- A partição é decidida **por arquivo ou por música, antes de cortar as janelas**. Hoje é por shard, e os mesmos trechos limpos aparecem no treino e no teste.
- O **nível do DI é normalizado antes da cadeia**. Hoje o `drive_gain` soa diferente conforme o nível de gravação de cada fonte.
- Há **dois testes**: um com as mesmas guitarras do treino e outro com guitarras e guitarristas nunca vistos. Há também uma **validação externa com pedais reais**, usando o EGFxSet.

**Base:** os relatórios de pesquisa de 26/11/2026, que leram as páginas oficiais, os diretórios centrais dos ZIPs e os cabeçalhos WAV por *range request*. As fontes estão no fim.

---

## 1. As fontes

### 1.1 Resumo

| Fonte | DI elétrico útil | Guitarras e guitarristas | Conteúdo | Formato original | Licença dos dados | Acesso |
| --- | --- | --- | --- | --- | --- | --- |
| **Guitar-TECHS** | ≈301 min | 3 guitarristas, cada um com 1 guitarra: P1 Ibanez PF300 (ponte), P2 EVH Wolfgang (braço), P3 Sire T7 (meio) | Técnicas, notas, escalas e acordes (P1, P2); 12 trechos musicais (P3, 8 min) | 48 kHz/24 bit, mono ou dual-mono; Bendings e Vibrato do P1 a 44,1 kHz | **CC BY 4.0** | Aberto, 4,1 GB em 9 ZIPs |
| **GOAT** | ≈354 min | Strat 66%, Strandberg, Jazzmaster, Les Paul; nº de guitarristas não informado | Covers de músicas, partes de guitarra | 44,1 kHz/16 bit, mono | **CC BY-NC 4.0**, só pesquisa | **Pedido de acesso** no Zenodo 15690894 |
| **IDMT-SMT-Guitar** | ≈208 min (≈169 min musicais) | 7 guitarras no total; d2: Les Paul, Strat, Aristides; d4: Career SG e Ibanez 2820 | d1 notas e acordes; d2 licks; d3 peças; d4 64 peças × 2 andamentos | 44,1 kHz, 16/24 bit, mono | **CC BY-NC-ND 4.0** | Aberto, 1,3 GB |
| **EGDB** | 118 min | 1 guitarrista, Strat-type com captador **hexafônico somado** | Solos, arpejos, comping | 44,1 kHz/16 bit, mono | **Não encontrada** | Pasta pública no Google Drive |
| **EGFxSet** | 57,5 min (notas) | 1 guitarrista, Strat, 5 posições de captador | 138 notas × 5 captadores, limpas e com 12 pedais reais | 48 kHz/24 bit, mono, 5 s por arquivo | **CC BY 4.0** | Aberto, 5,8 GB (só 13 ZIPs) |

### 1.2 O que usar de cada uma

**Guitar-TECHS: base do treino, a fonte mais livre.**
- Usar só `*/audio/directinput/*.wav`. Descartar `micamp/`, `video/`, `__MACOSX/` e `.DS_Store`.
- P1 e P2 vão para o treino e a validação. **P3 vai inteiro para o `test_out`**: é a única guitarra tipo Telecaster e o único material musical da fonte.
- Os arquivos são longos (técnicas de 1,6 a 9 min; `allsinglenotes` com 552 s). Atribuir cada arquivo a uma partição primeiro e só depois cortar.
- Atenção: o nível é baixo (RMS de −27 a −44 dBFS nos trechos medidos) e há pausas longas entre notas. A normalização e o filtro de silêncio são obrigatórios.
- Estéreo é dual-mono: usar o canal 0, em vez da média, para não somar ruído à toa.

**GOAT: o maior volume musical, se o acesso sair.**
- Usar só `*_di.wav`. Descartar `_amp1` a `_amp5` (NAM com IR), `_gp.wav` e `_gp_di.wav` (sínteses do Guitar Pro).
- Unidade de vazamento: **a música**. Partes de guitarra da mesma música viram arquivos diferentes. Como os nomes de música foram removidos, o agrupamento depende do CSV do pacote. Se o CSV não tiver a música, agrupar pelo prefixo do item e conferir à mão.
- O `test_in` do GOAT segue o notebook dos autores: as músicas com 'Dani', 'Lithium' e 'Reptilia' no caminho. Assim os números ficam comparáveis.
- Atenção:
  - cerca de 2 s de silêncio digital no início;
  - picos até −0,9 dBFS;
  - alguns itens truncados (issue #1).
- A licença é não comercial e o acesso é só para pesquisa. Os shards derivados **não podem ser publicados** (ver 2.4).

**IDMT-SMT-Guitar: complemento musical e uma guitarra para o `test_out`.**
- Todo o material elétrico é DI. **Excluir `acoustic_mic` e `acoustic_pickup`** do d4.
- **d4, Career SG (63 min) → `test_out`.** A guitarra é diferente de tudo no treino. Vão as mesmas peças tocadas na Ibanez, mas a gravação é outra; o que nunca cruza partições é a gravação idêntica.
- **d4, Ibanez 2820 (66 min) → treino e validação, por peça.** Ambos os andamentos da mesma peça ficam na mesma partição.
- **Cortar o início de cada arquivo do d4:** 1 compasso de silêncio mais 2 de dead notes = 12 tempos = `12 × 60 / BPM` segundos, com o BPM tirado do nome. Conferir ouvindo 5 arquivos, porque há gêneros que podem não estar em 4/4.
- **d2, licks (38 min) → treino e validação, por lick.** O mesmo lick nas 3 guitarras fica na mesma partição. Descartar os 63 arquivos de inicialização (`*_fret_0-20`, `*_muted5`, `*_NH_*`, `*_G_V_bending`).
- **d1, notas de 2,5 s (16 min):** só entram se faltar variedade de captador. Uma nota não enche os 3 s úteis da janela.
- **d3 (1,4 min):** entra no treino; é pouco para fazer diferença.
- Atenção:
  - a documentação do Zenodo troca os subconjuntos 1 e 2 (vale o PDF de dentro do ZIP);
  - há um arquivo espúrio de 0 bytes no d4;
  - há chunks `bext` e `junk` nos WAV.
- O "ND" proíbe distribuir material adaptado: uso interno apenas (ver 2.4).

**EGDB: segundo bloco do `test_out`, só com autorização.**
- Usar só `audio_DI/1.wav` a `240.wav`. Descartar `audio_<amp>/`, `audio_label/` e `RealData/`.
- O DI é a soma das 6 saídas do captador hexafônico, então o timbre não é o de um captador magnético comum. Por isso ele serve **melhor como teste** (o que acontece com um captador diferente?) do que como treino.
- Ordenar os arquivos numericamente, não como texto.
- Sem licença, a recomendação é **não usar até os autores responderem** (ver 2.2).

**EGFxSet: só validação externa, nunca treino.**
- Baixar `Clean.zip` mais os 9 pedais compatíveis com a cadeia: BluesDriver, TubeScreamer, RAT, Digital-Delay, TapeEcho, Sweep-Echo, Plate-Reverb, Hall-Reverb e Spring-Reverb. **Pular Chorus, Flanger e Phaser**: não há parâmetro na cadeia para eles, e isso poupa 1,3 GB.
- O pareamento é pelo caminho `<Captador>/<corda>-<casa>.wav` igual em cada pasta. As configurações ficam em `egfxset_metadata.csv`, uma por pedal.
- Atenção:
  - cada arquivo tem fade-out de 2 s e amplitude normalizada, então o ganho absoluto se perde;
  - há uma única configuração por pedal;
  - os reverbs passam por um amplificador Orange CR-60 (coloração extra);
  - pastas com espaço no nome (`Hall Reverb/`), mas ZIPs com hífen;
  - `Flanger/Bridge-Middle/3.0.wav` usa ponto (irrelevante: o Flanger fica de fora);
  - 7 arquivos com 5,0054 s.
- Numeração de cordas oposta à do IDMT (aqui a corda 1 é o E agudo). Só importa se cruzarem metadados.

**Descartadas:** GuitarSet (violão), NSynth (16 kHz), IDMT-SMT-Audio-Effects (redundante e "ND") e os sinais limpos do ToneTwist (reaproveitam o IDMT e o sinal de teste do NAM).

### 1.3 Volumes resultantes

| Partição | Fontes | DI (sem GOAT) | DI (com GOAT) |
| --- | --- | --- | --- |
| treino + validação + `test_in` | Guitar-TECHS P1+P2, IDMT d2 licks + d3 + d4 Ibanez, GOAT | ≈400 min | ≈754 min |
| `test_out` | Guitar-TECHS P3, IDMT d4 Career SG, EGDB (opcional) | ≈71 min (+118 com EGDB) | igual |
| validação externa | EGFxSet: 690 notas limpas × 9 pedais | — | — |

Os volumes ainda contam o silêncio. O filtro de −40 dBFS por janela vai cortar uma parte, mais no Guitar-TECHS do que nas outras fontes.

**Desequilíbrio de conteúdo:** sem o GOAT, o treino fica dominado por escalas e acordes do Guitar-TECHS, e o `match` vai ver trechos de música. O sorteio dos exemplos precisa de pesos por tipo de conteúdo (Task 3). A meta é pelo menos 50% de exemplos vindos de material musical.

---

## 2. Decisões para o grupo, antes de começar

1. **Pedir acesso ao GOAT?** Recomendado: o pedido é feito com uma conta Zenodo, num formulário com a descrição do uso. Precisa de alguém do grupo com conta, que declare uso acadêmico de pesquisa. Enquanto a resposta não chega, o plano roda sem o GOAT.
2. **EGDB:** mandar um e-mail aos autores (contato no demo do projeto) pedindo autorização para uso acadêmico. Sem resposta, fica fora.
3. **IDMT-SMT-Guitar com "ND":** usar só internamente, sem distribuir o áudio processado. A leitura de que gerar derivados para treinar, sem distribuí-los, é permitido é uma interpretação nossa. Se o grupo quiser certeza, pergunte ao contato da Fraunhofer.
4. **Onde os dados ficam:** o repositório é **público**. `data/` já é ignorado pelo git; manter assim. No Google Drive, a pasta `TimbrePro/` **não pode ser compartilhada publicamente**, porque os shards derivados do GOAT e do IDMT não podem ser redistribuídos. Os pesos treinados (`.pt`) também não vão para o repositório; isso já está no `.gitignore`.
5. **Nível de referência do DI:** a proposta é **RMS ativo de −20 dBFS** (RMS só das partes com som). Se o pico passar de −1 dBFS depois do ganho, o ganho é reduzido até caber. O mesmo nível vai valer para a calibração do ganho de entrada ao vivo (Task 7).

---

## 3. Organização em disco

Tudo dentro de `data/`, que o git ignora:

```text
data/
  raw/                          downloads originais, extraídos e intocados
    guitar-techs/  goat/  idmt-smt-guitar/  egdb/  egfxset/
  di/                           saída do prepare: mono, 48 kHz, FLAC 24 bit,
    guitar-techs/P1_chords__Set1_maj.flac   nível normalizado, pontas de silêncio aparadas
    idmt/d4_ibanez__metal_1_180BPM.flac
    ...
  manifest.csv                  uma linha por arquivo de data/di (versionável à parte, se quiser)
  dataset/
    train/   shard_*.npz  stats.npz      stats calculados SÓ no treino
    val/     shard_*.npz
    test_in/ shard_*.npz
    test_out/shard_*.npz
    meta.json                   semente, contagens, pesos, hash do manifesto
  eval/egfxset/                 pares (limpo, pedal) prontos para a validação externa
```

**Colunas do `manifest.csv`:**

| Coluna | Exemplo | Uso |
| --- | --- | --- |
| `id` | `gt_P1_chords_Set1_maj` | Chave estável |
| `fonte` | `guitar-techs` | Pesos e relatório |
| `original` | `raw/guitar-techs/P1_chords/audio/directinput/directinput_Set1_maj.wav` | Rastreabilidade |
| `guitarrista` | `gt_P1` | Unidade de vazamento |
| `guitarra` / `captador` | `Ibanez PF300` / `ponte` | Relatório e `test_out` |
| `conteudo` | `musica`, `lick`, `tecnica`, `escala`, `acorde`, `nota` | Pesos do sorteio |
| `grupo` | `gt_P1_chords_Set1_maj`, `idmt_d2_lick3`, `goat_<música>` | Tudo do mesmo grupo cai na mesma partição |
| `particao` | `train`, `val`, `test_in`, `test_out` | |
| `duracao_s`, `duracao_util_s` | `412.3`, `287.0` | Útil = depois do filtro de silêncio |
| `rms_ativo_db`, `ganho_db`, `pico_db` | `-38.2`, `+18.2`, `-6.4` | Auditoria da normalização |
| `licenca` | `CC BY 4.0` | Saber o que pode sair do grupo |
| `sha1` | | Detectar duplicatas |

**Nos shards**, além de `mels` e `params`, gravar `clip_id` (o `id` do manifesto mais o início do trecho em amostras) para cada exemplo. Isso:
- permite saber de onde veio cada exemplo;
- deixa o `evaluate` renderizar com o mesmo trecho;
- abre caminho para o ajuste fino com recompensa pelo som, porque dá para reconstruir o DI de cada exemplo.

**Espaço:**
- Downloads: cerca de 4,1 GB (Guitar-TECHS), 1,3 GB (IDMT), 4,5 GB (EGFxSet, 10 ZIPs) e o tamanho do GOAT, ainda desconhecido.
- `data/di` em FLAC: estimativa de 3 a 5 GB.
- Os 22.000 exemplos ocupam cerca de 1,6 GB.

O Drive gratuito tem 15 GB, então **gerem o dataset localmente e subam só `data/dataset/`** para o Drive.

---

## 4. Regras de separação

1. **A partição é decidida por `grupo`, antes de cortar janelas.** Nenhuma gravação aparece em duas partições.
2. **`test_out` é fixo por lista,** não sorteado: Guitar-TECHS P3, IDMT d4 Career SG e, com autorização, o EGDB. Mede a generalização para guitarra, captador e guitarrista novos.
3. **`test_in` e `val` são sorteados por grupo, dentro de cada fonte e de cada tipo de conteúdo,** com a meta de 10% e 10% da duração útil:
   - **GOAT:** o `test_in` são as 3 músicas do notebook dos autores, e o resto da regra dos 10% completa a partir daí.
   - **Guitar-TECHS P1 e P2:** por arquivo, garantindo que cada partição tenha escalas, acordes e pelo menos uma técnica de cada guitarrista. Como só há 5 técnicas por guitarrista, a regra é técnicas diferentes em cada partição.
   - **IDMT d2:** por número do lick. **IDMT d4 Ibanez:** por peça.
4. **O sorteio é determinístico:** `hash(semente, grupo)`. Mudar a semente muda a divisão, e o manifesto registra qual foi usada.
5. **Contagem de exemplos por partição:** treino 16.000, validação 2.000, `test_in` 2.000 e `test_out` 2.000. O total de 22.000 leva cerca de 3,4 h a 1,8 exemplo/s com 4 workers.
6. **Pesos do sorteio (só no treino):** cada exemplo escolhe primeiro a fonte e o tipo de conteúdo pelos pesos do `meta.json` e depois um trecho uniforme dentro deles. Assim uma fonte com muitas horas de escala não domina. Validação e testes sorteiam uniforme, para medir a distribuição real de cada partição.
7. **`stats.npz` vem só do treino** e é copiado para as outras partições. Hoje ele é calculado com tudo, o que vaza um pouco do teste para a padronização.

---

## 5. Tasks

### Task 1: download e extração

- [ ] Baixar Guitar-TECHS (9 ZIPs), IDMT-SMT-Guitar (1 ZIP, conferir o MD5 `06796e08731bccffaed6ae59361486e4`) e EGFxSet (`Clean.zip` mais os 9 pedais e `egfxset_metadata.csv`) para `data/raw/<fonte>/`.
- [ ] Pedir acesso ao GOAT (decisão 2.1) e escrever aos autores do EGDB (decisão 2.2).
- [ ] Anotar num `data/raw/FONTES.md` a data, a URL, a versão e a licença de cada download.

### Task 2: `timbrepro/prepare.py` (DI normalizado e manifesto)

Funções comuns, sem `torch`:
- `read_di(path)`: lê o arquivo, pega o canal 0 se for estéreo e reamostra para 48 kHz. Usar `soundfile`, que já tolera os chunks `bext`, `junk` e `JUNK`.
- `active_rms_db(audio)`: RMS só das janelas de 50 ms acima de −50 dBFS.
- `normalize_level(audio, alvo=-20.0, teto=-1.0)`: devolve o áudio e o ganho aplicado.
- `trim_edges(audio, limiar=-50.0)`: apara o silêncio das pontas.

Um adaptador por fonte devolve registros do manifesto. Cada um lista os arquivos certos, preenche guitarrista, guitarra, captador, conteúdo e grupo, e aplica as regras específicas:
- corte do início do IDMT d4;
- descarte dos arquivos de inicialização do IDMT d2;
- filtro `_di.wav` do GOAT;
- ordem numérica do EGDB.

A linha de comando é `python -m timbrepro prepare --source guitar-techs --raw data/raw/guitar-techs`, que grava em `data/di/` e acrescenta ou atualiza linhas do `manifest.csv`.

- [ ] Testes:
  - estéreo dual-mono vira mono igual ao canal 0;
  - 44,1 kHz vira 48 kHz com a duração preservada (±1 amostra por segundo);
  - `normalize_level` leva um seno de −40 dBFS para −20 dBFS de RMS ativo;
  - um sinal com pico alto é limitado ao teto, e o ganho registrado bate;
  - `trim_edges` remove 2 s de zeros do início;
  - os adaptadores, rodando sobre uma árvore falsa de pastas em `tmp_path`, pegam só os arquivos DI e preenchem `grupo` corretamente (por exemplo, o mesmo lick em 3 guitarras dá o mesmo grupo);
  - o corte do IDMT d4 a 120 BPM remove 6,0 s.
- [ ] Rodar, implementar, rodar, commit.

### Task 3: `assign_splits` e gerador por partição

- [ ] `assign_splits(manifest, semente)`: aplica as regras da seção 4 e grava a coluna `particao`.
  - Testes: nenhum `grupo` em duas partições; P3 e Career SG sempre em `test_out`; a mesma semente dá a mesma divisão; a duração de `val` e `test_in` fica entre 7% e 13% em cada fonte com grupos suficientes.
- [ ] `generate` passa a receber a lista de trechos de uma partição, os pesos e o prefixo da semente da partição, e grava `clip_id` nos shards.
  - `cmd_dataset --manifest data/manifest.csv` gera as quatro partições e o `meta.json`.
  - `stats.npz` vem só do treino.
  - Manter o modo antigo, `--di-dir` sem manifesto, para o teste rápido com o riff sintético.
- [ ] Testes:
  - os trechos de `test_out` nunca aparecem no treino (conferir pelo `clip_id`);
  - os pesos 0 e 1 entre duas fontes fazem 100% dos exemplos de treino virem da segunda;
  - o `stats.npz` do treino não muda quando se acrescentam exemplos ao teste;
  - os testes atuais de reprodutibilidade com 1 e 2 workers continuam passando.
- [ ] Rodar, implementar, rodar, commit.

### Task 4: treino e avaliação lendo as partições

- [ ] `train.main` passa a ler `train/`, `val/`, `test_in/` e `test_out/` em vez de `split_shards`, e grava o MAE dos dois testes e das linhas de base no `cnn_mae.json`. O `split_shards` fica só para o modo antigo.
- [ ] `evaluate` usa o `clip_id` para renderizar com o mesmo trecho do exemplo.
- [ ] Atualizar o notebook do Colab: a pasta do dataset agora tem subpastas.
- [ ] Testes: treinar uma época num dataset falso com as 4 pastas grava as duas métricas; o `evaluate` com `clip_id` usa o trecho certo.
- [ ] Rodar, implementar, rodar, commit.

### Task 5: validação externa com o EGFxSet

`timbrepro/validate_real.py`: para cada nota, prevê o preset da versão limpa e da versão com o pedal e compara as diferenças.

| Pedais | O que se espera da previsão do pedal em relação à limpa |
| --- | --- |
| BluesDriver, TubeScreamer, RAT (drive no máximo) | `drive_gain` maior |
| Digital Delay, Tape Echo, Sweep Echo | `delay_mix` maior. O `delay_time` deve bater com o tempo do pedal, que se tira do CSV (o Tape Echo está a 120 bpm) |
| Plate, Hall e Spring Reverb | `reverb_mix` maior. Ressalva: esses passam pelo Orange CR-60 |

Preparação: pegar os primeiros 3 s depois do ataque (antes do fade de 2 s), pôr 1 s de silêncio na frente como pré-rolagem, normalizar e calcular o mel igual ao treino.

A métrica é a fração das notas em que a mudança vai na direção esperada, com a mediana da diferença, por pedal e por captador. Isso mede um ponto só do espaço de parâmetros de cada pedal; deixar claro no relatório.

- [ ] Testes: o pareamento acha `RAT/Neck/6-22.wav` para `Clean/Neck/6-22.wav`; nomes com espaço e com ponto são tratados; com um modelo falso que devolve `drive_gain` alto só para áudio distorcido, a fração dá 1,0.
- [ ] Rodar, implementar, rodar, commit.

### Task 6: relatório de qualidade e escuta

- [ ] `python -m timbrepro report --manifest data/manifest.csv` imprime:
  - horas úteis por fonte, conteúdo e partição;
  - a distribuição de `ganho_db` e `pico_db`;
  - quantos arquivos têm amostras acima de 0,99 FS;
  - duplicatas por `sha1`.
- [ ] Escuta, antes do dataset completo:
  - gerar o piloto com `--save-audio`;
  - ouvir 10 exemplos por partição e 5 arquivos do IDMT d4 depois do corte;
  - conferir que não sobrou silêncio nem dead notes.

### Task 7: calibração da entrada ao vivo

- [ ] O dataset assume DI com RMS ativo de −20 dBFS. Acrescentar ao `live` uma opção `--input-gain-db` e um comando `calibrate`, que mede 10 s tocando e sugere o ganho. Sem isso, a guitarra de vocês entra num nível diferente do treino, e o `drive_gain` previsto não corresponde ao que soa.
- [ ] Testes: um seno de −35 dBFS leva à sugestão de +15 dB.

### Ordem e dependências

```text
Task 1 ──► Task 2 ──► Task 3 ──► gerar piloto ──► Task 6 (escuta) ──► gerar completo ──► Task 4 ──► treino no Colab
   │                                                                                       │
   └── pedidos GOAT/EGDB (em paralelo; entram numa segunda geração)                       └──► Task 5 (EGFxSet)
Task 7 é independente e pode ser feita por outra pessoa do grupo.
```

A primeira geração sai sem o GOAT e sem o EGDB. Se o acesso chegar, rodem `prepare` nas fontes novas, depois `assign_splits` (as fontes antigas mantêm a partição, porque o sorteio é por grupo) e gerem de novo. O `meta.json` registra qual versão do manifesto originou cada dataset.

---

## 6. O que entra no relatório do Checkpoint 2

- **Tabela das fontes:** horas, guitarras, licença e partição. É a 1.3, preenchida com as horas úteis reais.
- **MAE por parâmetro em `test_in` e `test_out`,** contra o preset médio e o aleatório. A diferença entre os dois testes é o custo de mudar de guitarra.
- **Resultado da validação com o EGFxSet,** por pedal.
- **Limites:**
  - poucos guitarristas no total;
  - o Guitar-TECHS é dominado por exercícios;
  - cada pedal do EGFxSet tem uma única configuração;
  - o EGDB usa soma hexafônica, se entrar.

---

## Fontes

**Guitar-TECHS:**
- [Zenodo 14963133](https://zenodo.org/records/14963133) · [site](https://guitar-techs.github.io/) · [arXiv 2501.03720](https://arxiv.org/abs/2501.03720)

**GOAT:**
- [dataset, Zenodo 15690894 (restrito)](https://zenodo.org/records/15690894) · [arXiv 2509.22655](https://arxiv.org/abs/2509.22655)
- [GitHub](https://github.com/JackJamesLoth/GOAT-Dataset) · [notebook render_amp](https://github.com/JackJamesLoth/GOAT-Dataset/blob/main/render_amp.ipynb) · [issues](https://github.com/JackJamesLoth/GOAT-Dataset/issues)

**IDMT-SMT-Guitar:**
- [Zenodo 7544110](https://zenodo.org/records/7544110) · [página da Fraunhofer](https://www.idmt.fraunhofer.de/en/publications/datasets/guitar.html)
- `SMT_GUITAR_dataset_description.pdf`, dentro do ZIP

**EGDB:**
- [arXiv 2202.09907](https://arxiv.org/abs/2202.09907) · [demo](https://ss12f32v.github.io/Guitar-Transcription/)
- [pasta no Drive](https://drive.google.com/drive/folders/1h9DrB4dk4QstgjNaHh7lL7IMeKdYw82_) · [repositório](https://github.com/ss12f32v/Guitar-Transcription)

**EGFxSet:**
- [Zenodo 7044411](https://zenodo.org/records/7044411) · [site](https://egfxset.github.io/) · [artigo](https://ccrma.stanford.edu/~iran/papers/Pedroza_et_al_ISMIR_2022.pdf)
- [loader do mirdata](https://github.com/mir-dataset-loaders/mirdata/blob/master/mirdata/datasets/egfxset.py) · [índice](https://zenodo.org/records/13930501/files/egfxset_index_1.json)
