# Painel de demonstração

Gera o painel dos resultados parciais (exemplos de áudio, presets nos pedais, validação com pedais
reais, teste com músicas reais e gráficos de erro) em `data/resultados/painel/`.

**A saída não vai para o Git.** `data/` é ignorado porque o painel contém áudio derivado do
IDMT-SMT-Guitar (CC BY-NC-ND 4.0: não se pode distribuir material adaptado) e, na versão local,
trechos de gravações comerciais. Cada pessoa regenera o painel na própria máquina.

## Passos

Todos rodam da raiz do repositório, com o `.venv` ativo.

1. **Treinar e avaliar** (ver o README principal) e copiar para `data/resultados/`:
   `cnn_mae.json`, `resnet_mae.json`, `cnn.pt`, os logs `2_train_cnn.log` e `3_train_resnet.log`,
   a saída do `evaluate` em `avaliacao_cnn.json` e a do `validate-real` em `egfx_cnn.json`.
2. **Análises dos testes** (precisa de `data/dataset/`, `data/di/` e `checkpoints/cnn.pt`; melhor com GPU):
   ```powershell
   python scripts/painel/analise_testes.py
   ```
   Gera `data/resultados/analise/`: as previsões em `test_in` e `test_out`, o erro por tipo de conteúdo e
   5 exemplos de áudio do `test_out`.
3. **Teste com músicas reais** (precisa das músicas em `data/musicas/`, de `checkpoints/` e do Demucs):
   ```powershell
   python scripts/painel/teste_musicas.py data/musicas/pride_and_joy.mp3 data/musicas/paranoid.mp3
   ```
   Para cada música: guitarra separada, preset previsto pela CNN e pela ResNet, e o DI da Sire T7
   (Guitar-TECHS, CC BY 4.0) tocado com esse preset. Arquivos que não sejam MP3/WAV/FLAC de verdade
   (por exemplo, AAC com extensão `.mp3`) precisam ser convertidos para WAV antes.
4. **Montar o painel** (sem GPU):
   ```powershell
   python scripts/painel/montar.py
   ```

## Saída

- `index.html`: versão local, para projetar sem internet. Inclui as guitarras separadas das músicas.
- `artifact.html`: versão para publicar como página do Claude. Não tem os trechos das gravações e
  não deve levar os arquivos de `audio/musica_local/`.

Os nomes, artistas e descrições das músicas ficam no dicionário `MUS` de `gerar_html.py`.
