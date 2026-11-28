# MobiProj — MobiPhysio

## Estrutura

```
MobiProj/
├── pipeline/                      # código usado sempre (rodar na ordem)
│   ├── caminhos.py                # todos os caminhos do projeto num só lugar
│   ├── extrair_landmarks_mobi.py  # 1) vídeos -> CSV de landmarks (33 pontos, image + world)
│   └── cortar_movimentos.py       # 2) landmarks -> 1 movimento por vídeo, mesmo tamanho
├── scripts_uso_unico/             # rodados uma vez só (download, separação)
│   ├── baixar_mobiphysio.py
│   └── separacao.py
├── dados/
│   ├── videos/                    # vídeos brutos, uma subpasta por exercício
│   │   └── E01(Abducition)/       #   ex.: E01_P01_AF_VFL_GM.mp4
│   ├── anotacoes/                 # Physiotherapist Exercise Marking.csv
│   └── saida/                     # tudo que é gerado (pode apagar e regerar)
│       ├── landmarks/
│       └── cortes/
├── modelos/                       # pose_landmarker_full.task (baixado automaticamente)
└── notebooks/                     # análises exploratórias
```

Nome dos vídeos: `EXERCICIO_PARTICIPANTE_CAMERA_VARIACAO_GRUPO` (ex.: `E01_P01_AF_VFL_GM`).

## Como rodar (a partir da pasta MobiProj)

```powershell
pip install -r requirements.txt
python pipeline/extrair_landmarks_mobi.py          # todos os vídeos de dados/videos
python pipeline/cortar_movimentos.py               # 1 movimento por vídeo
```

## Corte dos movimentos

1. Escolhe a coordenada de **maior variância** (sem rosto, só pontos com visibilidade ≥ 0,5).
2. Suaviza (Savitzky-Golay, 0,25 s) e detecta picos e vales (`find_peaks`, proeminência ≥ 30% da amplitude).
3. Repouso = nível do início do vídeo; um movimento = repouso → extremo → repouso.
4. Início/fim refinados onde o sinal sai/volta a 10% da excursão (evita pegar platô de repouso).
5. Usa o ciclo de **maior amplitude** (`--escolha primeiro` para o primeiro).
6. Reamostra o movimento para **100 passos** (`--passos N`) → todos ficam com o mesmo tamanho.

Conferir sempre `dados/saida/cortes/graficos/*.png` e `resumo_cortes.csv` (coluna `status`).
Se a maior variância escolher o ponto errado num exercício, force: `--ponto right_wrist --eixo world_y`.
