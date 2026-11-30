# MobiProj — MobiPhysio (E01 — Abdução)

Pipeline para recorte de 1 repetição completa e extração de landmarks do exercício **E01 (Abdução de ombro)** no dataset **MobiPhysio**, usando ângulo frontal (`AF`) e variações de iluminação (`VFL`, `VML`, `VLL`).

## Estrutura

```text
MobiProj/
├── pipeline/
│   ├── caminhos.py                # caminhos centrais do projeto
│   ├── cortar_movimentos.py       # 1) vídeos -> 1 movimento por vídeo (clipes + gráficos em graus)
│   ├── extrair_landmarks_mobi.py  # 2) clipes -> CSV com 8 landmarks (image + world)
│   └── preprocessing.py           # base para etapas futuras de pré-processamento
├── scripts_uso_unico/
│   ├── baixar_mobiphysio.py       # download do dataset do SharePoint (retomável)
│   └── separacao.py               # copia E01 frontal (AF + VFL/VML/VLL) para pasta própria
├── dados/
│   ├── videos/                    # vídeos brutos (fora do Git)
│   │   ├── E01_Frontal_Iluminacao/  # 133 vídeos filtrados em uso
│   │   └── ...
│   ├── anotacoes/                 # Physiotherapist Exercise Marking.csv + MobiPhysio.md
│   └── saida/                     # resultados gerados (fora do Git)
│       ├── E01_Movimento1_cortes/         # braço direito: clipes/, graficos/, resumo_cortes.csv
│       ├── E01_Movimento1_braco_esquerdo/ # braço esquerdo separado
│       └── E01_Movimento1_landmarks/      # 8 landmarks extraídos dos clipes
├── modelos/                       # pose_landmarker_full.task (baixado automaticamente)
└── notebooks/
    └── visualizar_cortes.ipynb    # inspeção dos gráficos e clipes cortados
```

Padrão de nome dos vídeos: `EXERCICIO_PARTICIPANTE_CAMERA_VARIACAO_GRUPO` (ex.: `E01_P01_AF_VFL_GM`).

## 8 Landmarks Selecionados (E01)

Ombros (`11, 12`), cotovelos (`13, 14`), punhos (`15, 16`) e quadris (`23, 24`) — esquerdo e direito.

## Como rodar (a partir da pasta `MobiProj`)

```powershell
pip install -r requirements.txt

# 1) Cortar 1 movimento completo por vídeo (padrão: dados/videos/E01_Frontal_Iluminacao)
python pipeline/cortar_movimentos.py

# 2) Extrair os 8 landmarks dos clipes cortados
python pipeline/extrair_landmarks_mobi.py `
  --videos dados\saida\E01_Movimento1_cortes\clipes `
  --saida dados\saida\E01_Movimento1_landmarks
```

## Critério de corte (`cortar_movimentos.py`)

1. Extrai em memória as coordenadas 3D espaciais (`world_x, world_y, world_z`) dos **8 pontos** do E01 (com rotação do vídeo corrigida).
2. Calcula o **ângulo de abdução (`quadril → ombro → punho`, em graus)** dos dois lados, aplica filtro de mediana (0,20 s) + Savitzky-Golay (0,25 s) e identifica automaticamente o **braço ativo** pela maior amplitude angular.
3. Detecta picos (extremo da abdução) e vales (repouso) com `find_peaks` (proeminência ≥ 30% da amplitude, distância mínima 0,30 s) e monta todos os ciclos completos `repouso → extremo → repouso`.
4. Seleciona o **ciclo do meio** (`ciclos[len(ciclos) // 2]`), refina início/fim a 10% acima do repouso e aplica **margem de 0,30 s antes e depois** (`--margem-s`).
5. Salva apenas os clipes válidos em `clipes/`, os gráficos em graus em `graficos/` e o resumo incremental em `resumo_cortes.csv` (retoma de onde parou; use `--forcar` para refazer).
