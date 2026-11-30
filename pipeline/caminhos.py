"""Caminhos centrais do projeto. Altere aqui se mudar a estrutura de pastas."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]

DADOS = RAIZ / "dados"
ANOTACOES = DADOS / "anotacoes"           # notas dos fisioterapeutas + MobiPhysio.md (documentação do dataset)
MODELOS = RAIZ / "modelos"                # pose_landmarker_full.task

# Vídeos
VIDEOS_DATASET = DADOS / "videos"                     # dataset baixado (uma subpasta por exercício)
VIDEOS = VIDEOS_DATASET / "E01_Frontal_Iluminacao"    # vídeos em uso: E01, frontal (AF), VFL/VML/VLL
VIDEOS_TESTE = VIDEOS_DATASET / "Teste10"             # 10 vídeos de E01 usados nos testes iniciais

# Saídas
SAIDA = DADOS / "saida"
CORTES = SAIDA / "E01_Movimento1_cortes"                         # braço direito: clipes/, graficos/, resumo_cortes.csv
CORTES_BRACO_ESQUERDO = SAIDA / "E01_Movimento1_braco_esquerdo"  # cortes do braço esquerdo, separados
LANDMARKS = SAIDA / "E01_Movimento1_landmarks"                   # próximo passo: 8 landmarks extraídos dos clipes
