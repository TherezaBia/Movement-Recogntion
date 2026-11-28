"""Caminhos centrais do projeto. Altere aqui se mudar a estrutura de pastas."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]

DADOS = RAIZ / "dados"
VIDEOS = DADOS / "videos"                 # dataset completo (uma subpasta por exercício)
VIDEOS_TESTE = VIDEOS / "teste10"         # 10 vídeos de E01 separados para testes rápidos
ANOTACOES = DADOS / "anotacoes"           # notas dos fisioterapeutas etc.
SAIDA = DADOS / "saida"
LANDMARKS = SAIDA / "landmarks"           # 1 CSV por vídeo (todos os frames)
CORTES = SAIDA / "cortes"                 # 1 movimento por vídeo + resumo + gráficos
MODELOS = RAIZ / "modelos"                # pose_landmarker_full.task
