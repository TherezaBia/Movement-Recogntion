from pathlib import Path
import re
import shutil

RAIZ = Path(__file__).resolve().parents[1]

# Pasta original do E01 (os arquivos originais permanecem intactos)
pasta_origem = RAIZ / "dados" / "videos" / "E01(Abduction)"

# Nova pasta apenas com E01, ângulo frontal (AF) e variações de iluminação (VFL, VML, VLL)
pasta_destino = RAIZ / "dados" / "videos" / "E01_Frontal_Iluminacao"
pasta_destino.mkdir(parents=True, exist_ok=True)

variacoes = {"VFL", "VML", "VLL"}
padrao = re.compile(r"E01_P\d+_AF_(?:VFL|VML|VLL)_[A-Za-z]+", re.IGNORECASE)

contador = 0
for arquivo in sorted(pasta_origem.iterdir()):
    if not arquivo.is_file() or arquivo.suffix.lower() != ".mp4":
        continue
    if not padrao.fullmatch(arquivo.stem):
        continue

    destino = pasta_destino / arquivo.name
    if not destino.exists():
        shutil.copy2(arquivo, destino)
    contador += 1

print(f"Total de arquivos selecionados e copiados: {contador}")
print(f"Pasta criada: {pasta_destino}")
