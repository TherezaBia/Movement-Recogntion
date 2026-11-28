from pathlib import Path
import shutil

# Caminho da pasta original
pasta_origem = Path(r"C:\caminho\Exercicio_1")

# Criar a nova pasta
pasta_destino = pasta_origem.parent / "E01_Frontal_Iluminacao"
pasta_destino.mkdir(exist_ok=True)

# Variações permitidas
variacoes = {"VFL", "VML", "VLL"}

contador = 0

for arquivo in pasta_origem.iterdir():
    if not arquivo.is_file():
        continue

    partes = arquivo.stem.split("_")

    if (
        len(partes) == 5
        and partes[0] == "E01"
        and partes[2] == "AF"
        and partes[3] in variacoes
    ):
        shutil.copy2(arquivo, pasta_destino / arquivo.name)
        contador += 1

print(f"Total de arquivos selecionados: {contador}")
print(f"Pasta criada: {pasta_destino}")