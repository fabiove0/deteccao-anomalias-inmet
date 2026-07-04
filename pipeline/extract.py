from pathlib import Path
import duckdb


def extract(pasta):
    pasta = Path(pasta)
    pasta_utf8 = pasta / "utf8"

    pasta_utf8.mkdir(exist_ok=True)

    arquivos = list(pasta.glob("*.csv"))
    arquivos += list(pasta.glob("*.CSV"))

    print(f"{len(arquivos)} arquivos encontrados.")

    arquivos_convertidos = []

    for arquivo in arquivos:
        destino = pasta_utf8 / arquivo.name

        texto = arquivo.read_text(
            encoding="latin-1"
        )

        destino.write_text(
            texto,
            encoding="utf-8"
        )

        arquivos_convertidos.append(str(destino))

    df = duckdb.read_csv(
        arquivos_convertidos,
        delimiter=";",
        skiprows=8,
        header=True,
        all_varchar=True,
        union_by_name=True
    ).df()

    print("Extração concluída.")

    return df