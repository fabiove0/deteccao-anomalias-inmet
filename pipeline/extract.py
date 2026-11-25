from pathlib import Path
import duckdb


def ler_texto(arquivo):
    """Lê o arquivo tentando UTF-8 primeiro e, se falhar, Latin-1."""
    bruto = arquivo.read_bytes()

    try:
        return bruto.decode("utf-8-sig")
    except UnicodeDecodeError:
        return bruto.decode("latin-1")


def extract(pasta):
    pasta = Path(pasta)
    pasta_utf8 = pasta / "utf8"

    pasta_utf8.mkdir(exist_ok=True)

    # Evita duplicar arquivos em sistemas que não diferenciam .csv de .CSV
    arquivos = sorted(
        a for a in pasta.iterdir()
        if a.is_file() and a.suffix.lower() == ".csv"
    )

    print(f"{len(arquivos)} arquivos encontrados.")

    arquivos_convertidos = []

    for arquivo in arquivos:
        destino = pasta_utf8 / arquivo.name

        texto = ler_texto(arquivo)

        destino.write_text(
            texto,
            encoding="utf-8",
            newline=""
        )

        arquivos_convertidos.append(str(destino))

    df = duckdb.read_csv(
        arquivos_convertidos,
        delimiter=";",
        skiprows=8,
        header=True,
        all_varchar=True,
        union_by_name=True,
        null_padding=True
    ).df()

    print("Extração concluída.")
    print(f"Linhas lidas: {len(df)}")

    return df