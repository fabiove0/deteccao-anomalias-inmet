from pathlib import Path
import pandas as pd


PASTA_RAW = Path("/home/fabio/projeto_inmet/data/raw")
ARQUIVO_RELATORIO = Path(
    "/home/fabio/projeto_inmet/pipeline/relatorio_csvs.txt"
)


def descobrir_encoding(arquivo):
    encodings = ["utf-8", "utf-8-sig", "latin-1", "cp1252"]

    for encoding in encodings:
        try:
            with open(arquivo, "r", encoding=encoding) as f:
                f.read(2000)

            return encoding

        except UnicodeDecodeError:
            continue

    return "desconhecido"


def analisar_arquivo(arquivo):
    encoding = descobrir_encoding(arquivo)

    resultado = []
    resultado.append("=" * 100)
    resultado.append(f"ARQUIVO: {arquivo.name}")
    resultado.append(f"TAMANHO: {arquivo.stat().st_size / 1024:.2f} KB")
    resultado.append(f"ENCODING: {encoding}")

    if encoding == "desconhecido":
        resultado.append("Não foi possível identificar a codificação.")
        return "\n".join(resultado)

    # Mostra as primeiras linhas originais, incluindo metadados
    with open(arquivo, "r", encoding=encoding) as f:
        primeiras_linhas = []

        for _ in range(10):
            linha = f.readline()

            if not linha:
                break

            primeiras_linhas.append(linha.rstrip())

    resultado.append("\nPRIMEIRAS 10 LINHAS DO ARQUIVO:")

    for numero, linha in enumerate(primeiras_linhas, start=1):
        resultado.append(f"{numero}: {linha}")

    try:
        # Lê o CSV pulando as 8 linhas de metadados
        df = pd.read_csv(
            arquivo,
            sep=";",
            skiprows=8,
            encoding=encoding,
            dtype=str,
            low_memory=False
        )

        resultado.append(f"\nTOTAL DE REGISTROS: {len(df)}")
        resultado.append(f"TOTAL DE COLUNAS: {len(df.columns)}")

        resultado.append("\nCABEÇALHO:")

        for numero, coluna in enumerate(df.columns, start=1):
            resultado.append(f"{numero}: {repr(coluna)}")

        duplicadas = df.columns[df.columns.duplicated()].tolist()

        resultado.append("\nCOLUNAS DUPLICADAS:")

        if duplicadas:
            resultado.append(str(duplicadas))
        else:
            resultado.append("Nenhuma")

        colunas_data = [
            coluna
            for coluna in df.columns
            if "DATA" in coluna.upper()
        ]

        colunas_hora = [
            coluna
            for coluna in df.columns
            if "HORA" in coluna.upper()
        ]

        resultado.append("\nCOLUNAS DE DATA ENCONTRADAS:")
        resultado.append(str(colunas_data))

        for coluna in colunas_data:
            valores = df[coluna].dropna().head(5).tolist()
            resultado.append(f"Exemplos de {repr(coluna)}: {valores}")

        resultado.append("\nCOLUNAS DE HORA ENCONTRADAS:")
        resultado.append(str(colunas_hora))

        for coluna in colunas_hora:
            valores = df[coluna].dropna().head(5).tolist()
            resultado.append(f"Exemplos de {repr(coluna)}: {valores}")

        resultado.append("\nPRIMEIRAS 3 LINHAS DOS DADOS:")
        resultado.append(df.head(3).to_string())

        resultado.append("\nQUANTIDADE DE VALORES PREENCHIDOS POR COLUNA:")

        for coluna in df.columns:
            preenchidos = df[coluna].notna().sum()
            vazios = df[coluna].isna().sum()

            resultado.append(
                f"{repr(coluna)}: "
                f"preenchidos={preenchidos}, vazios={vazios}"
            )

    except Exception as erro:
        resultado.append("\nERRO AO LER O ARQUIVO:")
        resultado.append(str(erro))

    return "\n".join(resultado)


def main():
    arquivos = sorted(
        arquivo
        for arquivo in PASTA_RAW.iterdir()
        if arquivo.is_file()
        and arquivo.suffix.lower() == ".csv"
    )

    print(f"{len(arquivos)} arquivos encontrados.")

    relatorios = []

    for numero, arquivo in enumerate(arquivos, start=1):
        print(f"Analisando {numero}/{len(arquivos)}: {arquivo.name}")

        relatorios.append(analisar_arquivo(arquivo))

    ARQUIVO_RELATORIO.write_text(
        "\n\n".join(relatorios),
        encoding="utf-8"
    )

    print("\nAnálise concluída.")
    print(f"Relatório salvo em: {ARQUIVO_RELATORIO}")


if __name__ == "__main__":
    main()