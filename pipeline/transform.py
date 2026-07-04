import pandas as pd
import unicodedata


def padronizar_nome(nome):
    nome = nome.lower().strip()

    nome = unicodedata.normalize("NFKD", nome)
    nome = nome.encode("ascii", "ignore").decode("utf-8")

    nome = nome.replace(" ", "_")
    nome = nome.replace("(", "")
    nome = nome.replace(")", "")
    nome = nome.replace("/", "_")

    return nome


def juntar_colunas_duplicadas(df):
    resultado = pd.DataFrame(index=df.index)

    for nome in dict.fromkeys(df.columns):
        colunas = df.loc[:, df.columns == nome]

        colunas = colunas.replace(
            r"^\s*$",
            pd.NA,
            regex=True
        )

        resultado[nome] = (
            colunas
            .bfill(axis=1)
            .iloc[:, 0]
        )

    return resultado


def transform(df):

    df = df.copy()

    # =====================================
    # 1. PADRONIZA OS NOMES DAS COLUNAS
    # =====================================

    df.columns = [
        padronizar_nome(coluna)
        for coluna in df.columns
    ]

    # Junta colunas que ficaram com o mesmo nome
    df = juntar_colunas_duplicadas(df)

    # =====================================
    # 2. PADRONIZA A DATA
    # =====================================

    data_antiga = pd.Series(
        pd.NA,
        index=df.index,
        dtype="string"
    )

    data_nova = pd.Series(
        pd.NA,
        index=df.index,
        dtype="string"
    )

    if "data_yyyy-mm-dd" in df.columns:
        data_antiga = (
            df["data_yyyy-mm-dd"]
            .astype("string")
            .str.strip()
            .replace(["", "nan", "None"], pd.NA)
        )

    if "data" in df.columns:
        data_nova = (
            df["data"]
            .astype("string")
            .str.strip()
            .replace(["", "nan", "None"], pd.NA)
        )

    # Usa a coluna disponível em cada linha
    df["data"] = data_nova.combine_first(data_antiga)

    # Converte datas como:
    # 2003-01-01
    # 2019/01/01
    data_convertida = pd.to_datetime(
        df["data"],
        format="mixed",
        yearfirst=True,
        errors="coerce"
    )

    # =====================================
    # 3. PADRONIZA A HORA
    # =====================================

    df["hora_utc"] = (
        df["hora_utc"]
        .astype("string")
        .str.replace("UTC", "", regex=False)
        .str.replace(":", "", regex=False)
        .str.strip()
        .str.zfill(4)
    )

    horas = pd.to_numeric(
        df["hora_utc"].str[:2],
        errors="coerce"
    )

    minutos = pd.to_numeric(
        df["hora_utc"].str[2:4],
        errors="coerce"
    )

    # Cria timestamp completo
    df["timestamp"] = (
        data_convertida
        + pd.to_timedelta(horas, unit="h")
        + pd.to_timedelta(minutos, unit="m")
    )

    # Padroniza também a coluna de data
    df["data"] = data_convertida.dt.strftime("%Y-%m-%d")

    # =====================================
    # 4. RENOMEIA AS VARIÁVEIS PRINCIPAIS
    # =====================================

    df = df.rename(columns={
        "precipitacao_total,_horario_mm":
            "precipitacao_mm",

        "pressao_atmosferica_ao_nivel_da_estacao,_horaria_mb":
            "pressao_estacao_hpa",

        "radiacao_global_kj_m2":
            "radiacao_global_kjm2",

        "temperatura_do_ar_-_bulbo_seco,_horaria_c":
            "temperatura_ar_c",

        "temperatura_do_ponto_de_orvalho_c":
            "temperatura_orvalho_c",

        "umidade_relativa_do_ar,_horaria_%":
            "umidade_relativa_pct",

        "vento,_direcao_horaria_gr__gr":
            "direcao_vento_graus",

        "vento,_rajada_maxima_m_s":
            "rajada_vento_ms",

        "vento,_velocidade_horaria_m_s":
            "velocidade_vento_ms"
    })

    # =====================================
    # 5. CONVERTE OS VALORES PARA NÚMEROS
    # =====================================

    colunas_texto = [
        "data",
        "data_yyyy-mm-dd",
        "hora_utc",
        "timestamp"
    ]

    for coluna in df.columns:

        if coluna not in colunas_texto:

            df[coluna] = (
                df[coluna]
                .astype("string")
                .str.strip()
                .replace(["", "nan", "None"], pd.NA)
                .str.replace(",", ".", regex=False)
            )

            df[coluna] = pd.to_numeric(
                df[coluna],
                errors="coerce"
            )

    # =====================================
    # 6. TRATA VALORES INVÁLIDOS DO INMET
    # =====================================

    df = df.replace(
        [-9999, -999, 9999],
        pd.NA
    )

    # Remove a coluna vazia criada pelo ; final
    colunas_vazias = [
        coluna
        for coluna in df.columns
        if coluna.startswith("column")
        or coluna.startswith("unnamed")
    ]

    df = df.drop(
        columns=colunas_vazias,
        errors="ignore"
    )

    # Remove a segunda coluna antiga de data
    df = df.drop(
        columns=["data_yyyy-mm-dd"],
        errors="ignore"
    )

    # =====================================
    # 7. ORGANIZA OS REGISTROS
    # =====================================

    # Remove apenas registros sem data ou hora válida
    df = df.dropna(subset=["timestamp"])

    # Remove timestamps duplicados
    df = df.drop_duplicates(subset=["timestamp"])

    # Coloca em ordem cronológica
    df = df.sort_values("timestamp").reset_index(drop=True)

    # =====================================
    # 8. INTERPOLAÇÃO DE LACUNAS CURTAS
    # =====================================

    colunas_interpolar = [
        "temperatura_ar_c",
        "temperatura_orvalho_c",
        "umidade_relativa_pct",
        "pressao_estacao_hpa",
        "velocidade_vento_ms",
        "rajada_vento_ms"
    ]

    colunas_interpolar = [
        coluna
        for coluna in colunas_interpolar
        if coluna in df.columns
    ]

    df[colunas_interpolar] = (
        df[colunas_interpolar]
        .interpolate(
            method="linear",
            limit=3,
            limit_area="inside"
        )
    )

    print("Transformação concluída.")
    print(f"Total de registros: {len(df)}")
    print(
        f"Período: {df['timestamp'].min()} "
        f"até {df['timestamp'].max()}"
    )

    return df