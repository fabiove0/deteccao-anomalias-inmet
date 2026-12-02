from pathlib import Path
import unicodedata

import numpy as np
import pandas as pd


# =====================================================
# CONFIGURAÇÕES (centralizadas para ficar fácil de achar)
# =====================================================

# Variáveis meteorológicas que entram no experimento
VARIAVEIS_EXPERIMENTO = [
    "precipitacao_mm",
    "temperatura_ar_c",
    "umidade_relativa_pct",
    "pressao_estacao_hpa",
    "velocidade_vento_ms",
    "rajada_vento_ms",
]

COLUNAS_TEMPO = ["data", "hora_utc", "timestamp"]

# Colunas que existem nos arquivos mas não entram no experimento
OUTRAS_CONHECIDAS = [
    "temperatura_orvalho_c",
    "radiacao_global_kjm2",
    "direcao_vento_graus",
]

# Só estas variáveis podem ser interpoladas (conforme a metodologia)
VARIAVEIS_INTERPOLAR = [
    "temperatura_ar_c",
    "umidade_relativa_pct",
    "pressao_estacao_hpa",
]

LIMITE_LACUNA_HORAS = 3
CODIGOS_INVALIDOS = [-9999, -999, 9999]
ARQUIVO_RELATORIO = "relatorio_qualidade.txt"


# =====================================================
# FUNÇÕES AUXILIARES
# =====================================================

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


def interpolar_lacunas_curtas(serie, max_gap=LIMITE_LACUNA_HORAS):
    """
    Interpola linearmente, mas só mantém o preenchimento das
    lacunas com no máximo `max_gap` horas consecutivas.
    Lacunas maiores voltam a ficar inteiras como NaN.
    Funciona porque a série já está com 1 linha = 1 hora.
    """
    interpolada = serie.interpolate(
        method="linear",
        limit_area="inside"
    )

    nulo = serie.isna()

    # Numera cada bloco de valores consecutivos (nulos ou não)
    grupo = (nulo != nulo.shift()).cumsum()

    # Tamanho do bloco de nulos a que cada linha pertence
    tamanho_lacuna = nulo.groupby(grupo).transform("sum")

    # Desfaz o preenchimento das lacunas longas
    return interpolada.mask(nulo & (tamanho_lacuna > max_gap))


# =====================================================
# TRANSFORMAÇÃO PRINCIPAL
# =====================================================

def transform(df):

    df = df.copy()

    # Tudo o que for impresso também vai para o relatório
    relatorio = []

    def registrar(texto=""):
        print(texto)
        relatorio.append(str(texto))

    registrar("=" * 60)
    registrar("RELATÓRIO DE QUALIDADE DOS DADOS")
    registrar("=" * 60)
    registrar(f"Linhas lidas (brutas): {len(df)}")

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

    data_convertida = pd.to_datetime(
        df["data"],
        format="mixed",
        yearfirst=True,
        errors="coerce"
    )

    # =====================================
    # 3. PADRONIZA A HORA E CRIA O TIMESTAMP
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

    df["timestamp"] = (
        data_convertida
        + pd.to_timedelta(horas, unit="h")
        + pd.to_timedelta(minutos, unit="m")
    )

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

    colunas_texto = COLUNAS_TEMPO + ["data_yyyy-mm-dd"]

    colunas_numericas = [
        coluna for coluna in df.columns
        if coluna not in colunas_texto
    ]

    for coluna in colunas_numericas:
        df[coluna] = (
            df[coluna]
            .astype("string")
            .str.strip()
            .replace(["", "nan", "None"], pd.NA)
            .str.replace(",", ".", regex=False)
        )

        # astype("float64") garante NaN comum (e não pd.NA),
        # que funciona bem com interpolate e com o DuckDB
        df[coluna] = pd.to_numeric(
            df[coluna],
            errors="coerce"
        ).astype("float64")

    # =====================================
    # 6. TRATA VALORES INVÁLIDOS DO INMET
    # =====================================

    codigos_encontrados = int(
        df[colunas_numericas].isin(CODIGOS_INVALIDOS).sum().sum()
    )

    df[colunas_numericas] = df[colunas_numericas].replace(
        CODIGOS_INVALIDOS,
        np.nan
    )

    registrar(
        f"Valores com código inválido ({CODIGOS_INVALIDOS}) "
        f"convertidos para NaN: {codigos_encontrados}"
    )

    # Remove colunas auxiliares e colunas totalmente vazias
    # (por exemplo, a criada pelo ';' no final de cada linha)
    colunas_lixo = [
        coluna
        for coluna in df.columns
        if coluna.startswith("column")
        or coluna.startswith("unnamed")
    ]

    df = df.drop(columns=colunas_lixo, errors="ignore")
    df = df.drop(columns=["data_yyyy-mm-dd"], errors="ignore")
    df = df.drop(columns=[c for c in df.columns if "hora_ant" in c])
    df = df.dropna(axis=1, how="all")

    # =====================================
    # 7. ORGANIZA OS REGISTROS
    # =====================================

    n_antes = len(df)
    df = df.dropna(subset=["timestamp"])
    registrar(
        f"Registros sem data/hora válida removidos: "
        f"{n_antes - len(df)}"
    )

    n_antes = len(df)
    df = df.drop_duplicates(subset=["timestamp"])
    registrar(
        f"Timestamps duplicados removidos: {n_antes - len(df)}"
    )

    df = df.sort_values("timestamp").reset_index(drop=True)

    # =====================================
    # 8. VERIFICAÇÃO DAS COLUNAS
    # =====================================

    obrigatorias = COLUNAS_TEMPO + VARIAVEIS_EXPERIMENTO
    faltando = [c for c in obrigatorias if c not in df.columns]

    if faltando:
        raise ValueError(
            f"Colunas obrigatórias ausentes após a padronização: "
            f"{faltando}. Verifique os nomes no rename."
        )

    conhecidas = obrigatorias + OUTRAS_CONHECIDAS
    inesperadas = [c for c in df.columns if c not in conhecidas]

    registrar()
    registrar("--- Verificação de colunas ---")
    registrar("Todas as colunas obrigatórias estão presentes.")

    if inesperadas:
        registrar(
            f"ATENÇÃO: colunas não reconhecidas (possível nome "
            f"não unificado): {inesperadas}"
        )
    else:
        registrar("Nenhuma coluna inesperada.")

    # Cobertura por ano: % de valores válidos de cada variável
    grupo_ano = df.groupby(df["timestamp"].dt.year)
    contagem = grupo_ano[VARIAVEIS_EXPERIMENTO].count()
    cobertura = contagem.div(grupo_ano.size(), axis=0) * 100

    registrar()
    registrar("% de valores válidos por ano (antes da reindexação):")
    registrar(cobertura.round(1).to_string())

    zeros = contagem[contagem.eq(0).any(axis=1)]
    if not zeros.empty:
        for ano, linha in zeros.iterrows():
            vazias = [v for v in VARIAVEIS_EXPERIMENTO if linha[v] == 0]
            registrar(
                f"ATENÇÃO: em {ano}, nenhuma leitura válida de: "
                f"{vazias}"
            )

    # =====================================
    # 9. REINDEXA PARA UMA SÉRIE HORÁRIA COMPLETA
    # =====================================

    fora_da_hora = int((df["timestamp"].dt.minute != 0).sum())
    if fora_da_hora > 0:
        registrar(
            f"ATENÇÃO: {fora_da_hora} registros com minuto diferente "
            f"de 00 (serão perdidos na reindexação)."
        )

    indice_completo = pd.date_range(
        df["timestamp"].min(),
        df["timestamp"].max(),
        freq="h"
    )

    presentes = df.groupby(df["timestamp"].dt.year).size()
    esperadas = pd.Series(
        1, index=indice_completo
    ).groupby(indice_completo.year).size()

    ausentes = (esperadas - presentes).fillna(esperadas).astype(int)

    tabela_horas = pd.DataFrame({
        "esperadas": esperadas,
        "presentes": presentes,
        "ausentes": ausentes,
    }).fillna(0).astype(int)
    tabela_horas["%_ausente"] = (
        tabela_horas["ausentes"] / tabela_horas["esperadas"] * 100
    ).round(2)

    df = (
        df.set_index("timestamp")
        .reindex(indice_completo)
        .rename_axis("timestamp")
        .reset_index()
    )

    # As linhas criadas nascem sem data e hora: recria a partir do timestamp
    df["data"] = df["timestamp"].dt.strftime("%Y-%m-%d")
    df["hora_utc"] = df["timestamp"].dt.strftime("%H%M")

    total_horas = len(df)
    total_ausentes = int(tabela_horas["ausentes"].sum())

    registrar()
    registrar("--- Horas ausentes nos arquivos originais ---")
    registrar(
        f"Total de horas esperadas: {total_horas} | "
        f"ausentes: {total_ausentes} "
        f"({total_ausentes / total_horas * 100:.2f}%)"
    )
    registrar(tabela_horas.to_string())

    # =====================================
    # 10. CONTROLE DE QUALIDADE (FILTROS HEURÍSTICOS)
    # =====================================

    t = "temperatura_ar_c"
    u = "umidade_relativa_pct"
    v = "velocidade_vento_ms"
    r = "rajada_vento_ms"

    registrar()
    registrar("--- Controle de qualidade ---")

    # Filtro 1: temperatura fora de 0 a 50 °C
    mascara = (df[t] < 0) | (df[t] > 50)
    registrar(f"QC1 temperatura fora de [0, 50] °C: {int(mascara.sum())}")
    casos = df.loc[mascara, ["timestamp", t]].assign(anterior=df[t].shift(1)[mascara])
    registrar(casos.to_string(index=False))
    df.loc[mascara, t] = np.nan

    # Filtro 2: umidade fora de 5% a 100%
    mascara = (df[u] < 5) | (df[u] > 100)
    registrar(f"QC2 umidade fora de [5, 100] %: {int(mascara.sum())}")
    df.loc[mascara, u] = np.nan

    # Filtro 3: velocidade do vento maior que a rajada
    mascara = df[v] > df[r]
    registrar(
        f"QC3 velocidade do vento > rajada (horas afetadas): "
        f"{int(mascara.sum())}"
    )
    df.loc[mascara, [v, r]] = np.nan

    # Filtro 4: salto de temperatura maior que 15 °C em 1 hora
    # (só compara horas consecutivas, graças à reindexação)
    mascara = df[t].diff().abs() > 15
    registrar(
        f"QC4 variação de temperatura > 15 °C em 1 h: "
        f"{int(mascara.sum())}"
    )
    df.loc[mascara, t] = np.nan

    # =====================================
    # 11. INTERPOLAÇÃO DE LACUNAS CURTAS
    # =====================================

    registrar()
    registrar(
        f"--- Interpolação linear (lacunas de até "
        f"{LIMITE_LACUNA_HORAS} h) ---"
    )

    linhas_interp = []

    for coluna in VARIAVEIS_INTERPOLAR:
        nulos_antes = int(df[coluna].isna().sum())

        df[coluna] = interpolar_lacunas_curtas(df[coluna])

        nulos_depois = int(df[coluna].isna().sum())
        interpolados = nulos_antes - nulos_depois

        linhas_interp.append({
            "variavel": coluna,
            "nulos_antes": nulos_antes,
            "interpolados": interpolados,
            "%_do_total_de_horas": round(
                interpolados / total_horas * 100, 3
            ),
            "nulos_restantes": nulos_depois,
        })

    registrar(pd.DataFrame(linhas_interp).to_string(index=False))

    # =====================================
    # 12. RESUMO FINAL
    # =====================================

    registrar()
    registrar("--- Resumo final (base horária) ---")
    registrar(f"Total de horas: {total_horas}")
    registrar(
        f"Período: {df['timestamp'].min()} até {df['timestamp'].max()}"
    )

    nulos_finais = pd.DataFrame({
        "nulos": df[VARIAVEIS_EXPERIMENTO].isna().sum(),
        "%": (
            df[VARIAVEIS_EXPERIMENTO].isna().mean() * 100
        ).round(2),
    })
    registrar("Valores ausentes finais por variável:")
    registrar(nulos_finais.to_string())

    Path(ARQUIVO_RELATORIO).write_text(
        "\n".join(relatorio),
        encoding="utf-8"
    )
    print(f"\nRelatório salvo em {ARQUIVO_RELATORIO}")

    return df