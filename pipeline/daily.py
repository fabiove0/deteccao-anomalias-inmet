"""Base diária: agregação, completude, rótulo, atributos dos 3 cenários e divisão temporal.

Lê a tabela horária `dados_meteorologicos` do DuckDB (gerada por load.py), grava a tabela
`base_diaria` no mesmo banco e escreve `relatorio_base_diaria.txt`.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
CAMINHO_BANCO = RAIZ / "meteorologia.duckdb"
TABELA_HORARIA = "dados_meteorologicos"
TABELA_DIARIA = "base_diaria"
ARQUIVO_RELATORIO = "relatorio_base_diaria.txt"

VARIAVEIS_HORARIAS = [
    "precipitacao_mm", "temperatura_ar_c", "umidade_relativa_pct",
    "pressao_estacao_hpa", "velocidade_vento_ms", "rajada_vento_ms",
]

MIN_HORAS = 18             # 75% de 24 h, nas seis variáveis
FIM_TREINO = 2020          # treino e referência: 2003-2020
FIM_VALIDACAO = 2023       # validação: 2021-2023; teste: 2024-2025
LIMITE_CHUVA_MM = 1.0      # percentil de precipitação só entre dias com chuva >= 1 mm
MIN_DIAS_JANELA = 7        # 7 = exige os 7 dias anteriores (como na metodologia)

# Agregações diárias: nome_novo = (coluna horária, função)
AGREGACOES = {
    "temp_media": ("temperatura_ar_c", "mean"),
    "temp_max": ("temperatura_ar_c", "max"),
    "temp_min": ("temperatura_ar_c", "min"),
    "umid_media": ("umidade_relativa_pct", "mean"),
    "umid_min": ("umidade_relativa_pct", "min"),
    "pressao_media": ("pressao_estacao_hpa", "mean"),
    "precip_total": ("precipitacao_mm", "sum"),
    "vento_medio": ("velocidade_vento_ms", "mean"),
    "vento_max": ("velocidade_vento_ms", "max"),
    "rajada_max": ("rajada_vento_ms", "max"),
}

# Cenário 1: variáveis diárias (a pressão entra como desvio em relação à mediana do ano)
CENARIO_1 = [
    "temp_media", "temp_max", "temp_min", "umid_media", "umid_min",
    "pressao_desvio_ano", "precip_total", "vento_medio", "vento_max", "rajada_max",
]
CENARIO_2 = CENARIO_1 + ["mes_sin", "mes_cos"]
ATRIBUTOS_HISTORICOS = [
    "temp_media_lag1", "pressao_desvio_ano_lag1", "precip_total_lag1", "rajada_max_lag1",
    "temp_media_mm7", "pressao_desvio_ano_mm7", "rajada_max_mm7",
    "precip_acum7",
]
CENARIO_3 = CENARIO_2 + ATRIBUTOS_HISTORICOS
CENARIOS = {1: CENARIO_1, 2: CENARIO_2, 3: CENARIO_3}

CONDICOES = ["cond_precip", "cond_tmax", "cond_tmin", "cond_umin", "cond_rajada"]


def agregar_dias(horario):
    """Agrega horas em dias (dia UTC) e marca os dias com 18 h em todas as variáveis."""
    if "timestamp" in horario.columns:
        horario = horario.set_index("timestamp")
    horario = horario.sort_index()
    dia = horario.index.floor("D")

    diario = horario.groupby(dia).agg(**AGREGACOES)
    horas_validas = horario[VARIAVEIS_HORARIAS].notna().groupby(dia).sum()

    calendario = pd.date_range(diario.index.min(), diario.index.max(), freq="D")
    diario = diario.reindex(calendario)
    horas_validas = horas_validas.reindex(calendario).fillna(0)

    diario["dia_valido"] = (horas_validas >= MIN_HORAS).all(axis=1)
    # Dia que não atende ao critério é removido por inteiro (valores viram NaN, linha fica no calendário
    # para que shift/rolling respeitem os dias de calendário e não "pulem" os dias removidos).
    diario.loc[~diario["dia_valido"], list(AGREGACOES)] = np.nan
    diario.index.name = "data"
    return diario, horas_validas


def normalizar_pressao(diario):
    """Pressão como desvio da mediana do próprio ano (atenua mudanças de nível do sensor)."""
    mediana = diario.groupby(diario.index.year)["pressao_media"].transform("median")
    diario["pressao_desvio_ano"] = diario["pressao_media"] - mediana
    return diario, mediana.groupby(diario.index.year).first()


def criar_atributos(diario, min_dias_janela=MIN_DIAS_JANELA):
    """Sazonais e históricos. shift(1) vem antes da janela: o próprio dia nunca entra."""
    d = diario.copy()
    d["mes_sin"] = np.sin(2 * np.pi * d.index.month / 12)
    d["mes_cos"] = np.cos(2 * np.pi * d.index.month / 12)
    for col in ["temp_media", "pressao_desvio_ano", "precip_total", "rajada_max"]:
        d[f"{col}_lag1"] = d[col].shift(1)
    for col in ["temp_media", "pressao_desvio_ano", "rajada_max"]:
        d[f"{col}_mm7"] = d[col].shift(1).rolling(7, min_periods=min_dias_janela).mean()
    # acumulado de 7 dias = média dos dias válidos x 7 (igual à soma quando há 7 dias válidos)
    d["precip_acum7"] = d["precip_total"].shift(1).rolling(7, min_periods=min_dias_janela).mean() * 7
    return d


def marcar_usaveis(d):
    return d["dia_valido"] & d[CENARIO_3].notna().all(axis=1)


def calcular_limiares(d):
    """Percentis mensais no período de referência. Precipitação: só dias com chuva >= 1 mm."""
    ref = d[d["dia_valido"] & (d.index.year <= FIM_TREINO)]
    chuvosos = ref[ref["precip_total"] >= LIMITE_CHUVA_MM]
    mes_ref, mes_chuva = ref.index.month, chuvosos.index.month
    lim = pd.DataFrame({
        "q95_precip": chuvosos.groupby(mes_chuva)["precip_total"].quantile(0.95),
        "q95_tmax": ref.groupby(mes_ref)["temp_max"].quantile(0.95),
        "q05_tmin": ref.groupby(mes_ref)["temp_min"].quantile(0.05),
        "q05_umin": ref.groupby(mes_ref)["umid_min"].quantile(0.05),
        "q95_rajada": ref.groupby(mes_ref)["rajada_max"].quantile(0.95),
        "dias_ref": ref.groupby(mes_ref).size(),
        "dias_chuvosos_ref": chuvosos.groupby(mes_chuva).size(),
    }).reindex(range(1, 13))
    lim.index.name = "mes"
    return lim


def rotular(d, lim):
    t = lim.reindex(d.index.month)
    t.index = d.index
    cond = pd.DataFrame(index=d.index)
    cond["cond_precip"] = d["precip_total"] >= t["q95_precip"]
    cond["cond_tmax"] = d["temp_max"] >= t["q95_tmax"]
    cond["cond_tmin"] = d["temp_min"] <= t["q05_tmin"]
    cond["cond_umin"] = d["umid_min"] <= t["q05_umin"]
    cond["cond_rajada"] = d["rajada_max"] >= t["q95_rajada"]
    d = d.join(cond)
    # Comparações com NaN dão False: dias removidos ficam 0, mas só valem os dias com usavel == True.
    d["evento_extremo"] = cond.any(axis=1).astype(int)
    return d


def dividir(index):
    ano = index.year
    return np.select([ano <= FIM_TREINO, ano <= FIM_VALIDACAO], ["treino", "validacao"], default="teste")


def construir_base_diaria(horario):
    """Devolve (base_diaria, linhas_do_relatorio)."""
    rel = []
    def registrar(txt=""):
        rel.append(str(txt))

    diario, horas_validas = agregar_dias(horario)
    diario, mediana_ano = normalizar_pressao(diario)
    d = criar_atributos(diario)
    d["usavel"] = marcar_usaveis(d)
    d["split"] = dividir(d.index)
    lim = calcular_limiares(d)
    d = rotular(d, lim)

    # ---------- Relatório ----------
    registrar("RELATÓRIO DA BASE DIÁRIA")
    registrar(f"Período: {d.index.min().date()} a {d.index.max().date()} (dia UTC)")
    registrar(f"Regra de completude: >= {MIN_HORAS} h em cada uma das 6 variáveis")
    registrar(f"Janelas móveis: mínimo de {MIN_DIAS_JANELA} dias válidos entre os 7 anteriores")

    registrar("\n1) Retenção de dias por ano")
    por_ano = pd.DataFrame({
        "dias_calendario": d.groupby(d.index.year).size(),
        "dias_validos": d.groupby(d.index.year)["dia_valido"].sum(),
        "dias_usaveis_cen3": d.groupby(d.index.year)["usavel"].sum(),
    })
    por_ano["% validos"] = (por_ano["dias_validos"] / por_ano["dias_calendario"] * 100).round(1)
    por_ano["% usaveis"] = (por_ano["dias_usaveis_cen3"] / por_ano["dias_calendario"] * 100).round(1)
    registrar(por_ano.to_string())

    registrar("\n2) Retenção por divisão (dias usáveis = válidos + atributos do Cenário 3 calculáveis)")
    ordem = ["treino", "validacao", "teste"]
    por_split = pd.DataFrame({
        "dias_calendario": d.groupby("split").size(),
        "dias_validos": d.groupby("split")["dia_valido"].sum(),
        "dias_usaveis": d.groupby("split")["usavel"].sum(),
    }).reindex(ordem)
    por_split["% usaveis"] = (por_split["dias_usaveis"] / por_split["dias_calendario"] * 100).round(1)
    registrar(por_split.to_string())

    registrar("\n3) Sensibilidade ao mínimo de dias válidos na janela de 7 dias (dias usáveis)")
    linhas = {}
    for k in (7, 6, 5, 4):
        dk = criar_atributos(diario, k)
        u = marcar_usaveis(dk)
        linhas[f"min {k} de 7"] = u.groupby(d["split"]).sum().reindex(ordem)
    registrar(pd.DataFrame(linhas).T.to_string())

    registrar("\n4) Dias válidos por mês do calendário no período de referência (2003-2020)")
    registrar(lim[["dias_ref", "dias_chuvosos_ref"]].to_string())
    pior, melhor = lim["dias_ref"].idxmin(), lim["dias_ref"].idxmax()
    registrar(f"Mês com menos dias: {pior} ({int(lim.loc[pior, 'dias_ref'])}); "
              f"com mais: {melhor} ({int(lim.loc[melhor, 'dias_ref'])})")
    pouco = lim.index[lim["dias_chuvosos_ref"].fillna(0) < 30].tolist()
    if pouco:
        registrar(f"ATENÇÃO: meses com menos de 30 dias chuvosos para estimar o percentil: {pouco}")

    registrar("\n5) Limiares mensais (referência 2003-2020)")
    registrar(lim.drop(columns=["dias_ref", "dias_chuvosos_ref"]).round(2).to_string())

    registrar("\n6) Prevalência do rótulo nos dias usáveis (%)")
    u = d[d["usavel"]]
    prev = pd.DataFrame({"dias": u.groupby("split").size(),
                         "eventos": u.groupby("split")["evento_extremo"].sum(),
                         "% eventos": (u.groupby("split")["evento_extremo"].mean() * 100).round(2)}).reindex(ordem)
    registrar(prev.to_string())
    registrar("\n   Contribuição de cada condição (% dos dias usáveis que a satisfazem)")
    registrar((u.groupby("split")[CONDICOES].mean() * 100).round(2).reindex(ordem).to_string())

    registrar("\n7) Mediana anual da pressão usada na normalização (hPa)")
    registrar(mediana_ano.round(1).to_string())

    return d, rel


def salvar_base_diaria(d):
    import duckdb
    saida = d.reset_index()
    saida["data"] = saida["data"].dt.date
    with duckdb.connect(str(CAMINHO_BANCO)) as con:
        con.register("saida", saida)
        con.execute(f"CREATE OR REPLACE TABLE {TABELA_DIARIA} AS SELECT * FROM saida")
        con.unregister("saida")
        total = con.execute(f"SELECT COUNT(*) FROM {TABELA_DIARIA}").fetchone()[0]
    if total != len(saida):
        raise ValueError(f"Linhas gravadas ({total}) diferentes do DataFrame ({len(saida)}).")
    print(f"Tabela '{TABELA_DIARIA}' salva em {CAMINHO_BANCO} ({total} linhas)")


def main():
    import duckdb
    with duckdb.connect(str(CAMINHO_BANCO), read_only=True) as con:
        horario = con.execute(f'SELECT * FROM {TABELA_HORARIA} ORDER BY "timestamp"').df()
    d, relatorio = construir_base_diaria(horario)
    texto = "\n".join(relatorio)
    print(texto)
    with open(ARQUIVO_RELATORIO, "w", encoding="utf-8") as f:
        f.write(texto + "\n")
    salvar_base_diaria(d)


if __name__ == "__main__":
    main()