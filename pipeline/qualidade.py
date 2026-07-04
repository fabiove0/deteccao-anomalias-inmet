import duckdb


conexao = duckdb.connect("meteorologia.duckdb")

colunas = [
    "precipitacao_mm",
    "temperatura_ar_c",
    "temperatura_orvalho_c",
    "umidade_relativa_pct",
    "pressao_estacao_hpa",
    "velocidade_vento_ms",
    "rajada_vento_ms",
    "direcao_vento_graus",
    "radiacao_global_kjm2"
]

total = conexao.execute("""
    SELECT COUNT(*)
    FROM dados_meteorologicos
""").fetchone()[0]

print(f"Total de registros: {total}\n")

for coluna in colunas:
    resultado = conexao.execute(f"""
        SELECT
            COUNT(*) - COUNT({coluna}) AS nulos,
            COUNT({coluna}) AS preenchidos
        FROM dados_meteorologicos
    """).fetchone()

    nulos = resultado[0]
    preenchidos = resultado[1]
    percentual = nulos / total * 100

    print(
        f"{coluna}: "
        f"{nulos} nulos "
        f"({percentual:.2f}%), "
        f"{preenchidos} preenchidos"
    )

conexao.close()