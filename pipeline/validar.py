import duckdb


conexao = duckdb.connect("meteorologia.duckdb")

# Quantidade de linhas
total = conexao.execute("""
    SELECT COUNT(*)
    FROM dados_meteorologicos
""").fetchone()[0]

print("Total de registros:", total)


# Primeiras linhas
print("\nPrimeiras linhas:")
print(
    conexao.execute("""
        SELECT *
        FROM dados_meteorologicos
        ORDER BY timestamp
        LIMIT 5
    """).df()
)


# Últimas linhas
print("\nÚltimas linhas:")
print(
    conexao.execute("""
        SELECT *
        FROM dados_meteorologicos
        ORDER BY timestamp DESC
        LIMIT 5
    """).df()
)


# Lista de colunas
print("\nColunas:")
print(
    conexao.execute("""
        DESCRIBE dados_meteorologicos
    """).df()
)


# Período dos dados
print("\nPeríodo:")
print(
    conexao.execute("""
        SELECT
            MIN(timestamp) AS inicio,
            MAX(timestamp) AS fim
        FROM dados_meteorologicos
    """).df()
)


# Quantidade de timestamps duplicados
print("\nTimestamps duplicados:")
print(
    conexao.execute("""
        SELECT COUNT(*) AS duplicados
        FROM (
            SELECT timestamp
            FROM dados_meteorologicos
            GROUP BY timestamp
            HAVING COUNT(*) > 1
        )
    """).df()
)


conexao.close()