import duckdb


conexao = duckdb.connect("meteorologia.duckdb")

resultado = conexao.execute("""
    SELECT
        YEAR(timestamp) AS ano,
        COUNT(*) AS total,

        ROUND(
            100.0 * (COUNT(*) - COUNT(temperatura_ar_c)) / COUNT(*),
            2
        ) AS temperatura_nulos_pct,

        ROUND(
            100.0 * (COUNT(*) - COUNT(precipitacao_mm)) / COUNT(*),
            2
        ) AS precipitacao_nulos_pct,

        ROUND(
            100.0 * (COUNT(*) - COUNT(pressao_estacao_hpa)) / COUNT(*),
            2
        ) AS pressao_nulos_pct,

        ROUND(
            100.0 * (COUNT(*) - COUNT(umidade_relativa_pct)) / COUNT(*),
            2
        ) AS umidade_nulos_pct,

        ROUND(
            100.0 * (COUNT(*) - COUNT(velocidade_vento_ms)) / COUNT(*),
            2
        ) AS vento_nulos_pct,

        ROUND(
            100.0 * (COUNT(*) - COUNT(radiacao_global_kjm2)) / COUNT(*),
            2
        ) AS radiacao_nulos_pct

    FROM dados_meteorologicos

    GROUP BY ano
    ORDER BY ano
""").df()

print(resultado.to_string(index=False))

conexao.close()