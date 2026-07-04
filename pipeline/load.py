import duckdb


def load(df):

    conexao = duckdb.connect("meteorologia.duckdb")

    conexao.register("df", df)

    conexao.execute("""
        CREATE OR REPLACE TABLE dados_meteorologicos AS
        SELECT *
        FROM df
    """)

    conexao.close()

    print("Dados salvos no DuckDB.")