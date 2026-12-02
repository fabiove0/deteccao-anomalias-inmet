from pathlib import Path
 
import duckdb
 
 
# O banco fica na raiz do projeto, independente de onde o comando é executado
RAIZ = Path(__file__).resolve().parent.parent
CAMINHO_BANCO = RAIZ / "meteorologia.duckdb"
TABELA = "dados_meteorologicos"
 
 
def load(df):
    with duckdb.connect(str(CAMINHO_BANCO)) as conexao:
        conexao.register("df", df)
 
        conexao.execute(f"""
            CREATE OR REPLACE TABLE {TABELA} AS
            SELECT *
            FROM df
        """)
 
        conexao.unregister("df")
 
        # Confere o que realmente foi gravado
        total, inicio, fim = conexao.execute(f"""
            SELECT COUNT(*), MIN("timestamp"), MAX("timestamp")
            FROM {TABELA}
        """).fetchone()
 
    if total != len(df):
        raise ValueError(
            f"Linhas gravadas ({total}) diferentes do DataFrame ({len(df)})."
        )
 
    print(f"Dados salvos em {CAMINHO_BANCO}")
    print(f"Tabela '{TABELA}': {total} linhas, de {inicio} até {fim}")
 