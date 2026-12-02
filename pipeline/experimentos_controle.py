"""Experimentos do EXPERIMENTO DE CONTROLE (anos anteriores a 2020).

Usa exatamente os mesmos métodos, cenários, grades e sementes do experimentos.py,
mas lê a tabela `base_diaria_controle` (gerada por daily_controle.py) e grava tudo
em `resultados_controle/`. Os resultados do experimento principal não são alterados.
Uso: python experimentos_controle.py
"""
import experimentos

TABELA = "base_diaria_controle"
PASTA = experimentos.RAIZ / "resultados_controle"


def main():
    import duckdb
    with duckdb.connect(str(experimentos.CAMINHO_BANCO), read_only=True) as con:
        base = con.execute(f"SELECT * FROM {TABELA}").df()
    base = base[base["split"].isin(experimentos.DIVISOES)]   # descarta os anos "fora"
    experimentos.rodar(base, PASTA)

    # Corrige os textos fixos do relatório para os anos do controle
    arq = PASTA / "relatorio_experimentos.txt"
    texto = arq.read_text(encoding="utf-8")
    texto = texto.replace("TESTE (2024-2025)", "TESTE (2017-2018)")
    texto = texto.replace("Arquivos gerados em resultados/", "Arquivos gerados em resultados_controle/")
    texto = texto.replace("RELATÓRIO DOS EXPERIMENTOS",
                          "RELATÓRIO DOS EXPERIMENTOS - CONTROLE (treino 2003-2014, validação 2015-2016, "
                          "teste 2017-2018)", 1)
    arq.write_text(texto, encoding="utf-8")


if __name__ == "__main__":
    main()
