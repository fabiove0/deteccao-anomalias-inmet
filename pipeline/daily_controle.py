"""Base diária do EXPERIMENTO DE CONTROLE (anos anteriores a 2020).

Reaproveita todas as funções do daily.py, mudando só a divisão temporal:
  treino e referência do rótulo: 2003-2014 | validação: 2015-2016 | teste: 2017-2018
Os anos de 2019 em diante ficam fora (split = "fora").
Os limiares do rótulo são recalculados com o período 2003-2014.

Grava a tabela `base_diaria_controle` (a `base_diaria` do experimento principal não é alterada)
e o relatório `relatorio_base_diaria_controle.txt`.
Uso: python daily_controle.py
"""
import numpy as np

import daily

FIM_TREINO, FIM_VALIDACAO, FIM_TESTE = 2014, 2016, 2018
TABELA = "base_diaria_controle"
RELATORIO = "relatorio_base_diaria_controle.txt"


def dividir_controle(index):
    ano = index.year
    return np.select([ano <= FIM_TREINO, ano <= FIM_VALIDACAO, ano <= FIM_TESTE],
                     ["treino", "validacao", "teste"], default="fora")


# Ajusta o daily.py só durante esta execução (o arquivo original não é modificado)
daily.FIM_TREINO = FIM_TREINO
daily.FIM_VALIDACAO = FIM_VALIDACAO
daily.dividir = dividir_controle
daily.TABELA_DIARIA = TABELA


def main():
    import duckdb
    with duckdb.connect(str(daily.CAMINHO_BANCO), read_only=True) as con:
        horario = con.execute(f'SELECT * FROM {daily.TABELA_HORARIA} ORDER BY "timestamp"').df()
    d, relatorio = daily.construir_base_diaria(horario)
    texto = "\n".join(relatorio).replace("2003-2020", f"2003-{FIM_TREINO}")
    texto = (f"EXPERIMENTO DE CONTROLE: treino 2003-{FIM_TREINO}, validação {FIM_TREINO + 1}-{FIM_VALIDACAO}, "
             f"teste {FIM_VALIDACAO + 1}-{FIM_TESTE} (anos posteriores ficam fora)\n\n" + texto)
    print(texto)
    with open(RELATORIO, "w", encoding="utf-8") as f:
        f.write(texto + "\n")
    daily.salvar_base_diaria(d)


if __name__ == "__main__":
    main()
