"""Gera as figuras do Capítulo 4 a partir dos CSVs salvos por experimentos.py.
 
Não treina nada: só lê a pasta `resultados/` e grava PNGs em `resultados/figuras/`.
Uso: python graficos.py            (procura ../resultados)
     python graficos.py caminho    (outra pasta de resultados)
"""
import re
import sys
from pathlib import Path
 
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.text import Text
from matplotlib.ticker import ScalarFormatter
from sklearn.metrics import precision_recall_curve
 
RAIZ = Path(__file__).resolve().parent.parent
PASTA = Path(sys.argv[1]) if len(sys.argv) > 1 else RAIZ / "resultados"
FIG = PASTA / "figuras"
FIG.mkdir(parents=True, exist_ok=True)
 
# Cor fixa por algoritmo (a mesma em todas as figuras)
ALGS = ["isolation_forest", "lof", "zscore"]
NOME = {"isolation_forest": "Isolation Forest", "lof": "LOF", "zscore": "Z-score"}
COR = {"isolation_forest": "#257de0", "lof": "#f47230", "zscore": "#00b894"}
CINZA, TEXTO = "#8a8a8a", "#191919"
NOME_CEN = {1: "Cenário 1\n(diário)", 2: "Cenário 2\n(+ sazonal)", 3: "Cenário 3\n(+ histórico)"}
NOME_COND = {"cond_tmax": "Calor", "cond_umin": "Umidade\nbaixa",
             "cond_tmin": "Frio", "cond_rajada": "Rajada", "cond_precip": "Chuva\nintensa"}
 
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": CINZA, "axes.labelcolor": TEXTO, "text.color": TEXTO,
    "xtick.color": TEXTO, "ytick.color": TEXTO,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False,
})
 
final = pd.read_csv(PASTA / "metricas_finais.csv")
grade = pd.read_csv(PASTA / "grade_hiperparametros.csv")
cond = pd.read_csv(PASTA / "revocacao_por_condicao.csv")
pont = pd.read_csv(PASTA / "pontuacoes_diarias.csv", parse_dates=["data"])
sem = pd.read_csv(PASTA / "robustez_sementes_iforest.csv")
teste = final[final["divisao"] == "teste"]
prev_teste = teste["prevalencia"].iloc[0]
ANOS = pont.groupby("divisao")["data"].agg(lambda x: f"{x.dt.year.min()}–{x.dt.year.max()}").to_dict()
INICIO_TESTE = pd.Timestamp(year=int(pont.loc[pont["divisao"] == "teste", "data"].dt.year.min()), month=1, day=1)
melhor = teste.loc[teste["pr_auc"].idxmax()]
gerados = []
 
 
_NUM = re.compile(r"(\d)\.(\d)")
 
 
def virgula_decimal(fig):
    """Troca o ponto decimal por vírgula em eixos, rótulos e legendas (padrão ABNT)."""
    fig.canvas.draw()
    for ax in fig.axes:
        for eixo, get_lim, set_lim in ((ax.xaxis, ax.get_xlim, ax.set_xlim),
                                       (ax.yaxis, ax.get_ylim, ax.set_ylim)):
            if isinstance(eixo.get_major_formatter(), ScalarFormatter):
                lim = get_lim()
                rotulos = [t.get_text().replace(".", ",") for t in eixo.get_ticklabels()]
                eixo.set_ticks(eixo.get_ticklocs(), rotulos)
                set_lim(lim)
    for t in fig.findobj(Text):
        t.set_text(_NUM.sub(r"\1,\2", t.get_text()))
 
 
def salvar(fig, nome):
    virgula_decimal(fig)
    fig.savefig(FIG / nome)
    plt.close(fig)
    gerados.append(nome)
 
 
def barras(ax, tabela, valor, rotulo_fmt="{:.2f}"):
    """Barras agrupadas: cenário no eixo x, uma barra por algoritmo."""
    largura = 0.26
    x = np.arange(len(NOME_CEN))
    for i, alg in enumerate(ALGS):
        v = tabela[tabela["algoritmo"] == alg].set_index("cenario").reindex(NOME_CEN)[valor].values
        b = ax.bar(x + (i - 1) * largura, v, largura * 0.92, color=COR[alg], label=NOME[alg])
        ax.bar_label(b, [rotulo_fmt.format(z) for z in v], padding=2, fontsize=8)
    ax.set_xticks(x, NOME_CEN.values())
 
 
# 1) PR-AUC no teste ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 4.2))
barras(ax, teste, "pr_auc")
ax.axhline(prev_teste, color=CINZA, ls="--", lw=1.2, label=f"Acaso (prevalência = {prev_teste:.2f})")
ax.set_ylim(0, max(0.8, teste["pr_auc"].max() + 0.15))
ax.set_ylabel(f"PR-AUC no teste ({ANOS['teste']})")
ax.set_title("PR-AUC por algoritmo e cenário")
ax.legend(ncol=2, loc="upper left", fontsize=8)
salvar(fig, "01_pr_auc_teste.png")
 
# 2) Validação x teste ----------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, div, tit in zip(axs, ["validacao", "teste"], [f"Validação ({ANOS['validacao']})", f"Teste ({ANOS['teste']})"]):
    t = final[final["divisao"] == div]
    barras(ax, t, "pr_auc")
    ax.axhline(t["prevalencia"].iloc[0], color=CINZA, ls="--", lw=1.2)
    ax.set_title(tit)
axs[0].set_ylabel("PR-AUC")
axs[0].set_ylim(0, 0.9)
axs[0].legend(ncol=3, loc="upper left")
fig.suptitle("PR-AUC na validação e no teste (linha tracejada = acaso)", fontweight="bold")
salvar(fig, "02_pr_auc_validacao_teste.png")
 
# 3) Curvas precisão-revocação no teste, uma por cenário -------------------------------
fig, axs = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
for ax, cen in zip(axs, NOME_CEN):
    for alg in ALGS:
        p = pont[(pont["divisao"] == "teste") & (pont["cenario"] == cen) & (pont["algoritmo"] == alg)]
        prec, rec, _ = precision_recall_curve(p["evento_extremo"], p["pontuacao"])
        auc = teste[(teste["cenario"] == cen) & (teste["algoritmo"] == alg)]["pr_auc"].iloc[0]
        ax.step(rec, prec, where="post", color=COR[alg], lw=2, label=f"{NOME[alg]} ({auc:.2f})")
        # ponto de operação (limiar escolhido na validação)
        linha = teste[(teste["cenario"] == cen) & (teste["algoritmo"] == alg)].iloc[0]
        ax.plot(linha["revocacao"], linha["precisao"], "o", ms=8, color=COR[alg],
                mec="white", mew=1.5)
    ax.axhline(prev_teste, color=CINZA, ls="--", lw=1)
    ax.set_title(NOME_CEN[cen].replace("\n", " "))
    ax.set_xlabel("Revocação")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper right", fontsize=8, title="PR-AUC", title_fontsize=8)
axs[0].set_ylabel("Precisão")
fig.suptitle("Curvas precisão-revocação no teste (círculo = limiar escolhido na validação)",
             fontweight="bold")
salvar(fig, "03_curvas_precisao_revocacao.png")
 
# 4) Precisão, revocação e F1 no teste --------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
for ax, (met, tit) in zip(axs, [("precisao", "Precisão"), ("revocacao", "Revocação"), ("f1", "F1-score")]):
    barras(ax, teste, met)
    ax.set_title(tit)
    ax.set_ylim(0, 1.15)
axs[2].axhline(teste["n_eventos"].iloc[0] * 2 / (teste["n_dias"].iloc[0] + teste["n_eventos"].iloc[0]),
               color=CINZA, ls="--", lw=1.2, label="F1 de marcar todos os dias")
axs[2].legend(loc="upper left", fontsize=8)
axs[0].legend(ncol=1, loc="upper left", fontsize=8)
fig.suptitle("Métricas no limiar escolhido na validação (teste)", fontweight="bold")
salvar(fig, "04_precisao_revocacao_f1.png")
 
# 5) Proporção de dias em alarme --------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 4.2))
t = teste.assign(pct=teste["pct_alarmes"] * 100)
barras(ax, t, "pct", "{:.0f}%")
ax.axhline(prev_teste * 100, color=CINZA, ls="--", lw=1.2,
           label=f"Dias realmente extremos ({prev_teste:.0%})")
ax.set_ylim(0, 125)
ax.set_ylabel("% dos dias de teste com alarme")
ax.set_title("Quantos dias cada modelo sinalizou")
ax.legend(ncol=2, loc="upper left", fontsize=8)
salvar(fig, "05_proporcao_alarmes.png")
 
# 6) Escolha dos hiperparâmetros -------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
cores_cen = {1: "#257de0", 2: "#f47230", 3: "#00b894"}
lof = grade[grade["algoritmo"] == "lof"]
for cen in NOME_CEN:
    g = lof[lof["cenario"] == cen].sort_values("param_n_neighbors")
    axs[0].plot(g["param_n_neighbors"], g["pr_auc_validacao"], "-o", color=cores_cen[cen], lw=2,
                ms=5, label=NOME_CEN[cen].replace("\n", " "))
    m = g.loc[g["pr_auc_validacao"].idxmax()]
    axs[0].plot(m["param_n_neighbors"], m["pr_auc_validacao"], "o", ms=11, mfc="none",
                mec=cores_cen[cen], mew=2)
axs[0].set_xscale("log")
ticks = sorted(lof["param_n_neighbors"].unique())
axs[0].set_xticks(ticks, [str(int(t)) for t in ticks])
axs[0].minorticks_off()
axs[0].set_xlabel("n_neighbors (escala log)")
axs[0].set_ylabel("PR-AUC na validação")
axs[0].set_title("LOF: tamanho da vizinhança")
axs[0].legend(fontsize=8)
ifo = grade[grade["algoritmo"] == "isolation_forest"]
for cen in NOME_CEN:
    g = ifo[ifo["cenario"] == cen].groupby("param_max_samples")["pr_auc_validacao"].max()
    axs[1].plot(g.index, g.values, "-o", color=cores_cen[cen], lw=2, ms=5,
                label=NOME_CEN[cen].replace("\n", " "))
axs[1].set_xscale("log", base=2)
axs[1].set_xticks(g.index, [str(int(v)) for v in g.index])
axs[1].minorticks_off()
axs[1].set_xlabel("max_samples (melhor combinação dos demais parâmetros)")
axs[1].set_title("Isolation Forest: amostras por árvore")
axs[1].legend(fontsize=8)
fig.suptitle("Seleção de hiperparâmetros na validação (círculo aberto = escolhido)", fontweight="bold")
salvar(fig, "06_selecao_hiperparametros.png")
 
# 7) Revocação por tipo de evento -------------------------------------------------------
c = cond[(cond["divisao"] == "teste") & (cond["dias_com_condicao"] > 0)]
conds = [k for k in NOME_COND if k in set(c["condicao"])]
n_dias = c.groupby("condicao")["dias_com_condicao"].first()
fig, axs = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
for ax, cen in zip(axs, NOME_CEN):
    x = np.arange(len(conds))
    for i, alg in enumerate(ALGS):
        v = c[(c["cenario"] == cen) & (c["algoritmo"] == alg)].set_index("condicao").reindex(conds)["revocacao"]
        ax.bar(x + (i - 1) * 0.26, v.values, 0.24, color=COR[alg], label=NOME[alg])
    ax.set_xticks(x, [f"{NOME_COND[k]}\n(n={n_dias[k]})" for k in conds], fontsize=8)
    ax.set_title(NOME_CEN[cen].replace("\n", " "))
    ax.set_ylim(0, 1.1)
axs[0].set_ylabel("Fração detectada (revocação)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=9)
fig.suptitle("Que tipo de evento extremo cada modelo encontrou (teste)", fontweight="bold")
salvar(fig, "07_revocacao_por_condicao.png")
 
# 8) Prevalência do rótulo por ano -----------------------------------------------------
um = pont[(pont["cenario"] == 1) & (pont["algoritmo"] == "zscore")].copy()
um["ano"] = um["data"].dt.year
anual = um.groupby("ano").agg(prev=("evento_extremo", "mean"), dias=("evento_extremo", "size"),
                              divisao=("divisao", "first"))
cor_div = {"treino": "#257de0", "validacao": "#f47230", "teste": "#00b894"}
nome_div = {"treino": "Treino", "validacao": "Validação", "teste": "Teste"}
fig, ax = plt.subplots(figsize=(11, 4))
for div, g in anual.groupby("divisao"):
    b = ax.bar(g.index, g["prev"] * 100, 0.8, color=cor_div[div], label=nome_div[div])
    for ano, r in g.iterrows():
        if r["dias"] < 100:
            ax.text(ano, r["prev"] * 100 + 1.5, f"n={r['dias']}", ha="center", fontsize=7, color=CINZA)
ax.axhline(um.loc[um["divisao"] == "treino", "evento_extremo"].mean() * 100, color=CINZA, ls="--", lw=1,
           label="Proporção no treino (todos os dias)")
ax.set_ylabel("% de dias com evento extremo")
ax.set_xticks(anual.index, anual.index, rotation=90)
ax.set_title("Proporção de dias extremos por ano (n = dias usáveis, quando < 100)")
handles, labels = ax.get_legend_handles_labels()
ordem = [labels.index(n) for n in ["Treino", "Validação", "Teste", "Proporção no treino (todos os dias)"] if n in labels]
ax.set_ylim(0, anual["prev"].max() * 100 + 8)
ax.legend([handles[i] for i in ordem], [labels[i] for i in ordem], ncol=2, loc="upper right", fontsize=8)
salvar(fig, "08_prevalencia_por_ano.png")
 
# 9) Melhor modelo ao longo do tempo (mensal) -------------------------------------------
cen, alg = int(melhor["cenario"]), melhor["algoritmo"]
p = pont[(pont["cenario"] == cen) & (pont["algoritmo"] == alg) & (pont["divisao"] != "treino")].copy()
p["mes"] = p["data"].dt.to_period("M").dt.to_timestamp()
mensal = p.groupby("mes").agg(eventos=("evento_extremo", "mean"), alarmes=("alarme", "mean"))
mensal = mensal.reindex(pd.date_range(mensal.index.min(), mensal.index.max(), freq="MS"))  # buracos
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(mensal.index, mensal["eventos"] * 100, "-o", color=TEXTO, lw=2, ms=4, label="Dias extremos (rótulo)")
ax.plot(mensal.index, mensal["alarmes"] * 100, "-o", color=COR[alg], lw=2, ms=4,
        label=f"Alarmes do {NOME[alg]}")
ax.axvline(INICIO_TESTE, color=CINZA, ls=":", lw=1.2)
ax.text(INICIO_TESTE + pd.Timedelta(days=20), 103, "teste →", fontsize=8, color=CINZA)
ax.text(INICIO_TESTE - pd.Timedelta(days=20), 103, "← validação", fontsize=8, color=CINZA, ha="right")
ax.set_ylim(0, 110)
ax.set_ylabel("% dos dias do mês")
ax.set_title(f"Melhor modelo ({NOME[alg]}, cenário {cen}): alarmes x dias extremos por mês")
ax.legend(loc="upper left", bbox_to_anchor=(0, -0.1), ncol=2, fontsize=9)
salvar(fig, "09_melhor_modelo_mensal.png")
 
# 10) Matriz de confusão do melhor modelo ------------------------------------------------
mc = np.array([[melhor["verdadeiros_negativos"], melhor["falsos_positivos"]],
               [melhor["falsos_negativos"], melhor["verdadeiros_positivos"]]])
fig, ax = plt.subplots(figsize=(4.6, 4))
ax.imshow(mc, cmap="Blues", vmin=0)
ax.grid(False)
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{mc[i, j]}\n({mc[i, j] / mc.sum():.0%})", ha="center", va="center",
                color="white" if mc[i, j] > mc.max() * 0.6 else TEXTO, fontsize=11)
ax.set_xticks([0, 1], ["Normal", "Alarme"])
ax.set_yticks([0, 1], ["Normal", "Extremo"])
ax.set_xlabel("Previsto pelo modelo")
ax.set_ylabel("Rótulo de referência")
ax.set_title(f"{NOME[alg]}, cenário {cen} (teste)")
salvar(fig, "10_matriz_confusao_melhor.png")
 
# 11) Robustez a sementes --------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4))
for cen in NOME_CEN:
    v = sem[sem["cenario"] == cen]["pr_auc_teste"]
    ax.scatter(np.full(len(v), cen) + np.linspace(-0.08, 0.08, len(v)), v, color=COR["isolation_forest"],
               s=40, alpha=0.7, label="outras sementes" if cen == 1 else None)
    escolhido = teste[(teste["cenario"] == cen) & (teste["algoritmo"] == "isolation_forest")]["pr_auc"].iloc[0]
    ax.plot(cen, escolhido, "D", color=TEXTO, ms=8, label="semente 42 (reportada)" if cen == 1 else None)
ax.axhline(prev_teste, color=CINZA, ls="--", lw=1.2)
ax.set_xticks(list(NOME_CEN), NOME_CEN.values())
ax.set_ylim(prev_teste - 0.05, teste["pr_auc"].max() + 0.08)
ax.set_ylabel("PR-AUC no teste")
ax.set_title("Isolation Forest: variação por semente aleatória")
ax.legend(fontsize=8, loc="upper right")
salvar(fig, "11_robustez_sementes.png")
 
print(f"{len(gerados)} figuras salvas em {FIG}:")
for n in gerados:
    print("  ", n)
 