"""Análises complementares: por que os métodos se comportaram de forma diferente.

Lê resultados/ e resultados_controle/ e grava em resultados_comparacao/:
  - relatorio_analises_complementares.txt (todas as tabelas, com explicação)
  - analise_*.csv (as mesmas tabelas, para uso posterior)
  - 19_deslocamento_pontuacoes.png
  - 20_pr_auc_por_estacao.png
  - 21_deteccao_topo_por_tipo.png
  - 22_concordancia_metodos.png

Análises:
  1) Deslocamento: % de dias da validação e do teste com pontuação acima do P95 do treino.
     Se os modelos "estranhassem" o período novo, esse valor ficaria bem acima de 5%.
  2) PR-AUC por estação (seca: maio a outubro; chuvosa: novembro a abril).
  3) Detecção no topo: entre os k dias mais suspeitos de cada modelo (k = número de eventos),
     a precisão e a fração de cada tipo de evento encontrada. Compara os métodos com o
     mesmo número de alarmes, sem depender do limiar escolhido na validação.
  4) Concordância entre métodos: correlação de Spearman das pontuações e sobreposição
     dos k dias mais suspeitos.
  5) Pontuação (em percentil) conforme o número de condições satisfeitas pelo dia.
  6) Composição dos eventos de cada período de teste.
Uso: python analises_complementares.py
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.text import Text
from matplotlib.ticker import ScalarFormatter
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

RAIZ = Path(__file__).resolve().parent.parent
EXPERIMENTOS = {"Principal": RAIZ / "resultados", "Controle": RAIZ / "resultados_controle"}
SAIDA = RAIZ / "resultados_comparacao"
SAIDA.mkdir(exist_ok=True)

ALGS = ["isolation_forest", "lof", "zscore"]
NOME = {"isolation_forest": "Isolation Forest", "lof": "LOF", "zscore": "Z-score"}
COR = {"isolation_forest": "#257de0", "lof": "#f47230", "zscore": "#00b894"}
CINZA = "#8a8a8a"
COND = {"cond_tmax": "Calor", "cond_umin": "Umidade baixa", "cond_tmin": "Frio",
        "cond_rajada": "Rajada", "cond_precip": "Chuva intensa"}
MESES_SECA = range(5, 11)  # maio a outubro

P = {}
for nome, pasta in EXPERIMENTOS.items():
    p = pd.read_csv(pasta / "pontuacoes_diarias.csv", parse_dates=["data"])
    p["estacao"] = np.where(p["data"].dt.month.isin(MESES_SECA), "seca", "chuvosa")
    P[nome] = p
ANOS = {n: p[p["divisao"] == "teste"]["data"].dt.year.agg(["min", "max"]).astype(str).str.cat(sep="-")
        for n, p in P.items()}

rel = []
add = rel.append
pd.set_option("display.width", 200)


def sel(p, cenario, alg, divisao=None):
    x = p[(p["cenario"] == cenario) & (p["algoritmo"] == alg)]
    return x if divisao is None else x[x["divisao"] == divisao]


add("ANÁLISES COMPLEMENTARES: POR QUE OS MÉTODOS SE COMPORTARAM DE FORMA DIFERENTE")
add("Experimentos: " + "; ".join(f"{n} (teste {a})" for n, a in ANOS.items()))

# 1) Deslocamento das pontuações ---------------------------------------------------------
linhas = []
for e, p in P.items():
    for c in (1, 2, 3):
        for a in ALGS:
            x = sel(p, c, a)
            q95 = x.loc[x["divisao"] == "treino", "pontuacao"].quantile(0.95)
            for d in ("validacao", "teste"):
                linhas.append({"experimento": e, "cenario": c, "algoritmo": NOME[a], "divisao": d,
                               "pct_acima_p95_treino": (x.loc[x["divisao"] == d, "pontuacao"] > q95).mean() * 100})
desl = pd.DataFrame(linhas)
desl.to_csv(SAIDA / "analise_deslocamento.csv", index=False)
add("\n1) % de dias com pontuação acima do percentil 95 do TREINO (esperado: cerca de 5% se nada mudou)")
add(desl.pivot_table(index=["experimento", "cenario", "algoritmo"], columns="divisao",
                     values="pct_acima_p95_treino").round(1).to_string())

# 2) PR-AUC por estação -------------------------------------------------------------------
linhas = []
for e, p in P.items():
    for c in (1, 2, 3):
        for a in ALGS:
            x = sel(p, c, a, "teste")
            for est in ("seca", "chuvosa"):
                y = x[x["estacao"] == est]
                linhas.append({"experimento": e, "cenario": c, "algoritmo": NOME[a], "estacao": est,
                               "dias": len(y), "prevalencia": y["evento_extremo"].mean(),
                               "pr_auc": average_precision_score(y["evento_extremo"], y["pontuacao"])})
est = pd.DataFrame(linhas)
est.to_csv(SAIDA / "analise_pr_auc_por_estacao.csv", index=False)
add("\n2) PR-AUC no teste por estação (seca: mai-out; chuvosa: nov-abr)")
add(est.pivot_table(index=["experimento", "cenario", "algoritmo"], columns="estacao", values="pr_auc")
    .round(3).to_string())
add("   Prevalência e dias por estação:")
add(est[(est["cenario"] == 1) & (est["algoritmo"] == "Z-score")][["experimento", "estacao", "dias", "prevalencia"]]
    .round(3).to_string(index=False))

# 3) Detecção no topo -------------------------------------------------------------------
linhas = []
for e, p in P.items():
    for c in (1, 2, 3):
        for a in ALGS:
            x = sel(p, c, a, "teste")
            k = int(x["evento_extremo"].sum())
            topo = x.nlargest(k, "pontuacao")
            r = {"experimento": e, "cenario": c, "algoritmo": NOME[a], "k": k,
                 "precisao_no_topo": topo["evento_extremo"].mean()}
            for cc, nm in COND.items():
                n = int(x[cc].sum())
                r[f"{nm} (n)"] = n
                r[nm] = topo[cc].sum() / n if n else np.nan
            linhas.append(r)
topo = pd.DataFrame(linhas)
topo.to_csv(SAIDA / "analise_deteccao_no_topo.csv", index=False)
add("\n3) Detecção no topo: entre os k dias mais suspeitos (k = nº de eventos do teste),")
add("   precisão e fração de cada tipo de evento encontrada")
add(topo[["experimento", "cenario", "algoritmo", "k", "precisao_no_topo", *COND.values()]]
    .round(2).to_string(index=False))
add("   Número de dias de cada tipo no teste: " + "; ".join(
    f"{e}: " + ", ".join(f"{nm} {int(topo[(topo['experimento'] == e)][f'{nm} (n)'].iloc[0])}" for nm in COND.values())
    for e in P))

# 4) Concordância -----------------------------------------------------------------------
linhas = []
for e, p in P.items():
    for c in (1, 2, 3):
        s = {a: sel(p, c, a, "teste").sort_values("data") for a in ALGS}
        k = int(s["zscore"]["evento_extremo"].sum())
        for a1, a2 in [("isolation_forest", "lof"), ("isolation_forest", "zscore"), ("lof", "zscore")]:
            t1 = set(s[a1].nlargest(k, "pontuacao")["data"])
            t2 = set(s[a2].nlargest(k, "pontuacao")["data"])
            linhas.append({"experimento": e, "cenario": c, "par": f"{NOME[a1]} x {NOME[a2]}",
                           "spearman": spearmanr(s[a1]["pontuacao"], s[a2]["pontuacao"]).correlation,
                           "sobreposicao_topo": len(t1 & t2) / k})
conc = pd.DataFrame(linhas)
conc.to_csv(SAIDA / "analise_concordancia.csv", index=False)
add("\n4) Concordância entre os métodos no teste (Spearman das pontuações e sobreposição dos k dias mais suspeitos)")
add(conc.round(2).to_string(index=False))

# 5) Pontuação por número de condições -------------------------------------------------
linhas = []
for e, p in P.items():
    for c in (1, 2, 3):
        t = p[(p["divisao"] == "teste") & (p["cenario"] == c)].copy()
        t["n_condicoes"] = t[list(COND)].sum(axis=1).clip(upper=2)
        t["percentil"] = t.groupby("algoritmo")["pontuacao"].rank(pct=True)
        g = t.groupby(["algoritmo", "n_condicoes"])["percentil"].mean().unstack()
        for a in ALGS:
            linhas.append({"experimento": e, "cenario": c, "algoritmo": NOME[a],
                           **{f"{int(k)}{'+' if k == 2 else ''} condições": v for k, v in g.loc[a].items()}})
ncond = pd.DataFrame(linhas)
ncond.to_csv(SAIDA / "analise_pontuacao_por_condicoes.csv", index=False)
add("\n5) Percentil médio da pontuação no teste conforme o nº de condições satisfeitas pelo dia")
add(ncond.round(2).to_string(index=False))

# 6) Composição dos eventos -------------------------------------------------------------
add("\n6) Composição dos eventos no teste")
for e, p in P.items():
    t = sel(p, 1, "zscore", "teste")
    ev = t[t["evento_extremo"] == 1]
    n_cond = ev[list(COND)].sum(axis=1)
    add(f"   {e} ({ANOS[e]}): {len(ev)} eventos; calor ou ar seco: {int((ev['cond_tmax'] | ev['cond_umin']).sum())}; "
        f"apenas 1 condição: {int((n_cond == 1).sum())}; 2 ou mais: {int((n_cond >= 2).sum())}")

texto = "\n".join(rel)
(SAIDA / "relatorio_analises_complementares.txt").write_text(texto, encoding="utf-8")
print(texto)

# ------------------------------------------------------------------ figuras
_NUM = re.compile(r"(\d)\.(\d)")


def virgula_decimal(fig):
    fig.canvas.draw()
    for ax in fig.axes:
        for eixo, get_lim, set_lim in ((ax.xaxis, ax.get_xlim, ax.set_xlim), (ax.yaxis, ax.get_ylim, ax.set_ylim)):
            if isinstance(eixo.get_major_formatter(), ScalarFormatter):
                lim = get_lim()
                rot = [t.get_text().replace(".", ",") for t in eixo.get_ticklabels()]
                eixo.set_ticks(eixo.get_ticklocs(), rot)
                set_lim(lim)
    for t in fig.findobj(Text):
        t.set_text(_NUM.sub(r"\1,\2", t.get_text()))


def salvar(fig, nome):
    virgula_decimal(fig)
    fig.savefig(SAIDA / nome)
    plt.close(fig)
    print("Figura salva:", nome)


plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "axes.axisbelow": True, "legend.frameon": False,
                     "axes.titleweight": "bold"})
x3 = np.arange(3)
CEN = ["Cenário 1", "Cenário 2", "Cenário 3"]

# 19) Deslocamento
fig, axs = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
for ax, e in zip(axs, P):
    d = desl[(desl["experimento"] == e) & (desl["divisao"] == "teste")]
    for i, a in enumerate(ALGS):
        v = d[d["algoritmo"] == NOME[a]].set_index("cenario").reindex([1, 2, 3])["pct_acima_p95_treino"].values
        b = ax.bar(x3 + (i - 1) * 0.26, v, 0.24, color=COR[a], label=NOME[a])
        ax.bar_label(b, [f"{z:.0f}%" for z in v], padding=2, fontsize=7)
    ax.axhline(5, color=CINZA, ls="--", lw=1.2, label="Esperado sem mudança (5%)")
    ax.set_xticks(x3, CEN)
    ax.set_title(f"{e}: teste {ANOS[e]}")
    ax.legend(fontsize=7, ncol=2, loc="upper left")
axs[0].set_ylabel("% dos dias do teste acima do\npercentil 95 das pontuações do treino")
axs[0].set_ylim(0, max(15, desl["pct_acima_p95_treino"].max() + 4))
fig.suptitle("Os modelos estranharam o período de teste? (barras perto de 5% = não)", fontweight="bold")
salvar(fig, "19_deslocamento_pontuacoes.png")

# 20) PR-AUC por estação (Cenários 1 e 2)
fig, axs = plt.subplots(2, 2, figsize=(12, 7.5), sharey=True)
for j, e in enumerate(P):
    for i, estn in enumerate(("seca", "chuvosa")):
        ax = axs[i, j]
        d = est[(est["experimento"] == e) & (est["estacao"] == estn)]
        for k, a in enumerate(ALGS):
            v = d[d["algoritmo"] == NOME[a]].set_index("cenario").reindex([1, 2, 3])["pr_auc"].values
            b = ax.bar(x3 + (k - 1) * 0.26, v, 0.24, color=COR[a], label=NOME[a])
            ax.bar_label(b, [f"{z:.2f}" for z in v], padding=2, fontsize=7)
        prev = d["prevalencia"].iloc[0]
        ax.axhline(prev, color=CINZA, ls="--", lw=1.2, label=f"Acaso ({prev:.2f})")
        ax.set_xticks(x3, CEN)
        ax.set_ylim(0, 0.9)
        ax.set_title(f"{e} ({ANOS[e]}): estação {estn}")
        ax.legend(fontsize=7, ncol=2, loc="upper right")
    axs[0, j].set_ylabel("PR-AUC")
    axs[1, j].set_ylabel("PR-AUC")
fig.subplots_adjust(hspace=0.35)
fig.suptitle("PR-AUC no teste por estação (seca: maio a outubro; chuvosa: novembro a abril)", fontweight="bold")
salvar(fig, "20_pr_auc_por_estacao.png")

# 21) Detecção no topo por tipo de evento (Cenário 2)
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
nomes_cond = list(COND.values())
xc = np.arange(len(nomes_cond) + 1)
for ax, e in zip(axs, P):
    d = topo[(topo["experimento"] == e) & (topo["cenario"] == 2)]
    for i, a in enumerate(ALGS):
        r = d[d["algoritmo"] == NOME[a]].iloc[0]
        v = [r["precisao_no_topo"]] + [r[nm] for nm in nomes_cond]
        ax.bar(xc + (i - 1) * 0.26, v, 0.24, color=COR[a], label=NOME[a])
    rot = ["Precisão\nno topo"] + [f"{nm.replace(' ', chr(10))}\n(n={int(d[f'{nm} (n)'].iloc[0])})" for nm in nomes_cond]
    ax.set_xticks(xc, rot, fontsize=8)
    ax.axvline(0.5, color=CINZA, lw=0.8)
    ax.set_ylim(0, 1.1)
    ax.set_title(f"{e}: Cenário 2, teste {ANOS[e]}")
axs[0].set_ylabel("Fração (k dias mais suspeitos)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=9)
fig.suptitle("Com o mesmo número de alarmes (k = nº de eventos): acertos e tipos de evento encontrados",
             fontweight="bold")
salvar(fig, "21_deteccao_topo_por_tipo.png")

# 22) Concordância
fig, axs = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
pares = conc["par"].unique()
cores_par = ["#4a4a4a", "#8a8a8a", "#c4c4c4"]
for ax, e in zip(axs, P):
    d = conc[conc["experimento"] == e]
    for i, par in enumerate(pares):
        v = d[d["par"] == par].set_index("cenario").reindex([1, 2, 3])["sobreposicao_topo"].values
        b = ax.bar(x3 + (i - 1) * 0.26, v, 0.24, color=cores_par[i], label=par)
        ax.bar_label(b, [f"{z:.0%}" for z in v], padding=2, fontsize=7)
    ax.set_xticks(x3, CEN)
    ax.set_ylim(0, 1.1)
    ax.set_title(f"{e}: teste {ANOS[e]}")
axs[0].set_ylabel("Dias em comum entre os\nk mais suspeitos de cada método")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=9)
fig.suptitle("Os métodos apontam os mesmos dias?", fontweight="bold")
salvar(fig, "22_concordancia_metodos.png")
print(f"\nArquivos salvos em {SAIDA}")
