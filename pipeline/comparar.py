"""Compara o experimento principal com o experimento de controle (anos anteriores a 2020).
 
Lê resultados/ e resultados_controle/ (gerados por experimentos.py) e grava em
resultados_comparacao/: uma tabela (CSV), um relatório (TXT) e uma figura (PNG).
Uso: python comparar.py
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
from sklearn.metrics import average_precision_score, precision_recall_curve
 
RAIZ = Path(__file__).resolve().parent.parent
EXPERIMENTOS = {"Principal": RAIZ / "resultados", "Controle": RAIZ / "resultados_controle"}
SAIDA = RAIZ / "resultados_comparacao"
SAIDA.mkdir(exist_ok=True)
 
ALGS = ["isolation_forest", "lof", "zscore"]
NOME = {"isolation_forest": "Isolation Forest", "lof": "LOF", "zscore": "Z-score"}
COR = {"isolation_forest": "#257de0", "lof": "#f47230", "zscore": "#00b894"}
CINZA = "#8a8a8a"
 
 
def carregar(nome, pasta):
    f = pd.read_csv(pasta / "metricas_finais.csv")
    p = pd.read_csv(pasta / "pontuacoes_diarias.csv", parse_dates=["data"])
    anos = p.groupby("divisao")["data"].agg(lambda x: f"{x.dt.year.min()}-{x.dt.year.max()}")
    f["experimento"] = nome
    f["anos"] = f["divisao"].map(anos)
    s = pd.read_csv(pasta / "robustez_sementes_iforest.csv").assign(experimento=nome)
    return f, s, p.assign(experimento=nome)
 
 
partes = [carregar(n, p) for n, p in EXPERIMENTOS.items()]
final = pd.concat([a for a, _, _ in partes], ignore_index=True)
sementes = pd.concat([b for _, b, _ in partes], ignore_index=True)
pontos = pd.concat([c for _, _, c in partes], ignore_index=True)
final["pr_auc_normalizada"] = (final["pr_auc"] - final["prevalencia"]) / (1 - final["prevalencia"])
cols = ["experimento", "anos", "cenario", "algoritmo", "prevalencia", "pr_auc", "pr_auc_normalizada", "roc_auc", "lift_pr_auc",
        "precisao", "revocacao", "f1", "pct_alarmes", "hiperparametros"]
teste = final[final["divisao"] == "teste"][cols].copy()
teste["posicao_no_cenario"] = teste.groupby(["experimento", "cenario"])["pr_auc"].rank(ascending=False).astype(int)
teste.to_csv(SAIDA / "comparacao_teste.csv", index=False)
 
# ------------------------------------------------------------------ relatório
r = []
r.append("COMPARAÇÃO: EXPERIMENTO PRINCIPAL x EXPERIMENTO DE CONTROLE")
for nome in EXPERIMENTOS:
    x = final[(final["experimento"] == nome) & (final["cenario"] == 1) & (final["algoritmo"] == "zscore")]
    r.append(f"\n{nome}: " + "; ".join(f"{d} {a} (prevalência {p:.1%})"
                                       for d, a, p in zip(x["divisao"], x["anos"], x["prevalencia"])))
r.append("\nAtenção: a PR-AUC e o ganho sobre o acaso (lift) dependem da prevalência, que é diferente nos dois")
r.append("experimentos (o lift máximo possível é 1/prevalência). Para comparar ENTRE experimentos, use a ROC-AUC,")
r.append("que não depende da prevalência, e a PR-AUC normalizada = (PR-AUC - prevalência) / (1 - prevalência),")
r.append("que desconta o acaso mas ainda favorece o experimento com mais eventos (ver analises_complementares, 7c).")
r.append("Dentro de cada experimento, compare a ORDEM dos métodos e as diferenças entre cenários.")
 
r.append("\n1) PR-AUC no teste")
r.append(teste.pivot_table(index=["cenario", "algoritmo"], columns="experimento", values="pr_auc").round(3).to_string())
r.append("\n2) Comparação justa entre experimentos: PR-AUC normalizada e ROC-AUC no teste")
r.append(teste.pivot_table(index=["cenario", "algoritmo"], columns="experimento",
                           values=["pr_auc_normalizada", "roc_auc"]).round(3).to_string())
r.append("   Ganho sobre o acaso (lift), útil apenas dentro de cada experimento:")
r.append(teste.pivot_table(index=["cenario", "algoritmo"], columns="experimento", values="lift_pr_auc").round(2).to_string())
r.append("\n3) Posição de cada método dentro do cenário (1 = melhor PR-AUC no teste)")
r.append(teste.pivot_table(index=["cenario", "algoritmo"], columns="experimento", values="posicao_no_cenario").to_string())
r.append("\n4) Efeito dos cenários no teste (diferença de PR-AUC)")
for nome in EXPERIMENTOS:
    t = teste[teste["experimento"] == nome].pivot(index="algoritmo", columns="cenario", values="pr_auc")
    r.append(f"   {nome}: C2-C1 = " + ", ".join(f"{NOME[a]} {t.loc[a, 2] - t.loc[a, 1]:+.3f}" for a in ALGS)
             + " | C3-C2 = " + ", ".join(f"{NOME[a]} {t.loc[a, 3] - t.loc[a, 2]:+.3f}" for a in ALGS))
r.append("\n5) Precisão, revocação, F1 e % de alarmes no teste")
r.append(teste.set_index(["experimento", "cenario", "algoritmo"])[["precisao", "revocacao", "f1", "pct_alarmes"]]
         .round(3).to_string())
r.append("\n6) Isolation Forest com outras sementes (PR-AUC no teste)")
r.append(sementes.groupby(["experimento", "cenario"])["pr_auc_teste"].agg(["mean", "std", "min", "max"])
         .round(3).to_string())
texto = "\n".join(r)
(SAIDA / "relatorio_comparacao.txt").write_text(texto, encoding="utf-8")
print(texto)
 
# ------------------------------------------------------------------ figura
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
 
 
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "axes.axisbelow": True, "legend.frameon": False,
                     "axes.titleweight": "bold"})
fig, axs = plt.subplots(1, 3, figsize=(14, 4.4))
x = np.arange(3)
for ax, nome in zip(axs[:2], EXPERIMENTOS):
    t = teste[teste["experimento"] == nome]
    for i, alg in enumerate(ALGS):
        v = t[t["algoritmo"] == alg].set_index("cenario").reindex([1, 2, 3])["pr_auc"].values
        b = ax.bar(x + (i - 1) * 0.26, v, 0.24, color=COR[alg], label=NOME[alg])
        ax.bar_label(b, [f"{z:.2f}" for z in v], padding=2, fontsize=7)
    prev = t["prevalencia"].iloc[0]
    ax.axhline(prev, color=CINZA, ls="--", lw=1.2, label=f"Acaso ({prev:.2f})")
    ax.set_xticks(x, ["Cenário 1", "Cenário 2", "Cenário 3"])
    ax.set_ylim(0, 1)
    ax.set_title(f"{nome}: teste {t['anos'].iloc[0]}")
    ax.legend(fontsize=7, loc="upper right", ncol=2)
axs[0].set_ylabel("PR-AUC")
ax = axs[2]
for i, alg in enumerate(ALGS):
    for j, (nome, estilo) in enumerate([("Principal", "-o"), ("Controle", "--s")]):
        t = teste[(teste["experimento"] == nome) & (teste["algoritmo"] == alg)].set_index("cenario").reindex([1, 2, 3])
        ax.plot(x, t["pr_auc_normalizada"], estilo, color=COR[alg], lw=2, ms=6,
                label=f"{NOME[alg]} ({nome.lower()})")
ax.axhline(0, color=CINZA, ls=":", lw=1)
ax.set_xticks(x, ["Cenário 1", "Cenário 2", "Cenário 3"])
ax.set_ylim(0, 0.6)
ax.set_ylabel("(PR-AUC − acaso) / (1 − acaso)")
ax.set_title("PR-AUC normalizada")
ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
fig.suptitle("Experimento principal x experimento de controle (anos anteriores a 2020)", fontweight="bold")
virgula_decimal(fig)
fig.savefig(SAIDA / "12_comparacao_principal_controle.png")
plt.close(fig)
 
NOMES_EXP = list(EXPERIMENTOS)
ESTILO = {"Principal": "-o", "Controle": "--s"}
CORES_DIV = {"treino": "#257de0", "validacao": "#f47230", "teste": "#00b894"}
ROT_DIV = {"treino": "Treino", "validacao": "Validação", "teste": "Teste"}
 
 
def salvar(fig, nome):
    virgula_decimal(fig)
    fig.savefig(SAIDA / nome)
    plt.close(fig)
    print("Figura salva:", nome)
 
 
# 13) Proporção de dias extremos por ano nos dois experimentos ---------------------------
fig, axs = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True, sharey=True)
for ax, nome in zip(axs, NOMES_EXP):
    u = pontos[(pontos["experimento"] == nome) & (pontos["cenario"] == 1) & (pontos["algoritmo"] == "zscore")].copy()
    u["ano"] = u["data"].dt.year
    a = u.groupby("ano").agg(prev=("evento_extremo", "mean"), dias=("evento_extremo", "size"),
                             divisao=("divisao", "first"))
    for div, g in a.groupby("divisao"):
        ax.bar(g.index, g["prev"] * 100, 0.8, color=CORES_DIV[div], label=ROT_DIV[div])
    for ano, r in a[a["dias"] < 100].iterrows():
        ax.text(ano, min(r["prev"] * 100, 75) + 1.5, f"n={r['dias']}", ha="center", fontsize=7, color=CINZA)
    ref = u.loc[u["divisao"] == "treino", "evento_extremo"].mean() * 100
    ax.axhline(ref, color=CINZA, ls="--", lw=1, label=f"Proporção no treino ({ref:.1f}%)")
    ax.set_title(f"{nome}: limiares calculados com o treino {a[a['divisao'] == 'treino'].index.min()}-"
                 f"{a[a['divisao'] == 'treino'].index.max()}")
    ax.set_ylabel("% de dias extremos")
    ax.set_ylim(0, 80)
    h, l = ax.get_legend_handles_labels()
    ordem = [l.index(x) for x in ["Treino", "Validação", "Teste"] if x in l] + \
            [i for i, x in enumerate(l) if x.startswith("Proporção")]
    ax.legend([h[i] for i in ordem], [l[i] for i in ordem], ncol=2, fontsize=8, loc="upper right")
axs[1].set_xticks(range(2003, 2026), [str(a) for a in range(2003, 2026)], rotation=90)
fig.suptitle("Proporção de dias extremos por ano nos dois experimentos", fontweight="bold")
salvar(fig, "13_prevalencia_por_ano_dois_experimentos.png")
 
# 14) Porcentagem de alarmes no teste ---------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
for ax, nome in zip(axs, NOMES_EXP):
    t = teste[teste["experimento"] == nome]
    for i, alg in enumerate(ALGS):
        v = t[t["algoritmo"] == alg].set_index("cenario").reindex([1, 2, 3])["pct_alarmes"].values * 100
        b = ax.bar(x + (i - 1) * 0.26, v, 0.24, color=COR[alg], label=NOME[alg])
        ax.bar_label(b, [f"{z:.0f}%" for z in v], padding=2, fontsize=7)
    prev = t["prevalencia"].iloc[0] * 100
    ax.axhline(prev, color=CINZA, ls="--", lw=1.2, label=f"Dias realmente extremos ({prev:.0f}%)")
    ax.set_xticks(x, ["Cenário 1", "Cenário 2", "Cenário 3"])
    ax.set_title(f"{nome}: teste {t['anos'].iloc[0]}")
    ax.set_ylim(0, 115)
    ax.legend(fontsize=7, ncol=2, loc="upper left")
axs[0].set_ylabel("% dos dias do teste com alarme")
fig.suptitle("Quantidade de alarmes no teste nos dois experimentos", fontweight="bold")
salvar(fig, "14_alarmes_dois_experimentos.png")
 
# 15) Curvas precisão-revocação do Cenário 2 nos dois experimentos ----------------------
fig, axs = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, nome in zip(axs, NOMES_EXP):
    for alg in ALGS:
        q = pontos[(pontos["experimento"] == nome) & (pontos["divisao"] == "teste") &
                   (pontos["cenario"] == 2) & (pontos["algoritmo"] == alg)]
        pr, rc, _ = precision_recall_curve(q["evento_extremo"], q["pontuacao"])
        auc = average_precision_score(q["evento_extremo"], q["pontuacao"])
        ax.step(rc, pr, where="post", color=COR[alg], lw=2, label=f"{NOME[alg]} ({auc:.2f})")
    prev = q["evento_extremo"].mean()
    ax.axhline(prev, color=CINZA, ls="--", lw=1, label=f"Acaso ({prev:.2f})")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Revocação")
    ax.set_title(f"{nome}: Cenário 2, teste {teste[teste['experimento'] == nome]['anos'].iloc[0]}")
    ax.legend(fontsize=8, title="PR-AUC", title_fontsize=8, loc="upper right")
axs[0].set_ylabel("Precisão")
fig.suptitle("Curvas precisão-revocação no teste (Cenário 2)", fontweight="bold")
salvar(fig, "15_curvas_pr_cenario2_dois_experimentos.png")
 
# 16) Revocação por tipo de evento (Cenário 2) -------------------------------------------
COND = {"cond_tmax": "Calor", "cond_umin": "Umidade\nbaixa", "cond_tmin": "Frio",
        "cond_rajada": "Rajada", "cond_precip": "Chuva\nintensa"}
fig, axs = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, nome in zip(axs, NOMES_EXP):
    q = pontos[(pontos["experimento"] == nome) & (pontos["divisao"] == "teste") & (pontos["cenario"] == 2)]
    xc = np.arange(len(COND))
    for i, alg in enumerate(ALGS):
        qa = q[q["algoritmo"] == alg]
        v = [qa.loc[qa[c] == 1, "alarme"].mean() if (qa[c] == 1).any() else np.nan for c in COND]
        ax.bar(xc + (i - 1) * 0.26, v, 0.24, color=COR[alg], label=NOME[alg])
    n = [int((q[q["algoritmo"] == "zscore"][c] == 1).sum()) for c in COND]
    ax.set_xticks(xc, [f"{r}\n(n={k})" for r, k in zip(COND.values(), n)], fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.set_title(f"{nome}: Cenário 2, teste {teste[teste['experimento'] == nome]['anos'].iloc[0]}")
axs[0].set_ylabel("Fração detectada (revocação)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=9)
fig.suptitle("Tipos de evento encontrados no teste (Cenário 2)", fontweight="bold")
salvar(fig, "16_revocacao_por_condicao_dois_experimentos.png")
 
# 17 e 18) Incerteza das diferenças (bootstrap por meses) --------------------------------
# Sorteia, com reposição, os meses do período de teste e recalcula a PR-AUC muitas vezes.
# Se o intervalo de 95% da diferença não cruza o zero, a diferença dificilmente é sorte.
REPETICOES = 1000
rng = np.random.default_rng(42)
 
 
def bootstrap(nome, a1, c1, a2, c2):
    q = pontos[(pontos["experimento"] == nome) & (pontos["divisao"] == "teste")]
    s1 = q[(q["algoritmo"] == a1) & (q["cenario"] == c1)].sort_values("data")
    s2 = q[(q["algoritmo"] == a2) & (q["cenario"] == c2)].sort_values("data")
    y, p1, p2 = s1["evento_extremo"].values, s1["pontuacao"].values, s2["pontuacao"].values
    meses = s1["data"].dt.to_period("M").values
    grupos = [np.where(meses == m)[0] for m in np.unique(meses)]
    difs = []
    for _ in range(REPETICOES):
        idx = np.concatenate([grupos[k] for k in rng.integers(0, len(grupos), len(grupos))])
        if 0 < y[idx].sum() < len(idx):
            difs.append(average_precision_score(y[idx], p1[idx]) - average_precision_score(y[idx], p2[idx]))
    difs = np.array(difs)
    obs = average_precision_score(y, p1) - average_precision_score(y, p2)
    return obs, np.percentile(difs, 2.5), np.percentile(difs, 97.5)
 
 
linhas = []
for nome in NOMES_EXP:
    for alg in ALGS:
        for rot, (c1, c2) in {"Cenário 2 - Cenário 1 (sazonal)": (2, 1),
                              "Cenário 3 - Cenário 2 (histórico)": (3, 2)}.items():
            o, lo, hi = bootstrap(nome, alg, c1, alg, c2)
            linhas.append({"tipo": "cenarios", "experimento": nome, "comparacao": rot, "algoritmo": NOME[alg],
                           "diferenca": o, "ic95_inf": lo, "ic95_sup": hi})
    for cen in (1, 2, 3):
        for a1, a2 in [("isolation_forest", "lof"), ("isolation_forest", "zscore"), ("lof", "zscore")]:
            o, lo, hi = bootstrap(nome, a1, cen, a2, cen)
            linhas.append({"tipo": "metodos", "experimento": nome, "comparacao": f"{NOME[a1]} - {NOME[a2]}",
                           "algoritmo": f"Cenário {cen}", "diferenca": o, "ic95_inf": lo, "ic95_sup": hi})
boot = pd.DataFrame(linhas)
boot["diferenca_confiavel"] = (boot["ic95_inf"] > 0) | (boot["ic95_sup"] < 0)
boot.to_csv(SAIDA / "incerteza_bootstrap.csv", index=False)
 
 
def grafico_intervalos(dados, grupos, itens, cores, titulo, arquivo):
    fig, axs = plt.subplots(1, len(grupos), figsize=(6 * len(grupos), 4.6), sharey=True)
    for ax, grupo in zip(np.atleast_1d(axs), grupos):
        for j, nome in enumerate(NOMES_EXP):
            for i, item in enumerate(itens):
                r = dados[(dados["comparacao"] == grupo) & (dados["experimento"] == nome) &
                          (dados["algoritmo"] == item)].iloc[0]
                pos = i + (j - 0.5) * 0.3
                ax.errorbar(pos, r["diferenca"], yerr=[[r["diferenca"] - r["ic95_inf"]], [r["ic95_sup"] - r["diferenca"]]],
                            fmt="o" if nome == "Principal" else "s", color=cores[i], ms=8, capsize=4, lw=2,
                            mfc=cores[i] if nome == "Principal" else "white", mew=2)
        ax.axhline(0, color="#191919", lw=1)
        ax.set_xticks(range(len(itens)), itens)
        ax.set_title(grupo)
    np.atleast_1d(axs)[0].set_ylabel("Diferença de PR-AUC no teste\n(intervalo de 95%)")
    from matplotlib.lines import Line2D
    leg = [Line2D([], [], marker="o", color=CINZA, ls="", ms=8, label="Principal (ponto cheio)"),
           Line2D([], [], marker="s", color=CINZA, mfc="white", mew=2, ls="", ms=8, label="Controle (ponto vazado)")]
    fig.legend(handles=leg, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.01), fontsize=9)
    fig.suptitle(titulo, fontweight="bold")
    salvar(fig, arquivo)
 
 
grafico_intervalos(boot[boot["tipo"] == "cenarios"],
                   ["Cenário 2 - Cenário 1 (sazonal)", "Cenário 3 - Cenário 2 (histórico)"],
                   [NOME[a] for a in ALGS], [COR[a] for a in ALGS],
                   "Efeito dos atributos: acima de zero ajudou, abaixo atrapalhou (barras = incerteza)",
                   "17_efeito_cenarios_incerteza.png")
pares = ["Isolation Forest - LOF", "Isolation Forest - Z-score", "LOF - Z-score"]
grafico_intervalos(boot[boot["tipo"] == "metodos"], pares, ["Cenário 1", "Cenário 2", "Cenário 3"],
                   ["#4a4a4a", "#4a4a4a", "#4a4a4a"],
                   "Diferença entre métodos: barras que cruzam o zero indicam empate",
                   "18_diferenca_metodos_incerteza.png")
 
with open(SAIDA / "relatorio_comparacao.txt", "a", encoding="utf-8") as arq:
    arq.write("\n\n7) Incerteza das diferenças de PR-AUC no teste (bootstrap por meses, "
              f"{REPETICOES} repetições, intervalo de 95%)\n")
    arq.write("   'confiavel' = o intervalo não inclui zero\n")
    b = boot.copy()
    b[["diferenca", "ic95_inf", "ic95_sup"]] = b[["diferenca", "ic95_inf", "ic95_sup"]].round(3)
    arq.write(b.drop(columns="tipo").to_string(index=False))
print(boot.round(3).to_string(index=False))
print(f"\nArquivos salvos em {SAIDA}")
 