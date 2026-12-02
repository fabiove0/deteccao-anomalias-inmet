"""
Figuras conceituais do Capítulo 2 (Fundamentação Teórica).

Todas usam dados sintéticos (inventados só para ilustrar cada conceito), com
exceção da Figura 1, que usa os números da Tabela 2 da revisão da literatura.
O estilo (cores, fontes, grade) é o mesmo das figuras do Capítulo 4.

Uso:  python figuras_fundamentacao.py   ->  gera os PNG na pasta "figuras/"
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from scipy.stats import norm
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

SAIDA = Path(__file__).resolve().parent / "figuras"
SAIDA.mkdir(exist_ok=True)

# Mesmas cores e configurações das figuras do Capítulo 4
AZUL, LARANJA, VERDE = "#257de0", "#f47230", "#00b894"
CINZA, TEXTO = "#8a8a8a", "#191919"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": CINZA, "axes.labelcolor": TEXTO, "text.color": TEXTO,
    "xtick.color": TEXTO, "ytick.color": TEXTO,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False,
})
MESES = ["Jan", "Fev", "Mar", "Abr", "Mai", "Jun", "Jul", "Ago", "Set", "Out", "Nov", "Dez"]


def salvar(fig, nome):
    fig.savefig(SAIDA / nome)
    plt.close(fig)
    print("gerada:", nome)


def caixa(ax, x, y, w, h, texto, cor_borda, cor_fundo, negrito=False, tam=10):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.03",
                                linewidth=1.4, edgecolor=cor_borda, facecolor=cor_fundo))
    ax.text(x, y, texto, ha="center", va="center", fontsize=tam,
            fontweight="bold" if negrito else "normal", linespacing=1.4)


def seta(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14,
                                 color=CINZA, linewidth=1.4))


# ---------------------------------------------------------------------------
# Figura 1 (Seção 2.1.3) - Fluxo de seleção dos trabalhos
# Números da Tabela 2: 239 -> 88 -> 11 (+ 4 incluídos manualmente) = 15
# ---------------------------------------------------------------------------
def fig_selecao():
    fig, ax = plt.subplots(figsize=(9, 6.2))
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    azul_f, cinza_f, verde_f = "#e9f2fc", "#f2f2f2", "#e5f7f3"
    xc, xe, w, we, h = 3.5, 8.25, 5.4, 3.3, 1.25

    caixa(ax, xc, 8.95, w, 1.45, "Registros encontrados nas quatro bases (n = 239)\n"
          "IEEE Xplore: 26 · ACM Digital Library: 116\nGoogle Scholar: 47 · ScienceDirect: 50", AZUL, azul_f, tam=9.5)
    caixa(ax, xc, 6.7, w, h, "Mantidos após a leitura do título e do resumo\n(n = 88)", AZUL, azul_f)
    caixa(ax, xc, 4.4, w, h, "Selecionados após a leitura completa\n(estudos aplicados, n = 11)", AZUL, azul_f)
    caixa(ax, xc, 1.4, w, h, "Estudos utilizados na revisão\n(n = 15)", VERDE, verde_f, negrito=True)

    caixa(ax, xe, 7.85, we, 0.95, "Excluídos pelos critérios\nde inclusão e exclusão (n = 151)", CINZA, cinza_f, tam=9)
    caixa(ax, xe, 5.55, we, 0.95, "Excluídos pelos critérios\nde inclusão e exclusão (n = 77)", CINZA, cinza_f, tam=9)
    caixa(ax, xe, 2.95, we, 1.3, "Trabalhos clássicos incluídos\nmanualmente (n = 4)\n(algoritmos e métricas)",
          CINZA, cinza_f, tam=9)

    seta(ax, xc, 8.95 - 1.45 / 2, xc, 6.7 + h / 2)
    seta(ax, xc, 6.7 - h / 2, xc, 4.4 + h / 2)
    seta(ax, xc, 4.4 - h / 2, xc, 1.4 + h / 2)
    seta(ax, xc, 7.85, xe - we / 2, 7.85)
    seta(ax, xc, 5.55, xe - we / 2, 5.55)
    seta(ax, xe - we / 2, 2.95, xc + 0.02, 2.95)
    ax.set_title("Etapas de seleção dos trabalhos da revisão da literatura")
    salvar(fig, "fund_01_selecao_trabalhos.png")


# ---------------------------------------------------------------------------
# Figura 2 (Seção 2.5) - Percentis mensais: o mesmo valor pode ou não ser extremo
# ---------------------------------------------------------------------------
def fig_percentis():
    rng = np.random.default_rng(7)
    meses = {"Junho (estação seca, mais fria)": rng.normal(31.0, 2.0, 600),
             "Setembro (fim da estação seca, mais quente)": rng.normal(36.2, 2.0, 600)}
    valor = 37.0
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    bins = np.arange(24, 44, 0.5)
    for ax, (titulo, dados) in zip(axs, meses.items()):
        p95 = np.percentile(dados, 95)
        n, b, barras = ax.hist(dados, bins=bins, color=AZUL, alpha=0.85, edgecolor="white", linewidth=0.5)
        for barra, esq in zip(barras, b[:-1]):
            if esq >= p95:
                barra.set_facecolor(LARANJA)
        ax.axvline(p95, color=TEXTO, ls="--", lw=1.3)
        ax.axvline(valor, color=VERDE, lw=2.2)
        extremo = valor >= p95
        if extremo:
            ax.text(p95 + 0.15, n.max() * 0.97, "percentil\n95", fontsize=8.5, va="top")
            ax.text(valor + 0.3, n.max() * 0.62, f"dia com {valor:.0f} °C:\nEXTREMO",
                    fontsize=8.5, color=VERDE, fontweight="bold", va="top")
        else:
            ax.text(p95 + 0.2, n.max() * 0.97, "percentil\n95", fontsize=8.5, va="top")
            ax.annotate(f"dia com {valor:.0f} °C:\nnormal para o mês", xy=(valor, n.max() * 0.75),
                        xytext=(p95 + 0.3, n.max() * 0.62), fontsize=8.5, color=VERDE, fontweight="bold",
                        va="top", arrowprops=dict(arrowstyle="->", color=VERDE))
        ax.set_xticks(range(24, 45, 2))
        ax.set_title(titulo, fontsize=10)
        ax.set_xlabel("Temperatura máxima do dia (°C)")
    axs[0].set_ylabel("Número de dias")
    h = [Rectangle((0, 0), 1, 1, color=AZUL), Rectangle((0, 0), 1, 1, color=LARANJA)]
    fig.legend(h, ["Dias comuns do mês", "5% de dias mais quentes do mês (extremos)"],
               ncol=2, loc="upper center", bbox_to_anchor=(0.5, 0.0), fontsize=9)
    fig.suptitle("O limiar do percentil 95 é calculado separadamente para cada mês", fontweight="bold")
    fig.tight_layout()
    salvar(fig, "fund_02_percentis_mensais.png")


# ---------------------------------------------------------------------------
# Figura 3 (Seção 2.6) - Codificação cíclica do mês
# ---------------------------------------------------------------------------
def fig_ciclica():
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4), gridspec_kw={"width_ratios": [1.25, 1]})
    m = np.arange(1, 13)

    ax = axs[0]
    ax.scatter(m, np.zeros(12), s=60, color=AZUL, zorder=3)
    ax.scatter([1, 12], [0, 0], s=80, color=LARANJA, zorder=4)
    for mi in m:
        ax.text(mi, -0.12, f"{mi}\n{MESES[mi - 1]}", ha="center", va="top", fontsize=8.5)
    ax.annotate("", xy=(12, 0.18), xytext=(1, 0.18),
                arrowprops=dict(arrowstyle="<->", color=LARANJA, lw=1.5))
    ax.text(6.5, 0.24, "Dezembro e janeiro ficam a 11 unidades de distância", ha="center",
            color=LARANJA, fontsize=9, fontweight="bold")
    ax.set_xlim(0.3, 12.7); ax.set_ylim(-0.5, 0.45); ax.axis("off")
    ax.set_title("Mês como número (1 a 12)")

    ax = axs[1]
    ang = 2 * np.pi * m / 12
    s, c = np.sin(ang), np.cos(ang)
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(t), np.sin(t), color="#d0d0d0", lw=1, zorder=1)
    cores = [LARANJA if mi in (1, 12) else AZUL for mi in m]
    ax.scatter(c, s, s=60, color=cores, zorder=3)
    for mi, xi, yi in zip(m, c, s):
        ax.text(xi * 1.2, yi * 1.2, MESES[mi - 1], ha="center", va="center", fontsize=8.5)
    ax.annotate("vizinhos", xy=(0.93, 0.25), xytext=(1.45, 0.75), fontsize=9, color=LARANJA,
                fontweight="bold", arrowprops=dict(arrowstyle="->", color=LARANJA))
    ax.set_xlim(-1.5, 1.7); ax.set_ylim(-1.5, 1.5); ax.set_aspect("equal")
    ax.set_xlabel("mes_cos"); ax.set_ylabel("mes_sin")
    ax.set_title("Mês com seno e cosseno")
    fig.tight_layout()
    salvar(fig, "fund_03_codificacao_ciclica.png")


# ---------------------------------------------------------------------------
# Figura 4 (Seção 2.7) - Tipos de anomalia em uma série de temperatura
# ---------------------------------------------------------------------------
def fig_tipos_anomalia():
    rng = np.random.default_rng(3)
    dias = np.arange(365)
    # temperatura máxima típica: mais baixa em junho/julho e mais alta em setembro/outubro
    meio_mes = np.arange(12) * 30.4 + 15
    media_mes = [32.5, 32.5, 32.5, 32.3, 31.0, 30.0, 30.5, 33.0, 35.0, 35.0, 33.5, 32.5]
    base = (np.interp(dias, np.r_[meio_mes - 365, meio_mes, meio_mes + 365], media_mes * 3)
            + rng.normal(0, 0.9, 365))

    fig, axs = plt.subplots(3, 1, figsize=(10, 7.6), sharex=True)
    titulos = ["(a) Anomalia pontual: um valor muito diferente de todos os outros",
               "(b) Anomalia contextual: valor comum no ano, mas incomum para a época",
               "(c) Anomalia coletiva: valores comuns isoladamente, mas a sequência é incomum"]
    for ax, tit in zip(axs, titulos):
        ax.set_title(tit, loc="left", fontsize=10)
        ax.set_ylabel("Temperatura (°C)")
        ax.set_ylim(26, 44)

    # (a) pontual
    y = base.copy(); y[95] = 42.5
    axs[0].plot(dias, y, color=AZUL, lw=1)
    axs[0].scatter([95], [y[95]], s=70, color=LARANJA, zorder=4)
    axs[0].annotate("muito acima de qualquer\noutro dia do ano", xy=(95, y[95]), xytext=(125, 40.5),
                    fontsize=8.5, color=LARANJA, arrowprops=dict(arrowstyle="->", color=LARANJA))

    # (b) contextual
    y = base.copy(); d = 170; y[d] = 35.5
    axs[1].plot(dias, y, color=AZUL, lw=1)
    axs[1].scatter([d], [y[d]], s=70, color=LARANJA, zorder=4)
    axs[1].axvspan(152, 181, color=LARANJA, alpha=0.08)
    axs[1].annotate("comum em setembro e outubro,\nmas raro em junho", xy=(d, y[d]), xytext=(195, 40.5),
                    fontsize=8.5, color=LARANJA, arrowprops=dict(arrowstyle="->", color=LARANJA))
    axs[1].axhline(35.5, color=CINZA, ls="--", lw=1)

    # (c) coletiva: sensor travado repetindo o mesmo valor
    y = base.copy(); y[230:252] = round(y[229], 1)
    axs[2].plot(dias, y, color=AZUL, lw=1)
    axs[2].plot(dias[230:252], y[230:252], color=LARANJA, lw=2.5)
    axs[2].annotate("o mesmo valor repetido por\nvários dias (ex.: sensor travado)", xy=(241, y[240]),
                    xytext=(268, 38.5), fontsize=8.5, color=LARANJA,
                    arrowprops=dict(arrowstyle="->", color=LARANJA))

    axs[2].set_xticks(meio_mes, MESES)
    fig.suptitle("Tipos de anomalia em uma série de temperatura (dados ilustrativos)", fontweight="bold")
    fig.tight_layout()
    salvar(fig, "fund_04_tipos_anomalia.png")


# ---------------------------------------------------------------------------
# Figura 5 (Seção 2.9) - Z-score
# ---------------------------------------------------------------------------
def fig_zscore():
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    z = np.linspace(-4.2, 4.2, 600)
    f = norm.pdf(z)
    faixas = [(0, 1, "#257de0", 0.55), (1, 2, "#257de0", 0.35), (2, 3, "#257de0", 0.18)]
    for a, b, cor, al in faixas:
        for sinal in (1, -1):
            lo, hi = sorted((sinal * a, sinal * b))
            m = (z >= lo) & (z <= hi)
            ax.fill_between(z[m], f[m], color=cor, alpha=al, lw=0)
    for sinal in (1, -1):
        m = (sinal * z >= 3)
        ax.fill_between(z[m], f[m], color=LARANJA, alpha=0.9, lw=0)
    ax.plot(z, f, color=TEXTO, lw=1.6)
    for v in (-3, 3):
        ax.axvline(v, color=CINZA, ls="--", lw=1.2)

    ax.text(0, 0.18, "68% dos valores\n(entre −1 e +1)", ha="center", fontsize=9, color="white",
            fontweight="bold")
    for sinal in (1, -1):
        ax.text(sinal * 1.5, 0.06, "13,6%", ha="center", fontsize=8.5)
        ax.annotate("2,1%", xy=(sinal * 2.4, 0.012), xytext=(sinal * 2.55, 0.08), ha="center", fontsize=8.5,
                    arrowprops=dict(arrowstyle="-", color=CINZA, lw=0.8))
    ax.annotate("|Z| > 3: cerca de 0,3% dos valores,\nsomando os dois lados\n(candidatos a anomalia)", xy=(3.2, 0.003),
                xytext=(1.9, 0.30), fontsize=9, color=LARANJA, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=LARANJA))
    ax.scatter([3.5], [0.0], s=70, color=LARANJA, zorder=5, clip_on=False)
    ax.text(3.75, 0.035, "exemplo\n(Z = 3,5)", ha="center", fontsize=8.5, color=LARANJA)
    ax.text(-4.1, 0.36, "Exemplo: máxima de 39 °C num mês com\nmédia de 32 °C e desvio padrão de 2 °C\n"
            "Z = (39 − 32) / 2 = 3,5", fontsize=8.5, va="top",
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=CINZA, lw=0.8))
    ax.set_xticks(range(-4, 5))
    ax.set_yticks([])
    ax.set_xlabel("Z (quantos desvios padrão o valor está afastado da média)")
    ax.set_ylabel("Frequência dos valores")
    ax.set_ylim(0, 0.43)
    ax.set_title("Z-score em uma distribuição normal")
    salvar(fig, "fund_05_zscore.png")


# ---------------------------------------------------------------------------
# Figura 6 (Seção 2.10) - Isolation Forest: cortes aleatórios até isolar o ponto
# ---------------------------------------------------------------------------
def cortes_ate_isolar(X, alvo, rng, caixa_ini):
    atual = np.arange(len(X))
    cx = list(caixa_ini)  # [xmin, xmax, ymin, ymax]
    cortes = []
    while len(atual) > 1:
        f = rng.integers(2)
        lo, hi = X[atual, f].min(), X[atual, f].max()
        if lo == hi:
            break
        s = rng.uniform(lo, hi)
        cortes.append((f, s, tuple(cx)))
        if X[alvo, f] < s:
            atual = atual[X[atual, f] < s]
            cx[2 * f + 1] = s
        else:
            atual = atual[X[atual, f] >= s]
            cx[2 * f] = s
    return cortes, cx


def fig_isolation_forest():
    rng = np.random.default_rng(11)
    X = rng.normal(0, 1, (70, 2))
    X = np.vstack([X, [3.6, 3.1]])
    anom = len(X) - 1
    normal = int(np.argmin(np.linalg.norm(X[:-1] - X[:-1].mean(0), axis=1)))
    caixa_ini = (-3.3, 4.3, -3.3, 4.0)

    # sementes escolhidas para mostrar um caso típico de cada ponto
    melhor = None
    for sem in range(400):
        ca, _ = cortes_ate_isolar(X, anom, np.random.default_rng(sem), caixa_ini)
        cn, _ = cortes_ate_isolar(X, normal, np.random.default_rng(sem + 1000), caixa_ini)
        folga = min(abs(X[anom, f] - v) for f, v, _ in ca)
        if len(ca) == 3 and folga > 0.4 and 7 <= len(cn) <= 9:
            melhor = sem
            break
    ca, box_a = cortes_ate_isolar(X, anom, np.random.default_rng(melhor), caixa_ini)
    cn, box_n = cortes_ate_isolar(X, normal, np.random.default_rng(melhor + 1000), caixa_ini)

    fig, axs = plt.subplots(1, 2, figsize=(10, 4.8), sharex=True, sharey=True)
    for ax, cortes, alvo, box, tit in [
            (axs[0], ca, anom, box_a, f"Ponto afastado: isolado em {len(ca)} cortes"),
            (axs[1], cn, normal, box_n, f"Ponto no meio do grupo: {len(cn)} cortes")]:
        ax.scatter(X[:, 0], X[:, 1], s=18, color=AZUL, alpha=0.75, zorder=2)
        ax.scatter(*X[alvo], s=90, color=LARANJA, zorder=4, edgecolor="white", linewidth=1)
        ax.add_patch(Rectangle((box[0], box[2]), box[1] - box[0], box[3] - box[2],
                               color=LARANJA, alpha=0.12, zorder=1))
        numerar = alvo == anom  # no painel da direita os cortes ficam juntos demais para numerar
        for i, (f, s, cx) in enumerate(cortes, start=1):
            if f == 0:
                ax.plot([s, s], [cx[2], cx[3]], color=TEXTO, lw=1.1, zorder=3)
                if numerar:
                    ax.text(s, cx[3], str(i), fontsize=9, ha="center", va="bottom", color=TEXTO,
                            fontweight="bold")
            else:
                ax.plot([cx[0], cx[1]], [s, s], color=TEXTO, lw=1.1, zorder=3)
                if numerar:
                    ax.text(cx[1], s, " " + str(i), fontsize=9, ha="left", va="center", color=TEXTO,
                            fontweight="bold")
        ax.set_xlim(caixa_ini[0], caixa_ini[1] + 0.4); ax.set_ylim(caixa_ini[2], caixa_ini[3] + 0.4)
        ax.set_title(tit)
        ax.set_xlabel("Variável 1 (padronizada)")
        ax.grid(False)
    axs[0].set_ylabel("Variável 2 (padronizada)")
    fig.suptitle("Isolation Forest: cada linha é um corte aleatório; a área laranja é onde o ponto ficou sozinho",
                 fontweight="bold", fontsize=10.5)
    fig.tight_layout()
    salvar(fig, "fund_06_isolation_forest.png")
    print(f"   cortes: anomalia={len(ca)}, normal={len(cn)}")


# ---------------------------------------------------------------------------
# Figura 7 (Seção 2.11) - LOF: densidade do ponto comparada à dos vizinhos
# ---------------------------------------------------------------------------
def fig_lof():
    rng = np.random.default_rng(5)
    denso = rng.normal([2.0, 2.0], 0.28, (45, 2))
    espacado = rng.normal([7.0, 5.5], 1.15, (45, 2))
    P = np.array([[3.35, 2.15]])
    X = np.vstack([denso, espacado, P])
    k = 6
    lof = LocalOutlierFactor(n_neighbors=k).fit(X)
    pont = -lof.negative_outlier_factor_
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
    dist, idx = nn.kneighbors(X)
    raio = dist[:, -1]  # distância até o k-ésimo vizinho

    iP = len(X) - 1
    viz_P = idx[iP, 1:]
    # Q: ponto do grupo espaçado com círculo grande, mas LOF perto de 1
    esp = np.arange(45, 90)
    grandes = esp[raio[esp] >= np.percentile(raio[esp], 60)]
    iQ = int(grandes[np.argmin(np.abs(pont[grandes] - 1))])

    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    ax.scatter(X[:-1, 0], X[:-1, 1], s=20, color=AZUL, alpha=0.8, zorder=3)
    ax.scatter(*X[iP], s=90, color=LARANJA, zorder=5, edgecolor="white", linewidth=1)
    ax.scatter(*X[iQ], s=90, color=VERDE, zorder=5, edgecolor="white", linewidth=1)

    ax.add_patch(Circle(X[iP], raio[iP], fill=False, ec=LARANJA, lw=1.8, zorder=4))
    v = int(viz_P[np.argmin(raio[viz_P])])  # vizinho de P bem dentro do grupo denso
    ax.add_patch(Circle(X[v], raio[v], fill=False, ec=LARANJA, lw=1.6, ls="--", zorder=4))
    ax.add_patch(Circle(X[iQ], raio[iQ], fill=False, ec=VERDE, lw=1.8, zorder=4))
    vq = int(idx[iQ, 1:][np.argmin(np.abs(raio[idx[iQ, 1:]] - raio[iQ]))])
    ax.add_patch(Circle(X[vq], raio[vq], fill=False, ec=VERDE, lw=1.2, ls="--", zorder=4))

    ax.annotate(f"P: precisa de um círculo bem maior que o\ndos seus vizinhos para alcançar {k} vizinhos\n"
                f"→ LOF = {pont[iP]:.1f} (anomalia local)".replace(".", ","), xy=X[iP] + [raio[iP] * 0.7, -raio[iP] * 0.7],
                xytext=(4.4, -0.3), fontsize=9, color=LARANJA, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=LARANJA))
    ax.annotate(f"Q: está numa região espaçada, mas seus\nvizinhos também estão → LOF = {pont[iQ]:.1f} (normal)".replace(".", ","),
                xy=X[iQ] + [raio[iQ] * 0.7, raio[iQ] * 0.7], xytext=(5.6, 9.2), fontsize=9, color=VERDE,
                fontweight="bold", arrowprops=dict(arrowstyle="->", color=VERDE))
    ax.annotate("vizinho de P:\ncírculo pequeno", xy=X[v] + [-raio[v], -raio[v] * 0.3], xytext=(0.3, 0.2),
                fontsize=8.5, color=LARANJA, arrowprops=dict(arrowstyle="->", color=LARANJA))
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], color=TEXTO, lw=1.8), Line2D([], [], color=TEXTO, lw=1.2, ls="--")],
              [f"círculo que alcança os {k} vizinhos do ponto", "o mesmo círculo para um dos vizinhos"],
              loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, fontsize=8.5)
    ax.text(0.6, 3.3, "grupo denso", fontsize=9, color=CINZA)
    ax.text(8.6, 3.0, "grupo espaçado", fontsize=9, color=CINZA)
    ax.set_xlim(0, 11); ax.set_ylim(-1.4, 10.2); ax.set_aspect("equal")
    ax.set_xlabel("Variável 1"); ax.set_ylabel("Variável 2")
    ax.set_title(f"LOF: a densidade de cada ponto é comparada à de seus vizinhos (k = {k})")
    salvar(fig, "fund_07_lof.png")
    print(f"   LOF P={pont[iP]:.2f}  Q={pont[iQ]:.2f}")


# ---------------------------------------------------------------------------
# Figura 8 (Seção 2.12) - Divisão temporal e janela dos atributos históricos
# ---------------------------------------------------------------------------
def fig_divisao():
    anos = np.arange(2003, 2026)
    cor = {"treino": AZUL, "validacao": LARANJA, "teste": VERDE}
    crono = ["treino"] * 18 + ["validacao"] * 3 + ["teste"] * 2
    rng = np.random.default_rng(4)
    aleat = list(rng.permutation(crono))

    fig, axs = plt.subplots(2, 1, figsize=(10, 5.8), gridspec_kw={"height_ratios": [1.15, 1]})
    ax = axs[0]
    for linha, (rot, seq) in enumerate([("Divisão cronológica\n(usada neste trabalho)", crono),
                                        ("Divisão aleatória\n(mistura passado e futuro)", aleat)]):
        y = 1 - linha
        for a, d in zip(anos, seq):
            ax.add_patch(Rectangle((a - 0.45, y - 0.3), 0.9, 0.6, color=cor[d], alpha=1 if linha == 0 else 0.75))
        ax.text(2002.2, y, rot, ha="right", va="center", fontsize=9)
    ax.legend([Rectangle((0, 0), 1, 1, color=cor[d]) for d in ("treino", "validacao", "teste")],
              ["Treino (2003–2020)", "Validação (2021–2023)", "Teste (2024–2025)"],
              ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.93), fontsize=9)
    ax.set_xticks(anos[::2])
    ax.set_xlim(2002.4, 2025.6); ax.set_ylim(-0.5, 1.45)
    ax.set_yticks([]); ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.set_title("(a) O teste fica sempre no futuro em relação ao treino", loc="left", fontsize=10, pad=28)

    ax = axs[1]
    rngv = np.random.default_rng(9)
    vals = 31 + rngv.normal(0, 1.4, 9)
    rot = [f"d−{i}" for i in range(8, 0, -1)] + ["d"]
    cores = [CINZA] + [AZUL] * 7 + [LARANJA]
    ax.bar(range(9), vals - 25, bottom=25, color=cores, width=0.75)
    ax.set_xticks(range(9), rot)
    ax.set_ylim(25, 38.5); ax.set_ylabel("Temperatura (°C)")
    ax.annotate("", xy=(7.4, 37.2), xytext=(0.6, 37.2), arrowprops=dict(arrowstyle="<->", color=AZUL, lw=1.5))
    ax.text(4, 37.5, "janela de 7 dias: média móvel e acumulado usam só estes dias",
            ha="center", fontsize=9, color=AZUL, fontweight="bold")
    ax.text(8, 33.6, "dia avaliado\n(fica fora da\nprópria janela)", ha="center", fontsize=8.5,
            color=LARANJA, fontweight="bold")
    ax.set_yticks(range(25, 39, 3))
    ax.set_title("(b) Os atributos históricos de um dia usam apenas os dias anteriores", loc="left", fontsize=10)
    fig.suptitle("Cuidados para evitar o vazamento de informação", fontweight="bold")
    fig.tight_layout()
    salvar(fig, "fund_08_divisao_temporal.png")


# ---------------------------------------------------------------------------
# Figura 9 (Seção 2.13) - Matriz de confusão e curva de precisão e revocação
# ---------------------------------------------------------------------------
def fig_metricas():
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.6), gridspec_kw={"width_ratios": [1, 1.1]})

    ax = axs[0]
    ax.set_xlim(0, 3); ax.set_ylim(0, 3.2); ax.axis("off")
    cel = {(0, 0): ("VP", "evento detectado", VERDE), (1, 0): ("FN", "evento perdido", LARANJA),
           (0, 1): ("FP", "alarme falso", LARANJA), (1, 1): ("VN", "dia normal\nreconhecido", VERDE)}
    for (col, lin), (sig, txt, c) in cel.items():
        x, y = 1 + col, 1.6 - lin
        ax.add_patch(Rectangle((x, y), 1, 1, facecolor=c, alpha=0.18, edgecolor="white", lw=3))
        ax.text(x + 0.5, y + 0.62, sig, ha="center", fontsize=14, fontweight="bold")
        ax.text(x + 0.5, y + 0.3, txt, ha="center", va="center", fontsize=8.5)
    ax.text(1.5, 2.7, "Com alarme", ha="center", fontsize=9, fontweight="bold")
    ax.text(2.5, 2.7, "Sem alarme", ha="center", fontsize=9, fontweight="bold")
    ax.text(0.95, 2.1, "Dia extremo\n(rótulo)", ha="right", va="center", fontsize=9, fontweight="bold")
    ax.text(0.95, 1.1, "Dia normal\n(rótulo)", ha="right", va="center", fontsize=9, fontweight="bold")
    ax.text(2.0, 3.05, "Decisão do modelo", ha="center", fontsize=9, color=CINZA)
    ax.text(1.5, 0.95 - 0.55, "Precisão = VP / (VP + FP)\nRevocação = VP / (VP + FN)",
            ha="center", va="center", fontsize=9.5)
    ax.set_title("(a) Matriz de confusão", loc="left", fontsize=10)

    ax = axs[1]
    rng = np.random.default_rng(2)
    n, prop = 3000, 0.20
    y = np.r_[np.ones(int(n * prop)), np.zeros(n - int(n * prop))]
    s = np.r_[rng.normal(1.4, 1, int(n * prop)), rng.normal(0, 1, n - int(n * prop))]
    p, r, _ = precision_recall_curve(y, s)
    ap = average_precision_score(y, s)
    ax.fill_between(r, p, step="post", color=AZUL, alpha=0.15)
    ax.step(r, p, where="post", color=AZUL, lw=2, label=f"Modelo (PR-AUC = {ap:.2f})".replace(".", ","))
    ax.axhline(prop, color=CINZA, ls="--", lw=1.2, label=f"Acaso (PR-AUC = proporção de eventos = {prop:.2f})".replace(".", ","))
    ax.plot([0, 1], [1, 1], color=VERDE, ls=":", lw=1.8, label="Modelo perfeito (PR-AUC = 1)")
    ax.text(0.45, 0.3, "PR-AUC = área\nsombreada", ha="center", fontsize=9, color=AZUL, fontweight="bold")
    ax.annotate("início da lista: só os dias\nmais suspeitos, quase todos extremos", xy=(0.04, 0.95),
                xytext=(0.42, 0.86), fontsize=8.5, arrowprops=dict(arrowstyle="->", color=CINZA))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)
    ax.set_xlabel("Revocação (fração dos eventos encontrados)")
    ax.set_ylabel("Precisão (fração de alarmes corretos)")
    ax.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1)
    ax.set_title("(b) Curva de precisão e revocação (dados ilustrativos)", loc="left", fontsize=10)
    fig.tight_layout()
    salvar(fig, "fund_09_metricas.png")


if __name__ == "__main__":
    fig_selecao()
    fig_percentis()
    fig_ciclica()
    fig_tipos_anomalia()
    fig_zscore()
    fig_isolation_forest()
    fig_lof()
    fig_divisao()
    fig_metricas()
