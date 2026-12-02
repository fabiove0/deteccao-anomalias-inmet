"""Experimentos: Z-score, Isolation Forest e LOF nos 3 cenários de atributos.
 
Lê a tabela `base_diaria` (gerada por daily.py) e, para cada cenário e algoritmo:
  1. padroniza as colunas com média e desvio padrão do TREINO;
  2. ajusta o modelo só no treino (o rótulo nunca é usado no ajuste);
  3. escolhe os hiperparâmetros pela PR-AUC na VALIDAÇÃO;
  4. escolhe o limiar de decisão pelo F1 na VALIDAÇÃO;
  5. aplica tudo, uma única vez, no TESTE.
 
Tudo é salvo na pasta `resultados/` para análise posterior (ver README no relatório).
"""
import json
import platform
import time
from datetime import datetime
from pathlib import Path
 
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
 
from daily import CENARIOS, CONDICOES
 
RAIZ = Path(__file__).resolve().parent.parent
CAMINHO_BANCO = RAIZ / "meteorologia.duckdb"
TABELA_DIARIA = "base_diaria"
PASTA_SAIDA = RAIZ / "resultados"
 
SEMENTE = 42                      # fixa a aleatoriedade do Isolation Forest
SEMENTES_ROBUSTEZ = [0, 1, 2, 3, 4]  # repete o IF escolhido com outras sementes
 
# Hiperparâmetros testados na validação
GRADE_IF = [
    {"n_estimators": n, "max_samples": s, "max_features": f}
    for n in (100, 300)
    for s in (128, 256, 512, 1024, 2048)
    for f in (0.5, 1.0)
]
GRADE_LOF = [{"n_neighbors": k} for k in (5, 10, 20, 35, 50, 100, 150, 200, 300)]
GRADE_ZSCORE = [{}]               # o Z-score não tem hiperparâmetro; só o limiar
 
ROTULO = "evento_extremo"
DIVISOES = ["treino", "validacao", "teste"]
 
 
# ---------------------------------------------------------------- algoritmos
# Todos devolvem uma pontuação em que MAIOR = MAIS ANÔMALO.
 
def pontuar_zscore(X_tr, X_outros, _params, _semente):
    """Maior |z| entre as colunas. X já vem padronizado com o treino, então z = valor."""
    return [np.abs(X).max(axis=1) for X in X_outros]
 
 
def pontuar_iforest(X_tr, X_outros, params, semente):
    modelo = IsolationForest(random_state=semente, n_jobs=-1, **params).fit(X_tr)
    return [-modelo.score_samples(X) for X in X_outros]
 
 
def pontuar_lof(X_tr, X_outros, params, _semente):
    modelo = LocalOutlierFactor(novelty=True, n_jobs=-1, **params).fit(X_tr)
    return [-modelo.score_samples(X) for X in X_outros]
 
 
ALGORITMOS = {
    "zscore": (pontuar_zscore, GRADE_ZSCORE),
    "isolation_forest": (pontuar_iforest, GRADE_IF),
    "lof": (pontuar_lof, GRADE_LOF),
}
 
 
# ---------------------------------------------------------------- métricas
 
def limiar_por_f1(y, s):
    """Limiar que maximiza o F1 (usado só na validação)."""
    prec, rec, lim = precision_recall_curve(y, s)
    f1 = 2 * prec * rec / np.where(prec + rec == 0, 1, prec + rec)
    i = int(np.nanargmax(f1[:-1]))     # o último ponto da curva não tem limiar
    return float(lim[i])
 
 
def metricas(y, s, limiar):
    pred = (s >= limiar).astype(int)
    prev = y.mean()
    pr_auc = average_precision_score(y, s)
    return {
        "n_dias": len(y),
        "n_eventos": int(y.sum()),
        "prevalencia": prev,
        "pr_auc": pr_auc,
        "lift_pr_auc": pr_auc / prev if prev > 0 else np.nan,   # quantas vezes melhor que o acaso
        "roc_auc": roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan,
        "limiar": limiar,
        "n_alarmes": int(pred.sum()),
        "pct_alarmes": pred.mean(),
        "verdadeiros_positivos": int(((pred == 1) & (y == 1)).sum()),
        "falsos_positivos": int(((pred == 1) & (y == 0)).sum()),
        "falsos_negativos": int(((pred == 0) & (y == 1)).sum()),
        "verdadeiros_negativos": int(((pred == 0) & (y == 0)).sum()),
        "precisao": precision_score(y, pred, zero_division=0),
        "revocacao": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
    }
 
 
# ---------------------------------------------------------------- experimento
 
def preparar(base, colunas):
    partes = {d: base[base["split"] == d] for d in DIVISOES}
    scaler = StandardScaler().fit(partes["treino"][colunas])
    X = {d: scaler.transform(partes[d][colunas]) for d in DIVISOES}
    y = {d: partes[d][ROTULO].to_numpy().astype(int) for d in DIVISOES}
    padron = pd.DataFrame({"coluna": colunas, "media_treino": scaler.mean_,
                           "desvio_padrao_treino": scaler.scale_})
    return partes, X, y, padron
 
 
def rodar(base, pasta_saida=PASTA_SAIDA):
    inicio = time.time()
    pasta_saida = Path(pasta_saida)
    pasta_saida.mkdir(parents=True, exist_ok=True)
 
    base = base[base["usavel"]].copy()
    base["data"] = pd.to_datetime(base["data"])
    base = base.sort_values("data").reset_index(drop=True)
 
    tab_grade, tab_final, tab_padron, tab_cond, tab_sementes, pontuacoes = [], [], [], [], [], []
 
    for cen, colunas in CENARIOS.items():
        partes, X, y, padron = preparar(base, colunas)
        tab_padron.append(padron.assign(cenario=cen))
 
        for alg, (funcao, grade) in ALGORITMOS.items():
            # 1) Grade de hiperparâmetros: ajusta no treino, mede PR-AUC na validação
            melhor = None
            for params in grade:
                t0 = time.time()
                s_tr, s_va = funcao(X["treino"], [X["treino"], X["validacao"]], params, SEMENTE)
                linha = {"cenario": cen, "algoritmo": alg, "hiperparametros": json.dumps(params),
                         **{f"param_{k}": v for k, v in params.items()},
                         "pr_auc_treino": average_precision_score(y["treino"], s_tr),
                         "pr_auc_validacao": average_precision_score(y["validacao"], s_va),
                         "segundos": round(time.time() - t0, 2)}
                tab_grade.append(linha)
                if melhor is None or linha["pr_auc_validacao"] > melhor[1]:
                    melhor = (params, linha["pr_auc_validacao"])
            params = melhor[0]
 
            # 2) Configuração escolhida: pontua as 3 divisões, limiar pelo F1 da validação
            s = dict(zip(DIVISOES, funcao(X["treino"], [X[d] for d in DIVISOES], params, SEMENTE)))
            limiar = limiar_por_f1(y["validacao"], s["validacao"])
            for d in DIVISOES:
                tab_final.append({"cenario": cen, "algoritmo": alg, "divisao": d,
                                  "hiperparametros": json.dumps(params),
                                  **metricas(y[d], s[d], limiar)})
                pred = (s[d] >= limiar).astype(int)
                p = partes[d]
                pontuacoes.append(pd.DataFrame({
                    "data": p["data"].values, "divisao": d, "cenario": cen, "algoritmo": alg,
                    "pontuacao": s[d], "alarme": pred, ROTULO: y[d],
                    **{c: p[c].values for c in CONDICOES}}))
                # 3) Revocação por condição do rótulo: qual tipo de extremo o modelo acha
                for c in CONDICOES:
                    m = p[c].to_numpy().astype(bool)
                    tab_cond.append({"cenario": cen, "algoritmo": alg, "divisao": d,
                                     "condicao": c, "dias_com_condicao": int(m.sum()),
                                     "detectados": int(pred[m].sum()),
                                     "revocacao": pred[m].mean() if m.any() else np.nan})
 
            # 4) Robustez: IF escolhido com outras sementes (variação só pela aleatoriedade)
            if alg == "isolation_forest":
                for sem in SEMENTES_ROBUSTEZ:
                    sv, st = funcao(X["treino"], [X["validacao"], X["teste"]], params, sem)
                    lim = limiar_por_f1(y["validacao"], sv)
                    mt = metricas(y["teste"], st, lim)
                    tab_sementes.append({"cenario": cen, "semente": sem,
                                         "pr_auc_validacao": average_precision_score(y["validacao"], sv),
                                         "pr_auc_teste": mt["pr_auc"], "f1_teste": mt["f1"]})
            print(f"Cenário {cen} | {alg:16s} | escolhido {params} | "
                  f"PR-AUC val {melhor[1]:.3f}")
 
    # ---------------------------------------------------------------- salvar
    grade = pd.DataFrame(tab_grade)
    final = pd.DataFrame(tab_final)
    padron = pd.concat(tab_padron, ignore_index=True)
    cond = pd.DataFrame(tab_cond)
    sementes = pd.DataFrame(tab_sementes)
    pont = pd.concat(pontuacoes, ignore_index=True)
 
    grade.to_csv(pasta_saida / "grade_hiperparametros.csv", index=False)
    final.to_csv(pasta_saida / "metricas_finais.csv", index=False)
    padron.to_csv(pasta_saida / "padronizacao.csv", index=False)
    cond.to_csv(pasta_saida / "revocacao_por_condicao.csv", index=False)
    sementes.to_csv(pasta_saida / "robustez_sementes_iforest.csv", index=False)
    pont.to_csv(pasta_saida / "pontuacoes_diarias.csv", index=False)
 
    metadados = {
        "data_execucao": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(), "pandas": pd.__version__,
        "numpy": np.__version__, "scikit_learn": sklearn.__version__,
        "semente": SEMENTE, "sementes_robustez": SEMENTES_ROBUSTEZ,
        "grades": {"isolation_forest": GRADE_IF, "lof": GRADE_LOF},
        "cenarios": {str(k): v for k, v in CENARIOS.items()},
        "dias_por_divisao": base["split"].value_counts().to_dict(),
        "duracao_segundos": round(time.time() - inicio, 1),
    }
    (pasta_saida / "metadados.json").write_text(json.dumps(metadados, indent=2, ensure_ascii=False),
                                                encoding="utf-8")
 
    texto = relatorio(base, grade, final, padron, cond, sementes)
    (pasta_saida / "relatorio_experimentos.txt").write_text(texto, encoding="utf-8")
    print(texto)
    return final
 
 
def relatorio(base, grade, final, padron, cond, sementes):
    r = []
    add = r.append
    pd.set_option("display.width", 200)
    add("RELATÓRIO DOS EXPERIMENTOS")
    add(f"Gerado em {datetime.now():%Y-%m-%d %H:%M}")
    add("\n0) Dias usados (mesmos nos 3 cenários) e prevalência do rótulo")
    t = base.groupby("split")[ROTULO].agg(dias="size", eventos="sum", prevalencia="mean").reindex(DIVISOES)
    t["f1_marcar_todos"] = 2 * t["prevalencia"] / (1 + t["prevalencia"])
    add(t.round(4).to_string())
    add("Referências do acaso: PR-AUC aleatória ≈ prevalência ('lift' = PR-AUC ÷ prevalência);")
    add("F1 de marcar TODOS os dias como evento = f1_marcar_todos. Se pct_alarmes ≈ 1, o limiar")
    add("escolhido virou 'marcar tudo' e o F1 não diz nada sobre o modelo: compare pela PR-AUC.")
 
    add("\n1) RESULTADO PRINCIPAL: TESTE (2024-2025)")
    cols = ["pr_auc", "lift_pr_auc", "precisao", "revocacao", "f1", "pct_alarmes", "hiperparametros"]
    te = final[final["divisao"] == "teste"].set_index(["cenario", "algoritmo"])[cols]
    add(te.round(3).to_string())
 
    add("\n2) Mesmas métricas na VALIDAÇÃO (onde as escolhas foram feitas)")
    va = final[final["divisao"] == "validacao"].set_index(["cenario", "algoritmo"])[cols[:-1] + ["limiar"]]
    add(va.round(3).to_string())
 
    add("\n3) PR-AUC no teste: algoritmo x cenário")
    add(final[final["divisao"] == "teste"].pivot(index="algoritmo", columns="cenario",
                                                    values="pr_auc").round(3).to_string())
    add("\n   Melhor algoritmo em cada cenário (teste):")
    for cen, g in final[final["divisao"] == "teste"].groupby("cenario"):
        m = g.loc[g["pr_auc"].idxmax()]
        add(f"   Cenário {cen}: {m['algoritmo']} (PR-AUC {m['pr_auc']:.3f})")
 
    add("\n4) Matriz de confusão no teste")
    mc = ["verdadeiros_positivos", "falsos_positivos", "falsos_negativos", "verdadeiros_negativos", "limiar"]
    add(final[final["divisao"] == "teste"].set_index(["cenario", "algoritmo"])[mc].round(3).to_string())
 
    add("\n5) Grade de hiperparâmetros (PR-AUC na validação; * = escolhido)")
    escolhidos = set(zip(final["cenario"], final["algoritmo"], final["hiperparametros"]))
    g = grade.copy()
    g["escolhido"] = ["*" if (a, b, c) in escolhidos else "" for a, b, c in
                      zip(g["cenario"], g["algoritmo"], g["hiperparametros"])]
    for alg in ["isolation_forest", "lof"]:
        add(f"\n   {alg}")
        add(g[g["algoritmo"] == alg][["cenario", "hiperparametros", "pr_auc_treino",
                                      "pr_auc_validacao", "escolhido"]].round(3).to_string(index=False))
 
    add("\n6) Revocação por condição do rótulo no teste (fração de dias de cada tipo que viraram alarme)")
    c = cond[cond["divisao"] == "teste"].pivot_table(index=["cenario", "algoritmo"],
                                                     columns="condicao", values="revocacao")
    add(c.round(3).to_string())
    n = cond[(cond["divisao"] == "teste")].groupby("condicao")["dias_com_condicao"].first()
    add("   Dias de teste com cada condição: " + ", ".join(f"{k}={v}" for k, v in n.items()))
 
    add("\n7) Robustez do Isolation Forest a sementes (teste)")
    if len(sementes):
        add(sementes.groupby("cenario")[["pr_auc_teste", "f1_teste"]].agg(["mean", "std", "min", "max"])
            .round(3).to_string())
 
    add("\n8) Padronização: média e desvio padrão calculados no treino (cenário 3 contém todas as colunas)")
    add(padron[padron["cenario"] == max(CENARIOS)].drop(columns="cenario").round(3).to_string(index=False))
 
    add("\nArquivos gerados em resultados/:")
    add("  metricas_finais.csv            métricas de treino/validação/teste da configuração escolhida")
    add("  grade_hiperparametros.csv      cada configuração testada e sua PR-AUC")
    add("  pontuacoes_diarias.csv         pontuação, alarme e rótulo de cada dia (para gráficos)")
    add("  revocacao_por_condicao.csv     que tipo de extremo cada modelo encontra")
    add("  robustez_sementes_iforest.csv  variação do IF com outras sementes")
    add("  padronizacao.csv               média e desvio padrão do treino por cenário")
    add("  metadados.json                 versões, sementes, grades e data da execução")
    return "\n".join(r)
 
 
def main():
    import duckdb
    with duckdb.connect(str(CAMINHO_BANCO), read_only=True) as con:
        base = con.execute(f"SELECT * FROM {TABELA_DIARIA}").df()
    rodar(base)
 
 
if __name__ == "__main__":
    main()
 