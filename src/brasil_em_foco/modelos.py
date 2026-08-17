"""Os 3 modelos do desafio, com uma tentativa real de melhoria sobre a
versão original do hackathon (documentada em `docs/relatorio_critico.md`):

1. Prophet — projeção do PIB. Original usava changepoint_prior_scale=0.5;
   aqui comparamos com um valor mais baixo (menos overfitting) usando um
   holdout real (últimos 8 trimestres, 2023-2024).
2. K-Means — regimes econômicos. Original clusterizava direto nas 4
   features padronizadas; aqui comparamos com PCA antes do K-Means.
3. Regressão linear — desemprego. Original falhava feio no teste
   (R² -22.5) por causa de uma quebra estrutural real entre o período de
   treino (2014-2022, alto desemprego) e teste (2023-2024, baixo
   desemprego); aqui testamos Ridge + dummies de período de choque.

Todas as métricas reportadas por essas funções são calculadas de verdade
sobre os dados — nenhum valor é copiado dos relatórios do hackathon sem
ser recalculado aqui.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

HOLDOUT_TRIMESTRES = 8  # 2023-Q1 a 2024-Q4


def _rmse(y_real, y_previsto) -> float:
    return mean_squared_error(y_real, y_previsto) ** 0.5


# ─────────────────────────────────────────────────────────────────────────
# 1. Prophet — projeção do PIB
# ─────────────────────────────────────────────────────────────────────────

def treinar_prophet_pib(df_gold: pd.DataFrame, changepoint_prior_scale: float) -> dict:
    from prophet import Prophet

    ts = df_gold[["data_referencia", "pib_var_pct_trim"]].dropna().rename(
        columns={"data_referencia": "ds", "pib_var_pct_trim": "y"}
    ).sort_values("ds").reset_index(drop=True)

    treino = ts.iloc[:-HOLDOUT_TRIMESTRES]
    teste = ts.iloc[-HOLDOUT_TRIMESTRES:]

    m_holdout = Prophet(changepoint_prior_scale=changepoint_prior_scale, interval_width=0.8)
    m_holdout.fit(treino)
    future_holdout = m_holdout.make_future_dataframe(periods=HOLDOUT_TRIMESTRES, freq="QE")
    forecast_holdout = m_holdout.predict(future_holdout)
    pred_teste = forecast_holdout.tail(HOLDOUT_TRIMESTRES)["yhat"].to_numpy()
    real_teste = teste["y"].to_numpy()
    mae = mean_absolute_error(real_teste, pred_teste)
    rmse = _rmse(real_teste, pred_teste)

    # Refit com todos os dados para a projeção real 2025-2026
    m_full = Prophet(changepoint_prior_scale=changepoint_prior_scale, interval_width=0.8)
    m_full.fit(ts)
    future_full = m_full.make_future_dataframe(periods=HOLDOUT_TRIMESTRES, freq="QE")
    forecast_full = m_full.predict(future_full)
    previsao_futura = forecast_full.tail(HOLDOUT_TRIMESTRES)[["ds", "yhat", "yhat_lower", "yhat_upper"]]

    deltas = np.asarray(m_full.params["delta"]).reshape(-1)
    principais_changepoints = (
        pd.Series(deltas, index=m_full.changepoints).abs().sort_values(ascending=False).head(3)
    )

    return {
        "changepoint_prior_scale": changepoint_prior_scale,
        "holdout_mae": mae,
        "holdout_rmse": rmse,
        "previsao_media_futura": previsao_futura["yhat"].mean(),
        "previsao_futura": previsao_futura,
        "max_abs_delta": float(np.abs(deltas).max()),
        "changepoints_principais": [d.date().isoformat() for d in principais_changepoints.index],
        "serie_completa": ts,
    }


def testar_prophet_com_regressores(df_gold: pd.DataFrame, changepoint_prior_scale: float = 0.2) -> dict:
    """Experimento: Prophet com câmbio e juros real como regressores externos,
    avaliado no mesmo holdout (2023-2024). Só é possível para o holdout porque
    os valores reais de câmbio/juros desse período já são conhecidos — para uma
    previsão real de 2025-2026 seria necessário projetar essas variáveis
    também, o que está fora do escopo deste projeto (ver README)."""
    from prophet import Prophet

    cols = ["data_referencia", "pib_var_pct_trim", "cambio_brl_usd", "juros_real_pct"]
    ts = df_gold[cols].dropna().rename(
        columns={"data_referencia": "ds", "pib_var_pct_trim": "y"}
    ).sort_values("ds").reset_index(drop=True)

    treino = ts.iloc[:-HOLDOUT_TRIMESTRES]
    teste = ts.iloc[-HOLDOUT_TRIMESTRES:]

    m = Prophet(changepoint_prior_scale=changepoint_prior_scale, interval_width=0.8)
    m.add_regressor("cambio_brl_usd")
    m.add_regressor("juros_real_pct")
    m.fit(treino)
    forecast = m.predict(teste[["ds", "cambio_brl_usd", "juros_real_pct"]])

    mae = mean_absolute_error(teste["y"], forecast["yhat"])
    rmse = _rmse(teste["y"], forecast["yhat"])
    return {"holdout_mae": mae, "holdout_rmse": rmse}


def validar_forecast_vs_real(previsao_futura: pd.DataFrame, pib_real: pd.DataFrame) -> dict:
    """Compara a previsão do Prophet com o PIB que realmente aconteceu, usando
    dados IBGE que só existem porque este projeto está sendo reconstruído em
    2026 — a equipe original, em maio de 2026, não tinha como fazer essa
    checagem. `pib_real` vem de `ingestao.fetch_pib_var_trim_real`.
    """
    fut = previsao_futura.copy()
    fut["periodo"] = fut["ds"].dt.to_period("Q").astype(str).str.replace("Q", "-Q")
    comparado = fut.merge(pib_real[["periodo", "pib_var_pct_trim_real"]], on="periodo", how="inner")
    if comparado.empty:
        return {"n_trimestres": 0}

    mae = mean_absolute_error(comparado["pib_var_pct_trim_real"], comparado["yhat"])
    rmse = _rmse(comparado["pib_var_pct_trim_real"], comparado["yhat"])
    return {
        "n_trimestres": len(comparado),
        "mae": mae,
        "rmse": rmse,
        "tabela": comparado[["periodo", "yhat", "pib_var_pct_trim_real"]].rename(
            columns={"yhat": "previsto", "pib_var_pct_trim_real": "real"}
        ),
    }


# ─────────────────────────────────────────────────────────────────────────
# 2. K-Means — regimes econômicos
# ─────────────────────────────────────────────────────────────────────────

FEATURES_KMEANS = ["indice_de_miseria", "pib_var_pct_trim", "juros_real_pct", "cambio_brl_usd"]


def _rotular_clusters(df: pd.DataFrame, cluster_col: str) -> dict[int, str]:
    """Rotula cada cluster pelo choque_periodo predominante entre seus membros.

    Uma primeira versão rotulava os clusters ordenando pela média de
    pib_var_pct_trim ("Crise Profunda" = menor PIB médio, "Crescimento
    Estável" = maior). Isso se mostrou enganoso na prática: o cluster com
    maior PIB médio incluía 2020-Q3 a 2022-Q2 (o ricochete pós-crash da
    pandemia + a espiral inflacionária), que é justamente o regime de
    juros reais negativos e miséria mais alta da série — o oposto de
    "crescimento estável". Rotular pela pluralidade de choque_periodo é
    mais honesto: descreve o que o cluster de fato contém, em vez de
    forçar uma narrativa que só olhando o PIB médio não sustenta.
    """
    labels = {}
    for c, grupo in df.groupby(cluster_col):
        contagem = grupo["choque_periodo"].value_counts(normalize=True)
        plurality, pct = contagem.index[0], contagem.iloc[0]
        labels[c] = f"{plurality} ({pct:.0%} dos trimestres)"
    return labels


def treinar_kmeans_regimes(df_gold: pd.DataFrame, k: int = 3, random_state: int = 42) -> dict:
    from sklearn.metrics import adjusted_rand_score

    df = df_gold.dropna(subset=FEATURES_KMEANS).copy()
    X = StandardScaler().fit_transform(df[FEATURES_KMEANS])
    y_real = df["choque_periodo"]

    km_base = KMeans(n_clusters=k, random_state=random_state, n_init=10).fit(X)
    sil_base = silhouette_score(X, km_base.labels_)
    ari_base = adjusted_rand_score(y_real, km_base.labels_)

    X_pca = PCA(n_components=2, random_state=random_state).fit_transform(X)
    km_pca = KMeans(n_clusters=k, random_state=random_state, n_init=10).fit(X_pca)
    sil_pca = silhouette_score(X_pca, km_pca.labels_)
    ari_pca = adjusted_rand_score(y_real, km_pca.labels_)

    usar_pca = sil_pca > sil_base
    labels_finais = km_pca.labels_ if usar_pca else km_base.labels_
    df["cluster"] = labels_finais
    rotulos = _rotular_clusters(df, "cluster")
    df["regime"] = df["cluster"].map(rotulos)

    centroides = df.groupby("cluster")[FEATURES_KMEANS].mean().round(2)

    return {
        "silhouette_sem_pca": sil_base,
        "silhouette_com_pca": sil_pca,
        "ari_sem_pca": ari_base,
        "ari_com_pca": ari_pca,
        "usou_pca": usar_pca,
        "df_rotulado": df[["periodo", "ano", "trimestre", "choque_periodo", "cluster", "regime"] + FEATURES_KMEANS],
        "centroides": centroides,
    }


# ─────────────────────────────────────────────────────────────────────────
# 3. Regressão — desemprego
# ─────────────────────────────────────────────────────────────────────────

FEATURES_REGRESSAO = ["pib_var_pct_trim", "cambio_brl_usd", "taxa_selic_meta_pct"]


def treinar_regressao_desemprego(df_gold: pd.DataFrame) -> dict:
    df = df_gold.dropna(subset=FEATURES_REGRESSAO + ["taxa_desocupacao_pct"]).copy()
    treino = df[df["ano"] <= 2022]
    teste = df[df["ano"] >= 2023]

    # --- Baseline: réplica do modelo original ---
    X_treino = treino[FEATURES_REGRESSAO]
    y_treino = treino["taxa_desocupacao_pct"]
    X_teste = teste[FEATURES_REGRESSAO]
    y_teste = teste["taxa_desocupacao_pct"]

    baseline = LinearRegression().fit(X_treino, y_treino)
    r2_treino_base = r2_score(y_treino, baseline.predict(X_treino))
    r2_teste_base = r2_score(y_teste, baseline.predict(X_teste))
    rmse_teste_base = _rmse(y_teste, baseline.predict(X_teste))

    # --- Melhorado: Ridge + dummies de período de choque ---
    df_dummies = pd.get_dummies(df["choque_periodo"], prefix="choque", drop_first=True)
    df_full = pd.concat([df[FEATURES_REGRESSAO + ["ano", "taxa_desocupacao_pct"]], df_dummies], axis=1)
    cols_melhorado = FEATURES_REGRESSAO + list(df_dummies.columns)

    treino_m = df_full[df_full["ano"] <= 2022]
    teste_m = df_full[df_full["ano"] >= 2023]

    ridge = Ridge(alpha=1.0).fit(treino_m[cols_melhorado], treino_m["taxa_desocupacao_pct"])
    r2_treino_melhorado = r2_score(treino_m["taxa_desocupacao_pct"], ridge.predict(treino_m[cols_melhorado]))
    r2_teste_melhorado = r2_score(teste_m["taxa_desocupacao_pct"], ridge.predict(teste_m[cols_melhorado]))
    rmse_teste_melhorado = _rmse(teste_m["taxa_desocupacao_pct"], ridge.predict(teste_m[cols_melhorado]))

    return {
        "baseline": {
            "coeficientes": dict(zip(FEATURES_REGRESSAO, baseline.coef_, strict=True)),
            "intercepto": baseline.intercept_,
            "r2_treino": r2_treino_base,
            "r2_teste": r2_teste_base,
            "rmse_teste": rmse_teste_base,
        },
        "melhorado": {
            "features": cols_melhorado,
            "coeficientes": dict(zip(cols_melhorado, ridge.coef_, strict=True)),
            "intercepto": ridge.intercept_,
            "r2_treino": r2_treino_melhorado,
            "r2_teste": r2_teste_melhorado,
            "rmse_teste": rmse_teste_melhorado,
        },
        "desemprego_medio_treino": y_treino.mean(),
        "desemprego_medio_teste": y_teste.mean(),
    }
