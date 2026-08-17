"""Pipeline raw -> gold: uma visão trimestral única (2014-Q1 a 2024-Q4).

Porta para pandas a especificação usada originalmente com o Genie Code
(Databricks): agrega as 4 tabelas raw por trimestre e calcula as features
usadas nos modelos e nos gráficos (índice de miséria, juros real,
classificação de ciclo, período de choque).
"""

from __future__ import annotations

import pandas as pd


def _classificar_ciclo(pib_var: float | None) -> str:
    if pib_var is None or pd.isna(pib_var):
        return "Sem dado"
    if pib_var > 0.5:
        return "Expansão"
    if pib_var < -0.5:
        return "Contração"
    return "Estagnação"


def _classificar_choque(ano: int) -> str:
    if ano in (2015, 2016):
        return "Recessão 2015-16"
    if ano == 2020:
        return "Pandemia 2020"
    if ano in (2021, 2022):
        return "Espiral Inflacionária 2021-22"
    return "Período Normal"


def build_visao_integrada(
    macroeconomicos: pd.DataFrame,
    mercado_trabalho: pd.DataFrame,
    renda_distribuicao: pd.DataFrame,
    setor_externo: pd.DataFrame,
) -> pd.DataFrame:
    """Junta as 4 tabelas raw numa visão trimestral com features calculadas."""
    macro_q = (
        macroeconomicos.groupby(["ano", "trimestre"], as_index=False)
        .agg(
            ipca_acum_12m_pct=("ipca_acum_12m_pct", "mean"),
            taxa_selic_meta_pct=("taxa_selic_meta_pct", "mean"),
            pib_var_pct_trim=("pib_var_pct_trim", "max"),
        )
    )
    ext_q = (
        setor_externo.groupby(["ano", "trimestre"], as_index=False)
        .agg(
            cambio_brl_usd=("cambio_brl_usd", "mean"),
            reservas_internacionais_usd_bi=("reservas_internacionais_usd_bi", "mean"),
            balanca_comercial_usd_bi=("balanca_comercial_usd_bi", "sum"),
            divida_publica_pct_pib=("divida_publica_pct_pib", "mean"),
        )
    )

    df = macro_q.merge(mercado_trabalho, on=["ano", "trimestre"], how="left", suffixes=("", "_trab"))
    df = df.merge(ext_q, on=["ano", "trimestre"], how="left")
    df = df.merge(renda_distribuicao, on="ano", how="left")

    df["periodo"] = df["ano"].astype(str) + "-Q" + df["trimestre"].astype(str)
    df["indice_de_miseria"] = df["ipca_acum_12m_pct"] + df["taxa_desocupacao_pct"]
    df["juros_real_pct"] = df["taxa_selic_meta_pct"] - df["ipca_acum_12m_pct"]
    df["classificacao_ciclo"] = df["pib_var_pct_trim"].apply(_classificar_ciclo)
    df["choque_periodo"] = df["ano"].apply(_classificar_choque)

    df["data_referencia"] = pd.PeriodIndex(df["periodo"], freq="Q").to_timestamp(how="end").normalize()

    cols = [
        "periodo", "ano", "trimestre", "data_referencia",
        "ipca_acum_12m_pct", "taxa_selic_meta_pct", "pib_var_pct_trim",
        "taxa_desocupacao_pct", "pop_ocupada_mi", "taxa_formalizacao_pct", "rendimento_medio_real_brl",
        "cambio_brl_usd", "reservas_internacionais_usd_bi", "balanca_comercial_usd_bi",
        "indice_gini", "ratio_q5_q1", "taxa_pobreza_pct", "pib_per_capita_brl", "divida_publica_pct_pib",
        "indice_de_miseria", "juros_real_pct", "classificacao_ciclo", "choque_periodo",
    ]
    return df[cols].sort_values(["ano", "trimestre"]).reset_index(drop=True)
