"""Análise setorial: ROA, ROE e margem líquida de 3 setores (2014-2024).

Dados de origem: 6 blue chips (Vale, Petrobras, Itaú, Bradesco, Renner,
Magazine Luiza), coletados via Fundamentus durante o hackathon e já
consolidados por setor em `data/raw/setorial_roe_roa_margem.csv`.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

SETORES = ["Commodities", "Financeiro", "Varejo"]


def carregar_setorial(caminho: str | Path) -> pd.DataFrame:
    df = pd.read_csv(caminho)
    df["ano"] = df["ano"].astype(int)
    df["trimestre"] = df["trimestre"].astype(int)
    return df


def resumo_2014_vs_2024(df: pd.DataFrame) -> pd.DataFrame:
    """Compara ROA/ROE/margem médios de 2014 com 2024, por setor."""
    linhas = []
    for setor in SETORES:
        sub = df[df["setor"] == setor]
        ini = sub[sub["ano"] == 2014]
        fim = sub[sub["ano"] == 2024]
        for metrica, col in [("ROA (%)", "roa_setor_pct"), ("ROE (%)", "roe_setor_pct"), ("Margem Líquida (%)", "margem_liq_setor_pct")]:
            v_ini = ini[col].mean()
            v_fim = fim[col].mean()
            linhas.append({
                "setor": setor,
                "metrica": metrica,
                "2014": round(v_ini, 2),
                "2024": round(v_fim, 2),
                "variacao_p.p.": round(v_fim - v_ini, 2),
            })
    return pd.DataFrame(linhas)


def media_anual(df: pd.DataFrame) -> pd.DataFrame:
    """Média anual de ROA/ROE/margem por setor — para plotar a trajetória 2014-2024."""
    return (
        df.groupby(["setor", "ano"], as_index=False)
        .agg(
            roa_setor_pct=("roa_setor_pct", "mean"),
            roe_setor_pct=("roe_setor_pct", "mean"),
            margem_liq_setor_pct=("margem_liq_setor_pct", "mean"),
        )
    )
