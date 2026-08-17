"""Ingestão de dados macroeconômicos (2014-2024).

Porta para pandas puro a lógica do notebook Databricks original
(`01_ingestao.py`), que rodava em PySpark. As séries do Banco Central
(câmbio, Selic, IPCA, reservas, balança comercial) são buscadas ao vivo
na API pública do BCB SGS. PIB trimestral, desemprego, formalização e
distribuição de renda usam as mesmas tabelas-âncora do notebook original,
ancoradas em números oficiais do IBGE/IPEA — a extração ao vivo via IBGE
SIDRA já era tratada como "complexa" na versão original e permanece fora
de escopo aqui pelo mesmo motivo.
"""

from __future__ import annotations

import time
from datetime import date

import pandas as pd
import requests

ANO_INICIO = 2014
ANO_FIM = 2024
DATA_INICIO = f"{ANO_INICIO}-01-01"
DATA_FIM = f"{ANO_FIM}-12-31"

BCB_SGS_URL = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{serie}/dados"


def _fetch_bcb_sgs_janela(serie_id: int, data_inicio: str, data_fim: str, max_retries: int = 3) -> pd.DataFrame:
    ini = f"{data_inicio[8:10]}/{data_inicio[5:7]}/{data_inicio[:4]}"
    fim = f"{data_fim[8:10]}/{data_fim[5:7]}/{data_fim[:4]}"
    params = {"formato": "json", "dataInicial": ini, "dataFinal": fim}
    url = BCB_SGS_URL.format(serie=serie_id)
    for attempt in range(max_retries):
        try:
            r = requests.get(url, params=params, timeout=30)
            r.raise_for_status()
            data = r.json()
            if not isinstance(data, list) or not data:
                return pd.DataFrame(columns=["data_referencia", "valor"])
            df = pd.DataFrame(data)
            df["data_referencia"] = pd.to_datetime(df["data"], format="%d/%m/%Y")
            df["valor"] = df["valor"].astype(str).str.replace(",", ".").astype(float)
            return df[["data_referencia", "valor"]]
        except Exception:
            if attempt == max_retries - 1:
                return pd.DataFrame(columns=["data_referencia", "valor"])
            time.sleep(2**attempt)
    return pd.DataFrame(columns=["data_referencia", "valor"])


def fetch_bcb_sgs(serie_id: int, data_inicio: str, data_fim: str, max_retries: int = 3) -> pd.DataFrame:
    """Busca uma série temporal do BCB SGS.

    Séries diárias (câmbio, Selic, reservas) são limitadas pela API a janelas
    de no máximo 10 anos por requisição — para o período 2014-2024 (11 anos),
    a busca é feita em blocos de até 9 anos e depois concatenada.
    """
    inicio_dt, fim_dt = pd.Timestamp(data_inicio), pd.Timestamp(data_fim)
    blocos = []
    cursor = inicio_dt
    while cursor <= fim_dt:
        fim_bloco = min(cursor + pd.DateOffset(years=9, days=-1), fim_dt)
        blocos.append((cursor.strftime("%Y-%m-%d"), fim_bloco.strftime("%Y-%m-%d")))
        cursor = fim_bloco + pd.DateOffset(days=1)

    partes = [_fetch_bcb_sgs_janela(serie_id, ini, fim, max_retries) for ini, fim in blocos]
    partes = [p for p in partes if not p.empty]
    if not partes:
        return pd.DataFrame(columns=["data_referencia", "valor"])
    return pd.concat(partes, ignore_index=True).drop_duplicates("data_referencia").sort_values("data_referencia")


# ─── Tabelas-âncora (mesmos valores do notebook Databricks original,
#     ancorados em séries oficiais IBGE/BCB/IPEA) ──────────────────────────

PIB_VAR_TRIM = {
    "2014-Q1": 0.6, "2014-Q2": -0.8, "2014-Q3": 0.4, "2014-Q4": 0.1,
    "2015-Q1": -1.5, "2015-Q2": -2.4, "2015-Q3": -1.9, "2015-Q4": -1.5,
    "2016-Q1": -0.9, "2016-Q2": -0.4, "2016-Q3": -0.6, "2016-Q4": -0.5,
    "2017-Q1": 1.0, "2017-Q2": 0.5, "2017-Q3": 0.6, "2017-Q4": 0.3,
    "2018-Q1": 0.6, "2018-Q2": 0.4, "2018-Q3": 0.6, "2018-Q4": 0.4,
    "2019-Q1": 0.3, "2019-Q2": 0.4, "2019-Q3": 0.5, "2019-Q4": 0.4,
    "2020-Q1": -1.5, "2020-Q2": -9.2, "2020-Q3": 7.7, "2020-Q4": 3.2,
    "2021-Q1": 1.2, "2021-Q2": -0.1, "2021-Q3": 0.3, "2021-Q4": 0.5,
    "2022-Q1": 1.7, "2022-Q2": 1.0, "2022-Q3": 0.4, "2022-Q4": -0.1,
    "2023-Q1": 1.4, "2023-Q2": 0.9, "2023-Q3": 0.1, "2023-Q4": 0.0,
    "2024-Q1": 1.0, "2024-Q2": 1.4, "2024-Q3": 0.9, "2024-Q4": 0.2,
}

DESOCUP_TRIM = {
    "2014-Q1": 7.2, "2014-Q2": 6.8, "2014-Q3": 6.7, "2014-Q4": 6.5,
    "2015-Q1": 7.9, "2015-Q2": 8.3, "2015-Q3": 8.9, "2015-Q4": 9.0,
    "2016-Q1": 10.9, "2016-Q2": 11.3, "2016-Q3": 11.8, "2016-Q4": 12.0,
    "2017-Q1": 13.7, "2017-Q2": 13.0, "2017-Q3": 12.4, "2017-Q4": 11.8,
    "2018-Q1": 13.1, "2018-Q2": 12.4, "2018-Q3": 11.9, "2018-Q4": 11.6,
    "2019-Q1": 12.7, "2019-Q2": 12.0, "2019-Q3": 11.8, "2019-Q4": 11.0,
    "2020-Q1": 12.2, "2020-Q2": 13.3, "2020-Q3": 14.6, "2020-Q4": 13.9,
    "2021-Q1": 14.7, "2021-Q2": 14.1, "2021-Q3": 12.6, "2021-Q4": 11.1,
    "2022-Q1": 11.1, "2022-Q2": 9.3, "2022-Q3": 8.7, "2022-Q4": 7.9,
    "2023-Q1": 8.8, "2023-Q2": 8.0, "2023-Q3": 7.7, "2023-Q4": 7.4,
    "2024-Q1": 7.9, "2024-Q2": 6.9, "2024-Q3": 6.4, "2024-Q4": 6.1,
}

POP_OCUP_TRIM = {
    "2014-Q1": 91.7, "2014-Q2": 92.0, "2014-Q3": 92.4, "2014-Q4": 92.8,
    "2015-Q1": 91.5, "2015-Q2": 91.7, "2015-Q3": 91.5, "2015-Q4": 91.7,
    "2016-Q1": 89.8, "2016-Q2": 89.8, "2016-Q3": 89.5, "2016-Q4": 89.9,
    "2017-Q1": 89.0, "2017-Q2": 90.5, "2017-Q3": 91.3, "2017-Q4": 92.1,
    "2018-Q1": 91.3, "2018-Q2": 92.4, "2018-Q3": 93.2, "2018-Q4": 93.4,
    "2019-Q1": 92.8, "2019-Q2": 93.7, "2019-Q3": 94.4, "2019-Q4": 95.0,
    "2020-Q1": 92.7, "2020-Q2": 85.9, "2020-Q3": 82.0, "2020-Q4": 86.2,
    "2021-Q1": 85.7, "2021-Q2": 88.0, "2021-Q3": 92.6, "2021-Q4": 96.0,
    "2022-Q1": 95.7, "2022-Q2": 98.3, "2022-Q3": 99.7, "2022-Q4": 100.5,
    "2023-Q1": 99.0, "2023-Q2": 100.0, "2023-Q3": 100.5, "2023-Q4": 101.0,
    "2024-Q1": 100.2, "2024-Q2": 101.8, "2024-Q3": 102.6, "2024-Q4": 103.2,
}

FORMALIZ_TRIM = {
    "2014-Q1": 60.5, "2014-Q2": 60.8, "2014-Q3": 61.1, "2014-Q4": 61.3,
    "2015-Q1": 60.9, "2015-Q2": 60.7, "2015-Q3": 60.2, "2015-Q4": 59.8,
    "2016-Q1": 58.5, "2016-Q2": 58.2, "2016-Q3": 57.8, "2016-Q4": 57.5,
    "2017-Q1": 57.0, "2017-Q2": 57.3, "2017-Q3": 57.6, "2017-Q4": 57.9,
    "2018-Q1": 57.7, "2018-Q2": 58.0, "2018-Q3": 58.3, "2018-Q4": 58.5,
    "2019-Q1": 58.2, "2019-Q2": 58.5, "2019-Q3": 58.8, "2019-Q4": 59.1,
    "2020-Q1": 58.5, "2020-Q2": 56.8, "2020-Q3": 55.9, "2020-Q4": 56.5,
    "2021-Q1": 56.0, "2021-Q2": 56.8, "2021-Q3": 57.5, "2021-Q4": 58.2,
    "2022-Q1": 58.5, "2022-Q2": 59.0, "2022-Q3": 59.4, "2022-Q4": 59.8,
    "2023-Q1": 59.5, "2023-Q2": 59.9, "2023-Q3": 60.2, "2023-Q4": 60.5,
    "2024-Q1": 60.3, "2024-Q2": 60.7, "2024-Q3": 61.0, "2024-Q4": 61.2,
}

REND_MEDIO_TRIM = {
    "2014-Q1": 2620, "2014-Q2": 2640, "2014-Q3": 2660, "2014-Q4": 2680,
    "2015-Q1": 2600, "2015-Q2": 2580, "2015-Q3": 2550, "2015-Q4": 2520,
    "2016-Q1": 2480, "2016-Q2": 2470, "2016-Q3": 2475, "2016-Q4": 2495,
    "2017-Q1": 2530, "2017-Q2": 2570, "2017-Q3": 2590, "2017-Q4": 2615,
    "2018-Q1": 2620, "2018-Q2": 2640, "2018-Q3": 2660, "2018-Q4": 2680,
    "2019-Q1": 2700, "2019-Q2": 2720, "2019-Q3": 2740, "2019-Q4": 2760,
    "2020-Q1": 2780, "2020-Q2": 2820, "2020-Q3": 2780, "2020-Q4": 2740,
    "2021-Q1": 2680, "2021-Q2": 2620, "2021-Q3": 2580, "2021-Q4": 2560,
    "2022-Q1": 2580, "2022-Q2": 2660, "2022-Q3": 2720, "2022-Q4": 2780,
    "2023-Q1": 2820, "2023-Q2": 2870, "2023-Q3": 2920, "2023-Q4": 2960,
    "2024-Q1": 2980, "2024-Q2": 3030, "2024-Q3": 3070, "2024-Q4": 3110,
}

RENDA_ANUAL = {
    # ano: (gini, q1_pct, q5_pct, pobreza_pct, pobreza_ext_pct, pib_per_cap_brl, bolsa_fam_mi)
    2014: (0.524, 3.4, 51.6, 23.0, 5.3, 33500, 14.0),
    2015: (0.524, 3.4, 51.5, 25.7, 6.5, 32700, 14.0),
    2016: (0.539, 3.2, 53.0, 26.5, 7.4, 31900, 13.8),
    2017: (0.539, 3.2, 53.1, 25.7, 7.2, 32500, 13.6),
    2018: (0.539, 3.2, 53.1, 24.7, 6.4, 33200, 14.1),
    2019: (0.543, 3.0, 53.6, 24.7, 6.5, 35200, 13.2),
    2020: (0.524, 3.5, 51.0, 19.5, 4.8, 35700, 14.3),
    2021: (0.544, 3.0, 53.9, 29.4, 8.4, 37800, 14.7),
    2022: (0.518, 3.7, 50.7, 27.5, 7.0, 39600, 21.6),
    2023: (0.518, 3.7, 50.7, 27.4, 6.2, 40400, 21.0),
    2024: (0.515, 3.8, 50.4, 26.5, 5.8, 41200, 20.5),
}

DIVIDA_PIB_ANUAL = {
    2014: 56.3, 2015: 65.5, 2016: 69.8, 2017: 73.7, 2018: 75.3,
    2019: 74.4, 2020: 86.9, 2021: 78.3, 2022: 71.7, 2023: 74.4, 2024: 77.0,
}

CAMBIO_ANUAL_FALLBACK = {
    2014: 2.35, 2015: 3.34, 2016: 3.49, 2017: 3.19, 2018: 3.66,
    2019: 3.95, 2020: 5.16, 2021: 5.40, 2022: 5.16, 2023: 4.99, 2024: 4.95,
}


def build_macroeconomicos() -> pd.DataFrame:
    """Tabela mensal: IPCA, Selic, PIB var% trimestral (BCB ao vivo + âncora PIB)."""
    ipca_m = fetch_bcb_sgs(433, DATA_INICIO, DATA_FIM)
    ipca_12m = fetch_bcb_sgs(13522, DATA_INICIO, DATA_FIM)
    selic = fetch_bcb_sgs(432, DATA_INICIO, DATA_FIM)

    meses = pd.date_range(DATA_INICIO, f"{ANO_FIM}-12-01", freq="MS")
    df = pd.DataFrame({"data_referencia": meses})
    df["ano"] = df["data_referencia"].dt.year
    df["mes"] = df["data_referencia"].dt.month
    df["trimestre"] = (df["mes"] - 1) // 3 + 1

    def _merge_valor(base: pd.DataFrame, serie: pd.DataFrame, col: str) -> pd.DataFrame:
        if serie.empty:
            base[col] = pd.NA
            return base
        s = serie.copy()
        s["ano"] = s["data_referencia"].dt.year
        s["mes"] = s["data_referencia"].dt.month
        s = s.groupby(["ano", "mes"], as_index=False)["valor"].mean()
        base = base.merge(s.rename(columns={"valor": col}), on=["ano", "mes"], how="left")
        return base

    df = _merge_valor(df, ipca_m, "ipca_mensal_pct")
    df = _merge_valor(df, ipca_12m, "ipca_acum_12m_pct")
    df = _merge_valor(df, selic, "taxa_selic_meta_pct")

    df["periodo"] = df["ano"].astype(str) + "-Q" + df["trimestre"].astype(str)
    df["pib_var_pct_trim"] = df.apply(
        lambda r: PIB_VAR_TRIM.get(r["periodo"]) if r["mes"] in (3, 6, 9, 12) else None, axis=1
    )
    return df.drop(columns=["periodo"])


def build_mercado_trabalho() -> pd.DataFrame:
    """Tabela trimestral: desocupação, população ocupada, formalização, renda (âncora IBGE PNAD)."""
    rows = []
    mes_fim = {1: 3, 2: 6, 3: 9, 4: 12}
    dia_fim = {1: 31, 2: 30, 3: 30, 4: 31}
    for ano in range(ANO_INICIO, ANO_FIM + 1):
        for q in range(1, 5):
            chave = f"{ano}-Q{q}"
            pop_ocup = POP_OCUP_TRIM.get(chave)
            desocup = DESOCUP_TRIM.get(chave)
            pea = round(pop_ocup / (1 - desocup / 100), 1) if pop_ocup and desocup else None
            rows.append({
                "data_referencia": date(ano, mes_fim[q], dia_fim[q]),
                "ano": ano,
                "trimestre": q,
                "taxa_desocupacao_pct": desocup,
                "pop_ocupada_mi": pop_ocup,
                "pop_economicamente_ativa_mi": pea,
                "taxa_formalizacao_pct": FORMALIZ_TRIM.get(chave),
                "rendimento_medio_real_brl": REND_MEDIO_TRIM.get(chave),
            })
    return pd.DataFrame(rows)


def build_renda_distribuicao() -> pd.DataFrame:
    """Tabela anual: Gini, quintis, pobreza, PIB per capita (âncora IBGE/IPEA/Atlas Brasil)."""
    rows = []
    for ano, (gini, q1, q5, pob, pob_ext, pib_pc, bf) in RENDA_ANUAL.items():
        rows.append({
            "ano": ano,
            "indice_gini": gini,
            "quintil_1_renda_pct": q1,
            "quintil_5_renda_pct": q5,
            "ratio_q5_q1": round(q5 / q1, 2),
            "taxa_pobreza_pct": pob,
            "taxa_pobreza_extrema_pct": pob_ext,
            "pib_per_capita_brl": float(pib_pc),
            "beneficiarios_bf_mi": bf,
        })
    return pd.DataFrame(rows)


def build_setor_externo() -> pd.DataFrame:
    """Tabela mensal: câmbio, reservas, balança comercial (BCB ao vivo) + dívida/PIB (âncora)."""
    cambio = fetch_bcb_sgs(1, DATA_INICIO, DATA_FIM)
    reservas = fetch_bcb_sgs(3546, DATA_INICIO, DATA_FIM)
    balanca = fetch_bcb_sgs(22707, DATA_INICIO, DATA_FIM)

    meses = pd.date_range(DATA_INICIO, f"{ANO_FIM}-12-01", freq="MS")
    df = pd.DataFrame({"data_referencia": meses})
    df["ano"] = df["data_referencia"].dt.year
    df["mes"] = df["data_referencia"].dt.month
    df["trimestre"] = (df["mes"] - 1) // 3 + 1

    if not cambio.empty:
        c = cambio.copy()
        c["ano"] = c["data_referencia"].dt.year
        c["mes"] = c["data_referencia"].dt.month
        c = c.groupby(["ano", "mes"], as_index=False)["valor"].mean()
        df = df.merge(c.rename(columns={"valor": "cambio_brl_usd"}), on=["ano", "mes"], how="left")
    else:
        df["cambio_brl_usd"] = df["ano"].map(CAMBIO_ANUAL_FALLBACK)

    if not reservas.empty:
        r = reservas.copy()
        r["ano"] = r["data_referencia"].dt.year
        r["mes"] = r["data_referencia"].dt.month
        r = r.groupby(["ano", "mes"], as_index=False)["valor"].mean()
        df = df.merge((r.assign(valor=r["valor"] / 1000.0)).rename(columns={"valor": "reservas_internacionais_usd_bi"}),
                       on=["ano", "mes"], how="left")
    else:
        df["reservas_internacionais_usd_bi"] = pd.NA

    if not balanca.empty:
        b = balanca.copy()
        b["ano"] = b["data_referencia"].dt.year
        b["mes"] = b["data_referencia"].dt.month
        b = b.groupby(["ano", "mes"], as_index=False)["valor"].sum()
        df = df.merge((b.assign(valor=b["valor"] / 1000.0)).rename(columns={"valor": "balanca_comercial_usd_bi"}),
                       on=["ano", "mes"], how="left")
    else:
        df["balanca_comercial_usd_bi"] = pd.NA

    df["divida_publica_pct_pib"] = df["ano"].map(DIVIDA_PIB_ANUAL)
    return df


def fetch_pib_var_trim_real(n_trimestres: int = 12) -> pd.DataFrame:
    """Busca o PIB trimestral REAL via IBGE SIDRA (tabela 1621 — série encadeada
    do índice de volume trimestral **com ajuste sazonal**) e calcula a variação %
    vs. trimestre anterior — a mesma definição de `pib_var_pct_trim` usada na
    tabela-âncora do pipeline principal.

    Usado só para validação pós-hoc do forecast do Prophet — não faz parte do
    pipeline principal, que usa a mesma tabela-âncora do notebook original (a
    equipe original considerou o parsing dessa API "complexo demais" para o
    prazo do hackathon; aqui foi viável porque o objetivo é só validar alguns
    pontos recentes, não reconstruir a série inteira 2014-2024). Importante usar
    a série **com ajuste sazonal** (tabela 1621, variável 584) — a versão sem
    ajuste (tabela 1620, variável 583) tem um padrão sazonal de queda no 4º
    trimestre que não é comparável à série usada para treinar o modelo.
    """
    url = f"https://apisidra.ibge.gov.br/values/t/1621/n1/all/v/584/p/last%20{n_trimestres}/c11255/90707"
    data = None
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=20)
            r.raise_for_status()
            data = r.json()[1:]
            break
        except Exception:
            if attempt == 2:
                return pd.DataFrame(columns=["periodo", "indice", "pib_var_pct_trim"])
            time.sleep(2**attempt)

    trimestre_map = {"01": 1, "02": 2, "03": 3, "04": 4}
    rows = []
    for row in data:
        codigo = row["D3C"]  # formato AAAAQQ, ex: "202502"
        ano, tri = int(codigo[:4]), trimestre_map[codigo[4:]]
        try:
            valor = float(row["V"])
        except (ValueError, TypeError):
            continue
        rows.append({"ano": ano, "trimestre": tri, "indice": valor})

    df = pd.DataFrame(rows).sort_values(["ano", "trimestre"]).reset_index(drop=True)
    df["periodo"] = df["ano"].astype(str) + "-Q" + df["trimestre"].astype(str)
    df["pib_var_pct_trim_real"] = df["indice"].pct_change() * 100
    return df.dropna(subset=["pib_var_pct_trim_real"])[["periodo", "ano", "trimestre", "indice", "pib_var_pct_trim_real"]]


def ingestao_completa() -> dict[str, pd.DataFrame]:
    """Roda a ingestão completa e retorna as 4 tabelas raw."""
    return {
        "macroeconomicos": build_macroeconomicos(),
        "mercado_trabalho": build_mercado_trabalho(),
        "renda_distribuicao": build_renda_distribuicao(),
        "setor_externo": build_setor_externo(),
    }
