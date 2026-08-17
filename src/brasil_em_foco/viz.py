"""Helpers de visualização — tema escuro, paleta categórica fixa (slots
1-3 da paleta de referência da skill dataviz: azul/laranja/aqua, validados
para todos os pares em modo escuro) e cores de status para polaridade
(Expansão=good, Contração=critical, Estagnação=tom neutro).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

SURFACE = "#1a1a19"
INK_PRIMARY = "#ffffff"
INK_SECONDARY = "#c3c2b7"
INK_MUTED = "#898781"
GRID = "#2c2c2a"
BASELINE = "#383835"

CATEGORICAL = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767"]

STATUS_GOOD = "#0ca30c"
STATUS_CRITICAL = "#d03b3b"
STATUS_NEUTRO = INK_MUTED

CICLO_CORES = {"Expansão": STATUS_GOOD, "Contração": STATUS_CRITICAL, "Estagnação": STATUS_NEUTRO}


def novo_eixo(figsize=(9, 5)):
    fig, ax = plt.subplots(figsize=figsize, facecolor=SURFACE)
    fig.subplots_adjust(top=0.80, left=0.08, right=0.97)
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.7, axis="y")
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(BASELINE)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9)
    ax.xaxis.label.set_color(INK_SECONDARY)
    ax.yaxis.label.set_color(INK_SECONDARY)
    return fig, ax


def titulo(ax, texto: str, subtitulo: str | None = None):
    """Título e subtítulo em coordenadas de figura (não de eixo), para nunca
    colidir com o próprio gráfico ou com a legenda."""
    fig = ax.figure
    fig.text(0.02, 0.94, texto, color=INK_PRIMARY, fontsize=13.5, fontweight="bold", ha="left", va="top")
    if subtitulo:
        fig.text(0.02, 0.885, subtitulo, color=INK_SECONDARY, fontsize=9.5, ha="left", va="top")


def salvar(fig, caminho: str, fechar: bool = False):
    fig.savefig(caminho, dpi=160, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.25)
    if fechar:
        plt.close(fig)


def formatar_pct(ax, eixo="y"):
    fmt = mticker.FormatStrFormatter("%.0f%%")
    (ax.yaxis if eixo == "y" else ax.xaxis).set_major_formatter(fmt)
