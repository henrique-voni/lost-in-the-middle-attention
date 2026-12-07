"""Figuras do experimento e animação do post."""
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from litm.analysis import wilson_ci  # noqa: E402

# Paleta validada (dataviz): slots categóricos 1-3 em ordem fixa, cor segue o modelo.
NAMES = {"qwen3-4b": "Qwen3-4B", "phi4-mini": "Phi-4-mini", "smollm3-3b": "SmolLM3-3B"}
COLORS = {"qwen3-4b": "#2a78d6", "phi4-mini": "#eb6834", "smollm3-3b": "#1baf7a"}
FALLBACK = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cde2fb", "#6da7ec", "#2a78d6", "#1c5cab", "#0d366b"])
STYLE = {
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "font.size": 10,
}
# Peça do post (modo escuro, dataviz): azul sequencial = atenção; laranja = identidade da resposta.
DARK, DINK, DINK2, ANSWER = "#191919", "#f2f2f2", "#a3a3a3", "#e76624"
GLOW = LinearSegmentedColormap.from_list("glow", ["#1f2a38", "#173f73", "#338ced", "#9cc8f7", "#eef6fe"])


def _name(m):
    return NAMES.get(m, m)


def _color(m, i):
    return COLORS.get(m, FALLBACK[i % len(FALLBACK)])


def accuracy_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["model", "position"]).correct.agg(["sum", "count"]).reset_index()
    ci = [wilson_ci(int(k), int(n)) for k, n in zip(g["sum"], g["count"])]
    return pd.DataFrame({"model": g.model, "position": g.position, "acc": g["sum"] / g["count"],
                         "lo": [c[0] for c in ci], "hi": [c[1] for c in ci]})


def gold_curve(rel: np.ndarray, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Atenção relativa no ouro por posição: média ± 1,96·SE sobre as perguntas."""
    g = np.stack([rel[i, :, :, p - 1].astype(float).mean(-1) for i, p in enumerate(positions)])  # (P, N)
    return g.mean(1), 1.96 * g.std(1, ddof=1) / np.sqrt(g.shape[1])


def positional_bias(rel: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Atenção média em cada posição só quando ela NÃO tem o ouro (viés puro de posição)."""
    positions = np.asarray(positions)
    return np.array([rel[positions != d + 1][..., d].astype(float).mean() for d in range(rel.shape[-1])])


def _direct_labels(ax, ends, min_gap):
    """Rótulo com o nome no fim de cada linha, afastando os que colidem."""
    ends = sorted(ends, key=lambda e: e[1])
    ys = []
    for _, y, _ in ends:
        ys.append(max(y, ys[-1] + min_gap) if ys else y)
    for (m, _, _c), y in zip(ends, ys):
        ax.annotate(_name(m), (20, y), xytext=(18, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=9,
                    annotation_clip=False)


def plot_main(tables: dict, curves: dict, refs: dict, path: Path) -> None:
    """refs[modelo] = (acurácia sem documentos, acurácia só com o ouro), as referências do paper."""
    with plt.rc_context(STYLE):
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 7.5), sharex=True, constrained_layout=True)
        ends1, ends2 = [], []
        for i, m in enumerate(tables):
            t, c = tables[m], _color(m, i)
            dodge = 0.25 * (i - (len(tables) - 1) / 2)  # separa as barras de erro na mesma posição
            a1.errorbar(t.position + dodge, 100 * t.acc, yerr=[100 * (t.acc - t.lo), 100 * (t.hi - t.acc)],
                        color=c, lw=2, marker="o", ms=7, capsize=3, label=_name(m))
            ends1.append((m, 100 * t.acc.iloc[-1], c))
        for i, m in enumerate(refs):
            for v in refs[m]:
                a1.axhline(100 * v, color=_color(m, i), lw=1, ls="--", alpha=0.8)
        oracle, closed = min(r[1] for r in refs.values()), max(r[0] for r in refs.values())
        a1.annotate("só o documento relevante", (1, 100 * oracle), xytext=(0, -12), textcoords="offset points",
                    fontsize=8, color=INK2)
        a1.annotate("sem documentos (de memória)", (1, 100 * closed), xytext=(0, 4), textcoords="offset points",
                    fontsize=8, color=INK2)
        for i, m in enumerate(curves):
            mean, ci = curves[m]
            assert len(mean) == 20, "o Experimento 2 cobre as 20 posições"
            x = np.arange(1, 21)
            a2.fill_between(x, mean - ci, mean + ci, color=_color(m, i), alpha=0.15, lw=0)
            a2.plot(x, mean, color=_color(m, i), lw=2, marker="o", ms=4, label=_name(m))
            ends2.append((m, mean[-1], _color(m, i)))
        a2.axhline(1.0, color=INK2, lw=1, ls="--")
        a2.annotate("atenção uniforme", (1, 1.0), xytext=(0, 4), textcoords="offset points", fontsize=8, color=INK2)
        _direct_labels(a1, ends1, 4.5)
        _direct_labels(a2, ends2, 0.25)
        a1.set_ylabel("Acurácia (%)")
        a1.set_title("Acurácia × posição do documento relevante (IC 95%)", loc="left", fontsize=11)
        a2.set_ylabel("Atenção relativa no documento relevante")
        a2.set_title("Atenção no documento relevante (1 = proporcional ao tamanho)", loc="left", fontsize=11)
        a2.set_xlabel("Posição do documento relevante entre 20")
        a2.set_xticks([1, 5, 10, 15, 20])
        a1.set_ylim(20, 100)
        a1.legend(loc="upper left", frameon=False, ncol=3, fontsize=9)
        fig.savefig(path, dpi=200)
        plt.close(fig)


def plot_layer_heatmap(rel: np.ndarray, positions: np.ndarray, model: str, path: Path) -> None:
    mat = np.stack([rel[i, :, :, p - 1].astype(float).mean(0) for i, p in enumerate(positions)], axis=1)  # (L, P)
    with plt.rc_context({**STYLE, "axes.grid": False}):
        fig, ax = plt.subplots(figsize=(7, 5.5), constrained_layout=True)
        im = ax.imshow(mat, aspect="auto", origin="lower", cmap=BLUES,
                       extent=(positions[0] - 0.5, positions[-1] + 0.5, -0.5, mat.shape[0] - 0.5))
        fig.colorbar(im, ax=ax, label="Atenção relativa no documento relevante")
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_xlabel("Posição do documento relevante entre 20")
        ax.set_ylabel("Camada")
        ax.set_title(f"{_name(model)}: atenção no documento relevante por camada", loc="left", fontsize=11)
        fig.savefig(path, dpi=200)
        plt.close(fig)


def spotlight_frames(rels: dict) -> tuple[np.ndarray, np.ndarray]:
    """docs[k, d] = atenção relativa no documento d+1 com o ouro na posição k+1, média dos modelos.

    Cada modelo é resumido antes (média sobre perguntas e camadas), então o número de camadas não pesa.
    """
    per_model = []
    for rel, positions in rels.values():
        positions = np.asarray(positions)
        assert (np.sort(positions) == np.arange(1, 21)).all(), "a peça cobre as 20 posições"
        per_model.append(rel.astype(float).mean((1, 2))[np.argsort(positions)])
    docs = np.mean(per_model, 0)
    return docs, np.diag(docs).copy()


def _fmt(v):
    return f"{v:.1f}".replace(".", ",")


# 2 quadros/s: abre (e vira a prévia) com a resposta no meio por 4 s, depois varre 1..20.
POST_FRAMES = [9] * 8 + list(range(20)) + [19] * 2


def spotlight_figure(rels: dict):
    """Figura 4:5 (1080×1350) "holofote" e a função que desenha o quadro k (resposta na posição k+1)."""
    docs, gold = spotlight_frames(rels)
    norm = LogNorm(0.5, 4.5, clip=True)  # razões: 1× fica no meio da escala, 0,65× e 4× bem separados
    pitch, w, x0, y0, h = 48, 40, 64, 720, 240
    lines = [0.8, 0.65, 0.8, 0.5, 0.75, 0.8, 0.6, 0.7]  # "texto" dentro das folhas, fixo entre quadros
    fig = plt.figure(figsize=(5.4, 6.75), facecolor=DARK)
    ax = fig.add_axes([0, 0, 1, 1])
    cax = fig.add_axes([0.1, 0.12, 0.84, 0.17])

    def draw(k):
        p, v = k + 1, gold[k]
        ax.clear(); ax.set_xlim(0, 1080); ax.set_ylim(0, 1350); ax.axis("off"); ax.set_facecolor(DARK)
        ax.text(60, 1300, "Onde uma IA pequena olha\nquando você entrega\n20 documentos", color=DINK,
                fontsize=20, weight="bold", va="top", linespacing=1.1)
        ax.text(60, 1092, "Média de 3 modelos de 3 a 4 bilhões de parâmetros, 100 perguntas.\n"
                "Quanto mais claro, mais atenção o modelo dá ao documento.", color=DINK2, fontsize=9, va="top")
        for d in range(20):
            x, t = x0 + d * pitch, norm(docs[k, d])
            c = GLOW(t)
            for grow, a in [(16, 0.05), (10, 0.08), (4, 0.14)]:  # halo: só as folhas claras brilham
                ax.add_patch(FancyBboxPatch((x - grow, y0 - grow), w + 2 * grow, h + 2 * grow, color=c,
                                            alpha=a * t ** 1.5, lw=0, boxstyle=f"round,pad=0,rounding_size={6 + grow}"))
            ax.add_patch(FancyBboxPatch((x, y0), w, h, facecolor=c, lw=0, boxstyle="round,pad=0,rounding_size=6"))
            ink = DARK if t > 0.55 else "#000000"
            for n, f in enumerate(lines):
                ax.plot([x + 7, x + 7 + (w - 14) * f], [y0 + h - 22 - n * 26] * 2, color=ink, lw=1.6,
                        alpha=0.35, solid_capstyle="round")
            if d + 1 == p:
                ax.add_patch(FancyBboxPatch((x - 5, y0 - 5), w + 10, h + 10, fill=False, ec=ANSWER, lw=3,
                                            boxstyle="round,pad=0,rounding_size=9"))
                ax.annotate("resposta", (x + w / 2, y0 + h + 10), (np.clip(x + w / 2, 120, 960), y0 + h + 48),
                            color=DINK,
                            fontsize=10, weight="bold", ha="center",
                            arrowprops=dict(arrowstyle="-|>", color=ANSWER, lw=2.5))
        for x, label, ha in [(x0, "começo", "left"), (540, "meio", "center"), (x0 + 19 * pitch + w, "fim", "right")]:
            ax.text(x, y0 - 30, label, color=DINK2, fontsize=9, ha=ha, va="top")
        ax.text(60, 632, f"Com a resposta na posição {p}, ela recebe", color=DINK2, fontsize=10, va="center")
        ax.text(60, 552, f"{_fmt(v)}×", color=DINK, fontsize=44, weight="bold", va="center")
        ax.text(400, 552, "mais atenção do que se o\nmodelo dividisse por igual", color=DINK2, fontsize=10,
                va="center")
        rival = int(np.argmax(np.where(np.arange(20) == k, -np.inf, docs[k])))
        beaten = docs[k, rival] > v
        if beaten:
            msg = f"O documento {rival + 1} (tracejado), sem a resposta, recebe {_fmt(docs[k, rival])}×"
            ax.add_patch(FancyBboxPatch((x0 + rival * pitch - 5, y0 - 5), w + 10, h + 10, fill=False, ec=DINK,
                                        lw=1.5, ls=(0, (4, 3)), boxstyle="round,pad=0,rounding_size=9"))
        else:
            msg = "Nenhum outro documento recebe tanta atenção quanto ela."
        ax.text(60, 462, msg, color=DINK if beaten else DINK2, fontsize=9.5, va="center", weight="bold")
        cax.clear(); cax.set_facecolor(DARK)
        x = np.arange(1, 21)
        cax.axhline(1.0, color=DINK2, lw=0.8, ls="--")
        # abaixo da linha: a curva da resposta nunca desce de 1× (mínimo medido 1,35×)
        cax.annotate("atenção dividida por igual (1×)", (20.4, 1.0), xytext=(0, -4), textcoords="offset points",
                     color=DINK2, fontsize=9, va="top", ha="right")
        cax.plot(x, gold, color="#3a3a3a", lw=2)  # a curva inteira, apagada, para o olho antecipar o U
        cax.plot(x[:p], gold[:p], color=GLOW(0.85), lw=2.5)
        cax.plot(p, v, "o", ms=9, color=ANSWER, mec=DARK, mew=2)
        cax.set_xlim(0.5, 20.5); cax.set_ylim(0, gold.max() * 1.15)
        cax.set_xticks([1, 5, 10, 15, 20]); cax.set_yticks([])
        cax.tick_params(colors=DINK2, labelsize=9, length=0)
        for side in cax.spines.values():
            side.set_visible(False)
        cax.set_title("Atenção na resposta conforme a posição dela", color=DINK2, fontsize=9, loc="left")
        ax.text(60, 36, "Qwen3-4B · Phi-4-mini · SmolLM3-3B · perguntas do NQ-Open (Liu et al., 2023)\n"
                "github.com/henrique-voni/lost-in-the-middle-attention", color=DINK2, fontsize=6.5, va="bottom")

    return fig, draw


def make_gif(rels: dict, path: Path, mp4: bool = True) -> None:
    fig, draw = spotlight_figure(rels)
    anim = FuncAnimation(fig, draw, frames=POST_FRAMES)
    anim.save(path, writer=PillowWriter(fps=2), dpi=200, savefig_kwargs={"facecolor": DARK})
    if mp4 and shutil.which("ffmpeg"):
        anim.save(Path(path).with_suffix(".mp4"), writer=FFMpegWriter(fps=2), dpi=200,
                  savefig_kwargs={"facecolor": DARK})
    plt.close(fig)
