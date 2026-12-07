import numpy as np
import pandas as pd

from litm.plots import (accuracy_table, gold_curve, make_gif, plot_layer_heatmap, plot_main,
                        positional_bias, POST_FRAMES, spotlight_figure, spotlight_frames)
from matplotlib.text import Text

POS = np.arange(1, 21)


def _rel():
    rel = np.ones((20, 4, 3, 20))
    for i, p in enumerate(POS):
        rel[i, :, :, p - 1] = 2.0
    return rel


def test_gold_curve_constant():
    mean, ci = gold_curve(_rel(), POS)
    assert np.allclose(mean, 2.0) and np.allclose(ci, 0.0)


def test_positional_bias_excludes_gold():
    assert np.allclose(positional_bias(_rel(), POS), 1.0)


def test_spotlight_frames_average_and_order():
    a = _rel()                          # ouro = 2, resto = 1
    b = _rel()[:, :, :2] * 2            # outro nº de camadas: ouro = 4, resto = 2
    perm = POS[::-1]                    # positions fora de ordem
    docs, gold = spotlight_frames({"a": (a, POS), "b": (b[::-1], perm)})
    eye = np.eye(20, dtype=bool)
    assert docs.shape == (20, 20) and np.allclose(gold, 3.0)
    assert np.allclose(docs[eye], 3.0) and np.allclose(docs[~eye], 1.5)


def test_post_frames_open_on_the_middle():
    # 2 quadros/s: abre (e vira a prévia) com a resposta na posição 10 por 4 s, depois varre 1..20
    assert POST_FRAMES[:8] == [9] * 8 and POST_FRAMES[8] != 9
    assert sorted(set(POST_FRAMES)) == list(range(20)) and len(POST_FRAMES) / 2 <= 15


def test_spotlight_text_readable_on_phone():
    fig, draw = spotlight_figure({"m": (_rel(), POS)})
    draw(9)
    sizes = [t.get_fontsize() for t in fig.findobj(Text)
             if t.get_text().strip() and t.get_visible() and not t.get_text().startswith("Qwen3-4B")]
    assert min(sizes) >= 9


def test_accuracy_table():
    df = pd.DataFrame({"model": "m", "position": [1, 1, 20, 20], "qid": [0, 1, 0, 1], "correct": [1, 1, 0, 1]})
    t = accuracy_table(df)
    assert list(t.columns) == ["model", "position", "acc", "lo", "hi"]
    assert t.acc.tolist() == [1.0, 0.5]


def test_figures_smoke(tmp_path):
    df = pd.DataFrame({"model": "m", "position": [1, 10, 20] * 2, "qid": [0] * 3 + [1] * 3, "correct": [1, 0, 1, 1, 1, 0]})
    tables, rels = {"m": accuracy_table(df)}, {"m": (_rel(), POS)}
    plot_main(tables, {"m": gold_curve(_rel(), POS)}, {"m": (0.3, 0.9)}, tmp_path / "main.png")
    plot_layer_heatmap(_rel(), POS, "m", tmp_path / "heat.png")
    make_gif(rels, tmp_path / "post.gif", mp4=False)
    for f in ["main.png", "heat.png", "post.gif"]:
        assert (tmp_path / f).stat().st_size > 0
