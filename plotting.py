"""
plotting.py

Gráficos no estilo MATLAB (fundo branco, caixa fechada, grade, cores padrão do MATLAB, legenda
com moldura) e exportação dos dados. Sem interface: só matplotlib (Figure, sem pyplot), então
serve tanto para a janela quanto para scripts:

    t, x = store.snapshot_history(30)
    cols = plotting.columns(x)
    fig = plotting.build_figure(t, cols, ["roll", "pitch"], mode="stacked")
    plotting.save_figure(fig, "pose.png")
    plotting.export_data("pose.csv", t, cols, ["roll", "pitch"])      # ou .mat

Formatos do gráfico: .png .jpg .pdf .svg .eps. Dados: .csv, .mat (precisa de scipy).
"""

import csv
import math
import os

import numpy as np
from matplotlib.figure import Figure

import quantities

# cores padrão do MATLAB (get(groot,'defaultAxesColorOrder'))
MATLAB_COLORS = ("#0072BD", "#D95319", "#EDB120", "#7E2F8E", "#77AC30", "#4DBEEE", "#A2142F")
GRAPH_FORMATS = (".png", ".jpg", ".pdf", ".svg", ".eps")
MODES = ("overlay", "stacked", "trajectory")   # sobrepor / um eixo por grandeza / caminho na esfera
TRAJ_KEYS = ("px", "py", "pz", "polar", "lon")  # grandezas usadas (e salvas) na trajetória


def columns(x) -> dict:
    """Matriz do histórico -> {chave: vetor}."""
    return {k: x[:, i] for i, k in enumerate(quantities.KEYS)}


def label(key: str) -> str:
    q = quantities.BY_KEY[key]
    return f"{q.label} ({q.unit})" if q.unit else q.label


def style_axes(ax):
    """Aparência de eixos do MATLAB: caixa, grade fina, marcas para dentro."""
    ax.set_facecolor("white")
    ax.minorticks_on()
    ax.grid(True, which="major", color="#d9d9d9", linewidth=0.6)
    ax.grid(True, which="minor", color="#f0f0f0", linewidth=0.4)
    ax.set_axisbelow(True)
    ax.tick_params(which="both", direction="in", top=True, right=True, width=0.6)
    ax.tick_params(which="major", labelsize=9, length=4)
    ax.tick_params(which="minor", length=2)
    for sp in ax.spines.values():
        sp.set_linewidth(0.8)
        sp.set_color("#262626")


def _decimate(t, y, max_points):
    if max_points and len(t) > max_points:
        step = int(math.ceil(len(t) / max_points))
        return t[::step], y[::step]
    return t, y


def _break_wraps(t, y):
    """Ângulos que dão a volta (+180 -> -180) viram uma lacuna em vez de uma linha vertical."""
    if len(y) < 2:
        return t, y
    jump = np.where(np.abs(np.diff(y)) > 180.0)[0] + 1
    if not len(jump):
        return t, y
    return np.insert(t, jump, np.nan), np.insert(y, jump, np.nan)


def relative_time(t):
    """Tempo a partir da primeira amostra mostrada (igual no gráfico e nos dados salvos)."""
    t = np.asarray(t, float)
    return t - t[0] if len(t) else t


def build_figure(t, cols: dict, keys, mode: str = "overlay", title: str = "",
                 fig: Figure = None, max_points: int = 0) -> Figure:
    """
    t = tempos (s); cols = {chave: vetor} (columns()); keys = grandezas a plotar.
    mode "overlay": todas no mesmo eixo; "stacked": um eixo por grandeza, com o tempo ligado.
    max_points > 0 reduz a quantidade de pontos desenhados (só para a tela; ao salvar, use 0).
    """
    keys = [k for k in keys if k in quantities.BY_KEY]
    fig = fig if fig is not None else Figure(figsize=(9, 5.4), dpi=100)
    fig.clear()
    fig.set_facecolor("white")
    t = relative_time(t)
    if not keys or not len(t):
        ax = fig.add_subplot(111)
        style_axes(ax)
        ax.set_xlabel("Tempo (s)", fontsize=10)
        ax.text(0.5, 0.5, "selecione ao menos uma grandeza" if not keys else "sem dados",
                ha="center", va="center", transform=ax.transAxes, color="#7f7f7f")
        return fig
    t_end = float(t[-1]) if t[-1] > 0 else 1.0

    def draw(ax, key, color):
        tt, yy = _decimate(t, np.asarray(cols[key], float), max_points)
        if quantities.BY_KEY[key].unit == "°":
            tt, yy = _break_wraps(tt, yy)
        ax.plot(tt, yy, color=color, linewidth=1.2, label=label(key))
        ax.set_xlim(0.0, t_end)                     # eixo do tempo justo aos dados
        ax.margins(y=0.08)

    if mode == "stacked" and len(keys) > 1:
        axes = fig.subplots(len(keys), 1, sharex=True)
        for i, (ax, key) in enumerate(zip(axes, keys)):
            style_axes(ax)
            draw(ax, key, MATLAB_COLORS[i % len(MATLAB_COLORS)])
            q = quantities.BY_KEY[key]
            ax.set_ylabel(f"{q.label}\n({q.unit})" if q.unit else q.label, fontsize=9)
            if i < len(keys) - 1:
                ax.tick_params(labelbottom=False)
        axes[-1].set_xlabel("Tempo (s)", fontsize=10)
        if title:
            axes[0].set_title(title, fontsize=11, fontweight="normal")
        fig.align_ylabels(axes)
        fig.tight_layout(h_pad=0.4)
    else:
        ax = fig.add_subplot(111)
        style_axes(ax)
        for i, key in enumerate(keys):
            draw(ax, key, MATLAB_COLORS[i % len(MATLAB_COLORS)])
        units = {quantities.BY_KEY[k].unit for k in keys}
        ax.set_xlabel("Tempo (s)", fontsize=10)
        ax.set_ylabel(f"({units.pop()})" if len(units) == 1 and units != {""} else "Valor", fontsize=10)
        if title:
            ax.set_title(title, fontsize=11, fontweight="normal")
        leg = ax.legend(loc="best", fontsize=8.5, frameon=True, edgecolor="#262626",
                        fancybox=False, framealpha=0.9, ncol=1 if len(keys) <= 4 else 2)
        leg.get_frame().set_linewidth(0.6)
        fig.tight_layout()
    return fig


def build_trajectory(t, cols: dict, radius: float = float("nan"), title: str = "",
                     fig: Figure = None, max_points: int = 4000) -> Figure:
    """
    Caminho do sensor na esfera: à esquerda em 3D (sobre a malha da hemisfera), à direita visto
    de cima (polo no centro, distância ao centro = ângulo do polo, ângulo = longitude).
    Cor da linha = tempo. Início marcado com um círculo, fim com um quadrado.
    """
    from matplotlib.collections import LineCollection
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    from matplotlib import colormaps

    fig = fig if fig is not None else Figure(figsize=(11, 5.2), dpi=100)
    fig.clear()
    fig.set_facecolor("white")
    t = relative_time(t)
    x, y, z, th, lon = (np.asarray(cols[k], float) for k in TRAJ_KEYS)
    ok = np.isfinite(x) & np.isfinite(th) & np.isfinite(lon)
    if not np.isfinite(radius) or radius <= 0:
        r = np.sqrt(x[ok] ** 2 + y[ok] ** 2 + z[ok] ** 2)
        radius = float(np.median(r)) if len(r) else 1.0
    t_ok = t[ok] if len(t) else t
    cmap = colormaps["viridis"]
    span = (t_ok[-1] - t_ok[0]) if len(t_ok) > 1 else 1.0
    colors = cmap((t_ok - t_ok[0]) / span) if len(t_ok) else []

    # ---- 3D
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.set_facecolor("white")
    u = np.radians(np.arange(0, 361, 5))
    for lat in range(0, 90, 15):                      # paralelos (a cada 15° do polo)
        a = np.radians(lat)
        ax.plot(radius * np.sin(a) * np.cos(u), radius * np.sin(a) * np.sin(u),
                np.full_like(u, radius * np.cos(a)), color="#c8c8c8", lw=0.5)
    v = np.radians(np.arange(0, 91, 3))
    for m in range(0, 360, 30):                       # meridianos (a cada 30°)
        b = np.radians(m)
        ax.plot(radius * np.sin(v) * np.cos(b), radius * np.sin(v) * np.sin(b), radius * np.cos(v),
                color="#c8c8c8", lw=0.5)
    # a linha usa no máximo max_points pontos (mais que isso não muda o desenho e pesa muito)
    n_ok = int(ok.sum())
    step = int(math.ceil(n_ok / max_points)) if max_points and n_ok > max_points else 1
    idx = np.unique(np.r_[np.arange(0, n_ok, step), n_ok - 1]) if n_ok else np.array([], int)
    if ok.sum() > 1:
        xs, ys, zs = x[ok], y[ok], z[ok]
        pts = np.column_stack([xs[idx], ys[idx], zs[idx]])
        # uma coleção só (rápido), cada segmento com a cor do seu instante
        ax.add_collection3d(Line3DCollection(np.stack([pts[:-1], pts[1:]], axis=1),
                                             colors=colors[idx[:-1]], linewidths=1.6))
        ax.scatter(*[[v[0]] for v in (xs, ys, zs)], color=colors[0], s=40, marker="o", edgecolor="k")
        ax.scatter(*[[v[-1]] for v in (xs, ys, zs)], color=colors[-1], s=40, marker="s", edgecolor="k")
    lim = radius * 1.05
    z_min = min(0.0, float(np.nanmin(z[ok]))) if ok.any() else 0.0     # abaixo do equador também aparece
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(z_min, lim)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor("#d0d0d0")
    ax.set_box_aspect((2, 2, (lim - z_min) / lim))
    ax.set_xlabel("x (mm)", fontsize=9)
    ax.set_ylabel("y (mm)", fontsize=9)
    ax.set_zlabel("z (mm)", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.view_init(elev=30, azim=-60)

    # ---- vista de cima (mapa polar)
    ap = fig.add_subplot(1, 2, 2, projection="polar")
    if ok.sum() > 1:
        lo, tt, cl = np.radians(lon[ok])[idx], th[ok][idx], colors[idx]
        jump = np.where(np.abs(np.diff(lon[ok][idx])) > 180.0)[0] + 1     # 359° -> 1°: não cruza o mapa
        keep = np.ones(len(lo) - 1, bool)
        keep[jump - 1] = False                                        # sem segmento na volta
        seg = np.stack([np.column_stack([lo[:-1], tt[:-1]]), np.column_stack([lo[1:], tt[1:]])], axis=1)
        ap.add_collection(LineCollection(seg[keep], colors=cl[:-1][keep], linewidths=1.6), autolim=False)
        ap.scatter([lo[0]], [tt[0]], color=cl[0], s=40, marker="o", edgecolor="k", zorder=3, label="início")
        ap.scatter([lo[-1]], [tt[-1]], color=cl[-1], s=40, marker="s", edgecolor="k", zorder=3, label="fim")
        ap.legend(loc="upper left", bbox_to_anchor=(1.05, 1.05), fontsize=8.5, frameon=True,
                  edgecolor="#262626", fancybox=False)
    ap.set_rlim(0, max(90.0, float(np.nanmax(th[ok])) if ok.any() else 90.0))
    ap.set_rticks([15, 30, 45, 60, 75, 90])
    ap.set_rlabel_position(22.5)
    ap.tick_params(labelsize=8)
    ap.grid(True, color="#d0d0d0", lw=0.6)
    ap.set_title("vista de cima (raio = ângulo do polo; ângulo = longitude)", fontsize=9.5, pad=14)

    # barra de cores = tempo
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    sm = ScalarMappable(norm=Normalize(0, span if len(t_ok) else 1.0), cmap=cmap)
    cb = fig.colorbar(sm, ax=[ax, ap], shrink=0.7, pad=0.08, location="bottom", aspect=40)
    cb.set_label("tempo (s)", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    if title:
        fig.suptitle(title, fontsize=11)
    if not ok.any():
        fig.text(0.5, 0.5, "sem posição na esfera nesta janela", ha="center", color="#7f7f7f")
    return fig


def save_figure(fig: Figure, path: str, dpi: int = 200) -> str:
    """Salva o gráfico; o formato vem da extensão (padrão .png). Retorna o caminho final."""
    ext = os.path.splitext(path)[1]
    if ext.lower() not in GRAPH_FORMATS:
        path, ext = path + ".png", ".png"
    fig.savefig(path, dpi=dpi, facecolor="white", bbox_inches="tight")
    return path


def export_data(path: str, t, cols: dict, keys) -> str:
    """Salva as grandezas escolhidas (e o tempo) em .csv ou .mat. Retorna o caminho final."""
    keys = [k for k in keys if k in quantities.BY_KEY]
    ext = os.path.splitext(path)[1].lower()
    t = relative_time(t)
    if ext == ".mat":
        try:
            from scipy.io import savemat
        except ImportError as e:
            raise RuntimeError("salvar .mat precisa do scipy (pip install scipy); use .csv") from e
        savemat(path, {"t": t, **{k: np.asarray(cols[k], float) for k in keys}})
        return path
    if ext != ".csv":
        path += ".csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_s"] + [f"{k}[{quantities.BY_KEY[k].unit}]" if quantities.BY_KEY[k].unit else k
                              for k in keys])
        for i in range(len(t)):
            w.writerow([f"{t[i]:.4f}"] + ["" if math.isnan(cols[k][i]) else f"{cols[k][i]:.6g}"
                                          for k in keys])
    return path
