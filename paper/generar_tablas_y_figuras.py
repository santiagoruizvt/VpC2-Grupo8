"""Genera las tablas (LaTeX) y figuras del paper a partir de los CSV de results/ y del dataset preparado.

Uso (desde la raíz del repo):

    uv run python paper/generar_tablas_y_figuras.py

- Las tablas salen solo de results/*.csv: no hace falta GPU ni los pesos.
- Las figuras y la tabla de splits necesitan además datasets/pklot_yolo/ (generado por el notebook 02);
  si no está, se saltean y se conservan los archivos ya versionados en paper/figuras/.
- Todas las cifras van con coma decimal, como en el texto del paper.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results"
DS = REPO / "datasets" / "pklot_yolo"
OUT_TAB = REPO / "paper" / "tablas"
OUT_FIG = REPO / "paper" / "figuras"
DATASET_ID = "e60503c5"
DIA_ANOMALO = "2012-11-06"
CAMS = ["PUCPR", "UFPR04", "UFPR05"]


def num(x, d=3) -> str:
    """Número con coma decimal; '--' si falta."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return f"{x:.{d}f}".replace(".", ",")


def metricas(run: str) -> pd.DataFrame:
    d = pd.read_csv(RES / f"metricas_{run}.csv")
    assert (d["dataset_id"] == DATASET_ID).all(), f"{run}: dataset_id distinto de {DATASET_ID}"
    d["camara"] = d["subset"].str.extract(r"\| (\w+)")[0].fillna("global")
    return d.set_index("camara")


def umbral(run: str) -> pd.DataFrame:
    d = pd.read_csv(RES / f"umbral_{run}.csv")
    assert (d["dataset_id"] == DATASET_ID).all(), f"{run}: dataset_id distinto de {DATASET_ID}"
    d["camara"] = d["subset"].str.extract(r"\| (\w+)")[0].fillna("global")
    return d.set_index("camara")


def escribir(nombre: str, cuerpo: str) -> None:
    OUT_TAB.mkdir(parents=True, exist_ok=True)
    aviso = "% Generado por paper/generar_tablas_y_figuras.py a partir de results/. No editar a mano.\n"
    (OUT_TAB / f"{nombre}.tex").write_text(aviso + cuerpo, encoding="utf-8", newline="\n")
    print("tabla  :", nombre)


# ----------------------------------------------------------------------------------------------- tablas
def tabla_leakage() -> None:
    of, pd_ = metricas("yolo11m_oficial"), metricas("yolo11m_por_dia")
    filas = []
    for c in ["global", *CAMS]:
        a, b = of.loc[c, "mAP50-95"], pd_.loc[c, "mAP50-95"]
        nombre = "Global" if c == "global" else c
        delta = num(b - a).replace("-", "$-$")   # signo menos tipográfico, no guion
        filas.append(f"{nombre} & {num(a)} & {num(b)} & {delta} \\\\")
    escribir("tab_leakage", "\n".join([
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Test & \texttt{oficial} & \texttt{por\_dia} & $\Delta$ \\",
        r"\midrule",
        *filas,
        r"\bottomrule",
        r"\end{tabular}",
    ]) + "\n")


def tabla_modelos() -> None:
    lat = pd.read_csv(RES / "latencia_misma_sesion.csv").set_index("run")
    filas = []
    for run, nombre in [("yolo11m_por_dia", "YOLO11m"), ("rtdetr-l_por_dia", "RT-DETR-l")]:
        m, u = metricas(run), umbral(run)
        filas.append(" & ".join([
            nombre,
            num(m.loc["global", "mAP50"]), num(m.loc["global", "mAP50-95"]), num(m.loc["PUCPR", "mAP50-95"]),
            num(u.loc["global", "F1"]), num(lat.loc[run, "ms_total"], 1), num(lat.loc[run, "FPS"], 0),
        ]) + r" \\")
    escribir("tab_modelos", "\n".join([
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r" & \multicolumn{2}{c}{mAP global} & mAP & F1 & ms/ & \\",
        r"Modelo & @0,5 & @0,5:0,95 & PUCPR & @0,25 & imagen & FPS \\",
        r"\midrule",
        *filas,
        r"\bottomrule",
        r"\end{tabular}",
    ]) + "\n")


def tabla_por_camara() -> None:
    filas = []
    for c in CAMS:
        run = f"yolo11m_por_camara_{c}"
        m, u = metricas(run), umbral(run)
        filas.append(" & ".join([
            c, str(int(m.loc["global", "epochs"])), num(m.loc["global", "mAP50"]), num(m.loc["global", "mAP50-95"]),
            num(u.loc["global", "P"]), num(u.loc["global", "R"]),
        ]) + r" \\")
    escribir("tab_por_camara", "\n".join([
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Test & Épocas & mAP@0,5 & mAP@0,5:0,95 & P@0,25 & R@0,25 \\",
        r"\midrule",
        *filas,
        r"\bottomrule",
        r"\end{tabular}",
    ]) + "\n")


def tabla_ocupacion(meta: pd.DataFrame | None) -> None:
    if meta is None:
        print("tabla  : tab_ocupacion SALTEADA (falta datasets/pklot_yolo/metadata.csv)")
        return
    o = pd.read_csv(RES / "ocupacion_por_dia.csv").merge(meta[["file_name", "camera", "date", "occupancy"]], on="file_name")

    def met(g):
        ok = g["pred_25"].notna()
        e = (g.loc[ok, "pred_25"] - g.loc[ok, "occupancy"]) * 100
        return np.abs(e).mean(), np.corrcoef(g.loc[ok, "pred_25"], g.loc[ok, "occupancy"])[0, 1]

    filas = []
    sin = o[o["date"] != DIA_ANOMALO]
    for c in [*CAMS, "global"]:
        a = o if c == "global" else o[o["camera"] == c]
        b = sin if c == "global" else sin[sin["camera"] == c]
        (mae_a, r_a), (mae_b, r_b) = met(a), met(b)
        nombre = r"\textbf{Global}" if c == "global" else c
        filas.append(f"{nombre} & {num(mae_a, 2)} & {num(r_a)} & {num(mae_b, 2)} & {num(r_b)} \\\\")
    escribir("tab_ocupacion", "\n".join([
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Test completo} & \multicolumn{2}{c}{Sin " + DIA_ANOMALO + r"} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Cámara & MAE (pp) & $r$ & MAE (pp) & $r$ \\",
        r"\midrule",
        *filas,
        r"\bottomrule",
        r"\end{tabular}",
    ]) + "\n")


def tabla_splits(meta: pd.DataFrame | None) -> None:
    if meta is None:
        print("tabla  : tab_splits SALTEADA (falta datasets/pklot_yolo/metadata.csv)")
        return
    filas = []
    for s, nombre in [("oficial", r"\texttt{oficial}"), ("por_dia", r"\texttt{por\_dia}"),
                      *[(f"por_camara_{c}", r"\texttt{por\_camara\_" + c + "}") for c in CAMS]]:
        v = meta[f"split_{s}"].value_counts()
        filas.append(f"{nombre} & {v.get('train', 0):,} & {v.get('valid', 0):,} & {v.get('test', 0):,} \\\\".replace(",", "."))
    escribir("tab_splits", "\n".join([
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Estrategia & Train & Valid & Test \\",
        r"\midrule",
        *filas,
        r"\bottomrule",
        r"\end{tabular}",
    ]) + "\n")


# ---------------------------------------------------------------------------------------------- figuras
def _cajas(f: str) -> np.ndarray:
    return np.loadtxt(DS / "labels" / "all" / (Path(f).stem + ".txt"), ndmin=2).reshape(-1, 5)


def _dibujar(ax, f: str, titulo: str) -> None:
    import matplotlib.patches as mpatches
    from PIL import Image

    img = Image.open(DS / "images" / "all" / f)
    W, H = img.size
    ax.imshow(img)
    for c, cx, cy, w, h in _cajas(f):
        ax.add_patch(mpatches.Rectangle(((cx - w / 2) * W, (cy - h / 2) * H), w * W, h * H, fill=False, lw=0.6,
                                        ec="#2ca02c" if int(c) == 0 else "#d62728"))
    ax.set_title(titulo, fontsize=7)
    ax.axis("off")


def figuras(meta: pd.DataFrame | None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT_FIG.mkdir(parents=True, exist_ok=True)
    if meta is None:
        print("figuras: SALTEADAS (falta datasets/pklot_yolo/metadata.csv)")
        return
    test = meta[meta["split_por_dia"] == "test"].copy()
    test["hora"] = pd.to_datetime(test["datetime"]).dt.hour

    # 1) Una imagen por cámara con el ground truth: escala y disposición de las plazas anotadas (ROI)
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.65))
    for ax, c in zip(axes, CAMS):
        g = test[(test["camera"] == c) & (test["hora"].between(10, 15)) & (test["date"] != DIA_ANOMALO)]
        f = g.loc[(g["occupancy"] - 0.5).abs().sort_values(kind="stable").index[0], "file_name"]   # ocupación ≈ 50 %
        area = np.median(_cajas(f)[:, 3] * _cajas(f)[:, 4]) * 640 * 640
        _dibujar(ax, f, f"{c}: {len(_cajas(f))} plazas, área mediana {area:.0f} px²")
    fig.tight_layout(pad=0.4, w_pad=0.3)
    fig.savefig(OUT_FIG / "fig_camaras.jpg", dpi=300, pil_kwargs={"quality": 85})
    plt.close(fig)
    print("figura : fig_camaras.jpg")

    # 2) Día con ground truth anómalo: etiquetas casi todas "libre" con el estacionamiento lleno
    an = test[(test["camera"] == "PUCPR") & (test["date"] == DIA_ANOMALO)].sort_values("datetime")
    if len(an):
        f = an[an["hora"].between(11, 14)]["file_name"].iloc[0] if an["hora"].between(11, 14).any() else an["file_name"].iloc[len(an) // 2]
        occ = an.loc[an["file_name"] == f, "occupancy"].iloc[0]
        fig, ax = plt.subplots(figsize=(3.5, 2.9))
        _dibujar(ax, f, f"PUCPR {DIA_ANOMALO}: etiquetas con {occ * 100:.0f} % de ocupación")
        fig.tight_layout(pad=0.2)
        fig.savefig(OUT_FIG / "fig_anomalia.jpg", dpi=300, pil_kwargs={"quality": 85})
        plt.close(fig)
        print("figura : fig_anomalia.jpg")

    # 3) % de ocupación predicho vs. real (test de por_dia), con el día anómalo marcado
    o = pd.read_csv(RES / "ocupacion_por_dia.csv").merge(meta[["file_name", "camera", "date", "occupancy"]], on="file_name")
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.4), sharex=True, sharey=True)
    for ax, c in zip(axes, CAMS):
        g = o[o["camera"] == c]
        norm, mal = g[g["date"] != DIA_ANOMALO], g[g["date"] == DIA_ANOMALO]
        ax.plot([0, 100], [0, 100], color="#999", lw=0.8, ls="--")
        ax.scatter(norm["occupancy"] * 100, norm["pred_25"] * 100, s=4, alpha=0.5, color="#2a6fbb", label="resto del test")
        if len(mal):
            ax.scatter(mal["occupancy"] * 100, mal["pred_25"] * 100, s=6, alpha=0.8, color="#d9822b", marker="x",
                       label=f"día {DIA_ANOMALO}")
        ax.set_title(c, fontsize=8)
        ax.set_xlabel("ocupación real (%)", fontsize=7)
        ax.tick_params(labelsize=6)
    axes[0].set_ylabel("ocupación predicha (%)", fontsize=7)
    axes[0].legend(fontsize=6, loc="upper left", frameon=False)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT_FIG / "fig_ocupacion.pdf")
    plt.close(fig)
    print("figura : fig_ocupacion.pdf")


def figura_demo() -> None:
    """Un frame del GIF de la demo (docs/demo_ocupacion.gif)."""
    from PIL import Image

    gif = REPO / "docs" / "demo_ocupacion.gif"
    if not gif.exists():
        print("figura : fig_demo SALTEADA (falta docs/demo_ocupacion.gif)")
        return
    g = Image.open(gif)
    g.seek(g.n_frames // 2)
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    g.convert("RGB").save(OUT_FIG / "fig_demo.png")
    print("figura : fig_demo.png (del GIF; para mejor resolución, reemplazar por un frame del MP4)")


if __name__ == "__main__":
    meta = pd.read_csv(DS / "metadata.csv") if (DS / "metadata.csv").exists() else None
    tabla_splits(meta)
    tabla_leakage()
    tabla_modelos()
    tabla_por_camara()
    tabla_ocupacion(meta)
    figuras(meta)
    figura_demo()
