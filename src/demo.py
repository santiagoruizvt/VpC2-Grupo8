"""Demo: timelapse de un día de un estacionamiento con las plazas detectadas y el % de ocupación actualizándose.

Genera un MP4 y un GIF a partir de las imágenes de un día (una cada ~5 min) del dataset PKLot ya preparado:
cada frame muestra las plazas de la ROI en verde (libre) o rojo (ocupada) y, debajo, el porcentaje de ocupación
(con una media móvil exponencial opcional, `--alpha`) y la hora real de la imagen.

Uso (desde la raíz del repo):

    uv run python src/demo.py --camara PUCPR --fecha 2012-09-17

Necesita el dataset (`datasets/pklot_yolo`) y los pesos de `yolo11m_por_dia` (`runs/yolo11m_por_dia/weights/best.pt`).
El MP4 queda en `outputs/` (ignorado por git) y el GIF, liviano, en `docs/`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src import ocupacion as oc  # noqa: E402

DS = REPO_ROOT / "datasets" / "pklot_yolo"
VERDE, ROJO = (46, 204, 64), (231, 60, 62)
FONDO, TEXTO, GRIS = (24, 28, 36), (245, 245, 245), (150, 158, 170)
ALTO_PANEL = 130


def seleccionar_frames(meta: pd.DataFrame, camara: str, fecha: str) -> pd.DataFrame:
    """Imágenes de una cámara y un día, ordenadas por hora."""
    f = meta[(meta["camera"] == camara) & (meta["date"] == fecha)].sort_values("datetime").reset_index(drop=True)
    if f.empty:
        dias = sorted(meta.loc[meta["camera"] == camara, "date"].unique())
        raise SystemExit(f"No hay imágenes de {camara} el {fecha}. Días disponibles: {dias[:5]} ... ({len(dias)} días)")
    return f


def inferir(rutas: list[str], pesos: Path, conf_min: float, lote: int = 8) -> list[tuple]:
    """Detecciones (xywhn, clase, confianza) de cada imagen. Usa GPU (CUDA/MPS) si hay; si un lote falla, lo reintenta en CPU."""
    import torch
    from ultralytics import YOLO

    dispositivo = 0 if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print("Dispositivo:", dispositivo)
    modelo = YOLO(str(pesos))
    salida = []
    for k in range(0, len(rutas), lote):
        parte = rutas[k:k + lote]
        try:
            res = list(modelo.predict(parte, imgsz=640, conf=conf_min, device=dispositivo, batch=len(parte), verbose=False))
        except RuntimeError as e:                      # p. ej. falta de memoria en MPS
            print("  lote", k, "reintento en CPU:", str(e)[:60])
            res = list(modelo.predict(parte, imgsz=640, conf=conf_min, device="cpu", batch=len(parte), verbose=False))
        for r in res:
            b = r.boxes
            salida.append((b.xywhn.cpu().numpy(), b.cls.cpu().numpy().astype(int), b.conf.cpu().numpy()))
        print(f"  inferencia {min(k + lote, len(rutas))}/{len(rutas)}", end="\r", flush=True)
    print()
    return salida


def _fuente(tam: int, negrita: bool = True):
    rutas = (["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/Library/Fonts/Arial Bold.ttf", "C:/Windows/Fonts/arialbd.ttf",
              "DejaVuSans-Bold.ttf"] if negrita else
             ["/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf", "C:/Windows/Fonts/arial.ttf", "DejaVuSans.ttf"])
    for r in rutas:
        try:
            return ImageFont.truetype(r, tam)
        except OSError:
            continue
    return ImageFont.load_default(tam)


def dibujar_frame(img: Image.Image, xywhn, cls, conf, plazas, conf_min: float, pct: float, titulo: str, hora: str) -> Image.Image:
    """Imagen con las plazas de la ROI coloreadas y, debajo, el panel con el % de ocupación."""
    img = img.convert("RGB")
    W, H = img.size
    lienzo = Image.new("RGB", (W, H + ALTO_PANEL), FONDO)
    lienzo.paste(img, (0, 0))
    d = ImageDraw.Draw(lienzo)

    ok = (conf >= conf_min) & oc.en_roi(xywhn, plazas) if len(xywhn) else np.zeros(0, dtype=bool)
    for (cx, cy, w, h), c in zip(xywhn[ok], cls[ok]):
        d.rectangle([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H], outline=VERDE if c == oc.LIBRE else ROJO, width=2)
    libres, ocupados = int(((cls == oc.LIBRE) & ok).sum()), int(((cls == oc.OCUPADO) & ok).sum())

    # banda superior: cámara, fecha y hora real del frame
    d.rectangle([0, 0, W, 38], fill=(0, 0, 0))
    d.text((12, 6), titulo, font=_fuente(22), fill=TEXTO)
    d.text((W - 12, 6), hora, font=_fuente(22), fill=TEXTO, anchor="ra")

    # panel inferior: % de ocupación (suavizado) y barra
    y0 = H
    txt = "--" if np.isnan(pct) else f"{pct * 100:.0f} %"
    d.text((16, y0 + 10), txt, font=_fuente(64), fill=TEXTO)
    d.text((16, y0 + 84), "OCUPACIÓN", font=_fuente(20), fill=GRIS)
    bx0, bx1, by0, by1 = 220, W - 20, y0 + 22, y0 + 52
    d.rounded_rectangle([bx0, by0, bx1, by1], radius=8, fill=(58, 64, 76))
    if not np.isnan(pct):
        d.rounded_rectangle([bx0, by0, bx0 + max(10, (bx1 - bx0) * pct), by1], radius=8, fill=ROJO)
    d.text((bx0, y0 + 66), f"Libres {libres}", font=_fuente(26), fill=VERDE)
    d.text((bx0 + 170, y0 + 66), f"Ocupadas {ocupados}", font=_fuente(26), fill=ROJO)
    d.text((16, y0 + 106), f"{len(plazas)} plazas anotadas", font=_fuente(15, negrita=False), fill=GRIS)
    return lienzo


def escribir_mp4(frames: list[Image.Image], ruta: Path, fps: float) -> str:
    """MP4 con OpenCV. Prueba H.264 (avc1) y si no está disponible cae a mp4v. Devuelve el códec usado."""
    import cv2

    ruta.parent.mkdir(parents=True, exist_ok=True)
    W, H = frames[0].size
    fourcc = getattr(cv2, "VideoWriter_fourcc", None) or cv2.VideoWriter.fourcc
    for codec in ("avc1", "mp4v"):
        w = cv2.VideoWriter(str(ruta), fourcc(*codec), fps, (W, H))
        if w.isOpened():
            for f in frames:
                w.write(cv2.cvtColor(np.asarray(f), cv2.COLOR_RGB2BGR))
            w.release()
            return codec
    raise RuntimeError("OpenCV no pudo abrir ningún códec de MP4 (avc1, mp4v)")


def escribir_gif(frames: list[Image.Image], ruta: Path, fps: float, ancho: int, paso: int) -> None:
    """GIF animado liviano: reduce el tamaño, toma un frame de cada `paso` y usa una paleta adaptativa."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    sel = frames[::paso]
    if sel[-1] is not frames[-1]:
        sel = sel + [frames[-1]]
    alto = round(sel[0].height * ancho / sel[0].width)
    pq = [f.resize((ancho, alto), Image.LANCZOS).quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in sel]
    pq[0].save(ruta, save_all=True, append_images=pq[1:], duration=int(1000 / fps * paso), loop=0, optimize=True, disposal=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camara", default="PUCPR", choices=["PUCPR", "UFPR04", "UFPR05"])
    ap.add_argument("--fecha", default="2012-09-17", help="día (AAAA-MM-DD). Para una demo honesta, un día del test de por_dia")
    ap.add_argument("--pesos", type=Path, default=REPO_ROOT / "runs" / "yolo11m_por_dia" / "weights" / "best.pt")
    ap.add_argument("--conf", type=float, default=0.25, help="umbral de confianza (el mismo que el notebook 05)")
    ap.add_argument("--alpha", type=float, default=0.7,
                    help="suavizado EMA del %%: 1 = sin suavizar, menor = más suave. En este timelapse (frames a ~5 min) el %% crudo ya es muy "
                         "exacto y el suavizado solo añade retraso (MAE 0.9 pp sin suavizar contra 1.4 con 0.7 y 3.9 con 0.3 el 2012-09-17): "
                         "tiene más sentido en video continuo")
    ap.add_argument("--fps", type=float, default=8.0, help="frames por segundo del MP4 (cada frame son ~5 min reales)")
    ap.add_argument("--mp4", type=Path, default=None, help="salida MP4 (por defecto outputs/demo_<cámara>_<fecha>.mp4)")
    ap.add_argument("--gif", type=Path, default=REPO_ROOT / "docs" / "demo_ocupacion.gif")
    ap.add_argument("--gif-ancho", type=int, default=420)
    ap.add_argument("--gif-paso", type=int, default=3, help="el GIF usa un frame de cada N")
    ap.add_argument("--limite", type=int, default=None, help="solo los primeros N frames (pruebas rápidas)")
    a = ap.parse_args(argv)
    mp4 = a.mp4 or REPO_ROOT / "outputs" / f"demo_{a.camara}_{a.fecha}.mp4"

    meta = pd.read_csv(DS / "metadata.csv")
    frames_df = seleccionar_frames(meta, a.camara, a.fecha)
    if a.limite:
        frames_df = frames_df.head(a.limite)
    split = frames_df["split_por_dia"].iloc[0]
    if split != "test":
        print(f"AVISO: {a.fecha} está en '{split}' de por_dia: el modelo lo vio al entrenar y la demo sería optimista.")
    assert a.pesos.exists(), f"Falta {a.pesos}: copiar el best.pt de yolo11m_por_dia (no está en el repo)"
    print(f"{a.camara} {a.fecha}: {len(frames_df)} imágenes ({frames_df['datetime'].iloc[0][11:16]} a {frames_df['datetime'].iloc[-1][11:16]})")

    rutas = [str(DS / "images" / "all" / f) for f in frames_df["file_name"]]
    dets = inferir(rutas, a.pesos, a.conf)

    # % por frame (solo plazas de la ROI) y suavizado temporal
    plazas = [oc.cargar_etiquetas(DS / "labels" / "all" / (Path(f).stem + ".txt"))[:, 1:5] for f in frames_df["file_name"]]
    crudo = np.array([oc.contar_en_roi(x, c, p, pl, conf_min=a.conf)["ocupacion"] for (x, c, p), pl in zip(dets, plazas)])
    suave = oc.suavizar_ema(crudo, alpha=a.alpha)
    print(f"Ocupación: {np.nanmin(crudo) * 100:.0f} % a {np.nanmax(crudo) * 100:.0f} % | frames sin detecciones: {int(np.isnan(crudo).sum())}")

    frames = []
    for k, r in enumerate(frames_df.itertuples()):
        x, c, p = dets[k]
        frames.append(dibujar_frame(Image.open(DS / "images" / "all" / r.file_name), x, c, p, plazas[k], a.conf, suave[k],
                                    f"{a.camara} · {a.fecha}", str(r.datetime)[11:16]))

    codec = escribir_mp4(frames, mp4, a.fps)
    print(f"MP4 ({codec}): {mp4}  [{mp4.stat().st_size / 1e6:.1f} MB]")
    escribir_gif(frames, a.gif, a.fps, a.gif_ancho, a.gif_paso)
    print(f"GIF: {a.gif}  [{a.gif.stat().st_size / 1e6:.1f} MB]")
    return frames_df, crudo, suave


if __name__ == "__main__":
    main()
