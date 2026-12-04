"""Porcentaje de ocupación de un estacionamiento a partir de detecciones por plaza.

Formato de cajas: YOLO normalizado (cx, cy, w, h) en [0, 1]. Clases: 0 = space-empty, 1 = space-occupied.

PKLot solo anota una ROI fija por cámara (100 / 28 / 40 plazas). Las "plazas" que se pasan a estas funciones son
esas cajas anotadas: una detección cuenta únicamente si su centro cae dentro de alguna de ellas (la ROI).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

LIBRE, OCUPADO = 0, 1
SIN_DETECCION = -1


def porcentaje_ocupacion(ocupados: float, libres: float) -> float:
    """ocupados / (ocupados + libres). NaN si no hay ninguna plaza."""
    total = ocupados + libres
    return float("nan") if total == 0 else ocupados / total


def cargar_etiquetas(path: str | Path) -> np.ndarray:
    """Lee un .txt de YOLO y devuelve un array (N, 5): clase, cx, cy, w, h. Vacío -> (0, 5)."""
    a = np.loadtxt(path, ndmin=2)
    return a.reshape(-1, 5)


def id_layout(plazas: np.ndarray) -> str:
    """Huella de la disposición de plazas (no depende del orden). UFPR04 tiene dos disposiciones distintas."""
    p = np.round(np.asarray(plazas, dtype=float)[:, :4], 3)
    p = p[np.lexsort((p[:, 0], p[:, 1], p[:, 2], p[:, 3]))]
    return hashlib.sha1(p.tobytes()).hexdigest()[:8]


def a_xyxy(cajas: np.ndarray) -> np.ndarray:
    """(cx, cy, w, h) -> (x1, y1, x2, y2)."""
    c = np.asarray(cajas, dtype=float).reshape(-1, 4)
    return np.stack([c[:, 0] - c[:, 2] / 2, c[:, 1] - c[:, 3] / 2, c[:, 0] + c[:, 2] / 2, c[:, 1] + c[:, 3] / 2], axis=1)


def iou(a_xywh: np.ndarray, b_xywh: np.ndarray) -> np.ndarray:
    """Matriz de IoU (len(a), len(b)) entre dos conjuntos de cajas (cx, cy, w, h)."""
    a, b = a_xyxy(a_xywh), a_xyxy(b_xywh)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def en_roi(pred_xywh: np.ndarray, plazas_xywh: np.ndarray) -> np.ndarray:
    """True para cada predicción cuyo centro cae dentro de alguna plaza anotada."""
    p = np.asarray(pred_xywh, dtype=float).reshape(-1, 4)
    pl = a_xyxy(plazas_xywh)
    if len(p) == 0 or len(pl) == 0:
        return np.zeros(len(p), dtype=bool)
    cx, cy = p[:, 0:1], p[:, 1:2]
    return ((cx >= pl[None, :, 0]) & (cx <= pl[None, :, 2]) & (cy >= pl[None, :, 1]) & (cy <= pl[None, :, 3])).any(axis=1)


def contar_en_roi(pred_xywh, pred_cls, pred_conf, plazas_xywh, conf_min: float = 0.25) -> dict:
    """Cuenta libres y ocupados predichos dentro de la ROI con confianza >= conf_min (y los que quedan fuera)."""
    pred_xywh = np.asarray(pred_xywh, dtype=float).reshape(-1, 4)
    cls = np.asarray(pred_cls).reshape(-1)
    conf = np.asarray(pred_conf, dtype=float).reshape(-1)
    ok = conf >= conf_min
    dentro = en_roi(pred_xywh, plazas_xywh) if len(pred_xywh) else np.zeros(0, dtype=bool)
    libres = int(((cls == LIBRE) & ok & dentro).sum())
    ocupados = int(((cls == OCUPADO) & ok & dentro).sum())
    return {"libres": libres, "ocupados": ocupados, "fuera_roi": int((ok & ~dentro).sum()),
            "ocupacion": porcentaje_ocupacion(ocupados, libres)}


def estado_por_plaza(plazas_xywh, pred_xywh, pred_cls, pred_conf, conf_min: float = 0.25, iou_min: float = 0.5) -> np.ndarray:
    """Estado predicho de cada plaza (0 libre, 1 ocupada, -1 sin detección).

    Asignación voraz por confianza: cada predicción (conf >= conf_min) se asocia a la plaza libre con mayor IoU (>= iou_min).
    """
    plazas = np.asarray(plazas_xywh, dtype=float).reshape(-1, 4)
    estados = np.full(len(plazas), SIN_DETECCION, dtype=int)
    pred = np.asarray(pred_xywh, dtype=float).reshape(-1, 4)
    cls = np.asarray(pred_cls).reshape(-1)
    conf = np.asarray(pred_conf, dtype=float).reshape(-1)
    if len(plazas) == 0 or len(pred) == 0:
        return estados
    m = iou(pred, plazas)
    for i in np.argsort(-conf):
        if conf[i] < conf_min:
            break
        j = int(np.argmax(np.where(estados == SIN_DETECCION, m[i], -1.0)))
        if estados[j] == SIN_DETECCION and m[i, j] >= iou_min:
            estados[j] = int(cls[i])
    return estados


def roi_poligono(plazas_xywh, ancho: int, alto: int) -> np.ndarray:
    """Envolvente convexa (en píxeles) de todas las plazas anotadas, para dibujar la ROI."""
    import cv2

    xyxy = a_xyxy(plazas_xywh) * np.array([ancho, alto, ancho, alto])
    pts = np.concatenate([xyxy[:, [0, 1]], xyxy[:, [2, 1]], xyxy[:, [2, 3]], xyxy[:, [0, 3]]]).astype(np.float32)
    return cv2.convexHull(pts).reshape(-1, 2)


def metricas_ocupacion(pred, real) -> dict:
    """Error del % de ocupación (en puntos porcentuales) entre predicho y real: MAE, RMSE, sesgo, Pearson r."""
    p, r = np.asarray(pred, dtype=float), np.asarray(real, dtype=float)
    ok = ~(np.isnan(p) | np.isnan(r))
    p, r = p[ok], r[ok]
    if len(p) == 0:
        return {"n": 0, "MAE_pp": np.nan, "RMSE_pp": np.nan, "sesgo_pp": np.nan, "pearson_r": np.nan}
    e = (p - r) * 100
    corr = float(np.corrcoef(p, r)[0, 1]) if len(p) > 1 and p.std() > 0 and r.std() > 0 else float("nan")
    return {"n": int(len(p)), "MAE_pp": float(np.abs(e).mean()), "RMSE_pp": float(np.sqrt((e ** 2).mean())),
            "sesgo_pp": float(e.mean()), "pearson_r": corr}


def suavizar_ema(serie, alpha: float = 0.3) -> np.ndarray:
    """Media móvil exponencial de una serie temporal (p. ej. el % de ocupación frame a frame).

    out[t] = alpha * x[t] + (1 - alpha) * out[t-1]. Un NaN (frame sin detecciones) mantiene el último valor suavizado;
    mientras no haya ningún valor válido, la salida es NaN. alpha = 1 no suaviza.
    """
    if not 0 < alpha <= 1:
        raise ValueError("alpha debe estar en (0, 1]")
    x = np.asarray(serie, dtype=float)
    out = np.full(len(x), np.nan)
    previo = np.nan
    for i, v in enumerate(x):
        if not np.isnan(v):
            previo = v if np.isnan(previo) else alpha * v + (1 - alpha) * previo
        out[i] = previo
    return out
