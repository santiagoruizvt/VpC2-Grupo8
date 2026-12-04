"""Pruebas con cajas sintéticas. Se corren con `uv run python tests/test_ocupacion.py` (o con pytest, si está instalado)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import ocupacion as oc  # noqa: E402

# 4 plazas en una fila: centros en x = 0.1, 0.3, 0.5, 0.7; y = 0.5; w = 0.15, h = 0.2
PLAZAS = np.array([[x, 0.5, 0.15, 0.2] for x in (0.1, 0.3, 0.5, 0.7)])


def test_porcentaje():
    assert oc.porcentaje_ocupacion(3, 1) == 0.75
    assert oc.porcentaje_ocupacion(0, 5) == 0.0
    assert oc.porcentaje_ocupacion(5, 0) == 1.0
    assert np.isnan(oc.porcentaje_ocupacion(0, 0))


def test_iou():
    a = np.array([[0.5, 0.5, 0.2, 0.2]])
    assert np.isclose(oc.iou(a, a)[0, 0], 1.0)
    assert oc.iou(a, np.array([[0.9, 0.9, 0.1, 0.1]]))[0, 0] == 0.0
    # mitad desplazada en x: intersección = 0.1*0.2, unión = 2*0.04 - 0.02
    assert np.isclose(oc.iou(a, np.array([[0.6, 0.5, 0.2, 0.2]]))[0, 0], 0.02 / 0.06)


def test_en_roi():
    pred = np.array([[0.1, 0.5, 0.15, 0.2], [0.9, 0.5, 0.15, 0.2], [0.3, 0.9, 0.15, 0.2]])
    assert oc.en_roi(pred, PLAZAS).tolist() == [True, False, False]
    assert oc.en_roi(np.zeros((0, 4)), PLAZAS).shape == (0,)


def test_contar_en_roi():
    pred = np.array([PLAZAS[0], PLAZAS[1], PLAZAS[2], PLAZAS[3], [0.9, 0.5, 0.15, 0.2]])
    cls = [1, 1, 0, 1, 1]
    conf = [0.9, 0.9, 0.9, 0.1, 0.9]      # la 4.ª tiene confianza baja; la 5.ª está fuera de la ROI
    r = oc.contar_en_roi(pred, cls, conf, PLAZAS, conf_min=0.25)
    assert (r["ocupados"], r["libres"], r["fuera_roi"]) == (2, 1, 1)
    assert np.isclose(r["ocupacion"], 2 / 3)
    vacio = oc.contar_en_roi(np.zeros((0, 4)), [], [], PLAZAS)
    assert np.isnan(vacio["ocupacion"]) and vacio["fuera_roi"] == 0


def test_estado_por_plaza():
    pred = np.array([PLAZAS[0], PLAZAS[2], PLAZAS[2] + [0.001, 0, 0, 0]])
    cls = [1, 0, 1]
    conf = [0.9, 0.9, 0.5]                # la 3.ª es un duplicado de menor confianza: no debe pisar a la 2.ª
    e = oc.estado_por_plaza(PLAZAS, pred, cls, conf)
    assert e.tolist() == [1, oc.SIN_DETECCION, 0, oc.SIN_DETECCION]


def test_id_layout():
    a = oc.id_layout(PLAZAS)
    assert a == oc.id_layout(PLAZAS[::-1])
    assert a != oc.id_layout(PLAZAS + [0.05, 0, 0, 0])


def test_roi_poligono():
    poly = oc.roi_poligono(PLAZAS, 640, 480)
    assert poly[:, 0].min() == 0.025 * 640 and poly[:, 0].max() == 0.775 * 640
    assert np.isclose(poly[:, 1].min(), 0.4 * 480) and np.isclose(poly[:, 1].max(), 0.6 * 480)


def test_metricas():
    real = np.array([0.0, 0.5, 1.0])
    m = oc.metricas_ocupacion(real, real)
    assert m["MAE_pp"] == 0 and np.isclose(m["pearson_r"], 1.0)
    m = oc.metricas_ocupacion(real + 0.1, real)
    assert np.isclose(m["MAE_pp"], 10) and np.isclose(m["sesgo_pp"], 10)
    assert oc.metricas_ocupacion([np.nan], [0.5])["n"] == 0


def test_suavizar_ema():
    assert np.allclose(oc.suavizar_ema([0.5, 0.5, 0.5]), 0.5)                      # constante
    e = oc.suavizar_ema([0.0, 1.0, 1.0, 1.0], alpha=0.5)                            # escalón: sube de a poco
    assert e.tolist() == [0.0, 0.5, 0.75, 0.875]
    assert oc.suavizar_ema([0.2, 0.9], alpha=1.0).tolist() == [0.2, 0.9]            # alpha = 1 no suaviza
    n = oc.suavizar_ema([np.nan, 0.4, np.nan, 0.8], alpha=0.5)                      # NaN al inicio y en medio
    assert np.isnan(n[0]) and n[1] == 0.4 and n[2] == 0.4 and np.isclose(n[3], 0.6)
    assert oc.suavizar_ema([]).shape == (0,)
    try:
        oc.suavizar_ema([0.1], alpha=0)
        raise AssertionError("debía fallar con alpha = 0")
    except ValueError:
        pass


if __name__ == "__main__":
    n = 0
    for nombre, f in sorted(globals().items()):
        if nombre.startswith("test_") and callable(f):
            f(); n += 1; print("ok", nombre)
    print(f"{n} pruebas OK")
