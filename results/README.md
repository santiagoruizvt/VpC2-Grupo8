# results/

CSV de las corridas de entrenamiento y evaluación (se versionan; los pesos no). Todos incluyen el `dataset_id` del zip usado y deben coincidir (hoy `e60503c5`).

| Archivo | Lo genera | Contenido |
|---|---|---|
| `metricas_<modelo>_<estrategia>.csv` | `03_entrenamiento_yolo.ipynb` (Colab) | P, R, F1, mAP@0.5 y mAP@0.5:0.95, global, por clase y por cámara. Ej.: `metricas_yolo11m_por_dia.csv` |
| `umbral_<modelo>_<estrategia>.csv` | `04_comparativa.ipynb`, sección 7 (Colab) | P, R y F1 con un umbral de confianza fijo (0,25), el mismo para todos los modelos |
| `latencia_misma_sesion.csv` | `04_comparativa.ipynb`, sección 7 (Colab) | ms por imagen y FPS de YOLO11m y RT-DETR-l, medidos en la misma sesión y GPU (T4, FP16, batch 1) |
| `sensibilidad_por_dia_sin_2012-11-06.csv` | cálculo local con `yolo11m_por_dia` | mAP con y sin el día 2012-11-06 de PUCPR (análisis de sensibilidad; ver el notebook 04, sección 6.2) |
| `ocupacion_por_dia.csv` | `05_ocupacion.ipynb` | una fila por imagen del test de `por_dia`: % de ocupación predicho con tres umbrales, y acierto por plaza |

Los `best.pt` **no** van acá: se quedan en Drive (`Mi unidad/vpc2/runs/`).
