# results/

Métricas de las corridas de entrenamiento/evaluación (se versionan; los pesos no).

Convención de nombres, generada por `notebooks/03_entrenamiento_yolo.ipynb`:

```
metricas_<modelo>_<estrategia>.csv     # ej.: metricas_yolo11m_por_dia.csv
```

Cada CSV incluye el `dataset_id` del zip usado. Todos deben coincidir (hoy `e60503c5`).
Los `best.pt` **no** van acá: se quedan en Drive (`Mi unidad/vpc2/runs/`).
