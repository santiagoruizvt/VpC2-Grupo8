# Release Notes

## Paper: esqueleto en LaTeX

- Nueva carpeta `paper/` con el paper en formato de conferencia IEEE (`IEEEtran`, A4, en español), organizado según las pautas: Resumen, Introducción, Metodología, Resultados y análisis, Conclusiones y Bibliografía. Compila en Overleaf, en TeXstudio y con `latexmk`.
- `paper/generar_tablas_y_figuras.py` genera las 5 tablas y las 4 figuras a partir de `results/` y del dataset, y verifica que todo corresponda al mismo `DATASET_ID`.
- Las secciones traen un borrador de conclusiones y las cifras clave como guía; lo que falta escribir aparece marcado en rojo con `\pendiente{...}`.

## Detección de plazas libres en estacionamientos (PKLot): estado del proyecto

Prototipo que detecta plazas libres y ocupadas en imágenes de estacionamientos y calcula el porcentaje de ocupación (TP de Visión por Computadora 2, CEIA).

- **Datos (notebooks 01 y 02):** EDA de PKLot (12.142 imágenes limpias de 3 cámaras), conversión de COCO a YOLO y tres estrategias de split: `oficial`, `por_dia` y `por_camara_*`. Una huella de los splits (`DATASET_ID = e60503c5`) garantiza que todo el grupo use los mismos datos.
- **Entrenamiento (03):** YOLO11m y RT-DETR-l preentrenados en COCO, con *fine-tuning* en Colab (T4).
- **Comparativa (04):** mAP, P/R/F1 con un umbral fijo y latencia medida en una misma sesión. En `por_dia`, YOLO11m obtiene un mAP@0.5:0.95 de 0,924 con 13,6 ms por imagen (~74 FPS); RT-DETR-l, 0,856 con 25,8 ms.
- **Hallazgos:** el split oficial infla el mAP por *leakage* temporal (0,990 contra 0,924); el modelo no generaliza a una cámara no vista (mAP de 0,00 a 0,07); un día de PUCPR (2012-11-06) tiene el ground truth anómalo.
- **Ocupación (05):** % de ocupación por imagen dentro de la ROI de plazas anotadas, con un error absoluto medio de 4,7 pp en el test completo y de 0,34 pp sin el día anómalo.
- **Demo:** `src/demo.py` genera un timelapse (MP4 y GIF) de un día de test con las plazas coloreadas y el % de ocupación.
- **Reproducibilidad:** entorno con `uv` (`pyproject.toml` y `uv.lock`), métricas versionadas en `results/` y tests de la lógica de ocupación.

## Workflows compartidos

- Se incorporan los workflows de pre-release y release automático gestionados por santiagoruizvt/sr-workflows.

