# paper/

Paper en formato de conferencia IEEE (clase `IEEEtran`, A4), en español.

```
paper/
├── main.tex                          # documento principal: título, autores e \input de cada sección
├── secciones/
│   ├── 00_resumen.tex                # resumen y palabras clave
│   ├── 01_introduccion.tex           # contexto, caso real (2018+), antecedentes, objetivo y contribuciones
│   ├── 02_metodologia.tex            # dataset, particiones, modelos, evaluación, ocupación y demo
│   ├── 03_resultados.tex             # tablas, figuras y análisis
│   └── 04_conclusiones.tex           # conclusiones (al menos 5) y trabajo futuro
├── referencias.bib                   # bibliografía (al menos 5)
├── tablas/                           # generadas a partir de results/ (no editar a mano)
├── figuras/                          # generadas a partir de results/ y del dataset
└── generar_tablas_y_figuras.py
```

## Requisitos de las pautas

- [ ] Entre **4 y 6 páginas**, incluida la bibliografía.
- [ ] Resumen, Introducción, Metodología, Resultados y análisis, Conclusiones, Bibliografía.
- [ ] Al menos **un caso real** de un proyecto similar de **2018 o posterior**, citado en la Introducción.
- [ ] Al menos **5 conclusiones** y al menos **5 referencias**.
- [ ] Sin marcas `\pendiente{...}` (se ven en rojo en el PDF).

## Compilar

- **Overleaf:** comprimir la carpeta `paper/` en un zip, *New Project → Upload Project*, compilador **pdfLaTeX**.
- **TeXstudio:** abrir `main.tex` con MiKTeX o TeX Live instalado; *Herramientas → Compilar* (pdfLaTeX + BibTeX).
- **Consola:** `latexmk -pdf main.tex` desde `paper/`.

`IEEEtran` viene con Overleaf, MiKTeX y TeX Live.

## Tablas y figuras

Las tablas salen de `results/*.csv` y no se editan a mano. Si cambia algún CSV, regenerarlas desde la raíz del repo:

```bash
uv run python paper/generar_tablas_y_figuras.py
```

Las figuras usan además `datasets/pklot_yolo/` (notebook 02); si no está, se conservan las versionadas.
`fig_demo.png` sale del GIF de la demo: para mejor resolución, reemplazarla por un frame del MP4.

## Versión final

En `main.tex`, descomentar la línea que redefine `\pendiente`: la compilación falla si queda alguno sin resolver.
