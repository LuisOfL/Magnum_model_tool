# MVP — Aplicación de Auditoría de Congeladores

Contiene la interfaz web del auditor, el backend de inferencia y lanzadores alternativos.

## Contenido

- `index.html`: interfaz web servida directamente por FastAPI en `/`. Permite:
  - Configurar el número de serie del congelador (`DEFAULT`, `A001`, `B002`, etc.).
  - Subir fotos o videos para auditoría (drag & drop o selector).
  - Visualizar KPIs de inventario, las 4 capas de inspección visual (Detección, Segmentación, Profundidad SKUs, Plano de Rejilla) y el cumplimiento de planograma.
  - Cargar nuevas plantillas de referencia (esquemáticas por OCR o fotos reales con YOLO) y exportar tablas a CSV.
- `backend/`: servidor FastAPI con todos los modelos y utilidades (ver [backend/README.md](backend/README.md)).
- `app.py`: cliente de escritorio heredado construido con Flet.
- `databricks_launcher.py` / `databricks_launcher_nb.ipynb`: scripts auxiliares para levantar el servicio detrás del Driver Proxy de Databricks.

## Ejecución

El frontend no requiere compilación ni servidor separado; FastAPI sirve `MVP/index.html` automáticamente al iniciar `backend/main.py`.
