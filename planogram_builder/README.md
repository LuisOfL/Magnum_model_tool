# Planogram Builder

Editor web autónomo (HTML/Canvas sin dependencias de compilación) para crear imágenes esquemáticas de planogramas de congelador compatibles con el extractor `Esquema (OCR sin YOLO)` del backend.

## Archivos

- `index.html`: aplicación completa. Puede abrirse directamente en cualquier navegador con doble clic.

## Plantillas soportadas

- **1 fila:** `3×1`, `4×1`, `5×1`
- **2 filas:** `3×2`, `4×2`, `5×2`
- **Cuadrículas:** `3×3`, `4×3`, `5×3`, `4×4`

## Flujo de uso

1. Selecciona una plantilla base según las divisiones físicas de tu congelador.
2. Arrastra sobre las celdas para asignar zonas por familia (`MAGNUM`, `MORDISKO`, `PALETA`, `CORNETTO`, `BOTE`, `SOLERO`, `FRUTTARE`, `KIDS`) o texto/SKU personalizado.
3. Ajusta divisores verticales/horizontales de rejilla si hace falta.
4. Exporta en **PNG** (recomendado: sin compresión con pérdida para 100% de lectura en OCR), **JSON** o envíalo directo al backend MVP.
5. Para añadir la plantilla al catálogo automático, guarda el PNG en `MVP/backend/static/planograms/referencias/`.
