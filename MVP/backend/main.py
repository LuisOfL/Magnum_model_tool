"""
API FastAPI de auditoría de congeladores (Smart Freezer Audit).

Endpoints principales:
- GET  /                         -> Interfaz web (MVP/index.html)
- GET  /health                   -> Estado del servicio
- POST /predict                  -> Auditoría completa de imagen o video (stock + profundidad + planograma)
- GET  /planograms               -> Lista y sincroniza las plantillas en static/planograms/referencias/
- GET  /planogram/{numero_serie} -> Consulta el planograma guardado de una serie
- POST /planogram/reference      -> Registra una nueva imagen de referencia (esquemática OCR o foto YOLO)
- DELETE /planogram/{serie}      -> Elimina la plantilla y su imagen de referencia
- GET  /videos/{video_filename}  -> Descarga de videos procesados
"""

import io
import logging
from pathlib import Path
from typing import Dict

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, ImageOps
from starlette.concurrency import run_in_threadpool

from config import REJILLA_KEYWORDS
from depth_utils import (
    calcular_mapa_profundidad_cm,
    calcular_mapas_profundidad_cm_lote,
    calibrar_mapa_profundidad_plano,
    construir_imagen_poligonos_rejillas,
    extraer_coordenadas_rejillas,
    extraer_profundidad_bbox,
    obtener_profundidad_rejilla_knn_pura,
)
from inference_utils import (
    depth_to_inferno_bgr,
    encode_bgr_jpeg_b64,
    estimar_inventario_productos,
    extraer_productos_yolo,
    extraer_rejillas_yolo,
)
from models import CLASS_NAMES, YOLO_DEVICE, model, seg_model
from planogram_utils import (
    cargar_planograma,
    carpeta_referencias,
    crear_mapa_planograma,
    eliminar_planograma,
    evaluar_planograma,
    guardar_planograma,
    inferir_grid_de_planograma,
    renderizar_mapa_referencia_bgr,
    seleccionar_planograma_mas_parecido,
    sincronizar_carpeta_referencias,
)
from rules import resolver_capacidad_sku, resolver_paso_profundidad
from schematic_planogram import extraer_planograma_esquematico
from video_utils import procesar_video_con_modelos

logger = logging.getLogger("freezer_audit")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

app = FastAPI(title="Smart Freezer Audit API - Profundidad Métrica (cm)")

BUILD = "v8-planogram-family-auto-template"
DET_CONF_THRESH = 0.40
SEG_CONF_THRESH = 0.10
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
VIDEO_EXTS = (".mp4", ".avi", ".mov", ".webm", ".mkv")

CARPETA_PROYECTO = Path(__file__).resolve().parent
INDEX_HTML = CARPETA_PROYECTO / "index.html"
if not INDEX_HTML.exists() and (CARPETA_PROYECTO.parent / "index.html").exists():
    INDEX_HTML = CARPETA_PROYECTO.parent / "index.html"

CARPETA_VIDEOS = CARPETA_PROYECTO / "static" / "videos"
CARPETA_VIDEOS.mkdir(parents=True, exist_ok=True)

CARPETA_PLANOGRAMAS = CARPETA_PROYECTO / "static" / "planograms"
CARPETA_PLANOGRAMAS.mkdir(parents=True, exist_ok=True)
CARPETA_REFERENCIAS = carpeta_referencias(CARPETA_PLANOGRAMAS)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _cargar_pil_rgb(file_bytes: bytes) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(io.BytesIO(file_bytes))).convert("RGB")


def _evaluar_planograma_automatico(
    pil_img: Image.Image,
    productos: list,
    rejillas: list,
    ancho: int,
    alto: int,
    numero_serie: str,
) -> Dict | None:
    """Sincroniza plantillas de referencia, elige la más parecida por rejillas y evalúa cumplimiento."""
    plantillas = sincronizar_carpeta_referencias(CARPETA_PLANOGRAMAS, extraer_planograma_esquematico)
    if not plantillas:
        return None

    planograma_ref, match_info = seleccionar_planograma_mas_parecido(
        plantillas=plantillas,
        rejillas=rejillas,
        productos=productos,
        ancho=ancho,
        alto=alto,
        numero_serie_preferida=numero_serie,
    )
    if planograma_ref is None or not planograma_ref.get("zonas"):
        return None

    orig_bgr = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
    res_plano, vis_fam_bgr = evaluar_planograma(
        img_bgr=orig_bgr,
        productos=productos,
        rejillas=rejillas,
        planograma=planograma_ref,
        match_info=match_info,
    )
    res_plano["imagen_familia_base64"] = encode_bgr_jpeg_b64(vis_fam_bgr)

    archivo_ref = planograma_ref.get("archivo_referencia")
    if archivo_ref:
        res_plano["archivo_referencia"] = archivo_ref
        ref_path = CARPETA_REFERENCIAS / Path(archivo_ref).name
        if ref_path.is_file():
            try:
                ref_data = np.fromfile(str(ref_path), dtype=np.uint8)
                ref_img_bgr = cv2.imdecode(ref_data, cv2.IMREAD_COLOR)
                if ref_img_bgr is not None:
                    res_plano["imagen_referencia_base64"] = encode_bgr_jpeg_b64(ref_img_bgr)
            except Exception as err:
                logger.warning("No se pudo cargar imagen de referencia %s: %s", ref_path.name, err)

    return res_plano


def _procesar_imagen_con_modelos(file_bytes: bytes, numero_serie: str) -> Dict:
    pil_img = _cargar_pil_rgb(file_bytes)
    ancho, alto = pil_img.size

    # 1. Detección de productos (OBB) y 2. Segmentación de rejillas
    with torch.inference_mode():
        resultado = model(pil_img, conf=DET_CONF_THRESH, device=YOLO_DEVICE, verbose=False)[0]
        resultado_seg = seg_model(
            pil_img,
            conf=SEG_CONF_THRESH,
            device=YOLO_DEVICE,
            retina_masks=True,
            verbose=False,
        )[0]

    productos = extraer_productos_yolo(resultado, model, CLASS_NAMES, id_prefix="det")
    rejillas = extraer_rejillas_yolo(
        resultado_seg, seg_model, REJILLA_KEYWORDS, ancho, alto, id_prefix="seg", incluir_mascaras=True
    )
    logger.info("[%s] productos=%d rejillas=%d", BUILD, len(productos), len(rejillas))

    # 3 & 4. Polígonos de rejilla + mapas de profundidad en lote + calibración de plano 3D
    pil_img_poligonos, poligonos_rejilla = construir_imagen_poligonos_rejillas(pil_img, rejillas)
    depth_cm, depth_plano_raw = calcular_mapas_profundidad_cm_lote([pil_img, pil_img_poligonos])
    depth_plano_cm = calibrar_mapa_profundidad_plano(
        depth_plano_raw=depth_plano_raw,
        depth_cm_orig=depth_cm,
        rejillas=rejillas,
        poligonos=poligonos_rejilla,
    )

    # 5 & 6. Índice espacial k-NN + estimación de stock
    knn_data = extraer_coordenadas_rejillas(rejillas, ancho, alto)
    detalle_detecciones, resumen_por_sku = estimar_inventario_productos(
        productos=productos,
        depth_cm=depth_cm,
        depth_plano_cm=depth_plano_cm,
        knn_data=knn_data,
        resolver_capacidad=lambda sku: resolver_capacidad_sku(sku, numero_serie=numero_serie),
        resolver_paso=lambda sku: resolver_paso_profundidad(sku, numero_serie=numero_serie),
    )

    # Visualizaciones (escala compartida entre mapa de SKUs y plano de rejilla)
    imagen_base64 = encode_bgr_jpeg_b64(resultado.plot(boxes=True, masks=False))
    imagen_seg_base64 = encode_bgr_jpeg_b64(
        resultado_seg.plot(boxes=False, masks=True, labels=False, probs=False)
    )
    vis_min = float(min(depth_cm.min(), depth_plano_cm.min()))
    vis_max = float(max(depth_cm.max(), depth_plano_cm.max()))
    imagen_depth_base64 = encode_bgr_jpeg_b64(depth_to_inferno_bgr(depth_cm, vis_min, vis_max))
    imagen_plano_base64 = encode_bgr_jpeg_b64(depth_to_inferno_bgr(depth_plano_cm, vis_min, vis_max))
    poligonos_bgr = cv2.cvtColor(np.asarray(pil_img_poligonos), cv2.COLOR_RGB2BGR)
    imagen_poligonos_base64 = encode_bgr_jpeg_b64(poligonos_bgr)

    # 7. Evaluación de Planograma por Familia / Categoría
    planograma_resultado = _evaluar_planograma_automatico(
        pil_img=pil_img,
        productos=productos,
        rejillas=rejillas,
        ancho=ancho,
        alto=alto,
        numero_serie=numero_serie,
    )

    return {
        "status": "success",
        "tipo": "image",
        "build": BUILD,
        "imagen_base64": imagen_base64,
        "imagen_seg_base64": imagen_seg_base64,
        "imagen_depth_base64": imagen_depth_base64,
        "imagen_plano_base64": imagen_plano_base64,
        "imagen_poligonos_base64": imagen_poligonos_base64,
        "detecciones": list(resumen_por_sku.values()),
        "detalle_detecciones": detalle_detecciones,
        "total_skus_detectados": len(productos),
        "total_rejillas_detectadas": len(rejillas),
        "planograma": planograma_resultado,
    }


def _crear_planograma_desde_imagen(
    file_bytes: bytes,
    numero_serie: str,
    modo_extraccion: str = "esquematico",
    filename: str = "referencia.png",
) -> Dict:
    pil_img = _cargar_pil_rgb(file_bytes)
    ancho, alto = pil_img.size
    orig_bgr = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)

    ext = Path(filename or "referencia.png").suffix.lower()
    if ext not in IMAGE_EXTS:
        ext = ".png"
    serie_limpia = (numero_serie or "DEFAULT").strip() or "DEFAULT"
    ref_img_path = CARPETA_REFERENCIAS / f"{serie_limpia}{ext}"
    ref_img_path.write_bytes(file_bytes)

    if modo_extraccion == "esquematico":
        planograma = extraer_planograma_esquematico(orig_bgr, numero_serie=serie_limpia)
        planograma["archivo_referencia"] = ref_img_path.name
        planograma["origen"] = "upload"
        guardar_planograma(CARPETA_PLANOGRAMAS, planograma)
        mapa_bgr = renderizar_mapa_referencia_bgr(orig_bgr, planograma)
        return {
            "status": "success",
            "planograma": planograma,
            "imagen_mapa_base64": encode_bgr_jpeg_b64(mapa_bgr),
        }

    with torch.inference_mode():
        resultado = model(
            pil_img, conf=DET_CONF_THRESH, iou=0.45, agnostic_nms=True, device=YOLO_DEVICE, verbose=False
        )[0]
        resultado_seg = seg_model(
            pil_img, conf=SEG_CONF_THRESH, device=YOLO_DEVICE, retina_masks=False, verbose=False
        )[0]

    productos = extraer_productos_yolo(resultado, model, CLASS_NAMES, id_prefix="ref")
    rejillas = extraer_rejillas_yolo(
        resultado_seg, seg_model, REJILLA_KEYWORDS, ancho, alto, id_prefix="ref_seg", incluir_mascaras=False
    )
    if not productos:
        raise ValueError("No se detectaron productos en la imagen de referencia para construir el mapa.")

    planograma = crear_mapa_planograma(
        productos=productos,
        rejillas=rejillas,
        ancho=ancho,
        alto=alto,
        numero_serie=serie_limpia,
    )
    planograma["archivo_referencia"] = ref_img_path.name
    planograma["origen"] = "upload"
    guardar_planograma(CARPETA_PLANOGRAMAS, planograma)

    mapa_bgr = renderizar_mapa_referencia_bgr(orig_bgr, planograma)
    return {
        "status": "success",
        "planograma": planograma,
        "imagen_mapa_base64": encode_bgr_jpeg_b64(mapa_bgr),
    }


@app.get("/", include_in_schema=False)
@app.get("", include_in_schema=False)
@app.get("/index.html", include_in_schema=False)
async def frontend():
    if not INDEX_HTML.exists():
        raise HTTPException(status_code=404, detail=f"No se encontró index.html en {INDEX_HTML}")
    return FileResponse(INDEX_HTML, media_type="text/html")


@app.get("/health", include_in_schema=False)
async def health():
    return {"status": "ok"}


@app.get("/planograms")
async def list_planograms():
    plantillas = await run_in_threadpool(
        sincronizar_carpeta_referencias,
        CARPETA_PLANOGRAMAS,
        extraer_planograma_esquematico,
    )
    resumen = [
        {
            "numero_serie": p.get("numero_serie", "DEFAULT"),
            "archivo_referencia": p.get("archivo_referencia"),
            "modo_extraccion": p.get("modo_extraccion", "esquematico"),
            "grid": inferir_grid_de_planograma(p),
            "total_zonas": p.get("total_zonas", len(p.get("zonas", []))),
            "familias": p.get("familias", {}),
            "tiene_familias": p.get("tiene_familias", True),
        }
        for p in plantillas
    ]
    return {
        "carpeta_referencias": str(CARPETA_REFERENCIAS),
        "total": len(resumen),
        "plantillas": resumen,
    }


@app.get("/planogram/{numero_serie}")
async def get_planogram(numero_serie: str):
    planograma = cargar_planograma(CARPETA_PLANOGRAMAS, numero_serie)
    return {"exists": planograma is not None, "planograma": planograma}


@app.delete("/planogram/{numero_serie}")
async def delete_planogram(numero_serie: str):
    return {"status": "ok", "deleted": eliminar_planograma(CARPETA_PLANOGRAMAS, numero_serie)}


@app.post("/planogram/reference")
@app.post("/planogram/reference/")
async def upload_planogram_reference(
    file: UploadFile = File(...),
    numero_serie: str = Form("DEFAULT"),
    modo_extraccion: str = Form("esquematico"),
):
    content_type = file.content_type or ""
    filename = (file.filename or "").lower()
    if not (content_type.startswith("image/") or filename.endswith(IMAGE_EXTS)):
        raise HTTPException(status_code=400, detail="La imagen de referencia debe ser un archivo de imagen válido.")
    try:
        file_bytes = await file.read()
        return await run_in_threadpool(
            _crear_planograma_desde_imagen,
            file_bytes,
            numero_serie,
            modo_extraccion,
            file.filename or "referencia.png",
        )
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err)) from err
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Error al generar mapa de planograma: {error}") from error


@app.get("/videos/{video_filename}")
async def get_video(video_filename: str):
    safe_name = Path(video_filename).name
    video_path = CARPETA_VIDEOS / safe_name
    if not video_path.is_file():
        raise HTTPException(status_code=404, detail="Video no encontrado")
    return FileResponse(video_path, media_type="video/mp4")


@app.post("/predict")
@app.post("/predict/")
@app.post("/{full_path:path}/predict")
@app.post("/{full_path:path}/predict/")
async def predict(
    file: UploadFile = File(...),
    numero_serie: str = Form("DEFAULT"),
):
    content_type = file.content_type or ""
    filename = (file.filename or "").lower()
    es_video = content_type.startswith("video/") or filename.endswith(VIDEO_EXTS)
    es_imagen = content_type.startswith("image/") or filename.endswith(IMAGE_EXTS)

    if not (es_video or es_imagen):
        raise HTTPException(status_code=400, detail="El archivo debe ser una imagen o video válido.")

    try:
        file_bytes = await file.read()

        if es_video:
            limite_frames = 50 if YOLO_DEVICE == 0 else 25
            resultado_video = await run_in_threadpool(
                procesar_video_con_modelos,
                video_bytes=file_bytes,
                model=model,
                seg_model=seg_model,
                depth_calc_func=calcular_mapa_profundidad_cm,
                class_names=CLASS_NAMES,
                rejilla_keywords=REJILLA_KEYWORDS,
                resolver_capacidad_sku=lambda sku: resolver_capacidad_sku(sku, numero_serie=numero_serie),
                resolver_paso_profundidad=lambda sku: resolver_paso_profundidad(sku, numero_serie=numero_serie),
                extraer_profundidad_bbox=extraer_profundidad_bbox,
                extraer_coordenadas_rejillas=extraer_coordenadas_rejillas,
                obtener_profundidad_rejilla_knn_pura=obtener_profundidad_rejilla_knn_pura,
                output_dir=CARPETA_VIDEOS,
                device=YOLO_DEVICE,
                max_frames=limite_frames,
            )
            resultado_video["build"] = BUILD
            return resultado_video

        return await run_in_threadpool(_procesar_imagen_con_modelos, file_bytes, numero_serie)

    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Error en procesamiento de auditoría: {error}") from error


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
