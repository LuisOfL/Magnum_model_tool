"""
Procesamiento de videos frame por frame para auditoría de congeladores.
Reutiliza los helpers de inference_utils.py para mantener exactamente la misma
lógica de detección, segmentación, profundidad y estimación de stock que imágenes.
"""

import base64
import os
import tempfile
import uuid
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

from depth_utils import (
    calcular_mapa_profundidad_cm,
    calcular_mapas_profundidad_cm_lote,
    calibrar_mapa_profundidad_plano,
    construir_imagen_poligonos_rejillas,
)
from inference_utils import (
    depth_to_inferno_bgr,
    encode_bgr_jpeg_b64,
    estimar_inventario_productos,
    extraer_productos_yolo,
    extraer_rejillas_yolo,
)

DET_CONF_THRESH = 0.40
SEG_CONF_THRESH = 0.10


def procesar_video_con_modelos(
    video_bytes: bytes,
    model,
    seg_model,
    depth_calc_func,
    class_names: Dict[int, str],
    rejilla_keywords: Tuple[str, ...],
    resolver_capacidad_sku,
    resolver_paso_profundidad,
    extraer_profundidad_bbox,
    extraer_coordenadas_rejillas,
    obtener_profundidad_rejilla_knn_pura,
    output_dir: Path,
    device=0,
    target_fps: float = 10.0,
    max_frames: int = 35,
) -> Dict:
    """
    Procesa un video generando las 3 salidas anotadas (detección, segmentación y
    mapa de profundidad), consolida el stock máximo estimado por SKU y devuelve
    el desglose del frame más representativo.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    session_id = uuid.uuid4().hex[:10]

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_in:
        temp_in.write(video_bytes)
        input_video_path = temp_in.name

    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        try:
            os.remove(input_video_path)
        except OSError:
            pass
        raise ValueError("No se pudo abrir el archivo de video para lectura.")

    orig_fps = cap.get(cv2.CAP_PROP_FPS)
    if orig_fps <= 0 or np.isnan(orig_fps):
        orig_fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames > max_frames:
        step = max(1, int(round(total_frames / max_frames)))
    elif orig_fps > target_fps:
        step = max(1, int(round(orig_fps / target_fps)))
    else:
        step = 1

    out_fps = max(5.0, round(orig_fps / step, 1))

    det_filename = f"video_det_{session_id}.mp4"
    seg_filename = f"video_seg_{session_id}.mp4"
    depth_filename = f"video_depth_{session_id}.mp4"

    det_path = output_dir / det_filename
    seg_path = output_dir / seg_filename
    depth_path = output_dir / depth_filename

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer_det = cv2.VideoWriter(str(det_path), fourcc, out_fps, (width, height))
    writer_seg = cv2.VideoWriter(str(seg_path), fourcc, out_fps, (width, height))
    writer_depth = cv2.VideoWriter(str(depth_path), fourcc, out_fps, (width, height))

    best_frame_details = []
    best_frame_score = -1.0
    best_frame_det_bgr = None
    best_frame_seg_bgr = None
    best_frame_depth_bgr = None
    best_frame_plano_bgr = None

    sku_max_visibles: Dict[str, int] = {}
    sku_best_estimados: Dict[str, int] = {}
    frame_counter = 0
    processed_count = 0
    use_batched_depth = depth_calc_func is calcular_mapa_profundidad_cm

    try:
        while True:
            if not cap.grab():
                break

            if frame_counter % step != 0:
                frame_counter += 1
                continue
            frame_counter += 1

            ret, frame = cap.retrieve()
            if not ret:
                break
            processed_count += 1

            pil_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            with torch.inference_mode():
                resultado_det = model(pil_frame, conf=DET_CONF_THRESH, device=device, verbose=False)[0]
                resultado_seg = seg_model(
                    pil_frame, conf=SEG_CONF_THRESH, device=device, retina_masks=True, verbose=False
                )[0]

            frame_det_bgr = resultado_det.plot(boxes=True, masks=False)
            writer_det.write(frame_det_bgr)

            frame_seg_bgr = resultado_seg.plot(boxes=False, masks=True, labels=False, probs=False)
            writer_seg.write(frame_seg_bgr)

            productos_frame = extraer_productos_yolo(
                resultado_det, model, class_names, id_prefix=f"f{processed_count}_det"
            )
            rejillas_frame = extraer_rejillas_yolo(
                resultado_seg, seg_model, rejilla_keywords, width, height, id_prefix=f"f{processed_count}_seg"
            )

            pil_frame_poligonos, poligonos_frame = construir_imagen_poligonos_rejillas(pil_frame, rejillas_frame)
            if use_batched_depth:
                depth_cm, depth_plano_raw = calcular_mapas_profundidad_cm_lote([pil_frame, pil_frame_poligonos])
            else:
                depth_cm = depth_calc_func(pil_frame)
                depth_plano_raw = depth_calc_func(pil_frame_poligonos)

            frame_depth_bgr = depth_to_inferno_bgr(depth_cm)
            writer_depth.write(frame_depth_bgr)

            depth_plano_cm = calibrar_mapa_profundidad_plano(
                depth_plano_raw=depth_plano_raw,
                depth_cm_orig=depth_cm,
                rejillas=rejillas_frame,
                poligonos=poligonos_frame,
            )

            knn_data = extraer_coordenadas_rejillas(rejillas_frame, width, height)
            detalles_frame, resumen_frame = estimar_inventario_productos(
                productos=productos_frame,
                depth_cm=depth_cm,
                depth_plano_cm=depth_plano_cm,
                knn_data=knn_data,
                resolver_capacidad=resolver_capacidad_sku,
                resolver_paso=resolver_paso_profundidad,
            )

            for sku, info in resumen_frame.items():
                if info["visibles"] > sku_max_visibles.get(sku, 0):
                    sku_max_visibles[sku] = info["visibles"]
                if info["stock_estimado"] > sku_best_estimados.get(sku, 0):
                    sku_best_estimados[sku] = info["stock_estimado"]

            score_frame = len(productos_frame) * 10.0 + sum(p["confianza"] for p in productos_frame)
            if score_frame > best_frame_score:
                best_frame_score = score_frame
                best_frame_details = detalles_frame
                best_frame_det_bgr = frame_det_bgr
                best_frame_seg_bgr = frame_seg_bgr
                vis_min = float(min(depth_cm.min(), depth_plano_cm.min()))
                vis_max = float(max(depth_cm.max(), depth_plano_cm.max()))
                best_frame_depth_bgr = depth_to_inferno_bgr(depth_cm, vis_min, vis_max)
                best_frame_plano_bgr = depth_to_inferno_bgr(depth_plano_cm, vis_min, vis_max)

    finally:
        cap.release()
        writer_det.release()
        writer_seg.release()
        writer_depth.release()
        try:
            os.remove(input_video_path)
        except OSError:
            pass

    video_det_b64 = base64.b64encode(det_path.read_bytes()).decode("ascii")
    video_seg_b64 = base64.b64encode(seg_path.read_bytes()).decode("ascii")
    video_depth_b64 = base64.b64encode(depth_path.read_bytes()).decode("ascii")

    resumen_skus = [
        {
            "etiqueta": sku,
            "visibles": visibles,
            "stock_estimado": sku_best_estimados.get(sku, visibles),
        }
        for sku, visibles in sku_max_visibles.items()
    ]

    return {
        "status": "success",
        "tipo": "video",
        "video_det_url": f"/videos/{det_filename}",
        "video_seg_url": f"/videos/{seg_filename}",
        "video_depth_url": f"/videos/{depth_filename}",
        "video_det_base64": video_det_b64,
        "video_seg_base64": video_seg_b64,
        "video_depth_base64": video_depth_b64,
        "imagen_base64": encode_bgr_jpeg_b64(best_frame_det_bgr) if best_frame_det_bgr is not None else "",
        "imagen_seg_base64": encode_bgr_jpeg_b64(best_frame_seg_bgr) if best_frame_seg_bgr is not None else "",
        "imagen_depth_base64": encode_bgr_jpeg_b64(best_frame_depth_bgr) if best_frame_depth_bgr is not None else "",
        "imagen_plano_base64": encode_bgr_jpeg_b64(best_frame_plano_bgr) if best_frame_plano_bgr is not None else "",
        "detecciones": resumen_skus,
        "detalle_detecciones": best_frame_details,
        "total_skus_detectados": sum(sku_max_visibles.values()),
        "total_frames_procesados": processed_count,
    }
