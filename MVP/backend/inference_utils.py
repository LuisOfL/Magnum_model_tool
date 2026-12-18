"""
Utilidades compartidas de inferencia, visualización y estimación de inventario.
Centraliza la extracción de detecciones YOLO, el cálculo de stock basado en profundidad
y la codificación de imágenes para evitar duplicación entre main.py y video_utils.py.
"""

import base64
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from depth_utils import (
    extraer_profundidad_bbox,
    obtener_profundidad_rejilla_knn_pura,
)
from planogram_utils import resolver_conjunto_planograma

JPEG_QUALITY = 90
_JPEG_PARAMS = [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]


def encode_bgr_jpeg_b64(img_bgr: np.ndarray) -> str:
    """Codifica una imagen BGR de OpenCV a JPEG en base64 ASCII."""
    ok, buf = cv2.imencode(".jpg", img_bgr, _JPEG_PARAMS)
    if not ok:
        raise RuntimeError("No se pudo codificar la imagen a JPEG")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def depth_to_inferno_bgr(
    depth_map: np.ndarray,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> np.ndarray:
    """Convierte un mapa de profundidad (cm) a mapa de calor BGR (paleta INFERNO invertida)."""
    if vmin is not None and vmax is not None and (vmax - vmin) > 1e-6:
        norm = np.clip((depth_map - vmin) * (255.0 / (vmax - vmin)), 0.0, 255.0).astype(np.uint8)
        cv2.bitwise_not(norm, dst=norm)
        return cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
    depth_vis = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    cv2.bitwise_not(depth_vis, dst=depth_vis)
    return cv2.applyColorMap(depth_vis, cv2.COLORMAP_INFERNO)


def extraer_productos_yolo(
    resultado,
    model,
    class_names: Dict[int, str],
    id_prefix: str = "det",
) -> List[Dict]:
    """Extrae cajas de productos (OBB o HBB) de un resultado de Ultralytics YOLO."""
    cajas_det = resultado.obb if getattr(resultado, "obb", None) is not None else resultado.boxes
    if cajas_det is None or len(cajas_det) == 0:
        return []

    ids_cls = cajas_det.cls.cpu().numpy().astype(int)
    confs = cajas_det.conf.cpu().numpy()
    xyxys = cajas_det.xyxy.cpu().numpy()

    productos: List[Dict] = []
    for idx in range(len(ids_cls)):
        clase_id = int(ids_cls[idx])
        nombre = class_names.get(clase_id, model.names.get(clase_id, f"Clase_{clase_id}"))
        familia, subfamilia = resolver_conjunto_planograma(nombre)
        x1, y1, x2, y2 = (
            float(xyxys[idx, 0]),
            float(xyxys[idx, 1]),
            float(xyxys[idx, 2]),
            float(xyxys[idx, 3]),
        )
        productos.append({
            "id_deteccion": f"{id_prefix}_{idx + 1}",
            "nombre": nombre,
            "familia": familia,
            "subfamilia": subfamilia,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "x_centro": (x1 + x2) * 0.5,
            "y_centro": (y1 + y2) * 0.5,
            "confianza": float(confs[idx]),
        })
    return productos


def extraer_rejillas_yolo(
    resultado_seg,
    seg_model,
    rejilla_keywords: Tuple[str, ...],
    ancho: int,
    alto: int,
    id_prefix: str = "seg",
    incluir_mascaras: bool = True,
) -> List[Dict]:
    """Extrae segmentos y máscaras de rejillas de un resultado de YOLO-Seg."""
    if resultado_seg.boxes is None or len(resultado_seg.boxes) == 0:
        return []

    seg_cls = resultado_seg.boxes.cls.cpu().numpy().astype(int)
    seg_confs = resultado_seg.boxes.conf.cpu().numpy()
    seg_xyxys = resultado_seg.boxes.xyxy.cpu().numpy()
    masks = (
        resultado_seg.masks.data.cpu().numpy()
        if (incluir_mascaras and resultado_seg.masks is not None)
        else None
    )
    unica_clase_seg = len(seg_model.names) == 1

    rejillas: List[Dict] = []
    for idx in range(len(seg_cls)):
        clase_id = int(seg_cls[idx])
        nombre = seg_model.names.get(clase_id, f"Clase_{clase_id}")
        if not (unica_clase_seg or any(k in nombre.lower() for k in rejilla_keywords)):
            continue

        x1, y1, x2, y2 = (
            float(seg_xyxys[idx, 0]),
            float(seg_xyxys[idx, 1]),
            float(seg_xyxys[idx, 2]),
            float(seg_xyxys[idx, 3]),
        )
        mask = masks[idx] if (masks is not None and idx < len(masks)) else None
        if mask is not None and mask.shape != (alto, ancho):
            mask = cv2.resize(mask, (ancho, alto), interpolation=cv2.INTER_NEAREST)

        item = {
            "id_deteccion": f"{id_prefix}_{idx + 1}",
            "nombre": nombre,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "x_centro": (x1 + x2) * 0.5,
            "y_centro": (y1 + y2) * 0.5,
            "confianza": float(seg_confs[idx]),
        }
        if incluir_mascaras:
            item["mask"] = mask
        rejillas.append(item)
    return rejillas


def estimar_inventario_productos(
    productos: List[Dict],
    depth_cm: np.ndarray,
    depth_plano_cm: np.ndarray,
    knn_data,
    resolver_capacidad: Callable[[str], int],
    resolver_paso: Callable[[str], float],
    k: int = 3,
) -> Tuple[List[Dict], Dict[str, Dict]]:
    """
    Calcula faltantes e inventario estimado por cada detección comparando la profundidad
    del SKU (depth_cm) contra la referencia k-NN del plano calibrado de rejillas (depth_plano_cm).
    """
    detalle_detecciones: List[Dict] = []
    resumen_por_sku: Dict[str, Dict] = {}

    for prod in productos:
        nombre_sku = prod["nombre"]
        fam_prod, sub_prod = resolver_conjunto_planograma(nombre_sku)
        familia = prod.get("familia") or fam_prod
        subfamilia = prod.get("subfamilia") if prod.get("subfamilia") is not None else sub_prod
        capacidad_max = resolver_capacidad(nombre_sku)
        paso_profundidad_cm = resolver_paso(nombre_sku)

        profundidad_sku = extraer_profundidad_bbox(depth_cm, prod)
        profundidad_rejilla = obtener_profundidad_rejilla_knn_pura(
            depth_cm=depth_plano_cm,
            producto=prod,
            knn_data=knn_data,
            k=k,
        )

        if profundidad_sku is None or profundidad_rejilla is None:
            faltantes = 0
            inventario_estimado = 1
            diferencia_cm = 0.0
            estado = "sin_profundidad"
            profundidad_texto = "N/A"
        else:
            diferencia_cm = max(0.0, profundidad_sku - profundidad_rejilla)
            faltantes = int(round(diferencia_cm / max(paso_profundidad_cm, 1e-6)))
            faltantes = int(np.clip(faltantes, 0, capacidad_max - 1))
            inventario_estimado = int(np.clip(capacidad_max - faltantes, 1, capacidad_max))
            estado = "estimado_exitoso"
            profundidad_texto = f"{round(profundidad_sku, 1)}cm / {round(profundidad_rejilla, 1)}cm"

        detalle_detecciones.append({
            "id_deteccion": prod["id_deteccion"],
            "sku": nombre_sku,
            "familia": familia,
            "subfamilia": subfamilia,
            "confianza": round(prod["confianza"], 3),
            "profundidad_sku": round(profundidad_sku, 2) if profundidad_sku is not None else None,
            "profundidad_rejilla": round(profundidad_rejilla, 2) if profundidad_rejilla is not None else None,
            "profundidad_texto": profundidad_texto,
            "diferencia_cm": round(diferencia_cm, 2) if diferencia_cm else None,
            "capacidad_maxima": capacidad_max,
            "faltantes_calculados": faltantes,
            "inventario_estimado": inventario_estimado,
            "estado": estado,
        })

        sku_entry = resumen_por_sku.get(nombre_sku)
        if sku_entry is None:
            resumen_por_sku[nombre_sku] = {
                "etiqueta": nombre_sku,
                "familia": familia,
                "subfamilia": subfamilia,
                "visibles": 1,
                "stock_estimado": inventario_estimado,
            }
        else:
            sku_entry["visibles"] += 1
            sku_entry["stock_estimado"] += inventario_estimado

    return detalle_detecciones, resumen_por_sku
