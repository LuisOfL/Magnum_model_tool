from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.spatial import cKDTree
import cv2
from models import depth_model, depth_processor, DEPTH_DEVICE, USE_CUDA

_HAS_GUIDED_FILTER = hasattr(cv2, "ximgproc")
_KERNEL_5X5 = np.ones((5, 5), np.uint8)
_KERNEL_15X15 = np.ones((15, 15), np.uint8)
_EMPTY_INT = np.empty(0, dtype=np.intp)


def _postprocesar_profundidad_cm(predicted: torch.Tensor, pil_img: Image.Image) -> np.ndarray:
    if predicted.ndim == 2:
        predicted = predicted.unsqueeze(0).unsqueeze(0)
    elif predicted.ndim == 3:
        predicted = predicted.unsqueeze(1)

    predicted = F.interpolate(
        predicted.float(),
        size=(pil_img.height, pil_img.width),
        mode="bicubic",
        align_corners=False,
    )[0, 0]

    depth_tensor = predicted.detach().cpu().numpy().astype(np.float32, copy=False)

    # Normalizar la profundidad nativa de Depth Anything V2 a [0, 1]
    d_min = float(depth_tensor.min())
    d_max = float(depth_tensor.max())
    d_span = d_max - d_min
    if d_span > 1e-6:
        inv_span = np.float32(1.0 / d_span)
        depth_norm = (depth_tensor - np.float32(d_min)) * inv_span

        if _HAS_GUIDED_FILTER:
            gray_guide = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2GRAY).astype(np.float32) * np.float32(1.0 / 255.0)
            depth_guiado = cv2.ximgproc.guidedFilter(
                guide=gray_guide,
                src=depth_norm,
                radius=4,    # Reducido de 8 a 4 para detectar barrotes más finos
                eps=1e-4     # Reducido de 1e-3 a 1e-4 para forzar los bordes
            )
        else:
            d_uint8 = (depth_norm * np.float32(255.0)).astype(np.uint8)
            depth_guiado = cv2.bilateralFilter(d_uint8, d=5, sigmaColor=50, sigmaSpace=50).astype(np.float32) * np.float32(1.0 / 255.0)

        depth_tensor = depth_guiado * np.float32(d_span) + np.float32(d_min)

    # Mapeo métrico físico final basado enteramente en la salida guiada del modelo
    v_min, v_max = np.percentile(depth_tensor, (2, 98))
    v_span = v_max - v_min
    if v_span > 1e-6:
        depth_normalizada = (depth_tensor - np.float32(v_min)) * np.float32(1.0 / v_span)
        depth_cm = (np.float32(1.0) - depth_normalizada) * np.float32(25.0) + np.float32(5.0)
    else:
        depth_cm = np.full_like(depth_tensor, 15.0, dtype=np.float32)

    return depth_cm


def calcular_mapas_profundidad_cm_lote(pil_imgs: List[Image.Image]) -> List[np.ndarray]:
    if not pil_imgs:
        return []

    with torch.inference_mode():
        inputs = depth_processor(images=pil_imgs, return_tensors="pt")
        inputs = {k: v.to(DEPTH_DEVICE, non_blocking=USE_CUDA) for k, v in inputs.items()}
        if USE_CUDA:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                predicted_batch = depth_model(**inputs).predicted_depth
        else:
            predicted_batch = depth_model(**inputs).predicted_depth

    return [
        _postprocesar_profundidad_cm(predicted_batch[i], pil_imgs[i])
        for i in range(len(pil_imgs))
    ]


def calcular_mapa_profundidad_cm(pil_img: Image.Image) -> np.ndarray:
    return calcular_mapas_profundidad_cm_lote([pil_img])[0]


def _obtener_coords_mascara(r: Dict, alto: int, ancho: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extrae y cachea (xs, ys) de la máscara de una rejilla escaneando únicamente
    su bounding box (con margen de seguridad) en lugar de toda la imagen.
    """
    xs = r.get("_xs")
    ys = r.get("_ys")
    if xs is not None and ys is not None:
        return xs, ys

    mask = r.get("mask")
    if mask is None:
        r["_xs"] = _EMPTY_INT
        r["_ys"] = _EMPTY_INT
        return _EMPTY_INT, _EMPTY_INT

    # Recortar al bbox de la rejilla (+2px de margen) para evitar escanear millones de ceros
    if "x1" in r and "x2" in r and "y1" in r and "y2" in r:
        ix1 = max(0, int(r["x1"]) - 2)
        iy1 = max(0, int(r["y1"]) - 2)
        ix2 = min(ancho, int(np.ceil(r["x2"])) + 2)
        iy2 = min(alto, int(np.ceil(r["y2"])) + 2)
        if ix2 > ix1 and iy2 > iy1:
            sub_ys, sub_xs = np.nonzero(mask[iy1:iy2, ix1:ix2] > 0)
            xs = sub_xs + ix1
            ys = sub_ys + iy1
        else:
            xs, ys = _EMPTY_INT, _EMPTY_INT
    else:
        ys, xs = np.nonzero(mask > 0)

    r["_xs"] = xs
    r["_ys"] = ys
    return xs, ys


def extraer_profundidad_bbox(depth_cm: np.ndarray, item: Dict, factor_recorte: float = 0.50) -> Optional[float]:
    if not item:
        return None

    alto, ancho = depth_cm.shape
    cx = (item["x1"] + item["x2"]) * 0.5
    cy_modificado = item["y1"] + (item["y2"] - item["y1"]) * 0.25

    bw = (item["x2"] - item["x1"]) * factor_recorte
    bh = (item["y2"] - item["y1"]) * factor_recorte

    x1 = max(0, int(cx - bw * 0.5))
    y1 = max(0, int(cy_modificado - bh * 0.5))
    x2 = min(ancho, int(cx + bw * 0.5))
    y2 = min(alto, int(cy_modificado + bh * 0.5))

    region = depth_cm[y1:y2, x1:x2]
    validos = region[np.isfinite(region)]

    if validos.size == 0:
        return None

    sin_rejilla = validos[validos > 7.0]
    if sin_rejilla.size > (validos.size * 0.15):
        validos = sin_rejilla

    return float(np.percentile(validos, 90))


def extraer_coordenadas_rejillas(rejillas: List[Dict], ancho: int, alto: int) -> Optional[tuple[cKDTree, np.ndarray]]:
    coords_list = []

    for r in rejillas:
        if r.get("mask") is not None:
            xs, ys = _obtener_coords_mascara(r, alto, ancho)
            if xs.size > 0:
                coords_list.append(np.column_stack((xs, ys)))
        else:
            x1, y1 = max(0, int(r["x1"])), max(0, int(r["y1"]))
            x2, y2 = min(ancho, int(r["x2"])), min(alto, int(r["y2"]))

            grid_y, grid_x = np.mgrid[y1:y2:3, x1:x2:3]
            if grid_y.size > 0:
                coords_list.append(np.column_stack((grid_x.ravel(), grid_y.ravel())))

    if not coords_list:
        return None

    todas_coords = np.vstack(coords_list)
    tree = cKDTree(todas_coords, compact_nodes=False, balanced_tree=False)
    return tree, todas_coords


def construir_imagen_poligonos_rejillas(
    pil_img: Image.Image,
    rejillas: List[Dict],
) -> tuple[Image.Image, List[np.ndarray]]:
    """
    Toma la imagen original y las coordenadas/máscaras detectadas por el segundo modelo
    de YOLO (segmentación de rejillas) y crea una imagen con polígonos sólidos dibujados
    sobre cada canastilla, bien delineados y delimitados por las rejillas detectadas.
    """
    img_rgb = np.asarray(pil_img)
    alto, ancho = img_rgb.shape[:2]

    if not rejillas:
        return Image.fromarray(img_rgb.copy()), []

    vert_segments = []
    horiz_segments = []
    mask_protegida = np.zeros((alto, ancho), dtype=np.uint8)

    y_mid_ref = alto * 0.55

    for r in rejillas:
        x1, y1, x2, y2 = float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])
        bw = x2 - x1
        bh = y2 - y1

        # Solo extraer coordenadas si es un segmento vertical u horizontal candidato
        es_vert = bh > bw * 1.8 and bh > alto * 0.06
        es_horiz = (not es_vert) and (bw > bh * 1.5 and bw > ancho * 0.04)
        if not (es_vert or es_horiz):
            continue

        xs, ys = _obtener_coords_mascara(r, alto, ancho)

        # Segmentos verticales de rejilla (divisores de canastillas)
        if es_vert:
            if xs.size >= 10:
                y_min_v = float(ys.min())
                y_max_v = float(ys.max())
                span_y = y_max_v - y_min_v
                if span_y > alto * 0.08:
                    m, b = np.polyfit(ys.astype(np.float64), xs.astype(np.float64), 1)
                    m = float(np.clip(m, -0.22, 0.22))
                    b = float(np.median(xs - m * ys))
                else:
                    m = 0.0
                    b = float(np.median(xs))
                x_mid = m * y_mid_ref + b
                vert_segments.append({
                    "m": m,
                    "b": b,
                    "x_mid": x_mid,
                    "xs": xs,
                    "ys": ys,
                    "y1": y_min_v,
                    "y2": y_max_v,
                    "span_y": span_y,
                    "x1": x1,
                    "x2": x2,
                    "has_mask": r.get("mask") is not None,
                })
            else:
                x_mid = (x1 + x2) * 0.5
                vert_segments.append({
                    "m": 0.0,
                    "b": x_mid,
                    "x_mid": x_mid,
                    "xs": np.array([x1, x2]),
                    "ys": np.array([y1, y2]),
                    "y1": y1,
                    "y2": y2,
                    "span_y": y2 - y1,
                    "x1": x1,
                    "x2": x2,
                    "has_mask": False,
                })
        # Segmentos horizontales de rejilla (barras transversales)
        else:
            horiz_segments.append({
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "y_centro": (y1 + y2) * 0.5,
                "xs": xs,
                "ys": ys,
                "has_mask": r.get("mask") is not None,
            })

    # Agrupar segmentos verticales pertenecientes al mismo divisor de canastilla
    vert_segments.sort(key=lambda s: s["x_mid"])
    clusters = []
    cluster_dist_thresh = ancho * 0.055

    for seg in vert_segments:
        if not clusters or abs(seg["x_mid"] - np.mean([s["x_mid"] for s in clusters[-1]])) > cluster_dist_thresh:
            clusters.append([seg])
        else:
            clusters[-1].append(seg)

    valid_clusters = [
        c for c in clusters
        if (max(s["y2"] for s in c) - min(s["y1"] for s in c)) > alto * 0.12
        or sum(s["y2"] - s["y1"] for s in c) > alto * 0.10
    ]
    if len(valid_clusters) >= 2:
        clusters = valid_clusters

    divisores = []
    margen_div = max(5.0, ancho * 0.005)

    for c in clusters:
        all_xs = np.concatenate([s["xs"] for s in c if s["xs"].size > 0])
        all_ys = np.concatenate([s["ys"] for s in c if s["ys"].size > 0])
        for s in c:
            if s["has_mask"] and s["xs"].size > 0:
                mask_protegida[s["ys"], s["xs"]] = 1

        long_segs = [s for s in c if s["span_y"] > alto * 0.12]
        if long_segs:
            weights = np.array([s["span_y"] for s in long_segs], dtype=np.float64)
            m = float(np.sum(np.array([s["m"] for s in long_segs]) * weights) / np.sum(weights))
        elif all_xs.size >= 10 and (all_ys.max() - all_ys.min()) > alto * 0.12:
            m, _ = np.polyfit(all_ys.astype(np.float64), all_xs.astype(np.float64), 1)
            m = float(np.clip(m, -0.22, 0.22))
        else:
            m = 0.0

        if all_xs.size >= 10:
            res_all = all_xs - m * all_ys
            b_izq, b, b_der = np.percentile(res_all, (15, 50, 85))
            b = float(b)
            b_izq = float(b_izq) - margen_div
            b_der = float(b_der) + margen_div
        else:
            b = float(np.mean([s["x_mid"] for s in c]))
            b_izq = b - margen_div
            b_der = b + margen_div

        divisores.append({
            "m": m,
            "b": b,
            "m_izq": m,
            "b_izq": b_izq,
            "m_der": m,
            "b_der": b_der,
            "x_mid": m * y_mid_ref + b,
            "y_min": float(min(s["y1"] for s in c)),
            "y_max": float(max(s["y2"] for s in c)),
        })

    # Si las barras horizontales muestran una canastilla en un extremo donde faltó el divisor exterior
    if horiz_segments and divisores:
        min_x_horiz = min(h["x1"] for h in horiz_segments)
        max_x_horiz = max(h["x2"] for h in horiz_segments)
        if divisores[0]["x_mid"] - min_x_horiz > ancho * 0.12:
            m_ext = divisores[0]["m"]
            b_ext = min_x_horiz - m_ext * y_mid_ref
            divisores.insert(0, {
                "m": m_ext, "b": b_ext,
                "m_izq": m_ext, "b_izq": b_ext - margen_div,
                "m_der": m_ext, "b_der": b_ext + margen_div,
                "x_mid": min_x_horiz,
                "y_min": divisores[0]["y_min"],
                "y_max": divisores[0]["y_max"],
            })
        if max_x_horiz - divisores[-1]["x_mid"] > ancho * 0.12:
            m_ext = divisores[-1]["m"]
            b_ext = max_x_horiz - m_ext * y_mid_ref
            divisores.append({
                "m": m_ext, "b": b_ext,
                "m_izq": m_ext, "b_izq": b_ext - margen_div,
                "m_der": m_ext, "b_der": b_ext + margen_div,
                "x_mid": max_x_horiz,
                "y_min": divisores[-1]["y_min"],
                "y_max": divisores[-1]["y_max"],
            })

    # Identificar las barras horizontales superiores que delimitan el inicio de las canastillas
    y_min_divisores = float(np.percentile([d["y_min"] for d in divisores], 25)) if divisores else alto * 0.15
    top_horiz = [
        h for h in horiz_segments
        if h["y_centro"] < alto * 0.28 and h["y_centro"] <= y_min_divisores + alto * 0.10
    ]
    for h in top_horiz:
        if h["has_mask"] and h["xs"].size > 0:
            mask_protegida[h["ys"], h["xs"]] = 1

    if top_horiz:
        min_top_y = min(h["y_centro"] for h in top_horiz)
        top_bars_principales = [h for h in top_horiz if h["y_centro"] <= min_top_y + alto * 0.06]
        y_top_global = float(np.median([h["y2"] for h in top_bars_principales]))
    elif divisores:
        y_top_global = y_min_divisores
    else:
        y_top_global = alto * 0.15

    # Ajustar una línea suave para el borde inferior usando los divisores que llegan hasta abajo
    if divisores:
        y_max_med = float(np.percentile([x["y_max"] for x in divisores], 50))
        divisores_largos_abajo = [d for d in divisores if d["y_max"] >= y_max_med]
    else:
        divisores_largos_abajo = []

    if len(divisores_largos_abajo) >= 2:
        xs_bot = np.array([d["x_mid"] for d in divisores_largos_abajo], dtype=np.float64)
        ys_bot = np.array(
            [float(alto) if d["y_max"] >= alto * 0.96 else d["y_max"] for d in divisores_largos_abajo],
            dtype=np.float64,
        )
        m_bot_global, b_bot_global = np.polyfit(xs_bot, ys_bot, 1)
        m_bot_global = float(np.clip(m_bot_global, -0.08, 0.08))
        b_bot_global = float(np.median(ys_bot - m_bot_global * xs_bot))
    else:
        m_bot_global = 0.0
        b_bot_global = float(alto)

    poligonos = []
    for i in range(len(divisores) - 1):
        d_izq = divisores[i]
        d_der = divisores[i + 1]

        ancho_canastilla = d_der["x_mid"] - d_izq["x_mid"]
        if ancho_canastilla < ancho * 0.12:
            continue

        bars_en_canastilla = [
            h for h in top_horiz
            if h["x2"] > d_izq["x_mid"] + ancho_canastilla * 0.15
            and h["x1"] < d_der["x_mid"] - ancho_canastilla * 0.15
        ]
        if bars_en_canastilla:
            bar_top = min(bars_en_canastilla, key=lambda h: h["y_centro"])
            if bar_top["xs"].size >= 10 and (bar_top["xs"].max() - bar_top["xs"].min()) > ancho * 0.05:
                mt, bt = np.polyfit(bar_top["xs"].astype(np.float64), bar_top["ys"].astype(np.float64), 1)
                mt = float(np.clip(mt, -0.15, 0.15))
                res_t = bar_top["ys"] - (mt * bar_top["xs"] + bt)
                bt_borde = bt + float(np.percentile(res_t, 80)) + 2.0
                x_approx_izq = d_izq["m_der"] * bar_top["y2"] + d_izq["b_der"]
                x_approx_der = d_der["m_izq"] * bar_top["y2"] + d_der["b_izq"]
                y_top_izq = mt * x_approx_izq + bt_borde
                y_top_der = mt * x_approx_der + bt_borde
            else:
                y_top_izq = bar_top["y2"] + 2.0
                y_top_der = bar_top["y2"] + 2.0
        else:
            y_top_izq = y_top_global
            y_top_der = y_top_global

        y_bot_izq = float(np.clip(m_bot_global * d_izq["x_mid"] + b_bot_global, alto * 0.80, alto))
        y_bot_der = float(np.clip(m_bot_global * d_der["x_mid"] + b_bot_global, alto * 0.80, alto))

        x_tl = np.clip(d_izq["m_der"] * y_top_izq + d_izq["b_der"], 0, ancho - 1)
        x_tr = np.clip(d_der["m_izq"] * y_top_der + d_der["b_izq"], 0, ancho - 1)
        x_br = np.clip(d_der["m_izq"] * y_bot_der + d_der["b_izq"], 0, ancho - 1)
        x_bl = np.clip(d_izq["m_der"] * y_bot_izq + d_izq["b_der"], 0, ancho - 1)

        if x_tr - x_tl > 15 and x_br - x_bl > 15:
            pts = np.array([
                [int(round(x_tl)), int(round(y_top_izq))],
                [int(round(x_tr)), int(round(y_top_der))],
                [int(round(x_br)), int(round(y_bot_der))],
                [int(round(x_bl)), int(round(y_bot_izq))],
            ], dtype=np.int32)
            poligonos.append(pts)

    # Respaldo si no se pudieron formar polígonos por falta de detecciones
    if not poligonos and rejillas:
        xs_all = [r["x1"] for r in rejillas] + [r["x2"] for r in rejillas]
        ys_all = [r["y1"] for r in rejillas] + [r["y2"] for r in rejillas]
        x_min_r, x_max_r = int(max(0, min(xs_all))), int(min(ancho - 1, max(xs_all)))
        y_min_r, y_max_r = int(max(0, min(ys_all))), int(min(alto - 1, max(ys_all)))
        if x_max_r - x_min_r > 40 and y_max_r - y_min_r > 40:
            w_col = (x_max_r - x_min_r) // 4
            for i in range(4):
                cx1 = x_min_r + i * w_col + 6
                cx2 = x_min_r + (i + 1) * w_col - 6
                pts = np.array([[cx1, y_min_r], [cx2, y_min_r], [cx2, y_max_r], [cx1, y_max_r]], dtype=np.int32)
                poligonos.append(pts)

    color_poligono = (205, 210, 218)
    img_con_poligonos = img_rgb.copy()
    if poligonos:
        cv2.fillPoly(img_con_poligonos, poligonos, color_poligono)

    # Mantener intactos los barrotes de rejilla detectados por YOLO segmentación que delimitan los polígonos
    if mask_protegida.any():
        mask_dilatada = cv2.dilate(mask_protegida, _KERNEL_5X5, iterations=1) > 0
        img_con_poligonos[mask_dilatada] = img_rgb[mask_dilatada]

    return Image.fromarray(img_con_poligonos), poligonos


def calibrar_mapa_profundidad_plano(
    depth_plano_raw: np.ndarray,
    depth_cm_orig: np.ndarray,
    rejillas: List[Dict],
    poligonos: List[np.ndarray],
) -> np.ndarray:
    """
    Calibra la salida de Depth Anything sobre la imagen con polígonos para que la
    profundidad de cada polígono ('capa invisible' / tapa de canastilla) coincida
    con la profundidad métrica real de las rejillas detectadas en esa canastilla.
    """
    alto, ancho = depth_cm_orig.shape
    depth_calibrado = depth_cm_orig.copy()

    if not poligonos:
        return depth_calibrado

    ys_r_list, xs_r_list = [], []
    for r in rejillas:
        if r.get("mask") is not None:
            xr, yr = _obtener_coords_mascara(r, alto, ancho)
            if xr.size > 0:
                xs_r_list.append(xr)
                ys_r_list.append(yr)

    if xs_r_list:
        all_xr = np.concatenate(xs_r_list)
        all_yr = np.concatenate(ys_r_list)
    else:
        all_xr = _EMPTY_INT
        all_yr = _EMPTY_INT

    pad = 8  # Radio del kernel 15x15 es 7; 8px garantiza exactitud en bordes
    n_tramos = 6

    # Paso 1: Recolectar puntos de control limpios (percentil 15 = parte superior de los barrotes,
    # evitando los píxeles "hundidos" por huecos oscuros) a través de todas las canastillas
    # para ajustar un único plano 3D coplanar z(x, y) = a*x + b*y + c.
    poly_cache = []
    pts_x, pts_y, pts_z = [], [], []

    for pts in poligonos:
        x_min_p = int(pts[:, 0].min())
        x_max_p = int(pts[:, 0].max())
        y_min_p = int(pts[:, 1].min())
        y_max_p = int(pts[:, 1].max())

        rx0 = max(0, x_min_p - pad)
        ry0 = max(0, y_min_p - pad)
        rx1 = min(ancho, x_max_p + pad + 1)
        ry1 = min(alto, y_max_p + pad + 1)
        if rx1 <= rx0 or ry1 <= ry0:
            continue

        pts_local = pts - np.array([[rx0, ry0]], dtype=np.int32)
        mask_poly_local = np.zeros((ry1 - ry0, rx1 - rx0), dtype=np.uint8)
        cv2.fillPoly(mask_poly_local, [pts_local], 255)
        mask_poly_ext_local = cv2.dilate(mask_poly_local, _KERNEL_15X15, iterations=1) > 0

        if all_xr.size > 0:
            in_bbox = (all_xr >= rx0) & (all_xr < rx1) & (all_yr >= ry0) & (all_yr < ry1)
            if in_bbox.any():
                cand_x = all_xr[in_bbox]
                cand_y = all_yr[in_bbox]
                en_canastilla = mask_poly_ext_local[cand_y - ry0, cand_x - rx0]
                xr_c = cand_x[en_canastilla]
                yr_c = cand_y[en_canastilla]
            else:
                xr_c, yr_c = _EMPTY_INT, _EMPTY_INT
        else:
            xr_c, yr_c = _EMPTY_INT, _EMPTY_INT

        poly_cache.append((mask_poly_local, rx0, ry0, xr_c, yr_c))

        if xr_c.size >= 20:
            y_bordes = np.linspace(y_min_p, y_max_p, n_tramos + 1)
            for ti in range(n_tramos):
                en_t = (yr_c >= y_bordes[ti]) & (yr_c <= y_bordes[ti + 1])
                if int(en_t.sum()) >= 5:
                    z_o = depth_cm_orig[yr_c[en_t], xr_c[en_t]]
                    val_o = z_o[np.isfinite(z_o) & (z_o > 7.0)]
                    if val_o.size >= 3:
                        pts_x.append(float(np.mean(xr_c[en_t])))
                        pts_y.append(0.5 * (y_bordes[ti] + y_bordes[ti + 1]))
                        pts_z.append(float(np.percentile(val_o, 15)))

    # Ajuste robusto de un plano 3D global z(x, y) = a*x + b*y + c
    plane_coeffs = None
    if len(pts_z) >= 3:
        ax = np.array(pts_x, dtype=np.float64)
        ay = np.array(pts_y, dtype=np.float64)
        az = np.array(pts_z, dtype=np.float64)
        A = np.column_stack((ax, ay, np.ones_like(ax)))
        coeffs, _, _, _ = np.linalg.lstsq(A, az, rcond=None)

        # Descartar tramos contaminados por huecos oscuros (residuo positivo > 1.0 cm) y reajustar
        residuos = az - (A @ coeffs)
        inliers = residuos <= 1.0
        if int(inliers.sum()) >= 3:
            coeffs, _, _, _ = np.linalg.lstsq(A[inliers], az[inliers], rcond=None)
        plane_coeffs = coeffs

    # Paso 2: Proyectar el plano 3D calibrado sobre cada canastilla y sus barrotes
    for mask_poly_local, rx0, ry0, xr_c, yr_c in poly_cache:
        local_py, local_px = np.nonzero(mask_poly_local)
        py_poly = local_py + ry0
        px_poly = local_px + rx0

        raw_vals = depth_plano_raw[py_poly, px_poly]
        if raw_vals.size > 0:
            raw_med = float(np.median(raw_vals))
            raw_std = max(float(np.std(raw_vals)), 1.0)
            delta_raw = np.clip((raw_vals - raw_med) / raw_std, -2.0, 2.0) * 0.25
        else:
            delta_raw = np.empty(0, dtype=np.float32)

        if plane_coeffs is not None:
            a, b, c = plane_coeffs
            z_base = a * px_poly + b * py_poly + c
            depth_calibrado[py_poly, px_poly] = (z_base + delta_raw).astype(np.float32)
            if xr_c.size > 0:
                z_rej = a * xr_c + b * yr_c + c
                depth_calibrado[yr_c, xr_c] = z_rej.astype(np.float32)
        elif xr_c.size >= 20:
            z_o_all = depth_cm_orig[yr_c, xr_c]
            val_o_all = z_o_all[np.isfinite(z_o_all) & (z_o_all > 7.0)]
            z_ref = float(np.percentile(val_o_all, 15)) if val_o_all.size > 0 else 20.0
            depth_calibrado[py_poly, px_poly] = (z_ref + delta_raw).astype(np.float32)
            depth_calibrado[yr_c, xr_c] = np.float32(z_ref)

    return depth_calibrado


def obtener_profundidad_rejilla_knn_pura(
    depth_cm: np.ndarray,
    producto: Dict,
    knn_data: Optional[tuple[cKDTree, np.ndarray]],
    k: int = 3
) -> Optional[float]:
    """
    Obtiene la profundidad de referencia de la rejilla buscando los k=3 píxeles
    más cercanos al producto sobre el segundo mapa de calor (generado aplicando
    Depth Anything a la imagen con los polígonos delimitados por YOLO segmentación).
    """
    if knn_data is None:
        return None

    tree, todas_coords = knn_data
    centro_paleta = np.array([producto["x_centro"], producto["y_centro"]])

    k_actual = min(k, len(todas_coords))
    _, indices = tree.query(centro_paleta, k=k_actual)

    if k_actual == 1:
        pixeles_cercanos = todas_coords[indices:indices + 1]
    else:
        pixeles_cercanos = todas_coords[indices]

    pxs = pixeles_cercanos[:, 0]
    pys = pixeles_cercanos[:, 1]
    alto, ancho = depth_cm.shape
    en_rango = (pys >= 0) & (pys < alto) & (pxs >= 0) & (pxs < ancho)
    if not en_rango.any():
        return None

    vals = depth_cm[pys[en_rango], pxs[en_rango]]
    finitos = vals[np.isfinite(vals)]
    if finitos.size > 0:
        return float(finitos.mean(dtype=np.float32))

    return None
