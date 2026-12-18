"""
Extractor determinista de planogramas esquemáticos (sin YOLO):
Usa RapidOCR (0° con clasificador de orientación vertical) + agrupación de líneas
por producto + expansión por color/vecinos en OpenCV para lograr ~100% de precisión
sobre imágenes esquemáticas de planogramas (bloques de color con texto impreso).
"""

import re
import unicodedata
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

_OCR_ENGINE: Optional[RapidOCR] = None

# Palabras de la carcasa del congelador que NO son productos
_IGNORE_TOKENS = {"MOTOR", "MOTOK", "MOT0R", "FREEZER", "CONGELADOR", "TAPA", "FRENTE", "PORTA"}

# Palabras que indican inicio/marca de producto (ayudan a unir líneas secundarias como sabor)
_BRAND_PREFIXES = (
    "MAGNUM", "FRUTTARE", "CORNETTO", "CORNETO", "TABLITO", "CHICABON",
    "MINI", "ESKIBON", "BRIGADEIRO", "FRUTILLY", "MORDISKO", "MORDIZCO",
    "SOLERO", "TWISTER", "CHOCO", "CHEMISSE", "CONEJO", "FLAMIN", "KOLORIX",
    "OREO", "VIENNETTA", "BOTE", "PINT", "PALETA", "KIDS",
)

# Equivalencias opcionales de nombres de planograma (ES/PT) -> SKU del modelo best.pt
_ALIAS_A_SKU_MODELO = [
    (("magnum", "classic"), "HOLANDA MAGNUM CLASICA 25X90ML"),
    (("magnum", "clasi"), "HOLANDA MAGNUM CLASICA 25X90ML"),
    (("magnum", "branco"), "HOLANDA MAGNUM BLANCO ALMENDRAS 25X90ML"),
    (("magnum", "blanco"), "HOLANDA MAGNUM BLANCO ALMENDRAS 25X90ML"),
    (("magnum", "avela"), "HOLANDA MAGNUM AVELLANAS CARAM 25X90ML"),
    (("magnum", "avellana"), "HOLANDA MAGNUM AVELLANAS CARAM 25X90ML"),
    (("magnum", "amendoa"), "HOLANDA MAGNUM ALMENDRAS 25X90ML"),
    (("magnum", "almendra"), "HOLANDA MAGNUM ALMENDRAS 25X90ML"),
    (("magnum", "cookie"), "HOLANDA MAGNUM CH COOKIE REMIX 25X85ML"),
    (("magnum", "praline"), "HOLANDA MAGNUM CHOC PRALINE"),
    (("magnum", "raspberry"), "HOLANDA MAGNUM DOUBLE RASPBERRY 25X93ML"),
    (("magnum", "frambuesa"), "HOLANDA MAGNUM DOUBLE RASPBERRY 25X93ML"),
    (("magnum", "euphoria"), "HOLANDA MAGNUM EUPHORIA CAFE VAI 25X90ML"),
    (("solero", "limon"), "HOLANDA SOLERO LIMON CITRUS MPK 8X4X65ML"),
    (("solero", "fresa"), "HOLANDA SOLERO FRESA 30X65ML"),
    (("solero", "frutos"), "HOLANDA SOLERO P FRUTOS ROJOS 25X94ML"),
    (("mordisko", "oreo"), "HOLANDA MORDISKO HEL OREO MPK 16X8X105ML"),
    (("mordisko", "cafe"), "HOLANDA HEL MORDISKO CAFE 24X105ML"),
    (("mordisko", "cajeta"), "HOLANDA HELADO MORDISKO CAJETA 24X105ML"),
    (("mordisko", "vain"), "HOLANDA HEL MORDISKO CLAS VAIN 24X105ML"),
    (("mordisko", "original"), "HOLANDA HEL MORDISKO CLAS VAIN 24X105ML"),
    (("mordisko", "choco"), "HOLANDA MORDISKO HEL CHOCOAVELL 24X105ML"),
    (("twister",), "HOLANDA PLTA TWISTER CH 24X70ML"),
    (("chemisse",), "HOLANDA CHEMISSE PINA COCO 30X65ML"),
    (("flamin",), "HOLANDA FLAMIN HOT MPK 8X4X65ML"),
    (("conejo",), "HOLANDA CONEJO PALETA 25X70ML"),
    (("choco crem", "fresa"), "HOLANDA CHOCO CREM FRESA 30X78ML"),
    (("choco crem", "chocolate"), "HOLANDA CHOCO CREM CHOCOLATE 30X78ML"),
]


def _get_ocr() -> RapidOCR:
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def _sin_acentos(texto: str) -> str:
    nk = unicodedata.normalize("NFKD", texto or "")
    return "".join(c for c in nk if not unicodedata.combining(c))


def _normalizar_token_ocr(texto: str) -> str:
    t = re.sub(r"\s+", " ", (texto or "").strip()).upper()
    # Arreglar separaciones comunes de OCR en fuentes compactas
    t = t.replace("COOKIES&CREAM", "COOKIES & CREAM")
    t = t.replace("CHOCOLATEZERO", "CHOCOLATE ZERO")
    t = t.replace("REDVELVET", "RED VELVET")
    t = t.replace("DOCEDELEITE", "DOCE DE LEITE")
    return t


def mapear_texto_a_sku(texto_crudo: str) -> str:
    limpio = _normalizar_token_ocr(texto_crudo)
    clave = _sin_acentos(limpio).lower()
    for palabras, sku_modelo in _ALIAS_A_SKU_MODELO:
        if all(p in clave for p in palabras):
            return sku_modelo
    return limpio


def clasificar_familia_esquematico(texto_o_sku: str) -> str:
    s = _sin_acentos(texto_o_sku or "").lower()
    if "magnum" in s:
        return "MAGNUM"
    if "cornetto" in s or "corneto" in s or "cono" in s:
        return "CORNETTO"
    if any(k in s for k in ("mordisko", "mordizco", "eskibon", "oreo")):
        return "MORDISKO"
    if any(k in s for k in ("bote", "pint", "litro", "viennetta", "tapa")):
        return "BOTE"
    if "solero" in s:
        return "SOLERO"
    if "fruttare" in s:
        return "FRUTTARE"
    if "kids" in s:
        return "KIDS"
    if any(k in s for k in (
        "paleta", "plta", "twister", "choco crem", "chemisse",
        "conejo", "flamin", "kolorix", "tablito", "chicabon",
        "brigadeiro", "frutilly", "mini",
    )):
        return "PALETA"
    return "OTRO"


def _color_fondo_local(img_lab: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    """Estima el color dominante de fondo alrededor de una caja de texto (en CIE-Lab)."""
    h, w = img_lab.shape[:2]
    pad = 4
    rx1, ry1 = max(0, x1 - pad), max(0, y1 - pad)
    rx2, ry2 = min(w, x2 + pad), min(h, y2 + pad)
    crop = img_lab[ry1:ry2, rx1:rx2]
    if crop.size == 0:
        return np.array([128.0, 128.0, 128.0], dtype=np.float32)
    # Usar borde del recorte para evitar los píxeles de la letra en el centro
    borde = np.concatenate([
        crop[0, :, :], crop[-1, :, :], crop[:, 0, :], crop[:, -1, :]
    ], axis=0).astype(np.float32)
    return np.median(borde, axis=0)


def _es_marca_principal(texto: str) -> bool:
    t = _sin_acentos(texto).upper().strip()
    return any(t == p or t.startswith(p + " ") for p in _BRAND_PREFIXES)


def _agrupar_lineas_de_producto(tokens: List[Dict], img_lab: np.ndarray) -> List[Dict]:
    """
    Asocia cada línea secundaria/sabor (ej. 'CLÁSSICO', 'ABACAXI', 'RED VELVET',
    'M&M', 'CHOCOLATE', 'DOCE DE LEITE') a su única marca padre inmediatamente
    superior (horizontal) o a la izquierda (vertical), evitando encadenamientos.
    """
    # Separar marcas padre y líneas de sabor/subtítulo
    padres: List[Dict] = []
    subtitulos: List[Dict] = []

    # Primero detectar tokens "MINI" horizontales para que "ESKIBON"/"CHICABON" justo debajo sea subtítulo
    minis = [t for t in tokens if not t["vertical"] and t["text"] == "MINI"]

    for t in tokens:
        es_padre = _es_marca_principal(t["text"])
        if es_padre and not t["vertical"] and t["text"] in ("ESKIBON", "CHICABON", "MORANGO"):
            # Si hay un "MINI" justo encima, este token es subtítulo de "MINI"
            for m in minis:
                mh = max(m["y2"] - m["y1"], 8.0)
                gap_y = t["y1"] - m["y2"]
                cx_diff = abs(((t["x1"] + t["x2"]) * 0.5) - ((m["x1"] + m["x2"]) * 0.5))
                if -mh * 0.4 <= gap_y <= mh * 1.4 and cx_diff < max(m["x2"] - m["x1"], t["x2"] - t["x1"]) * 0.65:
                    es_padre = False
                    break

        if es_padre:
            padres.append({
                "base": t,
                "miembros": [t],
                "x1": t["x1"], "y1": t["y1"], "x2": t["x2"], "y2": t["y2"],
                "vertical": t["vertical"],
                "bg_lab": t["bg_lab"],
            })
        else:
            subtitulos.append(t)

    # Asociar cada subtítulo a su único padre más cercano (arriba si horizontal, izquierda si vertical)
    huerfanos: List[Dict] = []
    for sub in subtitulos:
        scx = (sub["x1"] + sub["x2"]) * 0.5
        scy = (sub["y1"] + sub["y2"]) * 0.5
        sh = max(sub["y2"] - sub["y1"], 8.0)
        sw = max(sub["x2"] - sub["x1"], 8.0)

        mejor_padre = None
        mejor_dist = 1e9

        for p in padres:
            if p["vertical"] != sub["vertical"]:
                continue
            b = p["base"]
            pcx = (b["x1"] + b["x2"]) * 0.5
            pcy = (b["y1"] + b["y2"]) * 0.5
            ph = max(b["y2"] - b["y1"], 8.0)
            pw = max(b["x2"] - b["x1"], 8.0)

            if not sub["vertical"]:
                # El subtítulo debe estar debajo del padre (permitiendo ligero traslape)
                gap_y = sub["y1"] - b["y2"]
                if gap_y < -ph * 0.4 or gap_y > max(ph, sh) * 1.8:
                    continue
                if abs(scx - pcx) > max(pw, sw) * 0.85:
                    continue
                dist = abs(gap_y) + abs(scx - pcx) * 0.7
            else:
                # En vertical (leído de abajo hacia arriba), el subtítulo va a la derecha del padre
                gap_x = sub["x1"] - b["x2"]
                if gap_x < -pw * 0.4 or gap_x > max(pw, sw) * 1.8:
                    continue
                if abs(scy - pcy) > max(ph, sh) * 0.85:
                    continue
                dist = abs(gap_x) + abs(scy - pcy) * 0.7

            if dist < mejor_dist:
                mejor_dist = dist
                mejor_padre = p

        if mejor_padre is not None:
            mejor_padre["miembros"].append(sub)
            mejor_padre["x1"] = min(mejor_padre["x1"], sub["x1"])
            mejor_padre["y1"] = min(mejor_padre["y1"], sub["y1"])
            mejor_padre["x2"] = max(mejor_padre["x2"], sub["x2"])
            mejor_padre["y2"] = max(mejor_padre["y2"], sub["y2"])
        else:
            huerfanos.append(sub)

    grupos: List[Dict] = []
    for p in padres:
        if p["vertical"]:
            p["miembros"].sort(key=lambda m: m["x1"])
        else:
            p["miembros"].sort(key=lambda m: (m["y1"], m["x1"]))
        texto_unido = " ".join(m["text"] for m in p["miembros"])
        grupos.append({
            "text": texto_unido,
            "x1": p["x1"], "y1": p["y1"], "x2": p["x2"], "y2": p["y2"],
            "cx": (p["x1"] + p["x2"]) * 0.5,
            "cy": (p["y1"] + p["y2"]) * 0.5,
            "vertical": p["vertical"],
            "bg_lab": p["bg_lab"],
            "conf": float(np.mean([m["conf"] for m in p["miembros"]])),
        })

    for h in huerfanos:
        grupos.append({
            "text": h["text"],
            "x1": h["x1"], "y1": h["y1"], "x2": h["x2"], "y2": h["y2"],
            "cx": (h["x1"] + h["x2"]) * 0.5,
            "cy": (h["y1"] + h["y2"]) * 0.5,
            "vertical": h["vertical"],
            "bg_lab": h["bg_lab"],
            "conf": h["conf"],
        })

    return grupos


def _expandir_bloques_a_celdas(
    grupos: List[Dict],
    img_lab: np.ndarray,
    fx1: float,
    fy1: float,
    fx2: float,
    fy2: float,
    permitir_bloques_amplios: bool = False,
) -> List[Dict]:
    """
    Expande cada caja de texto agrupada hasta los bordes reales de su bloque de color
    (o hasta la mitad de la distancia con el producto vecino en esa dirección),
    produciendo cajas limpias y sin huecos artificiales.
    """
    h, w = img_lab.shape[:2]
    bridge_px = max(16, int(max(w, h) * 0.016))
    expandidos = []

    for i, g in enumerate(grupos):
        cx, cy = g["cx"], g["cy"]
        x1, y1, x2, y2 = g["x1"], g["y1"], g["x2"], g["y2"]
        bw, bh = max(x2 - x1, 10.0), max(y2 - y1, 10.0)

        # Límites por vecinos cercanos en cada dirección
        lim_left = fx1
        lim_right = fx2
        lim_top = fy1
        lim_bottom = fy2

        for j, o in enumerate(grupos):
            if i == j:
                continue
            # Vecino horizontal (misma franja Y)
            ov_y = min(y2, o["y2"]) - max(y1, o["y1"])
            if ov_y > -min(bh, o["y2"] - o["y1"]) * 0.2:
                if o["cx"] < cx:
                    mid = (o["x2"] + x1) * 0.5
                    if mid > lim_left and mid <= x1 + 2:
                        lim_left = mid
                elif o["cx"] > cx:
                    mid = (x2 + o["x1"]) * 0.5
                    if mid < lim_right and mid >= x2 - 2:
                        lim_right = mid

            # Vecino vertical (misma franja X)
            ov_x = min(x2, o["x2"]) - max(x1, o["x1"])
            if ov_x > -min(bw, o["x2"] - o["x1"]) * 0.2:
                if o["cy"] < cy:
                    mid = (o["y2"] + y1) * 0.5
                    if mid > lim_top and mid <= y1 + 2:
                        lim_top = mid
                elif o["cy"] > cy:
                    mid = (y2 + o["y1"]) * 0.5
                    if mid < lim_bottom and mid >= y2 - 2:
                        lim_bottom = mid

        # En bloques planos de plantilla/editor, usar máscara 2D de color dentro de [lim_left..lim_right, lim_top..lim_bottom]
        # para recuperar el rectángulo exacto incluso si una rejilla física cruza por el centro del bloque.
        bg = g["bg_lab"]
        if permitir_bloques_amplios:
            rx1 = max(0, int(np.floor(lim_left)))
            ry1 = max(0, int(np.floor(lim_top)))
            rx2 = min(w, int(np.ceil(lim_right)))
            ry2 = min(h, int(np.ceil(lim_bottom)))
            if rx2 > rx1 + 4 and ry2 > ry1 + 4:
                roi = img_lab[ry1:ry2, rx1:rx2].astype(np.float32)
                dist = np.linalg.norm(roi - bg.reshape(1, 1, 3), axis=2)
                es_blanco = (roi[:, :, 0] > 235.0) & (np.abs(roi[:, :, 1] - 128.0) < 6.0) & (np.abs(roi[:, :, 2] - 128.0) < 6.0)
                mask = ((dist <= 32.0) & (~es_blanco)).astype(np.uint8) * 255

                # Marcar la propia caja de texto para que las letras no dividan el bloque
                tx1_r = max(0, int(x1) - rx1)
                ty1_r = max(0, int(y1) - ry1)
                tx2_r = min(rx2 - rx1, int(np.ceil(x2)) - rx1)
                ty2_r = min(ry2 - ry1, int(np.ceil(y2)) - ry1)
                mask[ty1_r:ty2_r, tx1_r:tx2_r] = 255

                # Cerrar huecos delgados de rejillas físicas que cruzan un bloque multi-espacio
                mask_closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (bridge_px, 1)))
                mask_closed = cv2.morphologyEx(mask_closed, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, bridge_px)))

                num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_closed, connectivity=8)
                cy_r = int(np.clip(cy - ry1, 0, ry2 - ry1 - 1))
                cx_r = int(np.clip(cx - rx1, 0, rx2 - rx1 - 1))
                lbl = int(labels[cy_r, cx_r])
                if lbl > 0:
                    bx = int(stats[lbl, cv2.CC_STAT_LEFT])
                    by = int(stats[lbl, cv2.CC_STAT_TOP])
                    bw_c = int(stats[lbl, cv2.CC_STAT_WIDTH])
                    bh_c = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                    expandidos.append({
                        **g,
                        "x1": float(min(x1, rx1 + bx)),
                        "y1": float(min(y1, ry1 + by)),
                        "x2": float(max(x2, rx1 + bx + bw_c)),
                        "y2": float(max(y2, ry1 + by + bh_c)),
                    })
                    continue

        max_pad_x = bw * (1.2 if not g["vertical"] else 1.1)
        max_pad_y = bh * (1.1 if not g["vertical"] else 1.2)
        ex1 = max(lim_left, x1 - max_pad_x)
        ex2 = min(lim_right, x2 + max_pad_x)
        ey1 = max(lim_top, y1 - max_pad_y)
        ey2 = min(lim_bottom, y2 + max_pad_y)

        # Recortar también donde el color cambia drásticamente (borde blanco/gris del congelador)
        cy_i = int(np.clip(cy, 0, h - 1))
        cx_i = int(np.clip(cx, 0, w - 1))

        # Raycast hacia izquierda/derecha/arriba/abajo dentro de [ex1..ex2, ey1..ey2]
        def _ray_stop(start: int, end: int, step: int, axis: int) -> int:
            last_ok = start
            for pos in range(start, end, step):
                pix = img_lab[cy_i, pos].astype(np.float32) if axis == 0 else img_lab[pos, cx_i].astype(np.float32)
                if pix[0] > 235 and abs(pix[1] - 128) < 6 and abs(pix[2] - 128) < 6:
                    break
                if float(np.linalg.norm(pix - bg)) <= 36.0:
                    last_ok = pos
                elif abs(pos - start) > 6:
                    break
            return last_ok

        fx_l = _ray_stop(int(np.clip(x1, 0, w - 1)), int(np.clip(ex1, 0, w - 1)) - 1, -1, 0)
        fx_r = _ray_stop(int(np.clip(x2, 0, w - 1)), int(np.clip(ex2, 0, w - 1)) + 1, 1, 0)
        fy_t = _ray_stop(int(np.clip(y1, 0, h - 1)), int(np.clip(ey1, 0, h - 1)) - 1, -1, 1)
        fy_b = _ray_stop(int(np.clip(y2, 0, h - 1)), int(np.clip(ey2, 0, h - 1)) + 1, 1, 1)

        expandidos.append({
            **g,
            "x1": float(min(x1, fx_l)),
            "y1": float(min(y1, fy_t)),
            "x2": float(max(x2, fx_r)),
            "y2": float(max(y2, fy_b)),
        })

    return expandidos


def _agrupar_picos_1d(mask_vals: np.ndarray, threshold: float, min_gap: float) -> List[float]:
    """Encuentra centroides de picos contiguos en una señal 1D."""
    indices = np.where(mask_vals >= threshold)[0]
    if len(indices) == 0:
        return []
    grupos: List[List[int]] = [[int(indices[0])]]
    for idx in indices[1:]:
        if idx - grupos[-1][-1] <= min_gap:
            grupos[-1].append(int(idx))
        else:
            grupos.append([int(idx)])
    centroides = []
    for g in grupos:
        weights = mask_vals[g]
        w_sum = float(np.sum(weights))
        if w_sum > 0:
            centroides.append(float(np.sum(np.array(g, dtype=np.float32) * weights) / w_sum))
        else:
            centroides.append(float(np.mean(g)))
    return centroides


def _detectar_marco_y_rejillas(img_bgr: np.ndarray) -> Optional[Dict]:
    """
    Detecta el marco interior del congelador y las líneas divisorias verticales/horizontales
    (rejillas) en una imagen de plantilla o planograma esquemático.
    Funciona tanto con plantillas vacías (fondo blanco con líneas grises) como con
    planogramas coloreados exportados desde planogram_builder.
    """
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]

    # Máscara 1: píxeles grisáceos / líneas de división (no blanco puro, baja saturación)
    gray_lines = ((gray < 236) & (gray > 80) & (sat < 35)).astype(np.uint8) * 255

    # Máscara 2: bordes direccionales Sobel (captura divisores incluso junto a bloques de color)
    sobel_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    sobel_y = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    edge_v = (sobel_x > 40).astype(np.uint8) * 255
    edge_h = (sobel_y > 40).astype(np.uint8) * 255

    comb_v = cv2.bitwise_or(gray_lines, edge_v)
    comb_h = cv2.bitwise_or(gray_lines, edge_h)

    # Apertura morfológica para aislar SOLO líneas largas que cruzan buena parte de la imagen
    kv_len = max(20, int(h * 0.16))
    kh_len = max(20, int(w * 0.16))
    vert_mask = cv2.morphologyEx(comb_v, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, kv_len)))
    horiz_mask = cv2.morphologyEx(comb_h, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (kh_len, 1)))
    # Máscara estricta solo de rejillas grises (evita confundir bordes entre sub-zonas de color con rejillas físicas)
    gray_vert_mask = cv2.morphologyEx(gray_lines, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, kv_len)))
    gray_horiz_mask = cv2.morphologyEx(gray_lines, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (kh_len, 1)))

    # Proyecciones: fracción de píxeles activos a lo largo del eje
    prof_v = np.mean(vert_mask > 0, axis=0)
    prof_h = np.mean(horiz_mask > 0, axis=1)

    # Umbral adaptable: una línea de división/borde real cruza al menos ~35% del eje
    cand_v = _agrupar_picos_1d(prof_v, threshold=0.35, min_gap=max(10, w * 0.035))
    cand_h = _agrupar_picos_1d(prof_h, threshold=0.35, min_gap=max(10, h * 0.035))

    if len(cand_v) < 2 or len(cand_h) < 2:
        return None

    # Determinar el marco interior: en capturas con borde externo del congelador + marco interno,
    # hay dos líneas muy juntas en cada extremo (< 6% de distancia). Elegimos la línea interior
    # real de la cuadrícula de rejillas.
    def _filtrar_doble_borde(lines: List[float], span_total: float) -> Tuple[float, float, List[float]]:
        if len(lines) < 2:
            return 0.0, span_total, []
        margen_borde = span_total * 0.075
        left = lines[0]
        right = lines[-1]
        internas = lines[1:-1]

        # Si la segunda línea está muy cerca de la primera, descartar el borde exterior del marco
        if internas and (internas[0] - left) < margen_borde:
            left = internas[0]
            internas = internas[1:]
        if internas and (right - internas[-1]) < margen_borde:
            right = internas[-1]
            internas = internas[:-1]

        # Descartar cualquier interna que haya quedado pegada a los extremos
        fw_local = max(right - left, 1.0)
        internas = [x for x in internas if (x - left) > fw_local * 0.08 and (right - x) > fw_local * 0.08]
        return left, right, internas

    # Primero refinamos el marco usando solo las líneas que se cruzan dentro del área principal
    fx1, fx2, v_inner = _detectar_marco_interior_proyeccion(
        vert_mask, horiz_mask, gray_vert_mask, gray_horiz_mask, cand_v, cand_h, w, h, _filtrar_doble_borde
    )
    if fx1 is None:
        return None

    fy1, fy2, h_inner = fx1[1], fx2[1], v_inner[1]
    fx1, fx2, v_inner = fx1[0], fx2[0], v_inner[0]

    fw = fx2 - fx1
    fh = fy2 - fy1
    if fw < w * 0.30 or fh < h * 0.30:
        return None

    # Necesitamos al menos 1 divisor interno (vertical u horizontal) para que sea una cuadrícula válida
    if len(v_inner) == 0 and len(h_inner) == 0:
        return None

    v_norm = [round(float((x - fx1) / fw), 5) for x in sorted(v_inner)]
    h_norm = [round(float((y - fy1) / fh), 5) for y in sorted(h_inner)]

    return {
        "marco_ref": [round(fx1, 1), round(fy1, 1), round(fx2, 1), round(fy2, 1)],
        "cols": len(v_norm) + 1,
        "rows": len(h_norm) + 1,
        "v_dividers_norm": v_norm,
        "h_dividers_norm": h_norm,
    }


def _detectar_marco_interior_proyeccion(
    vert_mask: np.ndarray,
    horiz_mask: np.ndarray,
    gray_vert_mask: np.ndarray,
    gray_horiz_mask: np.ndarray,
    cand_v: List[float],
    cand_h: List[float],
    w: int,
    h: int,
    filtrar_fn,
):
    fx1, fx2, v_inner = filtrar_fn(cand_v, float(w))
    fy1, fy2, h_inner = filtrar_fn(cand_h, float(h))

    if (fx2 - fx1) < w * 0.25 or (fy2 - fy1) < h * 0.25:
        return None, None, None

    # Re-evaluar líneas internas exclusivamente dentro del recorte [fx1:fx2, fy1:fy2]
    # Priorizamos líneas grises reales (rejillas físicas) para que los bordes de sub-zonas de color
    # no se confundan con divisores de canastilla.
    rx1, rx2 = max(0, int(round(fx1))), min(w, int(round(fx2)))
    ry1, ry2 = max(0, int(round(fy1))), min(h, int(round(fy2)))
    sub_v = vert_mask[ry1:ry2, rx1:rx2]
    sub_h = horiz_mask[ry1:ry2, rx1:rx2]
    sub_gv = gray_vert_mask[ry1:ry2, rx1:rx2]
    sub_gh = gray_horiz_mask[ry1:ry2, rx1:rx2]
    if sub_v.size == 0 or sub_h.size == 0:
        return (fx1, fy1), (fx2, fy2), (v_inner, h_inner)

    sub_w = float(rx2 - rx1)
    sub_h_f = float(ry2 - ry1)

    g_peaks_v = _agrupar_picos_1d(np.mean(sub_gv > 0, axis=0), threshold=0.45, min_gap=max(10, sub_w * 0.04))
    g_peaks_h = _agrupar_picos_1d(np.mean(sub_gh > 0, axis=1), threshold=0.45, min_gap=max(10, sub_h_f * 0.04))
    gv_clean = [rx1 + p for p in g_peaks_v if sub_w * 0.08 < p < sub_w * 0.92]
    gh_clean = [ry1 + p for p in g_peaks_h if sub_h_f * 0.08 < p < sub_h_f * 0.92]

    if gv_clean or gh_clean:
        return (fx1, fy1), (fx2, fy2), (gv_clean, gh_clean)

    # Respaldo: si la plantilla no usa líneas grises (ej. bocetos de color), usar máscara combinada
    sub_prof_v = np.mean(sub_v > 0, axis=0)
    sub_prof_h = np.mean(sub_h > 0, axis=1)
    peaks_v = _agrupar_picos_1d(sub_prof_v, threshold=0.55, min_gap=max(10, sub_w * 0.04))
    peaks_h = _agrupar_picos_1d(sub_prof_h, threshold=0.55, min_gap=max(10, sub_h_f * 0.04))

    v_clean = [rx1 + p for p in peaks_v if sub_w * 0.08 < p < sub_w * 0.92]
    h_clean = [ry1 + p for p in peaks_h if sub_h_f * 0.08 < p < sub_h_f * 0.92]

    if not v_clean and v_inner:
        v_clean = v_inner
    if not h_clean and h_inner:
        h_clean = h_inner

    return (fx1, fy1), (fx2, fy2), (v_clean, h_clean)


def _es_solo_numero_celda(texto: str) -> bool:
    t = re.sub(r"\s+", "", texto or "")
    return bool(re.fullmatch(r"\d{1,3}", t))


def extraer_planograma_por_rejillas(
    img_bgr: np.ndarray,
    numero_serie: str = "DEFAULT",
) -> Optional[Dict]:
    """
    Extrae una plantilla de planograma usando las líneas divisorias (rejillas)
    detectadas en la imagen. Lee opcionalmente por OCR la familia esperada en cada celda.
    Si la plantilla está vacía (sin etiquetas de familia), conserva toda la geometría
    de la cuadrícula para poder empatarla contra fotos reales.
    """
    geometria = _detectar_marco_y_rejillas(img_bgr)
    if geometria is None:
        return None

    alto, ancho = img_bgr.shape[:2]
    fx1, fy1, fx2, fy2 = geometria["marco_ref"]
    fw = max(fx2 - fx1, 1.0)
    fh = max(fy2 - fy1, 1.0)
    v_norm = geometria["v_dividers_norm"]
    h_norm = geometria["h_dividers_norm"]
    cols = geometria["cols"]
    rows = geometria["rows"]

    x_edges = [0.0, *v_norm, 1.0]
    y_edges = [0.0, *h_norm, 1.0]

    # Leer OCR dentro del marco interior para detectar bloques pintados (incluyendo sub-zonas detalladas)
    tokens_ocr: List[Dict] = []
    crop = img_bgr[max(0, int(fy1)):min(alto, int(fy2)), max(0, int(fx1)):min(ancho, int(fx2))]
    cw_crop = max(crop.shape[1], 1) if crop.size > 0 else 1
    ch_crop = max(crop.shape[0], 1) if crop.size > 0 else 1
    crop_lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB) if crop.size > 0 else None

    try:
        if crop.size > 0 and crop_lab is not None:
            ocr = _get_ocr()
            res, _ = ocr(crop)
            if res:
                for box, txt, sc in res:
                    conf = float(sc)
                    if conf < 0.50:
                        continue
                    limpio = _normalizar_token_ocr(txt)
                    if not limpio or limpio in _IGNORE_TOKENS or _es_solo_numero_celda(limpio):
                        continue
                    pts = np.array(box, dtype=np.float32)
                    tx1, ty1 = float(pts[:, 0].min()), float(pts[:, 1].min())
                    tx2, ty2 = float(pts[:, 0].max()), float(pts[:, 1].max())
                    if (tx2 - tx1) < 5 or (ty2 - ty1) < 5:
                        continue
                    vertical = (ty2 - ty1) > (tx2 - tx1) * 1.35
                    bg_lab = _color_fondo_local(crop_lab, int(tx1), int(ty1), int(tx2), int(ty2))
                    tokens_ocr.append({
                        "text": limpio,
                        "x1": tx1, "y1": ty1, "x2": tx2, "y2": ty2,
                        "vertical": vertical,
                        "bg_lab": bg_lab,
                        "conf": conf,
                    })
    except Exception:
        pass

    # Si hay bloques pintados con texto, extraer cada zona/sub-zona con su geometría exacta
    # preservando al mismo tiempo la cuadrícula física de rejillas (grid).
    if tokens_ocr and crop_lab is not None:
        grupos = _agrupar_lineas_de_producto(tokens_ocr, crop_lab)
        bloques = _expandir_bloques_a_celdas(
            grupos, crop_lab, 0.0, 0.0, float(cw_crop), float(ch_crop),
            permitir_bloques_amplios=True,
        )

        # Asignar a cada bloque su celda física de rejilla (fila, columna) y ordenar en lectura natural
        bloques_norm = []
        for b in bloques:
            nx1 = float(np.clip(b["x1"] / cw_crop, 0.0, 1.0))
            ny1 = float(np.clip(b["y1"] / ch_crop, 0.0, 1.0))
            nx2 = float(np.clip(b["x2"] / cw_crop, 0.0, 1.0))
            ny2 = float(np.clip(b["y2"] / ch_crop, 0.0, 1.0))
            ncx = (nx1 + nx2) * 0.5
            ncy = (ny1 + ny2) * 0.5
            col_idx = min(cols - 1, max(0, next((i for i in range(cols) if x_edges[i] <= ncx <= x_edges[i + 1]), cols - 1)))
            row_idx = min(rows - 1, max(0, next((i for i in range(rows) if y_edges[i] <= ncy <= y_edges[i + 1]), rows - 1)))
            bloques_norm.append({
                "fila": row_idx,
                "columna": col_idx,
                "nx1": nx1, "ny1": ny1, "nx2": nx2, "ny2": ny2,
                "ncx": ncx, "ncy": ncy,
                "text": b["text"],
                "conf": b["conf"],
            })

        bloques_norm.sort(key=lambda b: (b["fila"], b["columna"], round(b["ny1"], 2), round(b["nx1"], 2)))

        zonas = []
        conteo_familias: Dict[str, int] = {}
        for idx, b in enumerate(bloques_norm, start=1):
            texto = b["text"]
            sku = mapear_texto_a_sku(texto)
            familia = clasificar_familia_esquematico(texto + " " + sku)
            conteo_familias[familia] = conteo_familias.get(familia, 0) + 1
            zonas.append({
                "id": f"Z{idx:02d}",
                "fila": b["fila"],
                "columna": b["columna"],
                "bbox_norm": [round(b["nx1"], 5), round(b["ny1"], 5), round(b["nx2"], 5), round(b["ny2"], 5)],
                "cx_norm": round(b["ncx"], 5),
                "cy_norm": round(b["ncy"], 5),
                "sku_esperado": sku,
                "texto_esquema": texto,
                "familia_esperada": familia,
                "confianza_ref": round(float(b["conf"]), 3),
            })

        return {
            "numero_serie": numero_serie or f"PLANTILLA_{cols}x{rows}",
            "modo_extraccion": "plantilla_rejillas",
            "ancho_ref": ancho,
            "alto_ref": alto,
            "marco_ref": geometria["marco_ref"],
            "grid": {
                "cols": cols,
                "rows": rows,
                "v_dividers_norm": v_norm,
                "h_dividers_norm": h_norm,
            },
            "total_zonas": len(zonas),
            "familias": conteo_familias,
            "tiene_familias": True,
            "zonas": zonas,
        }

    # Plantilla vacía (sin texto OCR): conservar todas las celdas físicas de rejillas como SIN_ASIGNAR
    zonas = []
    conteo_familias: Dict[str, int] = {}
    idx = 1
    for r in range(rows):
        for c in range(cols):
            nx1, nx2 = x_edges[c], x_edges[c + 1]
            ny1, ny2 = y_edges[r], y_edges[r + 1]
            sku = f"ESPACIO_{idx:02d}"
            familia = "SIN_ASIGNAR"
            conteo_familias[familia] = conteo_familias.get(familia, 0) + 1

            zonas.append({
                "id": f"Z{idx:02d}",
                "fila": r,
                "columna": c,
                "bbox_norm": [round(nx1, 5), round(ny1, 5), round(nx2, 5), round(ny2, 5)],
                "cx_norm": round((nx1 + nx2) * 0.5, 5),
                "cy_norm": round((ny1 + ny2) * 0.5, 5),
                "sku_esperado": sku,
                "texto_esquema": "",
                "familia_esperada": familia,
                "confianza_ref": 1.0,
            })
            idx += 1

    return {
        "numero_serie": numero_serie or f"PLANTILLA_{cols}x{rows}",
        "modo_extraccion": "plantilla_rejillas",
        "ancho_ref": ancho,
        "alto_ref": alto,
        "marco_ref": geometria["marco_ref"],
        "grid": {
            "cols": cols,
            "rows": rows,
            "v_dividers_norm": v_norm,
            "h_dividers_norm": h_norm,
        },
        "total_zonas": len(zonas),
        "familias": conteo_familias,
        "tiene_familias": any(z["familia_esperada"] != "SIN_ASIGNAR" for z in zonas),
        "zonas": zonas,
    }


def extraer_planograma_esquematico(
    img_bgr: np.ndarray,
    numero_serie: str = "DEFAULT",
) -> Dict:
    """
    Extrae un planograma completo en coordenadas normalizadas [0, 1] x [0, 1]
    a partir de una imagen esquemática o plantilla con rejillas divisorias.
    1) Intenta primero detectar las líneas divisorias (rejillas) de la plantilla.
    2) Si no hay rejillas claras, usa el extractor por bloques de color + RapidOCR.
    """
    por_rejillas = extraer_planograma_por_rejillas(img_bgr, numero_serie=numero_serie)
    if por_rejillas is not None:
        return por_rejillas

    alto, ancho = img_bgr.shape[:2]
    img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)

    ocr = _get_ocr()
    res, _ = ocr(img_bgr)
    if not res:
        raise ValueError("No se detectó texto en la imagen esquemática.")

    tokens: List[Dict] = []
    for box, txt, sc in res:
        conf = float(sc)
        if conf < 0.55:
            continue
        limpio = _normalizar_token_ocr(txt)
        if not limpio or len(limpio) < 2:
            continue
        if limpio in _IGNORE_TOKENS or any(tok == limpio for tok in _IGNORE_TOKENS):
            continue

        pts = np.array(box, dtype=np.float32)
        x1, y1 = float(pts[:, 0].min()), float(pts[:, 1].min())
        x2, y2 = float(pts[:, 0].max()), float(pts[:, 1].max())
        bw, bh = x2 - x1, y2 - y1
        if bw < 6 or bh < 6:
            continue

        vertical = bh > bw * 1.35
        bg_lab = _color_fondo_local(img_lab, int(x1), int(y1), int(x2), int(y2))

        tokens.append({
            "text": limpio,
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "vertical": vertical,
            "bg_lab": bg_lab,
            "conf": conf,
        })

    if not tokens:
        raise ValueError("No se encontraron etiquetas de producto válidas en el esquema.")

    grupos = _agrupar_lineas_de_producto(tokens, img_lab)

    # Marco interior del congelador (bounding box de todos los bloques de texto)
    fx1 = max(0.0, min(g["x1"] for g in grupos) - ancho * 0.02)
    fy1 = max(0.0, min(g["y1"] for g in grupos) - alto * 0.02)
    fx2 = min(float(ancho), max(g["x2"] for g in grupos) + ancho * 0.02)
    fy2 = min(float(alto), max(g["y2"] for g in grupos) + alto * 0.02)

    celdas = _expandir_bloques_a_celdas(grupos, img_lab, fx1, fy1, fx2, fy2)

    # Recalcular marco exacto con las celdas expandidas
    fx1 = min(c["x1"] for c in celdas)
    fy1 = min(c["y1"] for c in celdas)
    fx2 = max(c["x2"] for c in celdas)
    fy2 = max(c["y2"] for c in celdas)
    fw = max(fx2 - fx1, 1.0)
    fh = max(fy2 - fy1, 1.0)

    celdas.sort(key=lambda c: (round(((c["cx"] - fx1) / fw) * 8), (c["cy"] - fy1) / fh))

    zonas = []
    conteo_familias: Dict[str, int] = {}
    for idx, c in enumerate(celdas, start=1):
        nx1 = float(np.clip((c["x1"] - fx1) / fw, 0.0, 1.0))
        ny1 = float(np.clip((c["y1"] - fy1) / fh, 0.0, 1.0))
        nx2 = float(np.clip((c["x2"] - fx1) / fw, 0.0, 1.0))
        ny2 = float(np.clip((c["y2"] - fy1) / fh, 0.0, 1.0))
        sku = mapear_texto_a_sku(c["text"])
        familia = clasificar_familia_esquematico(c["text"] + " " + sku)
        conteo_familias[familia] = conteo_familias.get(familia, 0) + 1

        zonas.append({
            "id": f"Z{idx:02d}",
            "bbox_norm": [round(nx1, 5), round(ny1, 5), round(nx2, 5), round(ny2, 5)],
            "cx_norm": round((nx1 + nx2) * 0.5, 5),
            "cy_norm": round((ny1 + ny2) * 0.5, 5),
            "sku_esperado": sku,
            "texto_esquema": c["text"],
            "familia_esperada": familia,
            "confianza_ref": round(c["conf"], 3),
        })

    return {
        "numero_serie": numero_serie or "DEFAULT",
        "modo_extraccion": "esquematico_ocr",
        "ancho_ref": ancho,
        "alto_ref": alto,
        "marco_ref": [round(fx1, 1), round(fy1, 1), round(fx2, 1), round(fy2, 1)],
        "total_zonas": len(zonas),
        "familias": conteo_familias,
        "zonas": zonas,
    }
