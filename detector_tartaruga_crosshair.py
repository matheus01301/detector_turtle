import argparse
import ctypes
import time
from pathlib import Path

import cv2
import mss
import numpy as np

MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
VK_F10 = 0x79
VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def notify(message: str) -> None:
    print(message)
    try:
        ctypes.windll.user32.MessageBeep(0x00000040)
    except Exception:
        pass


def left_click() -> None:
    user32 = ctypes.windll.user32
    user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
    user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)


def is_f10_pressed() -> bool:
    return bool(ctypes.windll.user32.GetAsyncKeyState(VK_F10) & 0x8000)


def load_templates(path: Path) -> list[dict[str, object]]:
    candidates: list[Path] = []
    if path.is_dir():
        candidates = [p for p in sorted(path.iterdir()) if p.suffix.lower() in VALID_EXTENSIONS]
    elif path.exists():
        candidates = [path]

    templates: list[dict[str, object]] = []
    for candidate in candidates:
        bgr = cv2.imread(str(candidate), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        edge = cv2.Canny(gray, 60, 140)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        templates.append({"name": candidate.name, "gray": gray, "edge": edge, "hsv": hsv})

    return templates


def hue_ranges(center: int, tol: int) -> list[tuple[int, int]]:
    lo = center - tol
    hi = center + tol
    if lo < 0:
        return [(0, hi), (180 + lo, 179)]
    if hi > 179:
        return [(lo, 179), (0, hi - 180)]
    return [(lo, hi)]


def build_color_ranges(
    templates: list[dict[str, object]],
    h_tol: int,
    s_tol: int,
    v_tol: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    ranges: list[tuple[np.ndarray, np.ndarray]] = []

    for template in templates:
        hsv = template["hsv"]
        h, w, _ = hsv.shape
        x0, x1 = int(w * 0.2), int(w * 0.8)
        y0, y1 = int(h * 0.2), int(h * 0.8)
        center_crop = hsv[y0:y1, x0:x1]

        pixels = center_crop.reshape(-1, 3)
        valid = pixels[(pixels[:, 1] > 25) & (pixels[:, 2] > 25)]
        if len(valid) == 0:
            valid = pixels

        h_med = int(np.median(valid[:, 0]))
        s_med = int(np.median(valid[:, 1]))
        v_med = int(np.median(valid[:, 2]))

        s_min = max(0, s_med - s_tol)
        s_max = min(255, s_med + s_tol)
        v_min = max(0, v_med - v_tol)
        v_max = min(255, v_med + v_tol)

        for h_min, h_max in hue_ranges(h_med, h_tol):
            lower = np.array([h_min, s_min, v_min], dtype=np.uint8)
            upper = np.array([h_max, s_max, v_max], dtype=np.uint8)
            ranges.append((lower, upper))

    return ranges


def color_presence_score(hsv_patch: np.ndarray, color_ranges: list[tuple[np.ndarray, np.ndarray]]) -> float:
    if hsv_patch.size == 0 or not color_ranges:
        return 0.0

    best_ratio = 0.0
    total = hsv_patch.shape[0] * hsv_patch.shape[1]

    for lower, upper in color_ranges:
        mask = cv2.inRange(hsv_patch, lower, upper)
        ratio = float(cv2.countNonZero(mask)) / float(total)
        if ratio > best_ratio:
            best_ratio = ratio

    return best_ratio


def best_template_score(
    gray_roi: np.ndarray,
    edge_roi: np.ndarray,
    templates: list[dict[str, object]],
    edge_weight: float,
) -> tuple[float, float, float, tuple[int, int], tuple[int, int], str]:
    best_score = -1.0
    best_gray_score = -1.0
    best_edge_score = -1.0
    best_loc = (0, 0)
    best_size = (0, 0)
    best_name = ""

    edge_weight = float(np.clip(edge_weight, 0.0, 1.0))
    gray_weight = 1.0 - edge_weight

    for template in templates:
        gray_template = template["gray"]
        edge_template = template["edge"]
        template_name = template["name"]

        for scale in np.linspace(0.45, 1.8, 18):
            w = int(gray_template.shape[1] * scale)
            h = int(gray_template.shape[0] * scale)
            if w < 10 or h < 10:
                continue
            if w > gray_roi.shape[1] or h > gray_roi.shape[0]:
                continue

            resized_gray = cv2.resize(gray_template, (w, h), interpolation=cv2.INTER_AREA)
            resized_edge = cv2.resize(edge_template, (w, h), interpolation=cv2.INTER_AREA)

            result_gray = cv2.matchTemplate(gray_roi, resized_gray, cv2.TM_CCOEFF_NORMED)
            _, max_gray, _, max_loc_gray = cv2.minMaxLoc(result_gray)

            result_edge = cv2.matchTemplate(edge_roi, resized_edge, cv2.TM_CCOEFF_NORMED)
            _, max_edge, _, _ = cv2.minMaxLoc(result_edge)

            combined = float(max_gray) * gray_weight + float(max_edge) * edge_weight
            if combined > best_score:
                best_score = combined
                best_gray_score = float(max_gray)
                best_edge_score = float(max_edge)
                best_loc = max_loc_gray
                best_size = (w, h)
                best_name = str(template_name)

    return best_score, best_gray_score, best_edge_score, best_loc, best_size, best_name


def crosshair_inside_box(
    cross_x: int,
    cross_y: int,
    box_x: int,
    box_y: int,
    box_w: int,
    box_h: int,
    tolerance: int,
) -> bool:
    left = box_x - tolerance
    right = box_x + box_w + tolerance
    top = box_y - tolerance
    bottom = box_y + box_h + tolerance
    return left <= cross_x <= right and top <= cross_y <= bottom


def run_detector(
    template_path: Path,
    threshold: float,
    roi_size: int,
    cooldown: float,
    click_interval: float,
    edge_weight: float,
    confirm_frames: int,
    aim_tolerance: int,
    color_threshold: float,
    color_box: int,
    h_tol: int,
    s_tol: int,
    v_tol: int,
    color_only: bool,
    show_debug: bool,
) -> None:
    if not template_path.exists():
        raise FileNotFoundError(
            f"Template nao encontrado: {template_path}. "
            "Use um arquivo de imagem ou uma pasta com recortes de tartaruga."
        )

    templates = load_templates(template_path)
    if not templates:
        raise ValueError("Nenhum template valido foi carregado.")

    color_ranges = build_color_ranges(templates, h_tol=h_tol, s_tol=s_tol, v_tol=v_tol)
    if not color_ranges:
        raise ValueError("Nao foi possivel montar faixas de cor a partir dos templates.")

    last_trigger = 0.0
    last_click = 0.0
    detection_streak = 0

    with mss.mss() as sct:
        if len(sct.monitors) <= 3:
            raise ValueError(
                f"Monitor 3 nao encontrado. Monitores disponiveis: {len(sct.monitors) - 1}."
            )
        monitor = sct.monitors[3]

        while True:
            if is_f10_pressed():
                print("F10 pressionado. Encerrando detector.")
                break

            shot = sct.grab(monitor)
            frame = np.array(shot)[:, :, :3]
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)

            h, w, _ = frame.shape
            cx, cy = w // 2, h // 2

            half = roi_size // 2
            left = max(cx - half, 0)
            top = max(cy - half, 0)
            right = min(cx + half, w)
            bottom = min(cy + half, h)

            roi = frame[top:bottom, left:right]
            roi_gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
            roi_edge = cv2.Canny(roi_gray, 60, 140)

            score, gray_score, edge_score, loc, size, template_name = best_template_score(
                roi_gray, roi_edge, templates, edge_weight
            )

            x, y = loc
            tw, th = size
            cross_x_roi = roi.shape[1] // 2
            cross_y_roi = roi.shape[0] // 2

            aligned = False
            if size != (0, 0):
                aligned = crosshair_inside_box(cross_x_roi, cross_y_roi, x, y, tw, th, aim_tolerance)

            cb_half = color_box // 2
            c_left = max(cx - cb_half, 0)
            c_top = max(cy - cb_half, 0)
            c_right = min(cx + cb_half, w)
            c_bottom = min(cy + cb_half, h)
            color_patch = frame_hsv[c_top:c_bottom, c_left:c_right]
            color_score = color_presence_score(color_patch, color_ranges)
            color_detected = color_score >= color_threshold

            if color_only:
                raw_detected = color_detected
            else:
                raw_detected = score >= threshold and aligned and color_detected

            detection_streak = detection_streak + 1 if raw_detected else 0
            detected = detection_streak >= max(confirm_frames, 1)

            now = time.time()
            if detected and (now - last_trigger) >= cooldown:
                notify(
                    f"[ALERTA] Tem tartaruga na mira! template={score:.3f}, color={color_score:.3f}, mode={'color' if color_only else 'hybrid'}"
                )
                last_trigger = now

            if detected and (now - last_click) >= click_interval:
                left_click()
                last_click = now

            if show_debug:
                debug = frame.copy()
                cv2.rectangle(debug, (left, top), (right, bottom), (255, 255, 0), 1)
                cv2.rectangle(debug, (c_left, c_top), (c_right, c_bottom), (255, 0, 255), 1)
                cv2.drawMarker(debug, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 18, 1)

                if size != (0, 0):
                    box_color = (0, 255, 0) if aligned else (0, 140, 255)
                    cv2.rectangle(debug, (left + x, top + y), (left + x + tw, top + y + th), box_color, 2)

                status = "TARTARUGA DETECTADA" if detected else "procurando..."
                cv2.putText(
                    debug,
                    f"{status} | tpl={score:.3f} c={color_score:.3f} | f={detection_streak}/{confirm_frames}",
                    (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0) if detected else (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    debug,
                    f"mode={'color' if color_only else 'hybrid'} aligned={'sim' if aligned else 'nao'} template={template_name or '-'}",
                    (20, 55),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 220, 255) if color_detected else (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

                cv2.imshow("Detector de Tartaruga (mira)", cv2.cvtColor(debug, cv2.COLOR_RGB2BGR))
            else:
                cv2.waitKey(1)

    cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detecta tartaruga na regiao da mira e clica com botao esquerdo quando confirmado."
    )
    parser.add_argument(
        "--template",
        type=Path,
        default=Path("tartaruga_template.png"),
        help="Arquivo de template ou pasta com varios templates",
    )
    parser.add_argument("--threshold", type=float, default=0.67, help="Limiar do match template [0..1]")
    parser.add_argument("--roi", type=int, default=220, help="Tamanho da regiao da mira para template")
    parser.add_argument("--cooldown", type=float, default=2.0, help="Segundos entre alertas")
    parser.add_argument("--click-interval", type=float, default=0.09, help="Intervalo entre cliques")
    parser.add_argument("--edge-weight", type=float, default=0.35, help="Peso das bordas no template [0..1]")
    parser.add_argument("--confirm-frames", type=int, default=3, help="Frames seguidos para confirmar")
    parser.add_argument("--aim-tolerance", type=int, default=12, help="Margem da mira no box do template")

    parser.add_argument("--color-threshold", type=float, default=0.20, help="Limiar de presenca de cor [0..1]")
    parser.add_argument("--color-box", type=int, default=36, help="Area (px) ao redor da mira para cor")
    parser.add_argument("--h-tol", type=int, default=15, help="Tolerancia de Hue")
    parser.add_argument("--s-tol", type=int, default=85, help="Tolerancia de Saturation")
    parser.add_argument("--v-tol", type=int, default=85, help="Tolerancia de Value")
    parser.add_argument("--color-only", action="store_true", help="Usa apenas cor para detectar")

    parser.add_argument("--no-debug", action="store_true", help="Nao abre janela de debug")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_detector(
        template_path=args.template,
        threshold=args.threshold,
        roi_size=args.roi,
        cooldown=args.cooldown,
        click_interval=args.click_interval,
        edge_weight=args.edge_weight,
        confirm_frames=args.confirm_frames,
        aim_tolerance=args.aim_tolerance,
        color_threshold=args.color_threshold,
        color_box=args.color_box,
        h_tol=args.h_tol,
        s_tol=args.s_tol,
        v_tol=args.v_tol,
        color_only=args.color_only,
        show_debug=not args.no_debug,
    )


if __name__ == "__main__":
    main()
