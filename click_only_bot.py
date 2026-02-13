from __future__ import annotations

import ctypes
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pyautogui

from config import default_config
from vision import Detection, ScreenGrabber, draw_overlay

VK_F8 = 0x77
VK_F9 = 0x78
VK_F10 = 0x79


class HotkeyPoller:
    def __init__(self) -> None:
        self._last_state: dict[int, bool] = {}

    def pressed_once(self, vk: int) -> bool:
        current = (ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000) != 0
        prev = self._last_state.get(vk, False)
        self._last_state[vk] = current
        return current and not prev


@dataclass(slots=True)
class Fragment:
    gray: np.ndarray
    edge: np.ndarray
    hsv_mean: tuple[float, float, float]


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("tatu_template_click_only")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(h)
    return logger


def nms(dets: list[Detection], iou_thr: float = 0.35) -> list[Detection]:
    if not dets:
        return []

    def iou(a: Detection, b: Detection) -> float:
        ax1, ay1, ax2, ay2 = a.x, a.y, a.x + a.w, a.y + a.h
        bx1, by1, bx2, by2 = b.x, b.y, b.x + b.w, b.y + b.h
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        union = (a.w * a.h) + (b.w * b.h) - inter
        return inter / max(1.0, float(union))

    ordered = sorted(dets, key=lambda d: d.final_score, reverse=True)
    out: list[Detection] = []
    while ordered:
        best = ordered.pop(0)
        out.append(best)
        ordered = [d for d in ordered if iou(best, d) < iou_thr]
    return out


def build_fragments(template_path: Path) -> list[Fragment]:
    img = cv2.imread(str(template_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Template invalido: {template_path}")

    h, w = img.shape[:2]
    x0, x1 = int(w * 0.10), int(w * 0.90)
    y0, y1 = int(h * 0.10), int(h * 0.90)
    core = img[y0:y1, x0:x1]
    ch, cw = core.shape[:2]

    fragments: list[Fragment] = []
    # Overlapping windows so partial tatu can match.
    win_w = max(28, int(cw * 0.34))
    win_h = max(28, int(ch * 0.34))
    step_x = max(14, int(win_w * 0.45))
    step_y = max(14, int(win_h * 0.45))

    for y in range(0, max(1, ch - win_h + 1), step_y):
        for x in range(0, max(1, cw - win_w + 1), step_x):
            patch = core[y : y + win_h, x : x + win_w]
            if patch.shape[0] < 20 or patch.shape[1] < 20:
                continue
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            edge = cv2.Canny(gray, 60, 140)
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            hm, sm, vm = [float(np.mean(hsv[:, :, i])) for i in range(3)]
            fragments.append(Fragment(gray=gray, edge=edge, hsv_mean=(hm, sm, vm)))

    # Add one central larger patch as anchor.
    cx0, cx1 = int(cw * 0.25), int(cw * 0.75)
    cy0, cy1 = int(ch * 0.25), int(ch * 0.75)
    cpatch = core[cy0:cy1, cx0:cx1]
    cgray = cv2.cvtColor(cpatch, cv2.COLOR_BGR2GRAY)
    cedge = cv2.Canny(cgray, 60, 140)
    chsv = cv2.cvtColor(cpatch, cv2.COLOR_BGR2HSV)
    chm, csm, cvm = [float(np.mean(chsv[:, :, i])) for i in range(3)]
    fragments.append(Fragment(gray=cgray, edge=cedge, hsv_mean=(chm, csm, cvm)))

    return fragments


def color_similarity(patch_bgr: np.ndarray, ref_hsv: tuple[float, float, float]) -> float:
    if patch_bgr.size == 0:
        return 0.0
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    hm, sm, vm = [float(np.mean(hsv[:, :, i])) for i in range(3)]
    rh, rs, rv = ref_hsv

    dh = abs(hm - rh)
    dh = min(dh, 180.0 - dh)
    ds = abs(sm - rs)
    dv = abs(vm - rv)

    # Convert to similarity [0..1]
    sh = max(0.0, 1.0 - (dh / 40.0))
    ss = max(0.0, 1.0 - (ds / 120.0))
    sv = max(0.0, 1.0 - (dv / 120.0))
    return (sh * 0.45) + (ss * 0.30) + (sv * 0.25)


def detect_by_template_fragments(frame_bgr: np.ndarray, fragments: list[Fragment]) -> list[Detection]:
    if frame_bgr.size == 0 or not fragments:
        return []

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    edge = cv2.Canny(gray, 60, 140)

    candidates: list[Detection] = []
    scales = (0.75, 1.0, 1.25)

    for frag in fragments:
        for s in scales:
            tw = int(frag.gray.shape[1] * s)
            th = int(frag.gray.shape[0] * s)
            if tw < 18 or th < 18:
                continue
            if tw >= gray.shape[1] or th >= gray.shape[0]:
                continue

            tgray = cv2.resize(frag.gray, (tw, th), interpolation=cv2.INTER_AREA)
            tedge = cv2.resize(frag.edge, (tw, th), interpolation=cv2.INTER_AREA)

            rg = cv2.matchTemplate(gray, tgray, cv2.TM_CCOEFF_NORMED)
            re = cv2.matchTemplate(edge, tedge, cv2.TM_CCOEFF_NORMED)
            comb = (rg * 0.65) + (re * 0.35)

            _, maxv, _, maxloc = cv2.minMaxLoc(comb)
            if float(maxv) < 0.42:
                continue

            x, y = int(maxloc[0]), int(maxloc[1])
            patch = frame_bgr[y : y + th, x : x + tw]
            cs = color_similarity(patch, frag.hsv_mean)
            final = (float(maxv) * 0.7) + (cs * 0.3)
            if final < 0.46:
                continue

            candidates.append(
                Detection(
                    x=x,
                    y=y,
                    w=tw,
                    h=th,
                    template_score=float(maxv),
                    color_score=cs,
                    final_score=final,
                    label="tatu-frag",
                )
            )

    reduced = nms(candidates, iou_thr=0.35)
    reduced.sort(key=lambda d: d.final_score, reverse=True)
    return reduced[:10]


def filter_by_crosshair_range(detections: list[Detection], frame_shape: tuple[int, int, int], max_dist_px: float) -> list[Detection]:
    if not detections:
        return []
    h, w = frame_shape[:2]
    cx, cy = w // 2, h // 2
    out: list[Detection] = []
    for d in detections:
        tx, ty = d.center
        dist = float(((tx - cx) ** 2 + (ty - cy) ** 2) ** 0.5)
        if dist <= max_dist_px:
            out.append(d)
    return out


def choose_target(detections: list[Detection], frame_shape: tuple[int, int, int]) -> Detection | None:
    if not detections:
        return None
    h, w = frame_shape[:2]
    cx, cy = w // 2, h // 2

    best = None
    best_score = -1e9
    for d in detections:
        tx, ty = d.center
        dist = ((tx - cx) ** 2 + (ty - cy) ** 2) ** 0.5
        score = (d.final_score * 1.7) - (dist * 0.0010)
        if score > best_score:
            best_score = score
            best = d
    return best


def run() -> None:
    cfg = default_config()
    local_cfg = Path("local_config.py")
    if local_cfg.exists():
        namespace: dict[str, object] = {}
        exec(local_cfg.read_text(encoding="utf-8"), namespace, namespace)
        if "apply" in namespace and callable(namespace["apply"]):
            cfg = namespace["apply"](cfg)

    template_src = Path("tatu_template.png")
    if not template_src.exists():
        raise FileNotFoundError("tatu_template.png nao encontrado na raiz do projeto")

    fragments = build_fragments(template_src)
    logger = setup_logger()
    grabber = ScreenGrabber(cfg.capture)

    pyautogui.FAILSAFE = True
    pyautogui.PAUSE = 0.0

    paused = False
    overlay_on = True
    hotkeys = HotkeyPoller()

    click_interval = 0.12
    min_click_score = 0.50
    confirm_hits_needed = 3
    confirm_dist_px = 70.0
    crosshair_range_px = 140.0

    frame_idx = 0
    last_click = 0.0
    detections: list[Detection] = []
    last_target: Detection | None = None
    confirm_hits = 0

    logger.info("template-fragment click bot started | F8 pause | F9 overlay | F10 exit")

    try:
        while True:
            frame_idx += 1
            now = time.time()

            if hotkeys.pressed_once(VK_F10):
                logger.info("exit requested")
                break
            if hotkeys.pressed_once(VK_F8):
                paused = not paused
                logger.info("paused=%s", paused)
            if hotkeys.pressed_once(VK_F9):
                overlay_on = not overlay_on
                logger.info("overlay=%s", overlay_on)
                if not overlay_on:
                    cv2.destroyAllWindows()

            packet = grabber.grab()
            frame = packet.frame_bgr

            if (frame_idx % 2) == 0:
                detections = detect_by_template_fragments(frame, fragments)
            in_range = filter_by_crosshair_range(detections, frame.shape, crosshair_range_px)
            target = choose_target(in_range, frame.shape)

            if target is not None:
                if last_target is None:
                    confirm_hits = 1
                else:
                    tx, ty = target.center
                    lx, ly = last_target.center
                    dist = float(((tx - lx) ** 2 + (ty - ly) ** 2) ** 0.5)
                    confirm_hits = confirm_hits + 1 if dist <= confirm_dist_px else 1
                last_target = target
            else:
                last_target = None
                confirm_hits = 0

            if (not paused) and target is not None:
                if target.final_score >= min_click_score and confirm_hits >= confirm_hits_needed:
                    if (now - last_click) >= click_interval:
                        tx, ty = target.center
                        sx = int(grabber.monitor["left"]) + int(tx)
                        sy = int(grabber.monitor["top"]) + int(ty)
                        pyautogui.click(x=sx, y=sy, button="left")
                        last_click = now

            if overlay_on:
                overlay = draw_overlay(frame, in_range, "TEMPLATE_FRAG", fps=0.0, target=target)
                h, w = overlay.shape[:2]
                cx, cy = w // 2, h // 2
                cv2.circle(overlay, (cx, cy), int(crosshair_range_px), (255, 255, 0), 1, cv2.LINE_AA)
                cv2.putText(
                    overlay,
                    f"paused={paused} det={len(detections)} in={len(in_range)} conf={confirm_hits}/{confirm_hits_needed}",
                    (12, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow("Tatu Template-Fragment Click", overlay)
                cv2.waitKey(1)

            time.sleep(0.01)

    finally:
        grabber.close()
        cv2.destroyAllWindows()
        logger.info("template-fragment click bot stopped")


if __name__ == "__main__":
    run()
