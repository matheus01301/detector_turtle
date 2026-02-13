from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol

import cv2
import mss
import numpy as np

from config import CaptureConfig, VisionConfig


@dataclass(slots=True)
class FramePacket:
    frame_bgr: np.ndarray
    ts: float


@dataclass(slots=True)
class Detection:
    x: int
    y: int
    w: int
    h: int
    template_score: float
    color_score: float
    final_score: float
    label: str

    @property
    def center(self) -> tuple[int, int]:
        return (self.x + self.w // 2, self.y + self.h // 2)

    @property
    def area(self) -> int:
        return self.w * self.h

    def as_box(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)


class VisionDetector(Protocol):
    def detect(self, frame_bgr: np.ndarray, search_roi: tuple[int, int, int, int] | None = None) -> list[Detection]:
        ...

    def build_tracking_roi(self, det: Detection, frame_shape: tuple[int, int, int]) -> tuple[int, int, int, int]:
        ...


@dataclass(slots=True)
class TemplateAsset:
    name: str
    gray: np.ndarray
    edge: np.ndarray
    hsv_profile: tuple[np.ndarray, np.ndarray]


class ScreenGrabber:
    def __init__(self, cfg: CaptureConfig) -> None:
        self.cfg = cfg
        self._sct = mss.mss()

        monitor = self._sct.monitors[cfg.monitor_index]
        if cfg.region is None:
            self.monitor = {
                "left": int(monitor["left"]),
                "top": int(monitor["top"]),
                "width": int(monitor["width"]),
                "height": int(monitor["height"]),
            }
        else:
            left, top, width, height = cfg.region
            self.monitor = {
                "left": int(monitor["left"]) + int(left),
                "top": int(monitor["top"]) + int(top),
                "width": int(width),
                "height": int(height),
            }

    def grab(self) -> FramePacket:
        shot = self._sct.grab(self.monitor)
        frame_bgr = np.array(shot, dtype=np.uint8)[:, :, :3]
        return FramePacket(frame_bgr=frame_bgr, ts=time.time())

    def close(self) -> None:
        self._sct.close()


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b

    ax2 = ax + aw
    ay2 = ay + ah
    bx2 = bx + bw
    by2 = by + bh

    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0

    union = (aw * ah) + (bw * bh) - inter
    return float(inter) / float(max(1, union))


def _nms(detections: list[Detection], iou_threshold: float) -> list[Detection]:
    if not detections:
        return []
    sorted_det = sorted(detections, key=lambda d: d.final_score, reverse=True)
    kept: list[Detection] = []

    while sorted_det:
        best = sorted_det.pop(0)
        kept.append(best)
        filtered: list[Detection] = []
        for d in sorted_det:
            if _iou(best.as_box(), d.as_box()) < iou_threshold:
                filtered.append(d)
        sorted_det = filtered

    return kept


def _compute_hsv_profile(bgr_img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    x0, x1 = int(w * 0.2), int(w * 0.8)
    y0, y1 = int(h * 0.2), int(h * 0.8)
    crop = hsv[y0:y1, x0:x1]
    pixels = crop.reshape(-1, 3).astype(np.float32)
    mean = np.mean(pixels, axis=0)
    std = np.std(pixels, axis=0) + 1.0
    return mean, std


class HybridVisionDetector:
    def __init__(self, cfg: VisionConfig) -> None:
        self.cfg = cfg
        self.templates = self._load_templates(cfg.template_dir)
        if not self.templates:
            raise FileNotFoundError(f"Nenhum template valido encontrado em: {cfg.template_dir}")

    def _iter_template_paths(self, template_path: Path) -> Iterable[Path]:
        if template_path.is_file():
            yield template_path
            return
        if not template_path.exists():
            return
        for p in sorted(template_path.iterdir()):
            if p.is_file() and p.suffix.lower() in self.cfg.template_extensions:
                yield p

    def _load_templates(self, template_path: Path) -> list[TemplateAsset]:
        assets: list[TemplateAsset] = []
        for path in self._iter_template_paths(template_path):
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            edge = cv2.Canny(gray, 60, 140)
            profile = _compute_hsv_profile(img)
            assets.append(TemplateAsset(name=path.name, gray=gray, edge=edge, hsv_profile=profile))
        return assets

    def _template_candidates(self, gray: np.ndarray, edge: np.ndarray, roi_origin: tuple[int, int]) -> list[Detection]:
        edge_weight = float(np.clip(self.cfg.edge_weight, 0.0, 1.0))
        gray_weight = 1.0 - edge_weight
        candidates: list[Detection] = []
        ox, oy = roi_origin

        for tpl in self.templates:
            for scale in self.cfg.scales:
                tw = int(tpl.gray.shape[1] * scale)
                th = int(tpl.gray.shape[0] * scale)
                if tw < 12 or th < 12:
                    continue
                if tw >= gray.shape[1] or th >= gray.shape[0]:
                    continue

                t_gray = cv2.resize(tpl.gray, (tw, th), interpolation=cv2.INTER_AREA)
                t_edge = cv2.resize(tpl.edge, (tw, th), interpolation=cv2.INTER_AREA)

                r_gray = cv2.matchTemplate(gray, t_gray, cv2.TM_CCOEFF_NORMED)
                r_edge = cv2.matchTemplate(edge, t_edge, cv2.TM_CCOEFF_NORMED)
                combined = (r_gray * gray_weight) + (r_edge * edge_weight)

                ys, xs = np.where(combined >= self.cfg.match_threshold)
                for x, y in zip(xs, ys):
                    score = float(combined[y, x])
                    candidates.append(
                        Detection(
                            x=int(ox + x),
                            y=int(oy + y),
                            w=tw,
                            h=th,
                            template_score=score,
                            color_score=0.0,
                            final_score=score,
                            label=tpl.name,
                        )
                    )

                _, max_val, _, max_loc = cv2.minMaxLoc(combined)
                if float(max_val) >= float(self.cfg.match_peak_threshold):
                    px, py = max_loc
                    candidates.append(
                        Detection(
                            x=int(ox + px),
                            y=int(oy + py),
                            w=tw,
                            h=th,
                            template_score=float(max_val),
                            color_score=0.0,
                            final_score=float(max_val),
                            label=tpl.name,
                        )
                    )

        if len(candidates) <= self.cfg.max_candidates:
            return candidates
        candidates.sort(key=lambda c: c.final_score, reverse=True)
        return candidates[: self.cfg.max_candidates]

    def _color_score(self, roi_bgr: np.ndarray) -> float:
        if roi_bgr.size == 0:
            return 0.0
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        pixels = hsv.reshape(-1, 3).astype(np.float32)
        mean = np.mean(pixels, axis=0)

        best = 0.0
        for tpl in self.templates:
            tpl_mean, tpl_std = tpl.hsv_profile
            z = np.abs(mean - tpl_mean) / tpl_std
            dist = (z[0] * 0.8) + (z[1] * 1.0) + (z[2] * 1.0)
            score = float(np.exp(-dist * 0.45))
            if score > best:
                best = score
        return best

    def _is_wood_like(self, roi_gray: np.ndarray) -> bool:
        if roi_gray.size == 0:
            return True

        contrast = float(np.std(roi_gray))
        if contrast < self.cfg.texture_contrast_min:
            return True

        gx = cv2.Sobel(roi_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(roi_gray, cv2.CV_32F, 0, 1, ksize=3)
        mx = float(np.mean(np.abs(gx)))
        my = float(np.mean(np.abs(gy)))

        anisotropy = abs(mx - my) / max(1e-5, (mx + my))
        stripe_ratio = max(mx, my) / max(1e-5, min(mx, my))

        if anisotropy > self.cfg.texture_anisotropy_max:
            return True
        if stripe_ratio > self.cfg.wood_stripe_ratio_max:
            return True
        return False

    def detect(self, frame_bgr: np.ndarray, search_roi: tuple[int, int, int, int] | None = None) -> list[Detection]:
        h, w = frame_bgr.shape[:2]
        if search_roi is None:
            rx, ry, rw, rh = 0, 0, w, h
        else:
            rx, ry, rw, rh = search_roi
            rx = max(0, min(w - 1, int(rx)))
            ry = max(0, min(h - 1, int(ry)))
            rw = max(8, min(w - rx, int(rw)))
            rh = max(8, min(h - ry, int(rh)))

        roi_bgr = frame_bgr[ry : ry + rh, rx : rx + rw]
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        edge = cv2.Canny(gray, 60, 140)

        candidates = self._template_candidates(gray, edge, roi_origin=(rx, ry))
        filtered: list[Detection] = []

        for c in candidates:
            patch = frame_bgr[c.y : c.y + c.h, c.x : c.x + c.w]
            if patch.size == 0:
                continue
            patch_gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)

            color_score = self._color_score(patch)
            if color_score < self.cfg.color_score_threshold:
                continue
            if self._is_wood_like(patch_gray):
                continue

            final = (c.template_score * 0.75) + (color_score * 0.25)
            filtered.append(
                Detection(
                    x=c.x,
                    y=c.y,
                    w=c.w,
                    h=c.h,
                    template_score=c.template_score,
                    color_score=color_score,
                    final_score=final,
                    label=c.label,
                )
            )

        reduced = _nms(filtered, self.cfg.nms_iou_threshold)
        reduced.sort(key=lambda d: d.final_score, reverse=True)
        return reduced[: self.cfg.max_candidates]

    def build_tracking_roi(self, det: Detection, frame_shape: tuple[int, int, int]) -> tuple[int, int, int, int]:
        h, w = frame_shape[:2]
        expand = self.cfg.track_roi_expand
        rx = max(0, det.x - expand)
        ry = max(0, det.y - expand)
        rw = min(w - rx, det.w + (expand * 2))
        rh = min(h - ry, det.h + (expand * 2))
        return (rx, ry, rw, rh)


class YoloVisionDetector:
    def __init__(self, cfg: VisionConfig) -> None:
        self.cfg = cfg
        model_path = cfg.yolo_model
        if not model_path.exists():
            raise FileNotFoundError(
                f"Modelo YOLO nao encontrado em {model_path}. Exporte para ONNX e ajuste cfg.vision.yolo_model"
            )

        self.net = cv2.dnn.readNetFromONNX(str(model_path))
        self.input_size = int(cfg.yolo_input_size)

    def _letterbox(self, image: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        h, w = image.shape[:2]
        size = self.input_size
        scale = min(size / w, size / h)
        nw = int(round(w * scale))
        nh = int(round(h * scale))
        resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)

        canvas = np.full((size, size, 3), 114, dtype=np.uint8)
        pad_x = (size - nw) // 2
        pad_y = (size - nh) // 2
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
        return canvas, scale, pad_x, pad_y

    def _parse_output(self, output: np.ndarray) -> np.ndarray:
        arr = np.squeeze(output)
        if arr.ndim == 3:
            arr = np.squeeze(arr, axis=0)

        # YOLO format often [C, N], convert to [N, C]
        if arr.ndim == 2 and arr.shape[0] < arr.shape[1] and arr.shape[0] <= 128:
            arr = arr.T

        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return arr

    def detect(self, frame_bgr: np.ndarray, search_roi: tuple[int, int, int, int] | None = None) -> list[Detection]:
        h, w = frame_bgr.shape[:2]
        if search_roi is None:
            rx, ry, rw, rh = 0, 0, w, h
        else:
            rx, ry, rw, rh = search_roi
            rx = max(0, min(w - 1, int(rx)))
            ry = max(0, min(h - 1, int(ry)))
            rw = max(8, min(w - rx, int(rw)))
            rh = max(8, min(h - ry, int(rh)))

        roi = frame_bgr[ry : ry + rh, rx : rx + rw]
        if roi.size == 0:
            return []

        img, scale, pad_x, pad_y = self._letterbox(roi)
        blob = cv2.dnn.blobFromImage(img, 1.0 / 255.0, (self.input_size, self.input_size), swapRB=True, crop=False)
        self.net.setInput(blob)
        pred = self.net.forward()
        arr = self._parse_output(pred)

        boxes: list[list[int]] = []
        scores: list[float] = []
        labels: list[str] = []

        for row in arr:
            if row.size < 5:
                continue

            # [x,y,w,h,obj,cls...] or [x,y,w,h,cls...] for single class exports
            cx, cy, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            if row.size > 5:
                obj = float(row[4])
                cls_scores = row[5:]
                cls_idx = int(np.argmax(cls_scores))
                conf = obj * float(cls_scores[cls_idx])
                label = self.cfg.yolo_class_names[cls_idx] if cls_idx < len(self.cfg.yolo_class_names) else f"cls{cls_idx}"
            else:
                # single class compact output
                conf = float(row[4])
                label = self.cfg.yolo_class_names[0] if self.cfg.yolo_class_names else "target"

            if conf < self.cfg.yolo_conf_threshold:
                continue

            x = int((cx - (bw / 2) - pad_x) / max(scale, 1e-6))
            y = int((cy - (bh / 2) - pad_y) / max(scale, 1e-6))
            ww = int(bw / max(scale, 1e-6))
            hh = int(bh / max(scale, 1e-6))

            if ww <= 4 or hh <= 4:
                continue

            gx = max(0, min(w - 1, rx + x))
            gy = max(0, min(h - 1, ry + y))
            gw = max(1, min(w - gx, ww))
            gh = max(1, min(h - gy, hh))

            boxes.append([gx, gy, gw, gh])
            scores.append(conf)
            labels.append(label)

        if not boxes:
            return []

        idxs = cv2.dnn.NMSBoxes(boxes, scores, self.cfg.yolo_conf_threshold, self.cfg.yolo_nms_threshold)
        detections: list[Detection] = []

        if len(idxs) == 0:
            return detections

        idx_iter = idxs.flatten().tolist() if hasattr(idxs, "flatten") else [int(i) for i in idxs]
        for i in idx_iter:
            bx, by, bw, bh = boxes[i]
            sc = float(scores[i])
            detections.append(
                Detection(
                    x=bx,
                    y=by,
                    w=bw,
                    h=bh,
                    template_score=sc,
                    color_score=sc,
                    final_score=sc,
                    label=labels[i],
                )
            )

        detections.sort(key=lambda d: d.final_score, reverse=True)
        return detections[: self.cfg.max_candidates]

    def build_tracking_roi(self, det: Detection, frame_shape: tuple[int, int, int]) -> tuple[int, int, int, int]:
        h, w = frame_shape[:2]
        expand = self.cfg.track_roi_expand
        rx = max(0, det.x - expand)
        ry = max(0, det.y - expand)
        rw = min(w - rx, det.w + (expand * 2))
        rh = min(h - ry, det.h + (expand * 2))
        return (rx, ry, rw, rh)


def create_detector(cfg: VisionConfig) -> VisionDetector:
    backend = cfg.backend.lower().strip()
    if backend == "yolo":
        return YoloVisionDetector(cfg)
    return HybridVisionDetector(cfg)


def draw_overlay(
    frame_bgr: np.ndarray,
    detections: list[Detection],
    state_name: str,
    fps: float,
    target: Detection | None,
) -> np.ndarray:
    overlay = frame_bgr.copy()
    for det in detections:
        color = (0, 200, 255)
        cv2.rectangle(overlay, (det.x, det.y), (det.x + det.w, det.y + det.h), color, 1)
        cv2.putText(
            overlay,
            f"{det.label}:{det.final_score:.2f}",
            (det.x, max(16, det.y - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

    if target is not None:
        cv2.rectangle(
            overlay,
            (target.x, target.y),
            (target.x + target.w, target.y + target.h),
            (0, 255, 0),
            2,
        )

    h, w = overlay.shape[:2]
    cx, cy = w // 2, h // 2
    cv2.drawMarker(overlay, (cx, cy), (255, 255, 0), cv2.MARKER_CROSS, 14, 1)

    if target is not None:
        tx, ty = target.center
        cv2.line(overlay, (cx, cy), (tx, ty), (0, 255, 255), 2, cv2.LINE_AA)
        dist_px = float(((tx - cx) ** 2 + (ty - cy) ** 2) ** 0.5)
        diag = float((w * w + h * h) ** 0.5)
        dist_pct = (dist_px / max(1.0, diag)) * 100.0
        mx, my = (cx + tx) // 2, (cy + ty) // 2
        cv2.putText(
            overlay,
            f"{dist_px:.0f}px ({dist_pct:.1f}%)",
            (mx + 8, my - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    cv2.putText(
        overlay,
        f"state={state_name} fps={fps:.1f} det={len(detections)}",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return overlay
