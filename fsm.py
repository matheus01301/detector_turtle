from __future__ import annotations

import logging
import random
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path

import cv2
import numpy as np

from actions import ActionController, AimError
from config import BotConfig
from vision import Detection, VisionDetector, draw_overlay


class State(Enum):
    SEARCH = auto()
    CONFIRM_TARGET = auto()
    APPROACH = auto()
    ENGAGE = auto()
    CONFIRM_KILL = auto()
    RECOVER = auto()


@dataclass(slots=True)
class StepResult:
    overlay: np.ndarray | None
    detections: list[Detection]


class BotStateMachine:
    def __init__(
        self,
        cfg: BotConfig,
        detector: VisionDetector,
        actions: ActionController,
        logger: logging.Logger,
    ) -> None:
        self.cfg = cfg
        self.detector = detector
        self.actions = actions
        self.logger = logger

        self.state = State.SEARCH
        self.state_started = time.time()
        self.cooldown_until = 0.0

        self.current_target: Detection | None = None
        self.pending_target: Detection | None = None
        self.pending_hits = 0
        self.pending_frames = 0

        self.target_retries = 0
        self.lost_frames = 0
        self.kill_absence_frames = 0

        self._fps_ts = time.time()
        self._fps_frames = 0
        self.fps = 0.0

        self.debug_enabled = cfg.debug.enabled
        self.debug_root = cfg.debug.dump_root
        self.debug_root.mkdir(parents=True, exist_ok=True)

        self.bad_target_until = 0.0
        self.last_failure_reason = ""
        self._last_search_pan_ts = 0.0
        self._search_pan_dir = 1
        self._frame_idx = 0
        self._last_detect_frame = -99999
        self._last_detections: list[Detection] = []
        self._track_rescan_counter = 0

    def _update_fps(self) -> None:
        self._fps_frames += 1
        now = time.time()
        dt = now - self._fps_ts
        if dt >= 1.0:
            self.fps = self._fps_frames / dt
            self._fps_frames = 0
            self._fps_ts = now

    def _transition(self, new_state: State, reason: str) -> None:
        if new_state == self.state:
            return
        now = time.time()
        elapsed = now - self.state_started
        self.logger.info(
            "transition %s -> %s reason=%s elapsed=%.2fs retries=%d",
            self.state.name,
            new_state.name,
            reason,
            elapsed,
            self.target_retries,
        )
        self.state = new_state
        self.state_started = now

    def _target_distance(self, det: Detection, shape: tuple[int, int, int]) -> float:
        h, w = shape[:2]
        cx, cy = w // 2, h // 2
        tx, ty = det.center
        return float(((tx - cx) ** 2 + (ty - cy) ** 2) ** 0.5)

    def _pick_best(self, detections: list[Detection], shape: tuple[int, int, int]) -> Detection | None:
        if not detections:
            return None
        scored = []
        for d in detections:
            dist = self._target_distance(d, shape)
            score = (d.final_score * 1.6) - (dist * 0.0009)
            scored.append((score, d))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[0][1]

    def _match_previous(self, detections: list[Detection], prev: Detection | None) -> Detection | None:
        if prev is None or not detections:
            return None

        best: Detection | None = None
        best_score = -1.0
        px, py = prev.center
        for d in detections:
            dx, dy = d.center
            dist = abs(dx - px) + abs(dy - py)
            size_ratio = min(d.area, prev.area) / max(1, max(d.area, prev.area))
            score = (d.final_score * 1.2) + (size_ratio * 0.8) - (dist * 0.004)
            if score > best_score:
                best_score = score
                best = d
        if best_score < 0.05:
            return None
        return best

    def _tracking_roi(self, frame: np.ndarray) -> tuple[int, int, int, int] | None:
        if self.current_target is None:
            return None
        return self.detector.build_tracking_roi(self.current_target, frame.shape)

    def _detect_for_state(self, frame: np.ndarray, full_scan: bool = False) -> list[Detection]:
        if full_scan or self.current_target is None:
            self._track_rescan_counter = 0
            return self.detector.detect(frame, search_roi=None)

        roi = self._tracking_roi(frame)
        tracked = self.detector.detect(frame, search_roi=roi)
        if tracked:
            self._track_rescan_counter = 0
            return tracked

        # Avoid expensive full-frame fallback every cycle when tracking is unstable.
        self._track_rescan_counter += 1
        if (self._track_rescan_counter % max(1, self.cfg.vision.track_full_rescan_interval_frames)) == 0:
            return self.detector.detect(frame, search_roi=None)
        return []

    def _aim_and_approach(self, frame: np.ndarray, target: Detection) -> tuple[bool, bool]:
        h, w = frame.shape[:2]
        cx, cy = w // 2, h // 2
        tx, ty = target.center
        err_x = tx - cx
        err_y = ty - cy
        dist_px = float(((err_x * err_x) + (err_y * err_y)) ** 0.5)

        self.actions.aim_towards(AimError(dx=err_x, dy=err_y))

        tol = self.cfg.fsm.approach_center_tolerance_px
        centered = abs(err_x) <= tol and abs(err_y) <= tol
        close_enough = (
            target.area >= self.cfg.fsm.approach_engage_min_area
            and dist_px <= float(self.cfg.fsm.approach_engage_max_distance_px)
        )

        strafe_left = err_x < -tol
        strafe_right = err_x > tol
        self.actions.set_move(
            # Keep pushing forward while strafing to avoid stalling in approach.
            forward=not close_enough,
            back=False,
            left=strafe_left,
            right=strafe_right,
        )
        return centered, close_enough

    def _dump_debug(self, frame: np.ndarray, detections: list[Detection], reason: str) -> None:
        if not self.debug_enabled:
            return
        stamp = time.strftime("%Y%m%d_%H%M%S")
        suffix = f"{stamp}_{int(time.time() * 1000) % 1000:03d}_{reason}"
        base = self.debug_root / suffix
        base.mkdir(parents=True, exist_ok=True)

        overlay = draw_overlay(frame, detections, self.state.name, self.fps, self.current_target)
        cv2.imwrite(str(base / "frame.png"), frame)
        cv2.imwrite(str(base / "overlay.png"), overlay)

        if self.current_target is not None:
            t = self.current_target
            crop = frame[max(0, t.y) : max(0, t.y) + t.h, max(0, t.x) : max(0, t.x) + t.w]
            if crop.size > 0:
                cv2.imwrite(str(base / "target_crop.png"), crop)

    def _save_candidate_crop(self, frame: np.ndarray, det: Detection, tag: str) -> None:
        if not self.debug_enabled or not self.cfg.vision.save_candidate_crops:
            return
        folder = self.debug_root / "candidates" / tag
        folder.mkdir(parents=True, exist_ok=True)

        crop = frame[max(0, det.y) : max(0, det.y) + det.h, max(0, det.x) : max(0, det.x) + det.w]
        if crop.size == 0:
            return
        name = f"{int(time.time() * 1000)}_{det.final_score:.2f}.png"
        cv2.imwrite(str(folder / name), crop)

    def _reset_target(self) -> None:
        self.current_target = None
        self.pending_target = None
        self.pending_hits = 0
        self.pending_frames = 0
        self.lost_frames = 0
        self.kill_absence_frames = 0

    def step(self, frame_bgr: np.ndarray) -> StepResult:
        now = time.time()
        self._update_fps()
        self._frame_idx += 1

        if now < self.cooldown_until:
            self.actions.stop_move()
            self.actions.stop_attack()
            # Reuse last detections during cooldown to reduce load.
            detections = self._last_detections
            overlay = None
            if self.debug_enabled:
                overlay = draw_overlay(frame_bgr, detections, self.state.name, self.fps, self.current_target)
            return StepResult(overlay=overlay, detections=detections)

        full_scan = self.state in (State.SEARCH, State.CONFIRM_TARGET)
        detect_interval = max(1, self.cfg.vision.detect_interval_frames)
        should_detect = (self._frame_idx - self._last_detect_frame) >= detect_interval
        if should_detect:
            detections = self._detect_for_state(frame_bgr, full_scan=full_scan)
            self._last_detections = detections
            self._last_detect_frame = self._frame_idx
        else:
            detections = self._last_detections

        if self.state == State.SEARCH:
            self.actions.stop_attack()
            self.actions.stop_move()

            if now < self.bad_target_until:
                # avoid re-locking same problematic region immediately
                pass
            best = self._pick_best(detections, frame_bgr.shape)
            if best is not None and now >= self.bad_target_until:
                self.pending_target = best
                self.pending_hits = 1
                self.pending_frames = 1
                self._transition(State.CONFIRM_TARGET, "candidate_found")
            elif (now - self._last_search_pan_ts) >= self.cfg.fsm.search_pan_interval_s:
                # Keep scanning scene to discover targets outside current center.
                step = int(self.cfg.fsm.search_pan_step_px) * self._search_pan_dir
                self.actions.nudge_mouse(dx=step, dy=0)
                self._last_search_pan_ts = now
                if random.random() < 0.08:
                    self._search_pan_dir *= -1

        elif self.state == State.CONFIRM_TARGET:
            self.actions.stop_attack()
            self.actions.stop_move()

            match = self._match_previous(detections, self.pending_target)
            self.pending_frames += 1
            if match is not None:
                self.pending_target = match
                self.pending_hits += 1
                self._save_candidate_crop(frame_bgr, match, "positive")

            if self.pending_hits >= self.cfg.vision.confirm_hits and self.pending_frames <= self.cfg.vision.confirm_window:
                self.current_target = self.pending_target
                self._transition(State.APPROACH, "multiframe_confirmed")
            elif self.pending_frames >= self.cfg.vision.confirm_window:
                if self.pending_target is not None:
                    self._save_candidate_crop(frame_bgr, self.pending_target, "rejected")
                self._reset_target()
                self._transition(State.SEARCH, "confirm_failed")
            elif (now - self.state_started) > self.cfg.fsm.confirm_timeout_s:
                self._reset_target()
                self._transition(State.SEARCH, "confirm_timeout")

        elif self.state == State.APPROACH:
            self.actions.stop_attack()
            match = self._match_previous(detections, self.current_target)
            if match is None:
                self.lost_frames += 1
                if self.lost_frames > self.cfg.vision.track_lost_grace_frames:
                    self.last_failure_reason = "approach_lost_target"
                    self._dump_debug(frame_bgr, detections, self.last_failure_reason)
                    self._transition(State.RECOVER, "target_lost")
            else:
                self.current_target = match
                self.lost_frames = 0
                centered, close_enough = self._aim_and_approach(frame_bgr, match)
                if centered and close_enough:
                    self.actions.stop_move()
                    self._transition(State.ENGAGE, "in_range")
                elif (now - self.state_started) > self.cfg.fsm.approach_timeout_s:
                    self.last_failure_reason = "approach_timeout"
                    self._dump_debug(frame_bgr, detections, self.last_failure_reason)
                    self._transition(State.SEARCH, "approach_timeout")
                    self._reset_target()

        elif self.state == State.ENGAGE:
            self.actions.stop_move()
            match = self._match_previous(detections, self.current_target)
            if match is None:
                self.lost_frames += 1
                if self.lost_frames >= self.cfg.fsm.lost_to_kill_transition_frames:
                    self.actions.stop_attack()
                    self._transition(State.CONFIRM_KILL, "lost_after_engage")
            else:
                self.current_target = match
                self.lost_frames = 0
                h, w = frame_bgr.shape[:2]
                cx, cy = w // 2, h // 2
                tx, ty = match.center
                self.actions.aim_towards(AimError(dx=tx - cx, dy=ty - cy))
                self.actions.engage_tick(now)

                if (now - self.state_started) > self.cfg.fsm.engage_timeout_s:
                    self.actions.stop_attack()
                    if self.target_retries < self.cfg.fsm.max_retries_per_target:
                        self.target_retries += 1
                        self._transition(State.APPROACH, "engage_timeout_retry")
                    else:
                        self.last_failure_reason = "engage_exhausted"
                        self._dump_debug(frame_bgr, detections, self.last_failure_reason)
                        self.bad_target_until = now + self.cfg.fsm.target_bad_cooldown_s
                        self._reset_target()
                        self.target_retries = 0
                        self._transition(State.SEARCH, "bad_target")

        elif self.state == State.CONFIRM_KILL:
            self.actions.stop_attack()
            self.actions.stop_move()

            roi = None
            if self.current_target is not None:
                roi = self.detector.build_tracking_roi(self.current_target, frame_bgr.shape)
            post_detections = self.detector.detect(frame_bgr, search_roi=roi)
            match = self._match_previous(post_detections, self.current_target)

            if match is None:
                self.kill_absence_frames += 1
            else:
                self.kill_absence_frames = 0
                self.current_target = match
                self._transition(State.ENGAGE, "target_still_alive")

            if self.kill_absence_frames >= self.cfg.fsm.kill_absence_frames:
                self.logger.info("kill_confirmed retries=%d", self.target_retries)
                self._reset_target()
                self.target_retries = 0
                self.cooldown_until = now + 0.15
                self._transition(State.SEARCH, "kill_confirmed")
            elif (now - self.state_started) > self.cfg.fsm.kill_confirm_timeout_s:
                if self.target_retries < self.cfg.fsm.max_retries_per_target and self.current_target is not None:
                    self.target_retries += 1
                    self._transition(State.APPROACH, "kill_uncertain_retry")
                else:
                    self.last_failure_reason = "kill_confirm_timeout"
                    self._dump_debug(frame_bgr, post_detections, self.last_failure_reason)
                    self.bad_target_until = now + self.cfg.fsm.target_bad_cooldown_s
                    self._reset_target()
                    self.target_retries = 0
                    self._transition(State.SEARCH, "kill_timeout_reset")

        elif self.state == State.RECOVER:
            self.actions.stop_attack()
            self.actions.stop_move()

            # Small random yaw nudge to reacquire target safely.
            nudge = random.randint(-12, 12)
            if nudge != 0:
                self.actions.aim_towards(AimError(dx=nudge, dy=0))

            if (now - self.state_started) > self.cfg.fsm.recover_timeout_s:
                self._reset_target()
                self._transition(State.SEARCH, "recover_complete")

        overlay = None
        if self.debug_enabled:
            overlay = draw_overlay(frame_bgr, detections, self.state.name, self.fps, self.current_target)

        self.logger.debug(
            "state=%s det=%d target=%s retries=%d lost=%d kill_abs=%d",
            self.state.name,
            len(detections),
            "yes" if self.current_target else "no",
            self.target_retries,
            self.lost_frames,
            self.kill_absence_frames,
        )

        return StepResult(overlay=overlay, detections=detections)

    def shutdown(self) -> None:
        self.actions.release_all()
