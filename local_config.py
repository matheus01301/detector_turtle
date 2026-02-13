from __future__ import annotations

from pathlib import Path

from config import BotConfig


def apply(cfg: BotConfig) -> BotConfig:
    cfg.capture.monitor_index = 1
    cfg.capture.region = None
    cfg.capture.target_fps = 14

    cfg.vision.backend = "yolo"
    cfg.vision.yolo_model = Path("assets/models/tatu_yolo.onnx")
    cfg.vision.yolo_input_size = 640
    cfg.vision.yolo_conf_threshold = 0.08
    cfg.vision.yolo_nms_threshold = 0.45
    cfg.vision.yolo_class_names = ("tatu",)
    cfg.vision.detect_interval_frames = 2
    cfg.vision.track_full_rescan_interval_frames = 6

    cfg.fsm.approach_timeout_s = 10.0
    cfg.fsm.engage_timeout_s = 9.0
    cfg.fsm.max_retries_per_target = 4
    cfg.fsm.search_pan_interval_s = 0.20
    cfg.fsm.search_pan_step_px = 20
    cfg.fsm.approach_center_tolerance_px = 44
    cfg.fsm.approach_engage_min_area = 2600
    cfg.fsm.approach_engage_max_distance_px = 80

    cfg.actions.aim_gain_x = 0.34
    cfg.actions.aim_gain_y = 0.26
    cfg.actions.aim_max_step_px = 42
    cfg.actions.aim_deadzone_px = 2
    cfg.actions.use_win32_mouse_event = True

    cfg.debug.enabled = True
    return cfg
