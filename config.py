from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple


@dataclass(slots=True)
class CaptureConfig:
    monitor_index: int = 1
    # Region format: (left, top, width, height). None = full monitor.
    region: tuple[int, int, int, int] | None = None
    target_fps: int = 20


@dataclass(slots=True)
class VisionConfig:
    backend: str = "yolo"  # "yolo" or "hybrid"
    template_dir: Path = Path("assets/templates")
    template_extensions: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
    match_threshold: float = 0.56
    match_peak_threshold: float = 0.42
    edge_weight: float = 0.35
    scales: tuple[float, ...] = (0.55, 0.70, 0.85, 1.0, 1.15, 1.30, 1.45)
    nms_iou_threshold: float = 0.35
    max_candidates: int = 12

    # Anti false-positive filters
    color_score_threshold: float = 0.20
    texture_contrast_min: float = 14.0
    texture_anisotropy_max: float = 0.84
    wood_stripe_ratio_max: float = 3.2

    # Confirmation and tracking
    confirm_hits: int = 3
    confirm_window: int = 5
    track_roi_expand: int = 70
    track_lost_grace_frames: int = 2
    detect_interval_frames: int = 2
    track_full_rescan_interval_frames: int = 6

    # Candidate debug extraction
    save_candidate_crops: bool = True

    # YOLO backend
    yolo_model: Path = Path("assets/models/tatu_yolo.onnx")
    yolo_input_size: int = 640
    yolo_conf_threshold: float = 0.35
    yolo_nms_threshold: float = 0.45
    yolo_class_names: tuple[str, ...] = ("target",)


@dataclass(slots=True)
class ActionConfig:
    move_key_forward: str = "w"
    move_key_left: str = "a"
    move_key_back: str = "s"
    move_key_right: str = "d"
    attack_button: str = "left"

    click_cps_min: float = 6.0
    click_cps_max: float = 10.0
    attack_hold_ms: int = 40

    aim_deadzone_px: int = 4
    aim_gain_x: float = 0.16
    aim_gain_y: float = 0.14
    aim_max_step_px: int = 20
    move_jitter_px: int = 1
    use_win32_mouse_event: bool = True


@dataclass(slots=True)
class FsmConfig:
    search_scan_interval_s: float = 0.0
    search_pan_interval_s: float = 0.25
    search_pan_step_px: int = 18
    confirm_timeout_s: float = 2.0
    approach_timeout_s: float = 3.0
    engage_timeout_s: float = 8.0
    kill_confirm_timeout_s: float = 2.5
    recover_timeout_s: float = 1.0

    max_retries_per_target: int = 3
    target_bad_cooldown_s: float = 2.0

    approach_engage_min_area: int = 1600
    approach_engage_max_distance_px: int = 95
    approach_center_tolerance_px: int = 34
    kill_absence_frames: int = 5
    lost_to_kill_transition_frames: int = 2


@dataclass(slots=True)
class DebugConfig:
    enabled: bool = True
    overlay_window_name: str = "Tatu Bot Debug"
    dump_root: Path = Path("logs/debug")
    log_file: Path = Path("logs/bot.log")


@dataclass(slots=True)
class BotConfig:
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    actions: ActionConfig = field(default_factory=ActionConfig)
    fsm: FsmConfig = field(default_factory=FsmConfig)
    debug: DebugConfig = field(default_factory=DebugConfig)


def default_config() -> BotConfig:
    cfg = BotConfig()

    # Fallback for existing repository layout
    legacy_template = Path("templates_tatu")
    if legacy_template.exists() and legacy_template.is_dir():
        cfg.vision.template_dir = legacy_template
    elif Path("tatu_template.png").exists():
        cfg.vision.template_dir = Path("tatu_template.png")

    return cfg
