from __future__ import annotations

from config import BotConfig


def apply(cfg: BotConfig) -> BotConfig:
    # Capture region: (left, top, width, height) relative to monitor.
    cfg.capture.monitor_index = 1
    cfg.capture.region = None
    cfg.capture.target_fps = 20

    # Keys and attack cadence.
    cfg.actions.move_key_forward = "w"
    cfg.actions.move_key_left = "a"
    cfg.actions.move_key_back = "s"
    cfg.actions.move_key_right = "d"
    cfg.actions.click_cps_min = 6.0
    cfg.actions.click_cps_max = 9.0

    # Detection thresholds.
    cfg.vision.match_threshold = 0.64
    cfg.vision.color_score_threshold = 0.32
    cfg.vision.texture_anisotropy_max = 0.76
    cfg.vision.wood_stripe_ratio_max = 2.6

    # FSM timings.
    cfg.fsm.approach_timeout_s = 3.0
    cfg.fsm.engage_timeout_s = 8.0
    cfg.fsm.max_retries_per_target = 3

    cfg.debug.enabled = True
    return cfg
