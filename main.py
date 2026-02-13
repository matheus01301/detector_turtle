from __future__ import annotations

import ctypes
import logging
import time
from pathlib import Path

import cv2

from actions import ActionController
from config import BotConfig, default_config
from fsm import BotStateMachine
from vision import ScreenGrabber, create_detector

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


def setup_logging(cfg: BotConfig) -> logging.Logger:
    cfg.debug.log_file.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("tatu_bot")
    log_level = logging.DEBUG if cfg.debug.enabled else logging.INFO
    logger.setLevel(log_level)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(cfg.debug.log_file, encoding="utf-8")
    file_handler.setLevel(log_level)
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(fmt)
    logger.addHandler(console_handler)

    return logger


def run_bot(cfg: BotConfig) -> None:
    logger = setup_logging(cfg)
    detector = create_detector(cfg.vision)
    actions = ActionController(cfg.actions)
    fsm = BotStateMachine(cfg, detector, actions, logger)
    grabber = ScreenGrabber(cfg.capture)

    hotkeys = HotkeyPoller()
    paused = False
    overlay_on = cfg.debug.enabled

    logger.info(
        "bot_started backend=%s templates=%s yolo_model=%s",
        cfg.vision.backend,
        cfg.vision.template_dir,
        cfg.vision.yolo_model,
    )
    logger.info("hotkeys: F8 pause/resume | F9 overlay | F10 exit")

    target_frame_time = 1.0 / max(1, cfg.capture.target_fps)

    try:
        while True:
            loop_start = time.perf_counter()

            if hotkeys.pressed_once(VK_F10):
                logger.info("exit_requested key=F10")
                break
            if hotkeys.pressed_once(VK_F8):
                paused = not paused
                logger.info("pause_toggled paused=%s", paused)
                if paused:
                    actions.release_all()
            if hotkeys.pressed_once(VK_F9):
                overlay_on = not overlay_on
                logger.info("overlay_toggled enabled=%s", overlay_on)
                if not overlay_on:
                    cv2.destroyAllWindows()

            packet = grabber.grab()
            frame = packet.frame_bgr

            if paused:
                if overlay_on:
                    cv2.putText(
                        frame,
                        "PAUSED (F8 resume)",
                        (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.imshow(cfg.debug.overlay_window_name, frame)
                    cv2.waitKey(1)
            else:
                result = fsm.step(frame)
                if overlay_on and result.overlay is not None:
                    cv2.imshow(cfg.debug.overlay_window_name, result.overlay)
                    cv2.waitKey(1)

            elapsed = time.perf_counter() - loop_start
            sleep_for = target_frame_time - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)

    finally:
        fsm.shutdown()
        grabber.close()
        cv2.destroyAllWindows()
        logger.info("bot_stopped")


def main() -> None:
    cfg = default_config()

    # Optional project-local config override
    local_cfg = Path("local_config.py")
    if local_cfg.exists():
        try:
            namespace: dict[str, object] = {}
            exec(local_cfg.read_text(encoding="utf-8"), namespace, namespace)
            if "apply" in namespace and callable(namespace["apply"]):
                cfg = namespace["apply"](cfg)
        except Exception as exc:
            print(f"Falha ao carregar local_config.py: {exc}")

    run_bot(cfg)


if __name__ == "__main__":
    main()
