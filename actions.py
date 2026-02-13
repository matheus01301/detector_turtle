from __future__ import annotations

import ctypes
import random
import time
from dataclasses import dataclass

import pyautogui

from config import ActionConfig


@dataclass(slots=True)
class AimError:
    dx: int
    dy: int


class ActionController:
    def __init__(self, cfg: ActionConfig) -> None:
        self.cfg = cfg
        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0.0

        self._pressed: dict[str, bool] = {
            cfg.move_key_forward: False,
            cfg.move_key_left: False,
            cfg.move_key_back: False,
            cfg.move_key_right: False,
        }
        self._attack_down = False
        self._last_attack_ts = 0.0
        self._next_attack_interval = self._sample_attack_interval()

    def _move_mouse_rel(self, dx: int, dy: int) -> None:
        if dx == 0 and dy == 0:
            return
        if self.cfg.use_win32_mouse_event:
            # Works better in some fullscreen/raw-input paths on Windows.
            ctypes.windll.user32.mouse_event(0x0001, int(dx), int(dy), 0, 0)
        else:
            pyautogui.moveRel(int(dx), int(dy), duration=0)

    def _sample_attack_interval(self) -> float:
        cps = random.uniform(self.cfg.click_cps_min, self.cfg.click_cps_max)
        return 1.0 / max(1.0, cps)

    def set_move(self, *, forward: bool, left: bool, back: bool, right: bool) -> None:
        self._set_key(self.cfg.move_key_forward, forward)
        self._set_key(self.cfg.move_key_left, left)
        self._set_key(self.cfg.move_key_back, back)
        self._set_key(self.cfg.move_key_right, right)

    def stop_move(self) -> None:
        self.set_move(forward=False, left=False, back=False, right=False)

    def _set_key(self, key: str, pressed: bool) -> None:
        if self._pressed.get(key, False) == pressed:
            return
        if pressed:
            pyautogui.keyDown(key)
        else:
            pyautogui.keyUp(key)
        self._pressed[key] = pressed

    def aim_towards(self, err: AimError) -> None:
        deadzone = self.cfg.aim_deadzone_px
        dx = 0
        dy = 0

        if abs(err.dx) > deadzone:
            dx = int(err.dx * self.cfg.aim_gain_x)
        if abs(err.dy) > deadzone:
            dy = int(err.dy * self.cfg.aim_gain_y)

        if dx == 0 and abs(err.dx) > deadzone:
            dx = 1 if err.dx > 0 else -1
        if dy == 0 and abs(err.dy) > deadzone:
            dy = 1 if err.dy > 0 else -1

        max_step = self.cfg.aim_max_step_px
        dx = max(-max_step, min(max_step, dx))
        dy = max(-max_step, min(max_step, dy))

        jitter = self.cfg.move_jitter_px
        if jitter > 0:
            dx += random.randint(-jitter, jitter)
            dy += random.randint(-jitter, jitter)

        if dx != 0 or dy != 0:
            self._move_mouse_rel(dx, dy)

    def nudge_mouse(self, dx: int, dy: int = 0) -> None:
        self._move_mouse_rel(int(dx), int(dy))

    def engage_tick(self, now: float | None = None) -> bool:
        if now is None:
            now = time.time()
        if (now - self._last_attack_ts) < self._next_attack_interval:
            return False

        self._last_attack_ts = now
        self._next_attack_interval = self._sample_attack_interval()

        if not self._attack_down:
            pyautogui.mouseDown(button=self.cfg.attack_button)
            self._attack_down = True

        hold_s = max(0.01, self.cfg.attack_hold_ms / 1000.0)
        time.sleep(hold_s)
        pyautogui.mouseUp(button=self.cfg.attack_button)
        self._attack_down = False
        return True

    def stop_attack(self) -> None:
        if self._attack_down:
            pyautogui.mouseUp(button=self.cfg.attack_button)
            self._attack_down = False

    def release_all(self) -> None:
        self.stop_attack()
        for key, pressed in list(self._pressed.items()):
            if pressed:
                pyautogui.keyUp(key)
                self._pressed[key] = False
