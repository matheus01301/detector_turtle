from __future__ import annotations

import argparse
import csv
import ctypes
import time
from pathlib import Path

import cv2
import mss
import numpy as np

VK_F6 = 0x75
VK_F7 = 0x76
VK_F8 = 0x77
VK_F9 = 0x78
VK_F10 = 0x79


class HotkeyPoller:
    def __init__(self) -> None:
        self._last: dict[int, bool] = {}

    def pressed_once(self, vk: int) -> bool:
        current = (ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000) != 0
        prev = self._last.get(vk, False)
        self._last[vk] = current
        return current and not prev


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Capture dataset frames for YOLO training from game screen."
    )
    p.add_argument("--out", type=Path, default=Path("dataset_capture"), help="Output root directory")
    p.add_argument("--monitor", type=int, default=1, help="MSS monitor index")
    p.add_argument("--fps", type=float, default=2.0, help="Capture FPS while recording")
    p.add_argument("--width", type=int, default=0, help="Region width (0 = full monitor)")
    p.add_argument("--height", type=int, default=0, help="Region height (0 = full monitor)")
    p.add_argument("--left", type=int, default=0, help="Region left offset")
    p.add_argument("--top", type=int, default=0, help="Region top offset")
    p.add_argument("--no-preview", action="store_true", help="Disable OpenCV preview window")
    return p.parse_args()


def ensure_dirs(root: Path) -> tuple[Path, Path, Path]:
    tatu = root / "images" / "tatu"
    empty = root / "images" / "empty"
    meta = root / "meta"
    tatu.mkdir(parents=True, exist_ok=True)
    empty.mkdir(parents=True, exist_ok=True)
    meta.mkdir(parents=True, exist_ok=True)
    return tatu, empty, meta


def now_name(prefix: str) -> str:
    ts = time.strftime("%Y%m%d_%H%M%S")
    ms = int((time.time() * 1000) % 1000)
    return f"{prefix}_{ts}_{ms:03d}.jpg"


def main() -> None:
    args = parse_args()
    fps = max(0.2, float(args.fps))
    frame_interval = 1.0 / fps

    root = args.out
    tatu_dir, empty_dir, meta_dir = ensure_dirs(root)
    log_csv = meta_dir / "captures.csv"

    hotkeys = HotkeyPoller()
    recording = True
    mode_tatu = True
    single_shot_requested = False

    total_saved = 0
    last_save = 0.0

    with mss.mss() as sct, log_csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if log_csv.stat().st_size == 0:
            writer.writerow(["timestamp", "filename", "class", "monitor", "left", "top", "width", "height"])

        mon = sct.monitors[args.monitor]
        if args.width > 0 and args.height > 0:
            monitor = {
                "left": int(mon["left"] + args.left),
                "top": int(mon["top"] + args.top),
                "width": int(args.width),
                "height": int(args.height),
            }
        else:
            monitor = {
                "left": int(mon["left"]),
                "top": int(mon["top"]),
                "width": int(mon["width"]),
                "height": int(mon["height"]),
            }

        print("Dataset capture started")
        print("F6 toggle class: tatu/empty")
        print("F7 toggle recording pause/resume")
        print("F8 single frame capture")
        print("F9 preview on/off")
        print("F10 exit")

        preview_on = not args.no_preview

        while True:
            loop_start = time.perf_counter()

            if hotkeys.pressed_once(VK_F10):
                print("Stopping capture...")
                break
            if hotkeys.pressed_once(VK_F6):
                mode_tatu = not mode_tatu
                print(f"Class mode: {'tatu' if mode_tatu else 'empty'}")
            if hotkeys.pressed_once(VK_F7):
                recording = not recording
                print(f"Recording: {'ON' if recording else 'OFF'}")
            if hotkeys.pressed_once(VK_F8):
                single_shot_requested = True
            if hotkeys.pressed_once(VK_F9):
                preview_on = not preview_on
                if not preview_on:
                    cv2.destroyAllWindows()

            shot = sct.grab(monitor)
            frame = np.array(shot, dtype=np.uint8)[:, :, :3]

            should_save = False
            now = time.time()
            if single_shot_requested:
                should_save = True
                single_shot_requested = False
            elif recording and (now - last_save) >= frame_interval:
                should_save = True

            if should_save:
                class_name = "tatu" if mode_tatu else "empty"
                out_dir = tatu_dir if mode_tatu else empty_dir
                filename = now_name(class_name)
                path = out_dir / filename
                cv2.imwrite(str(path), frame)
                writer.writerow([
                    f"{now:.3f}",
                    str(path.as_posix()),
                    class_name,
                    args.monitor,
                    monitor["left"],
                    monitor["top"],
                    monitor["width"],
                    monitor["height"],
                ])
                f.flush()
                total_saved += 1
                last_save = now

            if preview_on:
                debug = frame.copy()
                txt = f"class={'tatu' if mode_tatu else 'empty'} rec={'ON' if recording else 'OFF'} saved={total_saved}"
                cv2.putText(debug, txt, (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(
                    debug,
                    "F6 class | F7 rec | F8 shot | F9 preview | F10 exit",
                    (15, 55),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow("Dataset Capture", debug)
                cv2.waitKey(1)

            elapsed = time.perf_counter() - loop_start
            sleep_for = max(0.0, (1.0 / 60.0) - elapsed)
            if sleep_for > 0:
                time.sleep(sleep_for)

    cv2.destroyAllWindows()
    print(f"Done. Total saved: {total_saved}")
    print(f"Images: {root / 'images'}")
    print(f"Metadata: {log_csv}")


if __name__ == "__main__":
    main()
