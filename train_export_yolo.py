from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train YOLO and export ONNX for the bot.")
    p.add_argument("--data", type=Path, default=Path("dataset/data.yaml"))
    p.add_argument("--model", type=str, default="yolov8n.pt")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--project", type=str, default="runs")
    p.add_argument("--name", type=str, default="tatu")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--copy-to", type=Path, default=Path("assets/models/tatu_yolo.onnx"))
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if not args.data.exists():
        raise SystemExit(f"Arquivo data.yaml nao encontrado: {args.data}")

    model = YOLO(args.model)
    result = model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        device=args.device,
    )

    best_pt = Path(result.save_dir) / "weights" / "best.pt"
    if not best_pt.exists():
        raise SystemExit(f"best.pt nao encontrado em {best_pt}")

    trained = YOLO(str(best_pt))
    export_path = Path(trained.export(format="onnx", imgsz=args.imgsz))

    args.copy_to.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(export_path, args.copy_to)

    print("Treino e export concluidos")
    print(f"best.pt: {best_pt.as_posix()}")
    print(f"onnx: {export_path.as_posix()}")
    print(f"copiado para: {args.copy_to.as_posix()}")


if __name__ == "__main__":
    main()
