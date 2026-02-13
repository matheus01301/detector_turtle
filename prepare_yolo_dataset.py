from __future__ import annotations

import argparse
import random
import shutil
from dataclasses import dataclass
from pathlib import Path

VALID_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(slots=True)
class ImageItem:
    image_path: Path
    label_path: Path | None
    class_name: str


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare YOLO dataset from dataset_capture folders.")
    p.add_argument("--capture-root", type=Path, default=Path("dataset_capture"))
    p.add_argument("--labels-dir", type=Path, default=Path("dataset_capture/labels/tatu"))
    p.add_argument("--out", type=Path, default=Path("dataset"))
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--class-name", type=str, default="tatu")
    p.add_argument("--copy-empty", action="store_true", help="Include empty images as negatives (recommended)")
    p.add_argument("--allow-missing-labels", action="store_true", help="Keep tatu images even without txt label (not recommended)")
    return p.parse_args()


def find_images(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VALID_IMG_EXTS])


def build_label_index(labels_dir: Path) -> dict[str, Path]:
    idx: dict[str, Path] = {}
    if not labels_dir.exists():
        return idx
    for p in labels_dir.rglob("*.txt"):
        idx[p.stem] = p
    return idx


def ensure_layout(out: Path) -> None:
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)


def write_data_yaml(out: Path, class_name: str) -> None:
    yaml_path = out / "data.yaml"
    content = (
        f"path: {out.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        f"  0: {class_name}\n"
    )
    yaml_path.write_text(content, encoding="utf-8")


def copy_item(item: ImageItem, out: Path, split: str) -> None:
    img_dst = out / "images" / split / item.image_path.name
    label_dst = out / "labels" / split / f"{item.image_path.stem}.txt"

    shutil.copy2(item.image_path, img_dst)

    if item.label_path is not None and item.label_path.exists():
        shutil.copy2(item.label_path, label_dst)
    else:
        # Negative sample or missing annotation: create empty label file.
        label_dst.write_text("", encoding="utf-8")


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    tatu_dir = args.capture_root / "images" / "tatu"
    empty_dir = args.capture_root / "images" / "empty"

    tatu_images = find_images(tatu_dir)
    empty_images = find_images(empty_dir)

    if not tatu_images:
        raise SystemExit(f"Nenhuma imagem em {tatu_dir}")

    label_index = build_label_index(args.labels_dir)

    items: list[ImageItem] = []
    missing_labels = 0

    for img in tatu_images:
        label = label_index.get(img.stem)
        if label is None:
            missing_labels += 1
            if not args.allow_missing_labels:
                continue
        items.append(ImageItem(image_path=img, label_path=label, class_name=args.class_name))

    if args.copy_empty:
        for img in empty_images:
            items.append(ImageItem(image_path=img, label_path=None, class_name="empty"))

    if not items:
        raise SystemExit(
            "Nenhum item selecionado. Verifique se labels do tatu foram exportados para --labels-dir "
            "ou use --allow-missing-labels (nao recomendado)."
        )

    random.shuffle(items)
    val_count = int(len(items) * max(0.05, min(0.5, args.val_ratio)))
    val_set = items[:val_count]
    train_set = items[val_count:]

    if args.out.exists():
        shutil.rmtree(args.out)
    ensure_layout(args.out)

    for item in train_set:
        copy_item(item, args.out, "train")
    for item in val_set:
        copy_item(item, args.out, "val")

    write_data_yaml(args.out, args.class_name)

    print("Dataset YOLO pronto")
    print(f"- total items: {len(items)}")
    print(f"- train: {len(train_set)}")
    print(f"- val: {len(val_set)}")
    print(f"- tatu images: {len(tatu_images)}")
    print(f"- empty images: {len(empty_images)}")
    print(f"- missing tatu labels: {missing_labels}")
    print(f"- data yaml: {(args.out / 'data.yaml').as_posix()}")


if __name__ == "__main__":
    main()
