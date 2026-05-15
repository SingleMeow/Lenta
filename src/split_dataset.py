import random
import shutil
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

IMG_TRAIN = BASE / "data" / "yolo" / "images" / "train"
LBL_TRAIN = BASE / "data" / "yolo" / "labels" / "train"

IMG_VAL = BASE / "data" / "yolo" / "images" / "val"
LBL_VAL = BASE / "data" / "yolo" / "labels" / "val"

# создаём только val папки
IMG_VAL.mkdir(parents=True, exist_ok=True)
LBL_VAL.mkdir(parents=True, exist_ok=True)


def get_pairs():
    pairs = []

    for img in IMG_TRAIN.glob("*.jpg"):
        lbl = LBL_TRAIN / f"{img.stem}.txt"

        if not lbl.exists():
            continue

        pairs.append((img, lbl))

    return pairs


def move_pair(img, lbl, img_out, lbl_out):
    shutil.move(str(img), str(img_out / img.name))
    shutil.move(str(lbl), str(lbl_out / lbl.name))


def main():
    pairs = get_pairs()

    if not pairs:
        raise RuntimeError("❌ no dataset found in train")

    print(f"📦 total pairs: {len(pairs)}")

    random.seed(42)
    random.shuffle(pairs)

    split_idx = int(len(pairs) * 0.8)

    train = pairs[:split_idx]
    val = pairs[split_idx:]

    print(f"🟢 train -> stays in train: {len(train)}")
    print(f"🔵 val -> moved to val: {len(val)}")

    # MOVE only val
    for img, lbl in val:
        move_pair(img, lbl, IMG_VAL, LBL_VAL)

    print("✅ split completed (MOVE mode)")


if __name__ == "__main__":
    main()