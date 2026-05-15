from pathlib import Path

BASE = Path("D:/Lenta")

print("train imgs:", len(list((BASE / "data/yolo/images/train").glob("*.jpg"))))
print("val imgs:", len(list((BASE / "data/yolo/images/val").glob("*.jpg"))))

print("train lbl:", len(list((BASE / "data/yolo/labels/train").glob("*.txt"))))
print("val lbl:", len(list((BASE / "data/yolo/labels/val").glob("*.txt"))))