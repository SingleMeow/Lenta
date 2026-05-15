from pathlib import Path
import shutil

BASE = Path("D:/Lenta")

VAL_IMG = BASE / "data/yolo/images/val"
VAL_LBL = BASE / "data/yolo/labels/val"

def clear_folder(folder: Path, pattern="*"):
    if not folder.exists():
        print(f"⚠️ skip (not exists): {folder}")
        return

    files = list(folder.glob(pattern))
    print(f"🧹 clearing {folder} → {len(files)} files")

    for f in files:
        try:
            if f.is_file():
                f.unlink()
            else:
                shutil.rmtree(f)
        except Exception as e:
            print(f"❌ failed: {f} → {e}")

clear_folder(VAL_IMG, "*.jpg")
clear_folder(VAL_LBL, "*.txt")

print("✅ val cleaned")