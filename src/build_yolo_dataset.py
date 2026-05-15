import cv2
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

VIDEO_DIR = BASE_DIR / "data" / "raw_videos" / "train"
CSV_DIR = BASE_DIR / "data" / "annotations" / "train_csv"

OUT_IMG = BASE_DIR / "data" / "yolo" / "images" / "train"
OUT_LBL = BASE_DIR / "data" / "yolo" / "labels" / "train"

OUT_IMG.mkdir(parents=True, exist_ok=True)
OUT_LBL.mkdir(parents=True, exist_ok=True)


def clean_df(df):
    cols = ["x_min", "y_min", "x_max", "y_max", "frame_timestamp"]

    for c in cols:
        df[c] = (
            df[c].astype(str)
            .str.replace(",", ".", regex=False)
            .str.replace(" ", "", regex=False)
        )
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["frame_timestamp"])
    df = df.sort_values("frame_timestamp").reset_index(drop=True)
    return df


def bbox_to_yolo(xmin, ymin, xmax, ymax, w, h):
    x_c = (xmin + xmax) / 2 / w
    y_c = (ymin + ymax) / 2 / h
    bw = (xmax - xmin) / w
    bh = (ymax - ymin) / h
    return x_c, y_c, bw, bh


def get_bbox(df, ts):
    valid = df[df["frame_timestamp"] <= ts]
    if len(valid) == 0:
        return None
    return valid.iloc[-1]


def process(video_path, csv_path):

    df = clean_df(pd.read_csv(csv_path))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"❌ cannot open {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0:
        print(f"❌ invalid FPS")
        return

    video_name = video_path.stem

    frame_id = 0
    saved = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        ts = (frame_id / fps) * 1000
        row = get_bbox(df, ts)

        if row is None:
            frame_id += 1
            continue

        xmin, ymin, xmax, ymax = row["x_min"], row["y_min"], row["x_max"], row["y_max"]

        if any(pd.isna([xmin, ymin, xmax, ymax])):
            frame_id += 1
            continue

        x_c, y_c, bw, bh = bbox_to_yolo(xmin, ymin, xmax, ymax, w, h)

        if bw <= 0 or bh <= 0:
            frame_id += 1
            continue

        img_name = f"{video_name}_{frame_id:06d}.jpg"
        lbl_name = f"{video_name}_{frame_id:06d}.txt"

        img_path = OUT_IMG / img_name
        lbl_path = OUT_LBL / lbl_name

        ok = cv2.imwrite(str(img_path), frame)

        if not ok:
            print(f"❌ write failed: {img_path}")
            break

        with open(lbl_path, "w") as f:
            f.write(f"0 {x_c:.6f} {y_c:.6f} {bw:.6f} {bh:.6f}\n")

        saved += 1
        frame_id += 1

    cap.release()
    print(f"✅ {video_name}: saved {saved} samples")


def main():
    videos = list(VIDEO_DIR.glob("*.mp4"))
    print(f"📦 Found videos: {len(videos)}")

    for v in videos:
        csv = CSV_DIR / f"{v.stem}.csv"
        if csv.exists():
            process(v, csv)
        else:
            print(f"⚠️ missing CSV {csv.name}")


if __name__ == "__main__":
    main()