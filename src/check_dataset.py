from pathlib import Path
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_VIDEO_DIR = BASE_DIR / "data" / "raw_videos" / "train"
TRAIN_CSV_DIR = BASE_DIR / "data" / "annotations" / "train_csv"


def clean_numeric_column(series: pd.Series) -> pd.Series:
    """
    Приводит строки вида:
    "2051,8" -> 2051.8
    """
    return pd.to_numeric(
        series.astype(str).str.replace(",", ".", regex=False),
        errors="coerce"
    )


def main():

    video_files = list(TRAIN_VIDEO_DIR.glob("*"))
    csv_files = list(TRAIN_CSV_DIR.glob("*.csv"))

    print(f"\nНайдено train видео: {len(video_files)}")
    print(f"Найдено csv: {len(csv_files)}")

    video_stems = {v.stem for v in video_files}
    csv_stems = {c.stem for c in csv_files}

    print("\nПроверка соответствия...\n")

    missing_csv = video_stems - csv_stems
    missing_video = csv_stems - video_stems

    if missing_csv:
        print("❌ Нет CSV для видео:")
        for item in missing_csv:
            print(item)

    if missing_video:
        print("\n❌ Нет видео для CSV:")
        for item in missing_video:
            print(item)

    if not missing_csv and not missing_video:
        print("✅ Все видео и CSV совпадают")

    print("\n========== СТАТИСТИКА ==========\n")

    total_rows = 0

    for csv_path in csv_files:

        df = pd.read_csv(csv_path)

        # --- чистим bbox ---
        for col in ["x_min", "y_min", "x_max", "y_max"]:
            if col in df.columns:
                df[col] = clean_numeric_column(df[col])

        rows = len(df)
        total_rows += rows

        print(csv_path.stem)
        print(f"  Ценников: {rows}")

        # --- timestamps ---
        if "frame_timestamp" in df.columns:
            ts = clean_numeric_column(df["frame_timestamp"])
            print(f"  Timestamp range: {ts.min()} - {ts.max()}")

        # --- bbox stats ---
        if {"x_min", "y_min", "x_max", "y_max"}.issubset(df.columns):

            widths = df["x_max"] - df["x_min"]
            heights = df["y_max"] - df["y_min"]

            print(f"  Средний bbox width: {widths.mean():.1f}")
            print(f"  Средний bbox height: {heights.mean():.1f}")

        print()

    print(f"Всего объектов: {total_rows}")


if __name__ == "__main__":
    main()