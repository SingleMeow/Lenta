import cv2
from pathlib import Path


VIDEO_DIR = Path("data/raw_videos/train")
FRAME_DIR = Path("data/frames/train")


FRAME_DIR.mkdir(parents=True, exist_ok=True)


def extract(video_path, step=10):
    cap = cv2.VideoCapture(str(video_path))

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_id = 0
    saved = 0

    video_name = video_path.stem
    out_dir = FRAME_DIR / video_name
    out_dir.mkdir(exist_ok=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_id % step == 0:
            cv2.imwrite(str(out_dir / f"{frame_id}.jpg"), frame)
            saved += 1

        frame_id += 1

    cap.release()
    print(f"{video_name}: saved {saved} frames")


def main():
    videos = list(VIDEO_DIR.glob("*.mp4"))

    for v in videos:
        extract(v, step=10)


if __name__ == "__main__":
    main()