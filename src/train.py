from ultralytics import YOLO


def main():

    model = YOLO("yolov8n.pt")

    model.train(
        data="D:/Lenta/data/yolo/dataset.yaml",

        epochs=50,

        imgsz=1280,

        batch=4,

        device=0,

        workers=2,

        cache=False,

        project="D:/Lenta/runs",
        name="price_detector",
    )


if __name__ == "__main__":
    main()