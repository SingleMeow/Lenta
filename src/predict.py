from ultralytics import YOLO


def main():

    model = YOLO("runsprice_detector/weights/best.pt")

    model.predict(
        source="data/yolo/images/val",
        conf=0.25,
        save=True,
        line_width=2
    )


if __name__ == "__main__":
    main()