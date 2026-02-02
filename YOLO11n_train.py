import os
from multiprocessing import freeze_support
from ultralytics import YOLO

def main():
    PROJECT_DIR = r"C:\Users\jessi\Documents\tum\ML4PD"
    DATA_YAML = os.path.join(PROJECT_DIR, "dataset", "data.yaml")

    model = YOLO("yolo11n.pt")
    model.train(
        data=DATA_YAML,
        epochs=200,
        imgsz=960,
        batch=2,
        project=os.path.join(PROJECT_DIR, "runs"),
        name="yolo11n_pingpong",
        device=0,     # change to "cpu" if no GPU
        workers=0,     # safest on Windows (prevents multiprocessing issues)
        patience=50,
        cache=False,
    )

if __name__ == "__main__":
    freeze_support()
    main()
