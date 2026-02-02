from ultralytics import YOLO
from multiprocessing import freeze_support
import os

def main():
    PROJECT_DIR = r"C:\Users\jessi\Documents\tum\ML4PD"

    MODEL_PATH = os.path.join(
        PROJECT_DIR,
        "runs",
        "yolo11n_pingpong",
        "weights",
        "best.pt"
    )

    DATA_YAML = os.path.join(PROJECT_DIR, "dataset", "data.yaml")

    # Load trained model
    model = YOLO(MODEL_PATH)

    # Validate on validation split
    metrics = model.val(
        data=DATA_YAML,
        split="val",
        imgsz=1280,
        conf=0.25,
        workers=0,
        project=PROJECT_DIR,     # 👈 save inside ML4PD
        name="val_results"       # 👈 folder name
    )

    print("\n===== VALIDATION RESULTS =====")
    print("Precision (mean):", metrics.box.mp)
    print("Recall (mean):", metrics.box.mr)
    print("Accuracy (mAP@0.5):", metrics.box.map50)
    print("mAP@0.5:0.95:", metrics.box.map)
    print("==============================\n")

if __name__ == "__main__":
    freeze_support()
    main()
