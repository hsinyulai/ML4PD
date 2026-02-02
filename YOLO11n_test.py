from ultralytics import YOLO
from multiprocessing import freeze_support
import os


def main():
    PROJECT_DIR = r"C:\Users\jessi\Documents\tum\ML4PD"

    MODEL_PATH = os.path.join(
        PROJECT_DIR,
        "runs",
        "yolo11n_pingpong3",
        "weights",
        "best.pt"
    )

    DATA_YAML = os.path.join(PROJECT_DIR, "dataset", "data.yaml")

    model = YOLO(MODEL_PATH)

    metrics = model.val(
        data=DATA_YAML,
        split="test",       
        device=0,
        workers=0,
        conf=0.1,            # keep low for small objects
        project=PROJECT_DIR,
        name="test_eval_yolo11n",
    )


    # --- SPEED & FPS ---
    speed = metrics.speed
    print("Speed breakdown (ms):", speed)

    if "inference" in speed and speed["inference"] > 0:
        fps = 1000 / speed["inference"]
        print(f"Inference time: {speed['inference']:.2f} ms")
        print(f"FPS:            {fps:.2f}")
    else:
        print("Inference speed not available")

    # Box detection metrics
    precision = metrics.box.mp       # mean precision
    recall = metrics.box.mr          # mean recall
    map50 = metrics.box.map50        # mAP@0.5
    map5095 = metrics.box.map        # mAP@0.5:0.95

    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"mAP@50:    {map50:.4f}")
    print(f"mAP@50-95: {map5095:.4f}")
    #print(metrics)

if __name__ == "__main__":
    freeze_support()
    main()
