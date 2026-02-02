import os
import cv2
import numpy as np
from ultralytics import YOLO

def detect_and_draw_two_images(
    image_folder,
    model_path,
    out_folder,
    class_id=0,
    conf=0.1,
    device=0
):
    os.makedirs(out_folder, exist_ok=True)

    image_files = sorted([
        f for f in os.listdir(image_folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])
    if len(image_files) < 2:
        raise ValueError("Need at least two images in the folder.")

    # pick first two images
    paths = [os.path.join(image_folder, image_files[0]),
             os.path.join(image_folder, image_files[1])]

    imgs = [cv2.imread(p) for p in paths]
    if any(im is None for im in imgs):
        raise ValueError("Failed to read one of the images. Check file paths.")

    model = YOLO(model_path)
    results = model.predict(imgs, conf=conf, device=device, verbose=False)

    def best_bbox_xyxy(result):
        """Best bbox (highest conf) for class_id in xyxy pixels, or None."""
        if result.boxes is None or len(result.boxes) == 0:
            return None
        boxes = result.boxes
        cls = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        xyxy = boxes.xyxy.cpu().numpy()

        idx = np.where(cls == class_id)[0]
        if len(idx) == 0:
            return None
        best = idx[np.argmax(confs[idx])]
        return xyxy[best]  # x1,y1,x2,y2

    def xyxy_to_cxcywh(b):
        x1, y1, x2, y2 = map(float, b)
        w = x2 - x1
        h = y2 - y1
        cx = x1 + w / 2.0
        cy = y1 + h / 2.0
        return cx, cy, w, h

    outputs = []
    for i, (img, res, fname) in enumerate(zip(imgs, results, image_files[:2])):
        bbox = best_bbox_xyxy(res)
        if bbox is None:
            print(f"{fname}: No detection for class_id={class_id}")
            outputs.append(None)
            continue

        cx, cy, w, h = xyxy_to_cxcywh(bbox)
        x1, y1, x2, y2 = bbox
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        cx_i, cy_i = int(round(cx)), int(round(cy))

        # Draw bbox + center
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.circle(img, (cx_i, cy_i), 4, (0, 0, 255), -1)

        # Put text (pixel coords)
        text = f"cx={cx:.1f}, cy={cy:.1f}, w={w:.1f}, h={h:.1f}"
        cv2.putText(img, text, (max(10, x1), max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        out_path = os.path.join(out_folder, f"annotated_{fname}")
        cv2.imwrite(out_path, img)

        print(f"{fname} -> (cx, cy, w, h) = ({cx:.2f}, {cy:.2f}, {w:.2f}, {h:.2f})")
        print("Saved:", out_path)

        outputs.append((cx, cy, w, h))

    return outputs[0], outputs[1]


if __name__ == "__main__":
    PROJECT_DIR = r"C:\Users\jessi\Documents\tum\ML4PD"
    IMAGE_FOLDER = os.path.join(PROJECT_DIR, "dataset", "images", "test")
    MODEL_PATH = os.path.join(PROJECT_DIR, "runs", "yolov8n_pingpong", "weights", "best.pt")
    OUT_FOLDER = os.path.join(PROJECT_DIR, "dataset", "outputs_3d")

    b1, b2 = detect_and_draw_two_images(
        image_folder=IMAGE_FOLDER,
        model_path=MODEL_PATH,
        out_folder=OUT_FOLDER,
        class_id=0,
        conf=0.1,
        device=0
    )

    print("Image1 bbox:", b1)
    print("Image2 bbox:", b2)
