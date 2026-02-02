import os
from pathlib import Path
import cv2
from glob import glob


def extract_frames(video_path: str | Path, output_dir: str | Path, fps: int = 1) -> int:
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    frame_idx = 0
    saved = 0
    frame_rate = cap.get(cv2.CAP_PROP_FPS) or fps
    interval = max(1, int(frame_rate / fps))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % interval == 0:
            filename = output_dir / f"frame_{saved:06d}.jpg"
            cv2.imwrite(str(filename), frame)
            saved += 1

        frame_idx += 1

    cap.release()
    return saved


images_dir = r"C:\Users\jessi\Documents\tum\ML4PD\train"     # folder with extracted .jpg
labels_dir = r"C:\Users\jessi\Documents\tum\ML4PD\YOLO"      # output folder for .txt labels (YOLO)
os.makedirs(labels_dir, exist_ok=True)

class_id = 0  # 0 = pingpong_ball
img_exts = ("*.jpg", "*.png", "*.jpeg")
# --------------------------

# Collect images
image_paths = []
for ext in img_exts:
    image_paths.extend(glob(os.path.join(images_dir, ext)))
image_paths = sorted(image_paths)

drawing = False
box = None  # (x1, y1, x2, y2)

def to_yolo(x1, y1, x2, y2, w, h):
    """Convert pixel box to YOLO normalized format."""
    x1, x2 = sorted([x1, x2])
    y1, y2 = sorted([y1, y2])
    bw = x2 - x1
    bh = y2 - y1
    xc = x1 + bw / 2.0
    yc = y1 + bh / 2.0
    return (xc / w, yc / h, bw / w, bh / h)

def mouse_callback(event, x, y, flags, param):
    global drawing, box
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        box = (x, y, x, y)
    elif event == cv2.EVENT_MOUSEMOVE and drawing and box is not None:
        x1, y1, _, _ = box
        box = (x1, y1, x, y)
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        if box is not None:
            x1, y1, _, _ = box
            box = (x1, y1, x, y)

cv2.namedWindow("Label")
cv2.setMouseCallback("Label", mouse_callback)

for i, img_path in enumerate(image_paths):
    img = cv2.imread(img_path)
    if img is None:
        print(f"Warning: could not read {img_path}")
        continue

    h, w = img.shape[:2]
    box = None

    while True:
        vis = img.copy()

        # Draw current box if any
        if box is not None:
            x1, y1, x2, y2 = box
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(vis, "pingpong_ball", (min(x1, x2), max(0, min(y1, y2) - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # HUD
        cv2.putText(vis, f"{i+1}/{len(image_paths)}  s=save  n=no-ball  r=reset  q=quit",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Label", vis)
        key = cv2.waitKey(20) & 0xFF

        # Quit
        if key == ord('q'):
            cv2.destroyAllWindows()
            raise SystemExit

        # Reset box
        if key == ord('r'):
            box = None

        # Mark as no-ball (empty label file)
        if key == ord('n'):
            base = os.path.splitext(os.path.basename(img_path))[0]
            label_path = os.path.join(labels_dir, base + ".txt")
            open(label_path, "w").close()
            print(f"[NO BALL] {label_path}")
            break

        # Save label (requires a box)
        if key == ord('s'):
            if box is None:
                print("Draw a box first, or press 'n' for no-ball.")
                continue

            x1, y1, x2, y2 = box
            # ignore tiny accidental boxes
            if abs(x2 - x1) < 3 or abs(y2 - y1) < 3:
                print("Box too small; redraw.")
                continue

            x_center, y_center, bw, bh = to_yolo(x1, y1, x2, y2, w, h)

            base = os.path.splitext(os.path.basename(img_path))[0]
            label_path = os.path.join(labels_dir, base + ".txt")
            with open(label_path, "w") as f:
                f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {bw:.6f} {bh:.6f}\n")

            print(f"[SAVED] {label_path}")
            break






if __name__ == "__main__":
    # defaults - adjust as needed or pass args
    default_video = Path(r"C:\Users\jessi\Documents\tum\ML4PD\vid_side.mp4")
    default_out = Path(r"C:\Users\jessi\Documents\tum\ML4PD\extracted_frames2")
    try:
        n = extract_frames(default_video, default_out, fps=5)
        print(f"Saved {n} frames.")
    except Exception as e:
        print("ERROR:", e)

    cv2.destroyAllWindows()
    print("Done labeling.")

