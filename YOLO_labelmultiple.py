import cv2
import os
from glob import glob

# ---------------- PATHS ----------------
PROJECT = r"C:\Users\jessi\Documents\tum\ML4PD"
IMG_DIR = os.path.join(PROJECT, "dataset", "images", "test")
LBL_DIR = os.path.join(PROJECT, "dataset", "labels", "test")
os.makedirs(LBL_DIR, exist_ok=True)

CLASS_ID = 0  # pingpong_ball
# --------------------------------------

images = sorted(
    glob(os.path.join(IMG_DIR, "*.jpg")) +
    glob(os.path.join(IMG_DIR, "*.jpeg")) +
    glob(os.path.join(IMG_DIR, "*.png"))
)

box = None
drawing = False
boxes = []  # list of finalized boxes for current image

def mouse(event, x, y, flags, param):
    global box, drawing
    if event == cv2.EVENT_LBUTTONDOWN:
        box = [x, y, x, y]
        drawing = True
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        box[2], box[3] = x, y
    elif event == cv2.EVENT_LBUTTONUP:
        box[2], box[3] = x, y
        drawing = False

def to_yolo(x1, y1, x2, y2, w, h):
    x1, x2 = sorted([x1, x2])
    y1, y2 = sorted([y1, y2])
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    xc = x1 + bw / 2
    yc = y1 + bh / 2
    return xc / w, yc / h, bw / w, bh / h

cv2.namedWindow("label")
cv2.setMouseCallback("label", mouse)

for i, img_path in enumerate(images):
    img = cv2.imread(img_path)
    if img is None:
        print(f"⚠️ Could not read: {img_path}")
        continue

    h, w = img.shape[:2]
    box = None
    boxes = []

    while True:
        vis = img.copy()

        # draw finalized boxes
        for (x1, y1, x2, y2) in boxes:
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 0), 2)
            cv2.putText(vis, "pingpong_ball", (x1, max(0, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)

        # draw current in-progress box
        if box:
            cv2.rectangle(vis, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
            cv2.putText(vis, "drag... (press 'a' to add)", (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.putText(
            vis,
            f"{i+1}/{len(images)}  a=add  u=undo  s=save/next  n=no-ball  r=reset  q=quit   boxes={len(boxes)}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.imshow("label", vis)
        k = cv2.waitKey(20) & 0xFF

        if k == ord("q"):
            cv2.destroyAllWindows()
            raise SystemExit

        if k == ord("r"):
            boxes = []
            box = None

        if k == ord("u"):
            if boxes:
                boxes.pop()

        if k == ord("a"):
            # add current box to list, stay on same image
            if box:
                x1, y1, x2, y2 = box
                x1, x2 = sorted([x1, x2])
                y1, y2 = sorted([y1, y2])
                if abs(x2 - x1) > 2 and abs(y2 - y1) > 2:
                    boxes.append((x1, y1, x2, y2))
                box = None

        if k == ord("n"):
            # write empty label file
            lbl_path = os.path.join(
                LBL_DIR,
                os.path.splitext(os.path.basename(img_path))[0] + ".txt"
            )
            open(lbl_path, "w").close()
            break

        if k == ord("s"):
            # save all boxes for this image and go next
            lbl_path = os.path.join(
                LBL_DIR,
                os.path.splitext(os.path.basename(img_path))[0] + ".txt"
            )
            with open(lbl_path, "w") as f:
                for (x1, y1, x2, y2) in boxes:
                    xc, yc, bw, bh = to_yolo(x1, y1, x2, y2, w, h)
                    f.write(f"{CLASS_ID} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")
            break

cv2.destroyAllWindows()
print("Multi-box labeling finished.")
