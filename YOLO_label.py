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
    glob(os.path.join(IMG_DIR, "*.jpeg"))
)

box = None
drawing = False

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
    bw = x2 - x1
    bh = y2 - y1
    xc = x1 + bw / 2
    yc = y1 + bh / 2
    return xc / w, yc / h, bw / w, bh / h

cv2.namedWindow("label")
cv2.setMouseCallback("label", mouse)

for i, img_path in enumerate(images):
    img = cv2.imread(img_path)
    h, w = img.shape[:2]
    box = None

    while True:
        vis = img.copy()
        if box:
            cv2.rectangle(vis, (box[0], box[1]), (box[2], box[3]), (0,255,0), 2)
            cv2.putText(vis, "pingpong_ball", (box[0], box[1]-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        cv2.putText(vis,
            f"{i+1}/{len(images)}  s=save  n=no-ball  r=reset  q=quit",
            (10,25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        cv2.imshow("label", vis)
        k = cv2.waitKey(20) & 0xFF

        if k == ord("q"):
            cv2.destroyAllWindows()
            quit()

        if k == ord("r"):
            box = None

        if k == ord("n"):
            open(os.path.join(
                LBL_DIR,
                os.path.splitext(os.path.basename(img_path))[0] + ".txt"
            ), "w").close()
            break

        if k == ord("s") and box:
            x1,y1,x2,y2 = box
            xc,yc,bw,bh = to_yolo(x1,y1,x2,y2,w,h)
            lbl_path = os.path.join(
                LBL_DIR,
                os.path.splitext(os.path.basename(img_path))[0] + ".txt"
            )
            with open(lbl_path, "w") as f:
                f.write(f"{CLASS_ID} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")
            break

cv2.destroyAllWindows()
print("Labeling finished.")
