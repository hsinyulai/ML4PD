import os
import random
import shutil
from glob import glob

# -------------------- CONFIG --------------------
images_dir = r"C:\Users\jessi\Documents\tum\ML4PD\extracted_frames"     # where your extracted images are
labels_dir = r"C:\Users\jessi\Documents\tum\ML4PD\extracted_frames "    # folder with YOLO label txt files (or same as images if using empty labels)
out_root   = "dataset"                  # output YOLO dataset root
create_empty_labels = True  # set to True to create empty label files if missing

train_ratio = 0.7
val_ratio   = 0.2
test_ratio  = 0.1

seed = 42
image_exts = (".jpg", ".jpeg", ".png")

class_names = ["pingpong_ball"]         # class 0
# ------------------------------------------------

assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-9, "Ratios must sum to 1."

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

# Create output dirs
for split in ["train", "val", "test"]:
    ensure_dir(os.path.join(out_root, "images", split))
    ensure_dir(os.path.join(out_root, "labels", split))

# Collect image paths
all_images = []
for ext in image_exts:
    all_images += glob(os.path.join(images_dir, f"*{ext}"))
all_images = sorted(all_images)

if not all_images:
    raise FileNotFoundError(f"No images found in {images_dir}")

# Shuffle reproducibly
random.seed(seed)
random.shuffle(all_images)

n = len(all_images)
n_train = int(n * train_ratio)
n_val = int(n * val_ratio)
n_test = n - n_train - n_val  # remainder

splits = {
    "train": all_images[:n_train],
    "val":   all_images[n_train:n_train + n_val],
    "test":  all_images[n_train + n_val:]
}

print(f"Total images: {n}")
print(f"Train: {len(splits['train'])}, Val: {len(splits['val'])}, Test: {len(splits['test'])}")

def copy_pair(img_path: str, split: str):
    base = os.path.splitext(os.path.basename(img_path))[0]
    label_path = os.path.join(labels_dir, base + ".txt")

    # Copy image
    dst_img = os.path.join(out_root, "images", split, os.path.basename(img_path))
    shutil.copy2(img_path, dst_img)

    # Copy label or create empty label
    dst_lbl = os.path.join(out_root, "labels", split, base + ".txt")
    if os.path.exists(label_path):
        shutil.copy2(label_path, dst_lbl)
    else:
        if create_empty_labels:
            open(dst_lbl, "w").close()
        else:
            # If you prefer: skip unlabeled images entirely
            # (but then you must also skip copying the image)
            raise FileNotFoundError(f"Missing label for {img_path}: expected {label_path}")

# Copy all
for split, imgs in splits.items():
    for p in imgs:
        copy_pair(p, split)

# Write data.yaml
yaml_path = os.path.join(out_root, "data.yaml")
with open(yaml_path, "w", encoding="utf-8") as f:
    f.write(f"path: {os.path.abspath(out_root)}\n")
    f.write("train: images/train\n")
    f.write("val: images/val\n")
    f.write("test: images/test\n\n")
    f.write("names:\n")
    for i, name in enumerate(class_names):
        f.write(f"  {i}: {name}\n")

print(f"Done. Wrote: {yaml_path}")
