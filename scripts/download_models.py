#!/usr/bin/env python3
"""
download_models.py
Downloads MobileNet SSD model files at Docker build time.
These are the Caffe-based SSD MobileNet files — stable on Jetson Nano
with OpenCV DNN backend (CUDA or CPU fallback).
"""

import os
import sys
import hashlib
import urllib.request

MODELS_DIR = "/app/models"

MODELS = [
    {
        "name": "MobileNetSSD_deploy.prototxt",
        "url": "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt",
        "md5": None,  # No checksum enforcement for prototxt (text file)
    },
    {
        "name": "MobileNetSSD_deploy.caffemodel",
        "url": "https://drive.google.com/uc?export=download&id=0B3gersZ2cHIxRm5PMWRoTkdHdHc",
        # Caffee model mirror (Google Drive may rate limit; we provide fallback)
        "fallback_url": "https://github.com/PINTO0309/MobileNet-SSD-RealSense/raw/master/caffemodel/MobileNetSSD_deploy.caffemodel",
        "md5": None,
    }
]

# Class labels for MobileNet SSD (COCO-derived)
LABELS = [
    "background", "aeroplane", "bicycle", "bird", "boat",
    "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
    "dog", "horse", "motorbike", "person", "pottedplant",
    "sheep", "sofa", "train", "tvmonitor"
]

PERSON_CLASS_ID = 15   # Index of "person" in above list


def download_file(url, dest_path, label=""):
    """Download a file with progress reporting."""
    print(f"[MODEL] Downloading {label or os.path.basename(dest_path)} ...")
    try:
        def reporthook(count, block_size, total_size):
            if total_size > 0:
                percent = int(count * block_size * 100 / total_size)
                sys.stdout.write(f"\r    Progress: {percent}%")
                sys.stdout.flush()

        urllib.request.urlretrieve(url, dest_path, reporthook)
        print(f"\n    Saved → {dest_path}")
        return True
    except Exception as e:
        print(f"\n    [WARN] Download failed: {e}")
        return False


def verify_file(path, min_bytes=1024):
    """Check that a file exists and is not empty / truncated."""
    if not os.path.exists(path):
        return False
    size = os.path.getsize(path)
    if size < min_bytes:
        print(f"    [WARN] File too small ({size} bytes): {path}")
        return False
    return True


def create_labels_file():
    """Persist class labels so runtime code can find them."""
    labels_path = os.path.join(MODELS_DIR, "labels.txt")
    with open(labels_path, "w") as f:
        for label in LABELS:
            f.write(label + "\n")
    print(f"[MODEL] Labels saved → {labels_path}")


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    create_labels_file()

    for model in MODELS:
        dest = os.path.join(MODELS_DIR, model["name"])

        if verify_file(dest, min_bytes=100):
            print(f"[MODEL] Already exists, skipping: {model['name']}")
            continue

        success = download_file(model["url"], dest, model["name"])

        if not success and "fallback_url" in model:
            print(f"[MODEL] Trying fallback URL ...")
            success = download_file(model["fallback_url"], dest, model["name"])

        if not success:
            print(f"[MODEL] FATAL: Could not download {model['name']}")
            print("[MODEL] The system will attempt to download at runtime.")

    # Verify final state
    prototxt = os.path.join(MODELS_DIR, "MobileNetSSD_deploy.prototxt")
    caffemodel = os.path.join(MODELS_DIR, "MobileNetSSD_deploy.caffemodel")

    if verify_file(prototxt, min_bytes=100) and verify_file(caffemodel, min_bytes=1_000_000):
        print("[MODEL] ✓ All model files verified successfully.")
    else:
        print("[MODEL] ⚠ Some model files missing — will retry at runtime.")


if __name__ == "__main__":
    main()
