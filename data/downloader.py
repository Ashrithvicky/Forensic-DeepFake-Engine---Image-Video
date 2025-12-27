import os, zipfile, subprocess, sys

DATASET = "xhlulu/dfdc-small"
TARGET_DIR = "data/raw/dfdc_small"

def download_dataset():
    os.makedirs("data/raw", exist_ok=True)
    zip_path = "data/raw/dfdc_small.zip"

    if not os.path.exists(zip_path):
        print(f"[INFO] Downloading {DATASET} from Kaggle...")
        try:
            subprocess.run(["kaggle", "datasets", "download", "-d", DATASET, "-p", "data/raw"], check=True)
        except Exception as e:
            print(f"[ERROR] Kaggle download failed: {e}")
            print("Please make sure Kaggle API is installed and configured. Run: pip install kaggle")
            sys.exit(1)
    else:
        print("[INFO] Dataset already downloaded.")

    print("[INFO] Extracting dataset...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(TARGET_DIR)
    print(f"[INFO] Dataset ready at: {TARGET_DIR}")

if __name__ == "__main__":
    download_dataset()
