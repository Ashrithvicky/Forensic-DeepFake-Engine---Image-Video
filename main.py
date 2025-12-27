import os
from src.core.pipeline import DeepFakePipeline

# =========================================================
# CONFIG
# =========================================================
VIDEO_PATH = "data/input/test_video.mp4"
OUTPUT_DIR = "data/output/reports"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# =========================================================
# MAIN
# =========================================================
def main():
    if not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

    print(f"[INFO] Processing video: {VIDEO_PATH}")

    pipeline = DeepFakePipeline(device="cpu")

    # Run detection
    result = pipeline.run_on_video(VIDEO_PATH)

    # ---------------- Output to console ----------------
    print("\n===== DeepFake Detection Report =====")
    print(f"Verdict    : {result['verdict']}")
    print(f"Score      : {result.get('score')}")
    print(f"Confidence : {result['confidence']}")
    print("\nDetails:")
    for name, detail in result["details"].items():
        print(f"  {name}: {detail}")

    # ---------------- Save report ----------------
    video_id = os.path.splitext(os.path.basename(VIDEO_PATH))[0]
    report_path = os.path.join(OUTPUT_DIR, f"{video_id}_report.txt")

    with open(report_path, "w") as f:
        f.write("===== DeepFake Detection Report =====\n")
        f.write(f"Video     : {VIDEO_PATH}\n")
        f.write(f"Verdict   : {result['verdict']}\n")
        f.write(f"Score     : {result.get('score')}\n")
        f.write(f"Confidence: {result['confidence']}\n\n")
        f.write("Details:\n")
        for name, detail in result["details"].items():
            f.write(f"  {name}: {detail}\n")

    print(f"\n[INFO] Report saved to: {report_path}")


if __name__ == "__main__":
    main()
