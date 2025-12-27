import os
from src.core.pipeline import DeepFakePipeline

# Paths
VIDEO_PATH = "data/input/test_video.mp4"
OUTPUT_DIR = "data/output/reports"

# Ensure output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Initialize and run
pipeline = DeepFakePipeline(device="cpu")

print(f"[INFO] Processing: {VIDEO_PATH}")
result = pipeline.run_on_video(VIDEO_PATH)

# Print results
print("\n===== DeepFake Detection Report =====")
print(f"video_fake_prob          : {result['video_fake_prob']}")
print("component_scores         :")
for k, v in result["component_scores"].items():
    print(f"  {k:40s}: {v}")

# Save report
report_path = os.path.join(OUTPUT_DIR, "report.txt")
with open(report_path, "w") as f:
    f.write("===== DeepFake Detection Report =====\n")
    f.write(f"video_fake_prob: {result['video_fake_prob']}\n")
    f.write("component_scores:\n")
    for k, v in result["component_scores"].items():
        f.write(f"  {k}: {v}\n")

print(f"\nReport saved to: {report_path}")
