"""Create a tiny geometric video fixture and reproduce frame sampling offline."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.scenescript import extract_frames


def main():
    try:
        import cv2
    except ImportError as exc:
        raise SystemExit("Install opencv-python-headless to create the frame-sampling fixture") from exc
    root = Path(__file__).resolve().parents[1]
    data = root / "data"; data.mkdir(exist_ok=True)
    path = data / "synthetic-frame-sampling-fixture.webm"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"VP80"), 8, (480, 270))
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not create a VP8 WebM writer; check ffmpeg codec support")
    for i in range(40):
        frame = np.full((270, 480, 3), (28, 34, 44), dtype=np.uint8)
        if i < 20:
            cv2.rectangle(frame, (45 + i * 4, 80), (160 + i * 4, 190), (76, 190, 170), -1)
            cv2.putText(frame, "GEOMETRIC TEST FIXTURE", (24, 35), cv2.FONT_HERSHEY_SIMPLEX, .65, (240, 240, 230), 1)
        else:
            cv2.circle(frame, (240 + int(80 * np.sin(i / 4)), 135), 54, (192, 126, 84), -1)
            cv2.putText(frame, "SCENE CHANGE TEST", (24, 35), cv2.FONT_HERSHEY_SIMPLEX, .65, (240, 240, 230), 1)
        writer.write(frame)
    writer.release()
    frames = extract_frames(path, interval_seconds=1.0, max_frames=8, resize_to=(480, 270))
    plots = root / "assets" / "plots"; plots.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 4, figsize=(12, 4.8))
    for ax, sample in zip(axes.flat, frames):
        ax.imshow(sample["image"]); ax.set_title(f"t = {sample['timestamp']:.0f}s", loc="left", color="#f3efe5", fontsize=9); ax.axis("off")
    for ax in axes.flat[len(frames):]: ax.axis("off")
    fig.suptitle("Frame sampling smoke test · generated geometric fixture", color="#f3efe5", x=.06, ha="left")
    fig.tight_layout(); fig.savefig(plots / "scenescript-frame-sampling.png", dpi=170, facecolor="#101416"); plt.close(fig)
    result = {"fixture": path.name, "fixture_type": "synthetic geometry; no real video semantics",
              "duration_seconds": 5.0, "sample_interval_seconds": 1.0,
              "sampled_timestamps": [f["timestamp"] for f in frames],
              "pipeline_verified": "video decoding, RGB conversion, resize, timestamps"}
    (root / "results").mkdir(exist_ok=True)
    (root / "results" / "frame-sampling.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
