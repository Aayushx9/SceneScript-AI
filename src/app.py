"""Gradio video upload app backed by SceneScript's CLIP + FLAN-T5 pipeline."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.scenescript import DEFAULT_LABELS, analyze_video, load_models

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_VIDEO = ROOT / "data" / "synthetic-frame-sampling-fixture.webm"


@lru_cache(maxsize=1)
def load_video_models():
    """Load the original CLIP ViT-B/32 and a reduced FLAN-T5-small summarizer."""
    return load_models(summary_model="google/flan-t5-small")


def _plot_results(result):
    frames, segments = result["frames_with_embeddings"], result["segments"]
    times = [frame["timestamp"] for frame in frames]
    confidence = [frame["confidence"] for frame in frames]
    fig_conf, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(times, confidence, marker="o", color="#148ea0")
    ax.set(title="CLIP top-label confidence", xlabel="Time (s)", ylabel="Confidence")
    ax.grid(alpha=.18); fig_conf.tight_layout()

    fig_timeline, ax = plt.subplots(figsize=(8, max(2.5, .45 * len(segments) + 1)))
    for i, segment in enumerate(segments):
        ax.barh(i, max(segment["end"] - segment["start"], .12), left=segment["start"],
                color=plt.cm.tab10(i % 10), height=.58)
        ax.text(segment["start"], i, f"  {segment['summary'][:38]}", va="center", fontsize=8)
    ax.set(title="Timestamped scene segments", xlabel="Time (s)", yticks=[])
    ax.grid(axis="x", alpha=.15); fig_timeline.tight_layout()

    label_scores = {}
    for frame in frames:
        for label, score in frame["labels"][:3]:
            label_scores[label] = label_scores.get(label, 0.0) + score
    top = sorted(label_scores.items(), key=lambda pair: pair[1])[-12:]
    fig_labels, ax = plt.subplots(figsize=(8, 4))
    ax.barh([item[0] for item in top], [item[1] for item in top], color="#5f84c7")
    ax.set(title="Weighted CLIP label frequency", xlabel="Sum of top-three scores")
    ax.grid(axis="x", alpha=.15); fig_labels.tight_layout()

    fig_pca, ax = plt.subplots(figsize=(5.5, 4.4))
    points = ax.scatter([f["pca_x"] for f in frames], [f["pca_y"] for f in frames],
                        c=times, cmap="viridis", s=42)
    ax.set(title="PCA of CLIP frame embeddings", xlabel="PC1", ylabel="PC2")
    fig_pca.colorbar(points, ax=ax, label="Time (s)"); fig_pca.tight_layout()
    return fig_conf, fig_timeline, fig_labels, fig_pca


def analyze_video_upload(video_path, interval, max_frames, threshold):
    if not video_path:
        return "Upload a video first.", {}, None, None, None, None, []
    try:
        result = analyze_video(video_path, load_video_models(), interval_seconds=float(interval),
            max_frames=int(max_frames), scene_threshold=float(threshold), labels=DEFAULT_LABELS)
        text = "\n\n".join(f"**[{s['start']:.1f}s–{s['end']:.1f}s]** {s['summary']}"
                            for s in result["segments"])
        stats = {"sampled_duration_seconds": result["duration_sampled"],
                 "frames_processed": len(result["frames"]), "segments": len(result["segments"]),
                 "vision_model": result["models"]["vision"], "summary_model": result["models"]["summary"],
                 "processing_scope": "Offline batch inference; not real-time."}
        return text, stats, *_plot_results(result), result["frame_images"]
    except Exception as exc:
        return f"Model/video error: {type(exc).__name__}: {exc}", {}, None, None, None, None, []


def build_demo():
    with gr.Blocks(title="SceneScript · video understanding") as demo:
        gr.Markdown("# SceneScript\nUpload a video to run OpenCV frame sampling, CLIP zero-shot labels, scene segmentation, and FLAN-T5 summaries. Model weights download on first inference; this is not a real-time service.")
        with gr.Row():
            with gr.Column(scale=1):
                video = gr.Video(label="Upload video", value=str(SAMPLE_VIDEO) if SAMPLE_VIDEO.exists() else None,
                                 sources=["upload"], height=260)
                interval = gr.Slider(.5, 10, value=1, step=.5, label="Frame interval (seconds)")
                max_frames = gr.Slider(2, 20, value=5, step=1, label="Maximum sampled frames")
                threshold = gr.Slider(.05, .4, value=.18, step=.01, label="Scene-change sensitivity")
                run = gr.Button("Analyze video", variant="primary")
                stats = gr.JSON(label="Model run details")
            with gr.Column(scale=2):
                summary = gr.Markdown(label="Timestamped summary")
                gallery = gr.Gallery(label="Sampled frames", columns=5, height=200)
        with gr.Row():
            confidence = gr.Plot(label="CLIP confidence timeline")
            timeline = gr.Plot(label="Scene timeline")
        with gr.Row():
            labels = gr.Plot(label="Top CLIP labels")
            pca = gr.Plot(label="Embedding PCA")
        run.click(analyze_video_upload, [video, interval, max_frames, threshold],
                  [summary, stats, confidence, timeline, labels, pca, gallery])
        gr.Markdown("The default bundled clip is a generated geometry fixture for smoke testing. Upload real footage for semantic analysis; review all model observations against the video.")
    return demo


if __name__ == "__main__":
    build_demo().launch(server_name="127.0.0.1", server_port=7860, share=False, show_error=True)
