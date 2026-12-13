"""SceneScript frame sampling and CLIP / text-generation video summarization."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

SCENE_LABELS = [
    "indoor scene", "outdoor scene", "urban street", "forest or nature",
    "beach or ocean", "office or workplace", "home interior", "stadium or arena",
    "restaurant or cafe", "road or highway", "airport or station",
    "classroom or lecture hall", "hospital or medical facility", "kitchen", "bedroom",
    "living room", "parking lot", "people talking or conversation", "person walking",
    "person running", "crowd of people", "fight or conflict", "celebration or party",
    "sports activity", "cooking or food preparation", "driving a vehicle",
    "person using a computer", "meeting or presentation", "dancing or performance",
    "person reading", "exercise or workout", "playing music", "shopping",
    "sleeping or resting", "text or title card on screen", "product or object close-up",
    "map or diagram", "news broadcast", "interview or talking head", "animation or cartoon",
    "night time scene", "aerial or drone shot", "slow motion footage", "close-up of a face",
    "wide establishing shot", "explosion or action sequence", "animal or wildlife",
    "vehicle or car", "food or meal", "music video", "documentary footage",
]
OBJECT_LABELS = [
    "a person", "multiple people", "a car or vehicle", "an animal", "a building",
    "trees or plants", "a screen or monitor", "food", "a phone or device",
    "text or writing", "sports equipment", "a crowd", "water or ocean", "fire or smoke",
]
MOOD_LABELS = [
    "calm and peaceful", "tense and dramatic", "happy and joyful", "dark and mysterious",
    "fast-paced and action-packed", "romantic and intimate", "comedic and funny",
    "sad or emotional", "informational and educational", "suspenseful",
]
DEFAULT_LABELS = SCENE_LABELS + OBJECT_LABELS + MOOD_LABELS


def extract_frames(video_path: str | Path, interval_seconds: float = 2.5,
                   max_frames: int = 60, resize_to: tuple[int, int] = (336, 336)) -> list[dict]:
    """Sample RGB frames with timestamps; OpenCV is imported only when called."""
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Install opencv-python-headless to read video files") from exc
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if interval_seconds <= 0 or max_frames < 1:
        raise ValueError("interval_seconds and max_frames must be positive")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 0
    frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    if fps <= 0:
        capture.release()
        raise ValueError("Video has no readable frame rate")
    duration = frame_count / fps if frame_count else 0.0
    samples = []
    for timestamp in np.arange(0, max(duration, 1 / fps), interval_seconds):
        if len(samples) >= max_frames:
            break
        capture.set(cv2.CAP_PROP_POS_MSEC, float(timestamp * 1000))
        ok, bgr = capture.read()
        if not ok:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, resize_to, interpolation=cv2.INTER_AREA)
        samples.append({"timestamp": float(timestamp), "image": rgb})
    capture.release()
    if not samples:
        raise ValueError("No frames could be sampled")
    return samples


def clip_frame_embeddings(frames: list[dict], clip_model, preprocess, device: str = "cpu") -> list[dict]:
    """Encode sampled frames with the same OpenAI CLIP ViT-B/32 path as the source notebook."""
    try:
        import torch
        from PIL import Image
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Install torch and Pillow to run CLIP encoding") from exc
    output = []
    clip_model.eval()
    with torch.no_grad():
        for frame in frames:
            tensor = preprocess(Image.fromarray(frame["image"])).unsqueeze(0).to(device)
            embedding = clip_model.encode_image(tensor)
            embedding = embedding / embedding.norm(dim=-1, keepdim=True)
            output.append({**frame, "embedding": embedding[0].cpu().numpy()})
    return output


def classify_embeddings(frames: list[dict], clip_model, text_tokens, labels: list[str],
                        device: str = "cpu", top_k: int = 5) -> list[dict]:
    """Rank candidate descriptions using CLIP cosine similarity (zero-shot)."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Install torch to classify with CLIP") from exc
    with torch.no_grad():
        text = clip_model.encode_text(text_tokens.to(device))
        text = text / text.norm(dim=-1, keepdim=True)
        for frame in frames:
            image = torch.as_tensor(frame["embedding"], device=device).float().reshape(1, -1)
            scores = (100.0 * image @ text.T).softmax(dim=-1)[0].cpu().numpy()
            order = np.argsort(scores)[::-1][:top_k]
            frame["labels"] = [(labels[i], float(scores[i])) for i in order]
            frame["top_label"] = frame["labels"][0][0]
            frame["confidence"] = frame["labels"][0][1]
    return frames


def detect_scene_segments(frames: list[dict], threshold: float = 0.18) -> list[dict]:
    """Split at low adjacent-frame embedding cosine similarity."""
    if not frames:
        return []
    starts = [0]
    for idx in range(1, len(frames)):
        left = np.asarray(frames[idx - 1]["embedding"], dtype=float)
        right = np.asarray(frames[idx]["embedding"], dtype=float)
        similarity = float(np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right) + 1e-12))
        if 1.0 - similarity >= threshold:
            starts.append(idx)
    ends = starts[1:] + [len(frames)]
    segments = []
    for number, (start, end) in enumerate(zip(starts, ends), 1):
        group = frames[start:end]
        labels = [f["top_label"] for f in group if f.get("top_label")]
        summary = max(set(labels), key=labels.count) if labels else "visual segment"
        segments.append({"segment": number, "start": group[0]["timestamp"],
                         "end": group[-1]["timestamp"], "summary": summary,
                         "frames": len(group),
                         "mean_confidence": float(np.mean([f.get("confidence", 0) for f in group]))})
    return segments


def generate_segment_summary(segment: dict, tokenizer=None, language_model=None,
                             max_new_tokens: int = 64) -> str:
    """Use FLAN-T5 when supplied; otherwise return the CLIP-observed label verbatim."""
    context = str(segment.get("summary", "visual segment"))
    if tokenizer is None or language_model is None:
        return context
    import torch
    prompt = f"Summarize this video segment using only these visual observations: {context}"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
    device = next(language_model.parameters()).device
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.no_grad():
        generated = language_model.generate(**inputs, max_new_tokens=max_new_tokens)
    return tokenizer.decode(generated[0], skip_special_tokens=True)


def load_models(device: str | None = None, summary_model: str = "google/flan-t5-small"):
    """Load the original CLIP ViT-B/32 encoder and a compact FLAN-T5 summarizer."""
    try:
        import clip
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Install openai-clip, torch, and transformers to load SceneScript models") from exc
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    clip_model, preprocess = clip.load("ViT-B/32", device=device)
    tokenizer = AutoTokenizer.from_pretrained(summary_model)
    language_model = AutoModelForSeq2SeqLM.from_pretrained(summary_model).to(device)
    return {"clip": clip_model, "preprocess": preprocess, "tokenizer": tokenizer,
            "language_model": language_model, "device": device}


def analyze_video(video_path: str | Path, models: dict, interval_seconds: float = 2.5,
                  max_frames: int = 30, scene_threshold: float = 0.18,
                  labels: list[str] | None = None) -> dict:
    """Run frame sampling -> CLIP embedding/zero-shot labels -> segments -> FLAN-T5."""
    try:
        import clip
        import torch
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Install openai-clip and torch to run the full pipeline") from exc
    device = models.get("device", "cpu")
    labels = labels or DEFAULT_LABELS
    frames = clip_frame_embeddings(extract_frames(video_path, interval_seconds, max_frames),
                                   models["clip"], models["preprocess"], device)
    tokens = clip.tokenize([f"a video frame showing {text}" for text in labels])
    frames = classify_embeddings(frames, models["clip"], tokens, labels, device)
    segments = detect_scene_segments(frames, scene_threshold)
    for segment in segments:
        segment["summary"] = generate_segment_summary(segment, models.get("tokenizer"),
                                                       models.get("language_model"))
    from sklearn.decomposition import PCA
    vectors = np.asarray([frame["embedding"] for frame in frames], dtype=float)
    coordinates = PCA(n_components=2).fit_transform(vectors) if len(vectors) > 1 else np.zeros((1, 2))
    visible_frames = []
    for index, frame in enumerate(frames):
        visible_frames.append({"timestamp": frame["timestamp"], "top_label": frame["top_label"],
            "confidence": frame["confidence"], "labels": frame["labels"],
            "pca_x": float(coordinates[index, 0]), "pca_y": float(coordinates[index, 1])})
    return {"frames": [{"timestamp": f["timestamp"], "top_label": f["top_label"],
                        "confidence": f["confidence"], "labels": f["labels"]} for f in frames],
            "frame_images": [frame["image"] for frame in frames],
            "frames_with_embeddings": visible_frames,
            "segments": segments, "duration_sampled": frames[-1]["timestamp"],
            "models": {"vision": "OpenAI CLIP ViT-B/32", "summary": "FLAN-T5"}}
