import numpy as np
import pytest

from src.scenescript import (DEFAULT_LABELS, MOOD_LABELS, OBJECT_LABELS, SCENE_LABELS,
                             detect_scene_segments, extract_frames, generate_segment_summary)


def test_embedding_changes_split_timestamped_segments():
    frames = [
        {"timestamp": 0.0, "embedding": np.array([1.0, 0.0]), "top_label": "office", "confidence": .8},
        {"timestamp": 2.0, "embedding": np.array([.99, .01]), "top_label": "office", "confidence": .7},
        {"timestamp": 4.0, "embedding": np.array([0.0, 1.0]), "top_label": "street", "confidence": .6},
    ]
    segments = detect_scene_segments(frames, threshold=.18)
    assert len(segments) == 2
    assert segments[0]["frames"] == 2 and segments[1]["start"] == 4.0


def test_original_zero_shot_vocabulary_is_preserved():
    assert (len(SCENE_LABELS), len(OBJECT_LABELS), len(MOOD_LABELS), len(DEFAULT_LABELS)) == (51, 14, 10, 75)


def test_invalid_video_path_is_reported():
    pytest.importorskip("cv2")
    with pytest.raises(FileNotFoundError):
        extract_frames("missing-video.mp4")


def test_timestamped_summary_uses_model_device():
    torch = pytest.importorskip("torch")

    class Tokenizer:
        def __call__(self, prompt, **kwargs):
            return {"input_ids": torch.tensor([[1, 2]])}
        def decode(self, output, skip_special_tokens=True):
            return "A person walks through a room."

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.weight = torch.nn.Parameter(torch.zeros(1))
        def generate(self, input_ids, max_new_tokens):
            assert input_ids.device == self.weight.device
            return input_ids

    assert generate_segment_summary({"summary": "person walking"}, Tokenizer(), Model()) == "A person walks through a room."
