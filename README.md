# SceneScript · AI that watches videos

SceneScript preserves the original multimodal sequence: sample video frames with OpenCV, embed them with CLIP ViT-B/32, score the original 75-description vocabulary (51 scene/action/content, 14 object, 10 mood labels), split scenes using adjacent embedding similarity, and optionally summarize segments with FLAN-T5. The pipeline accepts already-loaded models so Colab can use a smaller FLAN-T5 model and a short clip.

**Project site:** `docs/index.html` (not published yet) · **Existing repository:** [Aayushx9/SceneScript-AI](https://github.com/Aayushx9/SceneScript-AI) · **Colab:** pending update of the existing repository; see `notebooks/demo.ipynb`.

![Original project's saved scene timeline](assets/scene_segments.png)

## Reproduce

```bash
python -m pip install -r requirements.txt
python -m src.demo
python -m pytest -q
```

The default offline run creates and samples a small **synthetic geometry video fixture**. It verifies video decoding, frame sampling, timestamps, and resize only; it does not establish semantic video understanding. The notebook includes a full CLIP + FLAN-T5 inference path; model downloads are large and were **not run in the local QA environment**. The original authored notebook, saved diagrams, and original output figures are preserved in this folder.

## Models and limitations

CLIP scores each frame against a supplied text vocabulary (zero-shot similarity, not object ground truth). Similarity-based cuts are heuristic. The text-generation model only summarizes the CLIP observations supplied to it and can still overstate them. No real-time capability is claimed. Historical timing/quality claims in the original source README are not re-verified by the reduced fixture.

The existing project identifies Aayush Bharadwaj as author and carries an MIT license; it is included here. The Pages site is static and does not run video models. See [`DEPLOYMENT.md`](DEPLOYMENT.md).
