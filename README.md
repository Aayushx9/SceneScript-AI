# SceneScript: Multimodal Video Understanding

**From sampled frames to timestamped descriptions, with the evidence visible.**

<p align="justify">SceneScript samples a video with OpenCV, compares each frame with a fixed vocabulary using CLIP, looks for scene boundaries in the embeddings, and asks FLAN-T5 to write a summary from those labels. It is batch analysis of uploaded clips, not live video understanding.</p>

![Recorded output from the Gradio application](assets/screenshots/v3/app-dashboard.png)

*Recorded output from the Gradio application*

## Pipeline

```mermaid
flowchart LR
  V[Video] --> F[OpenCV frames] --> C[CLIP ViT-B/32] --> Z[Zero-shot labels]
  C --> E[Embeddings] --> S[Scene segments]
  Z --> T[FLAN-T5]
  S --> T --> O[Timestamped summaries]
```

- **Zero-shot labels:** 75 descriptions, made of 51 scene, 14 object and 10 mood labels.
- **Segmentation:** changes between neighbouring frame embeddings propose boundaries.
- **Summaries:** FLAN-T5 receives text labels, not pixels. The original notebook uses FLAN-T5 Large; the packaged code uses FLAN-T5-small.
- **Embedding analysis:** a PCA projection shows how frames relate.

## Recorded application example

A night-time clip of a deer, analysed at 2.5 s intervals (maximum 40 frames, scene sensitivity 0.18).

| Metric | Result |
|---|---|
| Video duration | 25.0 seconds |
| Processing time | 11.4 seconds |
| Real-time factor | 2.2× |
| Frames processed | 11 |
| Scenes detected | 1 |
| Hardware | CUDA |
| CLIP confidence | 27.2% |

Generated summary: "An animal is running in a night time scene."

Read it with care. The preview shows the deer with its head down, apparently grazing. Confidence is low, and labels such as "person walking" also appear. **One detected scene does not demonstrate multi-scene segmentation.**

![Recorded output: confidence, scene timeline, concepts and PCA](assets/screenshots/v3/app-analytics.png)

*Recorded output: confidence, scene timeline, concepts and PCA*

![Recorded output: run settings in the application](assets/screenshots/v3/app-controls.png)

*Recorded output: run settings in the application*

The original notebook also records a separate 30.4 s sample: 13 frames, one scene, 29.9% mean segment confidence.

![V3 showcase: notebook sample frames filtered by label (static page, not the app)](assets/screenshots/v3/interaction.png)

*V3 showcase: notebook sample frames filtered by label (static page, not the app)*

## Technology

Python, OpenCV, OpenAI CLIP, PyTorch, Transformers, scikit-learn, Pillow, Gradio, pytest.

## Installation and usage

```bash
git clone https://github.com/Aayushx9/SceneScript-AI.git
cd SceneScript-AI
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.demo   # frame-sampling check on a synthetic clip
python -m src.app    # video analyser at http://127.0.0.1:7860
python -m pytest -q
```

Installation needs Git because CLIP comes from GitHub. The first inference downloads model weights. A GPU is optional. The packaged app is not the same interface as the notebook dashboard shown above; for that, run `SceneScript - Video Understanding.ipynb`.

## Project structure

```text
src/         scenescript.py, demo.py, app.py
tests/       unit tests
notebooks/   original and walkthrough notebooks
data/        synthetic test clip
results/     frame-sampling output
docs/        GitHub Pages site
```

## Limitations

- Only the supplied labels can be chosen.
- Sparse sampling can miss short actions, and motion is not modelled.
- Summaries may state details the frames do not support.

## Future work

- Evaluate on annotated videos with several real scene changes.
- Add a low-confidence warning to summaries.
- Compare boundary thresholds against hand-marked cuts.

## Live showcase

[https://aayushx9.github.io/SceneScript-AI/](https://aayushx9.github.io/SceneScript-AI/)

> As checked on 23 December 2026, this address serves an earlier version of the site, with figures from a different run than the ones headlined here. The screenshots in this README come from the newer V3 showcase, which needs to be deployed.

## License

MIT. See [LICENSE](LICENSE). Datasets and pretrained model weights keep their own terms.
