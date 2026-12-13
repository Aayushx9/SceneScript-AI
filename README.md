![SceneScript AI — cinematic frame and semantic sequence analysis](assets/readme/scenescript-banner.svg)

# SceneScript AI · Video Understanding

> **Live project site:** [aayushx9.github.io/SceneScript-AI](https://aayushx9.github.io/SceneScript-AI/) · **Repository:** [Aayushx9/SceneScript-AI](https://github.com/Aayushx9/SceneScript-AI)

SceneScript samples timestamped video frames, ranks each against a fixed text vocabulary with CLIP, estimates scene boundaries from adjacent embeddings, and can summarize the labels with FLAN-T5. It is an offline batch-analysis workflow, not continuous or real-time video understanding.

![SceneScript app showing a video-analysis result](assets/screenshots/interactive-demo.png)

## Analysis path

![SceneScript workflow from video frames through CLIP, approximate cuts, and text summaries](assets/readme/scenescript-workflow.svg)

- OpenCV decodes and samples frames at a configured interval.
- CLIP ViT-B/32 ranks the frames against 75 supplied descriptions.
- Cosine distance between neighboring frame embeddings proposes scene segments.
- FLAN-T5-small summarizes the textual labels/observations supplied to it; it does not receive raw frames.

## Technology stack

Python, OpenCV, OpenAI CLIP, PyTorch, Transformers/FLAN-T5, Pillow, scikit-learn, and Gradio; the project site is static HTML/CSS/JavaScript.

## Demonstration and results

The bundled five-second geometric fixture verifies frame decoding, RGB conversion, resize, and timestamps. Its saved visual output is a **sampling smoke test**, not semantic video evaluation. Full CLIP/FLAN inference works through the local Python app/notebook; the generated captions can still be wrong and require review.

![Actual generated fixture frames at their sampled timestamps](assets/plots/scenescript-frame-sampling.png)

## Run locally

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -r requirements.txt
python -m src.demo                 # generate/sample the geometry fixture
python -m src.app                  # Gradio video analyzer at http://127.0.0.1:7860
python -m pytest -q
```

First model inference downloads CLIP and FLAN-T5 weights. A compatible PyTorch install and sufficient disk/network access are required; GPU is optional.

## Notebook, credits, and license

- [Project walkthrough](notebooks/demo.ipynb) · [Open in Colab](https://colab.research.google.com/github/Aayushx9/SceneScript-AI/blob/main/notebooks/demo.ipynb)
- [Authored source notebook](notebooks/original-SceneScript---Video-Understanding.ipynb)
- **Author:** Aayush Bharadwaj. The implementation uses OpenAI CLIP and Google FLAN-T5 packages/model weights; follow their upstream model/software terms. The project preserves its repository MIT license.

## Limitations

CLIP similarity is not calibrated factual certainty; scene segmentation is heuristic; summaries can overstate the text labels. The static Pages site does not run video inference.
