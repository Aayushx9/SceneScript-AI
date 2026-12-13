# SceneScript — AI That Watches Videos

> **Project website: [SceneScript on GitHub Pages](https://aayushx9.github.io/SceneScript-AI/)** — verified live (HTTP 200; title matched on 2026-12-12).  
> Repository: [Aayushx9/SceneScript-AI](https://github.com/Aayushx9/SceneScript-AI)

SceneScript samples frames from a video, compares them with a fixed text-label vocabulary using CLIP, groups frames with a similarity-based scene heuristic, and summarizes the resulting segments with FLAN-T5. It provides an inspectable video-understanding pipeline rather than a claim of real-time video comprehension.

![SceneScript Gradio app after analyzing the bundled video fixture](assets/screenshots/interactive-demo.png)

## Features and workflow

1. Decode and sample frames with OpenCV.
2. Score the configured 75-label vocabulary with CLIP ViT-B/32.
3. Detect candidate scene changes from adjacent frame embeddings.
4. Generate segment text with FLAN-T5 and inspect label/confidence, scene, and embedding visualizations.
- Gradio upload UI for short videos and adjustable sampling parameters.

Model weights download on first inference; allow internet access and storage for the CLIP and text-generation weights. The app uses the smaller `google/flan-t5-small` summarizer.

## Run locally

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -r requirements.txt
python -m src.demo                 # local frame-sampling fixture smoke test
python -m src.app                  # launch at http://127.0.0.1:7860
python -m pytest -q
```

## Notebook

- Walkthrough: [`notebooks/demo.ipynb`](notebooks/demo.ipynb)
- Authored full reference notebook: [open in Google Colab](https://colab.research.google.com/github/Aayushx9/SceneScript-AI/blob/main/notebooks/original-SceneScript---Video-Understanding.ipynb)

Colab can use its GPU runtime where available. Any Gradio share URL is temporary for the notebook session and is not permanent hosting.

## Results and limitations

The bundled geometry video verifies decoding, frame sampling, timestamps, and resizing. It is not a semantic benchmark. The live screenshot reflects actual CLIP/FLAN output on that fixture; generated summaries may be inaccurate or nonsensical and should be checked against the video. CLIP similarity is not object ground truth, scene cuts are heuristic, and FLAN-T5 can overstate the visual evidence. No real-time capability or broad accuracy metric is claimed.

## Credits and license

The implementation uses OpenAI CLIP and Google's FLAN-T5 through their published model/software packages. The project credits Aayush Bharadwaj and retains the repository's MIT license. GitHub Pages is static and does not host video inference.
