# Deploy the SceneScript project site

1. Push this project's contents to the existing [SceneScript-AI repository](https://github.com/Aayushx9/SceneScript-AI), retaining original notebooks/assets and history.
2. In GitHub, open **Settings → Pages**.
3. Select **Deploy from a branch**, choose the default branch and `/docs`, then save.
4. Copy the URL shown in Pages settings after the first successful build. This workspace has not published the site.
5. Verify the video fixture, archived result figures, and notebook links under the Pages subpath.

The static page does not run CLIP/FLAN-T5. Run the Python notebook or `python -m src.demo`; model downloads are optional and described there.
