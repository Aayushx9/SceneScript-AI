// SceneScript's site presents saved artifacts. The video element only plays the
// bundled synthetic frame-sampling fixture; Python/CLIP inference runs elsewhere.
const fixture = document.querySelector("video");
if (fixture) fixture.setAttribute("playsinline", "");
