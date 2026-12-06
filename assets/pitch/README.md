# Shalemaro pitch

The ten slides introduce the picking task and edge deployment goal,
explain the adaptability and safety challenges and the sorting loop,
highlight object detection, VLA and Anomalib, show data collection in
Studio and cloud training, show how calibration and IK
place the brick in its bin with minimum-jerk motion, compare inference time
per device, list the training and inference optimisations, and close
with the live demo.

Open `index.html` in a browser or serve this directory with any static HTTP
server. The HTML and stylesheet work offline.

The cover arm illustration uses the HMI's SO-101 CAD outline in its pick pose.

Edit `index.html` and `pitch.css`, then rebuild the PDF from the repository
root with Chrome or Chromium:

```sh
google-chrome --headless --no-pdf-header-footer \
  --print-to-pdf="$PWD/assets/pitch/shalemaro-pitch.pdf" \
  "$PWD/assets/pitch/index.html"
```

Replace `google-chrome` with your Chromium executable if needed. The
browser's **Print** → **Save as PDF** dialog also works. Disable headers and
footers and enable background graphics.

The third and fourth slides use a left-to-right Mermaid render of the
[Cycle state machine](../../documentation/diagrams/cycle.mmd). The fourth slide
adds transparent overlays for object detection, VLA and Anomalib.

The placing slide uses an overhead overlay from the first calibration run
(`calib-overhead.png`). Runtime numbers come from
[architecture.md](../../documentation/architecture.md).
