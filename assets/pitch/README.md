# Shalemaro pitch

The eleven slides introduce the picking task and edge deployment goal, explain
the adaptability and safety challenges and the sorting loop, highlight object
detection, VLA and Anomalib, describe how we recorded SmolVLA
demonstrations, cover the inspection datasets, brick detection and anomaly
scoring, compare laptop inference latency across CPU, iGPU and NPU, and close
with the live demo. See the
[inspection methodology and station results](../../documentation/anomaly-detection.md)
and the [architecture benchmarks](../../documentation/architecture.md) for
the underlying measurements.

Open `index.html` in a browser or serve this directory with any static HTTP
server. The HTML and stylesheet work offline.

The cover arm illustration uses the HMI's SO-101 CAD outline in its pick pose.
The five-position recording grid comes from the Brick Inspection Methodology
slides.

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
