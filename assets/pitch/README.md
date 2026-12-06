# Shalemaro pitch

The four slides introduce the challenge, explain the sorting loop, present
station benchmark results and close with the live demo.

Open `index.html` in a browser or serve this directory with any static HTTP
server. The HTML and stylesheet work offline.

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

See “Anomaly detector latency per device” in the
[architecture notes](../../documentation/architecture.md).
