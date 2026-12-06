# HMI web page

The operator screen for the sorter. A static `index.html` plus one
stylesheet and a little TypeScript with no runtime dependencies. The
server (`shalemaro/hmi/server.py`) serves the build from `dist/`.

## Build and run

From `code/`:

```
pixi run -e hmi-web hmi-build
pixi run -e hmi python -m shalemaro.hmi --fake --videos ../data/videos
```

Open http://127.0.0.1:8000. `--fake` drives a simulated cell with no
robot. `--videos` loops recorded clips as the cameras.

To work on the page with hot reload, run the server as above, then from
this folder run `pnpm dev`. Vite proxies `/ws`, `/stream` and `/api` to
`HMI_SERVER` (default `http://127.0.0.1:8000`).

## How it works

- `index.html`: the whole structure, with `data-f`, `data-t`,
  `data-act` and `data-cmd` hooks. The icons are an inline `<symbol>`
  sprite with Lucide paths (ISC licence)
- `src/hmi.css`: tokens as custom properties for both themes, and all
  the layout. Grids switch with container queries and aspect-ratio
  media. Every size is in rem, from one root font that follows the
  window. No script runs on resize
- `src/ws.ts`: one reconnecting WebSocket. It keeps only the latest
  snapshot and sends commands as JSON with an ack per command
- `src/render.ts`: one `requestAnimationFrame` pass per snapshot. The
  writers in `dom.ts` skip any value that did not change
- `src/drawings.ts`: the station drawings as SVG strings, one static
  drawing per state
- `src/dialogs.ts`: the station window and the enlarged camera, as
  native `<dialog>`s. The Details menu is a native `popover`
- `src/perf.ts`, `src/alarms.ts`, `src/cameras.ts`: the other views
  and the camera column

## Rules

- No motion. No transitions, keyframes, tweening or blinking: a new
  state swaps in a new static drawing
- Never colour alone: every state has a shape or icon and a word
- Contrast of at least 3:1 for every drawing in both themes. Every
  button takes clicks across at least 44 px
- Escape stops the arm, like STOP, unless a dialog or popover is open
