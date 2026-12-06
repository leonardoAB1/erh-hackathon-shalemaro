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

Add `--preview-survey` with `--fake --videos DIR` to run the RGB survey on
`DIR/overhead.mp4` and show its brick colour labels in the Overhead camera.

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
- Normal is neutral (ISA-101): ink and grey for normal states, teal only
  for the one active element, amber and red only for abnormal states.
  Healthy devices draw no symbol; only those to check get NE 107 marks
- Icons are outlined Lucide glyphs in two sizes, `--icon-sm` inline
  with text and `--icon-md` on buttons, the rail and status symbols.
  Machine states are solid ISA-101 shapes (circle, triangle, bars,
  square, and the red diamond for a fault); NE 107 health is a
  pictogram on its color. STOP is the word alone
- The gripper and the arm are traced from the SO-101 CAD
  (`python -m shalemaro.hmi.trace_so101 <so101-follower folder>` writes
  `src/so101.ts`): flat 2D, printed parts light, servos dark, the
  gripper side-on as the operator sees it, the arm in one tone in a
  static pose per step. The camera is a concept drawing seen from the
  side with the block in front. The tape square, and the plate as one
  flat disc with its AprilTag beside it, as on the table
- Contrast of at least 3:1 for every drawing in both themes. Every
  button takes clicks across at least 44 px
- Escape stops the arm, like STOP, unless a dialog or popover is open
