# Operator HMI (web)

One live page for the station screen, ISA-101 style. React 19 and
TypeScript, Tailwind CSS 4, framer-motion, Radix primitives and Lucide
icons, built with Vite and served as static files by the HMI server.

## Run

From `code/`:

```
pixi run -e hmi-web hmi-build      # builds dist/
pixi run -e hmi hmi --fake         # serves it on http://localhost:8000
```

For live editing, with the server running, in `code/shalemaro/hmi/web`:

```
pixi exec --spec nodejs --spec pnpm -- pnpm dev
```

- Vite proxies `/ws`, `/stream` and `/api` to `127.0.0.1:8000`;
  `HMI_SERVER` points it elsewhere.
- `?mock=1` runs without a server: `src/mock.ts` walks blocks through
  every station, with a fallback, an operator question, a missing tray
  and alarms of all three priorities.
- Escape stops the arm, like STOP. While a station window is open, Escape
  closes the window only.

## Layout

- Status bar: machine, mode, block, alarms, devices (NE 107), STOP.
- Rail: Process, Performance, Alarms.
- Process: one deck map of the cell in process order. Wide: pick area,
  gripper, inspect, then the trays stacked in one column on the right
  (good, bad, defect), with a full-width Home strip under all of them.
  Narrow: pick area, gripper and inspect, then the trays in a row, then
  Home. Tiles glide to their new place when the arrangement changes.
  Each tile draws its station from above as the overhead camera sees
  it: the black tape square with its bricks, the SO-101 gripper (fixed
  finger, jaw on a pivot), the RealSense over the score, round plates
  with their AprilTag, and the arm in the Home strip with a dot where it
  works. Bricks are 2x4 or 2x2 by type, grey until identified. The
  active tile is framed in teal; a tile with an alert turns amber. Click
  a tile for its window. Last events under the deck. The snapshot
  carries no block positions or arm pose, so brick spots in the square
  and the arm are schematic, and tray bricks are coloured only for
  blocks this page saw placed.
- Drawing board: `?board=1` shows every drawing in every state, light
  and dark.
- Run bar at the bottom: the only place for Pause, Start, One cycle,
  Stop cycle and Reset.
- Cameras on the right, the active station's camera outlined.

## Any window size

The whole UI scales like a slide: every size is in rem and the root font
follows the window's limiting side (16 px at 1920x1080, 21 px at
2560x1460, never under 16 px). On top of that, each part reacts to its
own space through container queries, not the window: the work area (main
panel and cameras), the process panel, the deck and each tile.

- Tall and narrow (half a screen): the cameras leave the side column and
  sit in a row under the deck, which gets the full width.
- Wide and short: one camera at a time, picked with tabs, and the last
  events beside the deck instead of under it.
- A narrow status bar folds Mode, Block and Devices into Details; Machine,
  Alarms and STOP always show.
- Each tile is a title, the drawing filling the middle and the state
  under it. The count chip sits in the drawing's top right corner, or
  beside the drawing in a broad tile. Inspect draws the camera right
  above the score, one group, with the held brick under the lenses.
- The Home strip is as high as its content: the travel box, the motion
  state and the step track. The track never cuts a word: when narrow it
  uses short names (Grasp, ID), then drops the marks, then keeps only the
  running step's name. Times sit under the names; full names, times and
  devices are in each step's tooltip.
- A portrait tile puts the chip above the drawing, and the gripper and
  the inspect camera's view cone grow taller to use the height.
- A small deck hides the state lines; the Home strip drops its state text
  and step times when it is narrow.

## Drawings

Every station is drawn as the real object. `?board=1` shows each drawing
in every state, light and dark; `?options=1` is a dev page with the
design options the current drawings were picked from.

- Brick: flat from above, studs lit from the top left, 2x4 or 2x2.
- Pick area: the black tape square, a teal crosshair on the brick being
  picked.
- Gripper: the SO-101 gripper from the side, with the curved jaw.
- Inspect: the camera bar from above with a view cone that turns teal
  while it looks, and the held brick in it.
- Trays: the plate from above with its AprilTag, bricks in a grid.
- Home: the arm from above as white capsule links, with the black square
  and the plates for context.
- Verdicts: outlined circles with a check, an x or a question mark.

## Files

- `src/types.ts`: snapshot types, by hand from `contracts.py`
- `src/fsm.ts`: mirror of `fsm.py`; keep them in step
- `src/connection.ts`: the reconnecting WebSocket and commands
- `src/process/`: the map, tiles, drawings, station window and cards
