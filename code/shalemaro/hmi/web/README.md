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
- Process: one deck map of the cell, a grid of flat tiles sized and
  placed like the real stations: pick area, gripper and inspect, then the
  trays in front, and a full-width Home strip under all of them (a
  top-view travel box with a dot where the arm works, its state and the
  cycle steps). Each tile
  draws a live schematic of what it holds: blocks left in the black
  square, the jaws open or closed on the brick, the score against the
  limit, one square per block placed on each tray. The active tile is
  framed in teal; a tile with an alert turns amber. Click a tile for its
  window (pose, tag binding, strategy, last attempts, camera). Last
  events under the deck. The snapshot carries no block positions or arm
  pose, so the marks in the square and the travel box are schematic, and
  tray squares are coloured only for blocks this page saw placed.
- Run bar at the bottom: the only place for Pause, Start, One cycle,
  Stop cycle and Reset.
- Cameras on the right, the active station's camera outlined.

## Any window size

Each part reacts to its own space through container queries, not the
window: the work area (main panel and cameras), the process panel, the
deck and each tile.

- Tall and narrow (half a screen): the cameras leave the side column and
  sit in a row under the deck, which gets the full width.
- Wide and short: one camera at a time, picked with tabs, and the last
  events beside the deck instead of under it.
- A narrow status bar folds Mode, Block and Devices into Details; Machine,
  Alarms and STOP always show.
- A small deck hides the state lines; the Home strip drops its state text
  and step times when it is narrow. Pictures scale with their tile.
- Type grows a little above full HD (the root size is a clamp()).

## Files

- `src/types.ts`: snapshot types, by hand from `contracts.py`
- `src/fsm.ts`: mirror of `fsm.py`; keep them in step
- `src/connection.ts`: the reconnecting WebSocket and commands
- `src/process/`: the map, tiles, drawings, station window and cards
