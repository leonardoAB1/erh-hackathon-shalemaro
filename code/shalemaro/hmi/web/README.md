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
- Process: the stations as one joined group of drawn blocks in process
  order (pick area, gripper, inspect, the trays stacked, home). The
  active block is framed in teal and holds the block token, done blocks
  show a check and the chosen tray lights after Decide. Click a block
  for its window (pose, tag binding, strategy, last attempts, camera).
  Under it: block, cycle steps and last events.
- Run bar at the bottom: the only place for Pause, Start, One cycle,
  Stop cycle and Reset.
- Cameras on the right, the active station's camera outlined.

## Files

- `src/types.ts`: snapshot types, by hand from `contracts.py`
- `src/fsm.ts`: mirror of `fsm.py`; keep them in step
- `src/connection.ts`: the reconnecting WebSocket and commands
- `src/process/`: the map, tiles, drawings, station window and cards
