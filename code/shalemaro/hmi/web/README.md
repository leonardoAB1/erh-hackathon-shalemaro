# Operator HMI (web)

One page for the station screen, ISA-101 style: status bar with STOP,
Process / Performance / Alarms tabs, cameras on the right, KPI strip at
the bottom. Vite + React, icons from Lucide.

## Run

From `code/`:

```
pixi run -e hmi-web hmi-build      # builds dist/, served by the server
pixi run -e hmi hmi --fake         # then open http://localhost:8000
```

For live editing, in `code/shalemaro/hmi/web`:

```
pixi exec --spec nodejs --spec pnpm -- pnpm dev
```

- Open `http://localhost:5173/?mock=1` to run without the server. The
  mock (`src/mock.js`) walks blocks through every station, with a
  learned-to-IK fallback, an operator question, a missing tray that holds
  the run and alarms of all three priorities. The gripper camera shows
  "No signal" on purpose.
- Without `?mock=1` the page connects to `/ws` and shows the cameras from
  `/stream/{overhead|inspect|gripper}`. Dev and preview proxy `/ws`,
  `/stream` and `/api` to `localhost:8000`.
- Escape sends the emergency stop, like the STOP button.

## Files

- `src/connection.js`: the WebSocket, commands and acks
- `src/fsm.js`: mirror of `code/shalemaro/fsm.py`; keep them in step
- `src/icons.jsx`: the one meaning-to-icon map
- `src/process.jsx`, `performance.jsx`, `alarms.jsx`, `cameras.jsx`: the
  views
