// The cell as it lies, seen from the overhead camera: the arm at the
// back, slightly left of centre, with inspect beside it and home at it;
// the pick area centre right; trays along the front, bad left and good
// right. Connectors follow the cycle: pick area > gripper > inspect >
// trays > home > pick area.
import * as Popover from '@radix-ui/react-popover'
import { motion } from 'framer-motion'
import {
  useCallback, useLayoutEffect, useMemo, useRef, useState,
} from 'react'
import type { Hmi } from '../connection'
import { activeEdge, TRAY_ROLES } from '../lib/cycle'
import { brickColour } from '../lib/format'
import type { Snapshot, Station } from '../types'
import { StationTile } from './StationTile'
import { StationWindow } from './StationWindow'

const MIN_COLS = 4
const BACK = 0
const MIDDLE = 1
const FRONT = 2
const ARROW_GAP_PX = 6
const TOKEN_PX = 18
const TOKEN_MOVE_S = 0.9
// The token rests on the station drawing, a little below its middle.
const TOKEN_REST_DY = 8

interface Cell {
  col: number
  row: number
}

/** Default cells for the fixed stations, in a MIN_COLS x 3 grid. */
const FIXED: Record<string, Cell> = {
  inspect: { col: 0, row: BACK },
  gripper: { col: 1, row: BACK },
  home: { col: 2, row: BACK },
  pick_area: { col: 2, row: MIDDLE },
  input_tray: { col: 3, row: MIDDLE },
}

const TRAY_ORDER: Record<string, number> = {
  bad_tray: 0,
  defect_tray: 1,
  good_tray: 2,
}

/** Trays go along the front. When every tray has been seen, their order
 * follows the world y axis (y points left, seen from the front); else
 * bad left, defect trays, good right. */
function trayOrder(trays: Station[]): Station[] {
  const located = trays.every((t) => t.seen && t.pose)
  return [...trays].sort((a, b) => located
    ? (b.pose?.y ?? 0) - (a.pose?.y ?? 0)
    : (TRAY_ORDER[a.role] ?? 1) - (TRAY_ORDER[b.role] ?? 1))
}

function layout(stations: Station[]): {
  cells: Map<string, Cell>
  cols: number
} {
  const trays = trayOrder(stations.filter((s) =>
    TRAY_ROLES.includes(s.role)))
  const cols = Math.max(MIN_COLS, trays.length)
  const cells = new Map<string, Cell>()
  for (const s of stations) {
    const cell = FIXED[s.role]
    if (cell) cells.set(s.id, cell)
  }
  // Keep trays out of the pick area's column, so the lines from them up
  // to home never cross it.
  const pickCol = FIXED.pick_area!.col
  const free = Array.from({ length: cols }, (_, c) => c)
    .filter((c) => trays.length >= cols || c !== pickCol)
  trays.forEach((t, i) => {
    const slot = trays.length === 1 ? free.length - 1
      : Math.round((i * (free.length - 1)) / (trays.length - 1))
    cells.set(t.id, { col: free[slot] ?? i, row: FRONT })
  })
  return { cells, cols }
}

interface Box {
  x: number
  y: number
  w: number
  h: number
}

interface Point {
  x: number
  y: number
}

/** How an edge leaves and enters its tiles, as a share of tile width,
 * and which side of the lane it takes, so parallel edges stay apart. */
interface Route {
  exit: number
  enter: number
  lane: number
}

const LANE_PX = 8
const ROUTES: Record<string, Route> = {
  pick: { exit: -0.25, enter: 0, lane: -LANE_PX },
  inspect: { exit: -0.15, enter: -0.15, lane: 0 },
  tray: { exit: 0.15, enter: -0.15, lane: LANE_PX },
  home: { exit: 0.15, enter: 0.15, lane: 0 },
  flat: { exit: 0, enter: 0, lane: 0 },
}

/** Orthogonal path from tile a to tile b through the gap next to b's row,
 * so connectors never cross a tile. */
function route(a: Box, b: Box, rowA: number, rowB: number, r: Route,
  gaps: number[]): Point[] {
  const ay = a.y + a.h / 2
  const by = b.y + b.h / 2
  if (rowA === rowB) {
    const right = b.x > a.x
    return [
      { x: right ? a.x + a.w + ARROW_GAP_PX : a.x - ARROW_GAP_PX, y: ay },
      { x: right ? b.x - ARROW_GAP_PX : b.x + b.w + ARROW_GAP_PX, y: by },
    ]
  }
  const down = rowB > rowA
  const lane = (gaps[down ? rowB - 1 : rowB] ?? (ay + by) / 2) + r.lane
  const ax = a.x + a.w / 2 + r.exit * a.w
  const bx = b.x + b.w / 2 + r.enter * b.w
  const y0 = down ? a.y + a.h + ARROW_GAP_PX : a.y - ARROW_GAP_PX
  const y1 = down ? b.y - ARROW_GAP_PX : b.y + b.h + ARROW_GAP_PX
  return [{ x: ax, y: y0 }, { x: ax, y: lane }, { x: bx, y: lane },
    { x: bx, y: y1 }]
}

const toPath = (points: Point[]) =>
  points.map((p, i) => `${i ? 'L' : 'M'}${p.x.toFixed(1)} ${p.y.toFixed(1)}`)
    .join('')

export function StationMap({ snapshot, hmi, openId, setOpenId,
  onShowCamera }: {
  snapshot: Snapshot
  hmi: Hmi
  openId: string | null
  setOpenId: (id: string | null) => void
  onShowCamera: (camera: string) => void
}) {
  const stations = useMemo(() => snapshot.stations.filter((s) =>
    s.role !== 'operator'), [snapshot.stations])
  const { cells, cols } = useMemo(() => layout(stations), [stations])
  const container = useRef<HTMLDivElement>(null)
  const tiles = useRef(new Map<string, HTMLElement>())
  const drawings = useRef(new Map<string, HTMLElement>())
  const [boxes, setBoxes] = useState<Record<string, Box>>({})
  const [spots, setSpots] = useState<Record<string, Box>>({})

  const measure = useCallback(() => {
    const root = container.current?.getBoundingClientRect()
    if (!root) return
    const read = (map: Map<string, HTMLElement>) => {
      const out: Record<string, Box> = {}
      for (const [id, el] of map) {
        const r = el.getBoundingClientRect()
        out[id] = { x: r.left - root.left, y: r.top - root.top,
          w: r.width, h: r.height }
      }
      return out
    }
    setBoxes(read(tiles.current))
    setSpots(read(drawings.current))
  }, [])

  useLayoutEffect(() => {
    measure()
    const observer = new ResizeObserver(measure)
    if (container.current) observer.observe(container.current)
    return () => observer.disconnect()
  }, [measure, stations.length, cols])

  // Tiles change height when a badge or a line appears.
  useLayoutEffect(measure, [measure, snapshot.step, snapshot.run_state,
    snapshot.cycle_index])

  const byRole = (role: string) => stations.filter((s) => s.role === role)
  const starts = [...byRole('pick_area'), ...byRole('input_tray')]
  const gripper = byRole('gripper')[0]
  const inspect = byRole('inspect')[0]
  const home = byRole('home')[0]
  const trays = stations.filter((s) => TRAY_ROLES.includes(s.role))

  const edges: [string, string, Route][] = []
  const link = (a: Station | undefined, b: Station | undefined,
    kind: Route) => {
    if (a && b) edges.push([a.id, b.id, kind])
  }
  starts.forEach((s) => link(s, gripper, ROUTES.pick!))
  link(gripper, inspect, ROUTES.flat!)
  trays.forEach((t) => {
    link(inspect, t, ROUTES.inspect!)
    link(t, home, ROUTES.tray!)
  })
  starts.forEach((s) => link(home, s, ROUTES.home!))

  // The middle of the gap below each row.
  const gaps: number[] = []
  for (let row = BACK; row < FRONT; row += 1) {
    const inRow = (r: number) => [...cells].filter(([, c]) => c.row === r)
      .map(([id]) => boxes[id]).filter((b): b is Box => Boolean(b))
    const above = inRow(row)
    const below = inRow(row + 1)
    if (above.length && below.length) {
      gaps[row] = (Math.max(...above.map((b) => b.y + b.h))
        + Math.min(...below.map((b) => b.y))) / 2
    }
  }
  const paths = new Map<string, Point[]>()
  for (const [a, b, kind] of edges) {
    const boxA = boxes[a]
    const boxB = boxes[b]
    const cellA = cells.get(a)
    const cellB = cells.get(b)
    if (boxA && boxB && cellA && cellB) {
      paths.set(`${a}>${b}`,
        route(boxA, boxB, cellA.row, cellB.row, kind, gaps))
    }
  }

  const { from, to } = activeEdge(snapshot)
  const chosen = snapshot.block?.target_station
  const isLit = (a: string, b: string) => (a === from && b === to)
    || (a === inspect?.id && b === chosen)

  const tokenSpot = to ? spots[to] : undefined
  const showToken = Boolean(snapshot.block && tokenSpot
    && snapshot.run_state !== 'idle')
  const rest = (spot: Box): Point => ({
    x: spot.x + spot.w / 2 - TOKEN_PX / 2,
    y: spot.y + spot.h / 2 + TOKEN_REST_DY - TOKEN_PX / 2,
  })
  // The token travels along the connector it just took.
  const travelled = from && to ? paths.get(`${from}>${to}`) : undefined
  const fromSpot = from ? spots[from] : undefined
  const keyframes: Point[] = tokenSpot ? [
    ...(travelled && fromSpot ? [rest(fromSpot), ...travelled.map((p) => ({
      x: p.x - TOKEN_PX / 2, y: p.y - TOKEN_PX / 2 }))] : []),
    rest(tokenSpot),
  ] : []

  return (
    <div ref={container}
      className="relative grid h-full min-h-0 gap-y-8 short:gap-y-4"
      style={{
        gridTemplateColumns: `repeat(${cols}, minmax(0, 13.5rem))`,
        gridTemplateRows: 'repeat(3, minmax(6rem, 1fr))',
        justifyContent: 'space-evenly',
      }}>
      <svg className="pointer-events-none absolute inset-0 size-full"
        aria-hidden>
        <defs>
          {['idle', 'lit'].map((kind) => (
            <marker key={kind} id={`arrow-${kind}`} viewBox="0 0 10 10"
              refX="9" refY="5" markerWidth="7" markerHeight="7"
              orient="auto-start-reverse">
              <path d="M0 0L10 5L0 10z" className={kind === 'lit'
                ? 'fill-accent' : 'fill-line-strong'} />
            </marker>
          ))}
        </defs>
        {edges.map(([a, b]) => {
          const points = paths.get(`${a}>${b}`)
          if (!points) return null
          const lit = isLit(a, b)
          return (
            <path key={`${a}-${b}`} d={toPath(points)} fill="none"
              strokeLinejoin="round"
              className={lit ? 'stroke-accent' : 'stroke-line-strong'}
              strokeWidth={lit ? 2.5 : 1.25}
              markerEnd={`url(#arrow-${lit ? 'lit' : 'idle'})`} />
          )
        })}
      </svg>

      {stations.map((station) => {
        const cell = cells.get(station.id)
        if (!cell) return null
        return (
          <div key={station.id} className="relative z-10 min-h-0 min-w-0"
            style={{ gridColumn: cell.col + 1, gridRow: cell.row + 1 }}>
            <Popover.Root open={openId === station.id}
              onOpenChange={(open) => setOpenId(open ? station.id : null)}>
              <StationTile station={station} snapshot={snapshot}
                selected={openId === station.id}
                tileRef={(el) => {
                  if (el) tiles.current.set(station.id, el)
                  else tiles.current.delete(station.id)
                }}
                drawingRef={(el) => {
                  if (el) drawings.current.set(station.id, el)
                  else drawings.current.delete(station.id)
                }} />
              <StationWindow station={station} snapshot={snapshot}
                hmi={hmi} boundary={container.current}
                onShowCamera={onShowCamera} />
            </Popover.Root>
          </div>
        )
      })}

      {showToken && tokenSpot && (
        <motion.div aria-hidden
          className="pointer-events-none absolute top-0 left-0 z-20 rounded-sm border border-black/30"
          style={{ width: TOKEN_PX, height: TOKEN_PX * 0.7,
            background: brickColour(snapshot.block?.brick) }}
          initial={false}
          animate={{
            x: keyframes.map((p) => p.x),
            y: keyframes.map((p) => p.y),
          }}
          transition={{ type: 'tween', ease: 'easeInOut',
            duration: TOKEN_MOVE_S }} />
      )}
    </div>
  )
}
