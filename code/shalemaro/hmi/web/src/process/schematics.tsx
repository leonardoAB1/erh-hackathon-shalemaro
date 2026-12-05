// Live schematics of what each station holds, drawn from the snapshot.
// Thin muted strokes, filled shapes in the drawing colour, brick colours
// where the brick is known. Not icons: each one changes with the cell.
import { motion } from 'framer-motion'
import { cn } from '../lib/cn'
import { activeView } from '../lib/cycle'
import { brickColour, fmt } from '../lib/format'
import type { BlockView, Snapshot, Station, Verdict } from '../types'

const SLOT_GRID = 5
const SLOT_SEED = 7
const LCG_A = 1664525
const LCG_C = 1013904223
const LCG_M = 2 ** 32
const TAPE = 7
const MARK_W = 11
const MARK_H = 6
const MARK_TURN = 40
const MOVE_S = 0.35

function random(seed: number): () => number {
  let state = seed
  return () => {
    state = (LCG_A * state + LCG_C) % LCG_M
    return state / LCG_M
  }
}

/** Fixed spots in the square, one per block left: the snapshot gives a
 * count, not the surveyed positions, so the layout is schematic. */
const SLOTS = (() => {
  const next = random(SLOT_SEED)
  const cell = (100 - 2 * TAPE - 8) / SLOT_GRID
  const cells = Array.from({ length: SLOT_GRID * SLOT_GRID }, (_, i) => ({
    x: TAPE + 4 + (i % SLOT_GRID) * cell + cell * (0.3 + next() * 0.4),
    y: TAPE + 4 + Math.floor(i / SLOT_GRID) * cell
      + cell * (0.3 + next() * 0.4),
    turn: (next() - 0.5) * MARK_TURN,
    order: next(),
  }))
  return cells.sort((a, b) => a.order - b.order)
})()

export function PickSchematic({ count, picking }: {
  count: number
  picking: boolean
}) {
  const shown = SLOTS.slice(0, Math.min(count, SLOTS.length))
  return (
    <svg viewBox="0 0 100 100" className="schematic size-full"
      role="img" aria-label={`Black square, ${count} blocks left`}>
      <path fillRule="evenodd" className="fill-draw-fill"
        d={`M0 0H100V100H0Z M${TAPE} ${TAPE}V${100 - TAPE}H${100 - TAPE}`
          + `V${TAPE}Z`} />
      {shown.map((slot, i) => {
        const target = picking && i === shown.length - 1
        return (
          <rect key={i} x={slot.x - MARK_W / 2} y={slot.y - MARK_H / 2}
            width={MARK_W} height={MARK_H} rx={1}
            transform={`rotate(${slot.turn} ${slot.x} ${slot.y})`}
            className={cn('fill-draw stroke-draw',
              target && 'stroke-accent')}
            strokeWidth={target ? 2.5 : 1.5} />
        )
      })}
    </svg>
  )
}

export function GripperSchematic({ holding, brick }: {
  holding: boolean
  brick: string | null
}) {
  const gap = holding ? 13 : 24
  return (
    <svg viewBox="0 0 100 80" className="schematic size-full" role="img"
      aria-label={holding ? 'Jaws closed on a block' : 'Jaws open'}>
      <rect x={36} y={4} width={28} height={12} rx={2}
        className="fill-none stroke-draw" strokeWidth={1.5} />
      <line x1={18} y1={20} x2={82} y2={20} className="stroke-draw"
        strokeWidth={1.5} />
      <line x1={50} y1={16} x2={50} y2={20} className="stroke-draw"
        strokeWidth={1.5} />
      {[-1, 1].map((side) => (
        <motion.rect key={side} y={20} width={7} height={46} rx={1.5}
          className="fill-draw-fill"
          initial={false}
          animate={{ x: side < 0 ? 50 - gap - 7 : 50 + gap }}
          transition={{ duration: MOVE_S }} />
      ))}
      {holding && (
        <rect x={37} y={38} width={26} height={20} rx={1.5}
          fill={brickColour(brick)} className="stroke-draw"
          strokeWidth={1.5} />
      )}
    </svg>
  )
}

const VERDICT_WORDS: Record<Verdict, string> = {
  good: 'Good',
  bad: 'Bad',
  unsure: 'Unsure',
}

/** A verdict as a shape and a word. Red is kept for Bad. */
export function VerdictMark({ verdict }: { verdict: Verdict | null }) {
  if (!verdict) return <span className="text-mute">No verdict</span>
  return (
    <span className={cn('inline-flex items-center gap-1.5 font-semibold',
      verdict === 'bad' ? 'text-bad' : 'text-ink')}>
      <svg viewBox="0 0 16 16" className="size-4" aria-hidden>
        {verdict === 'good' && (
          <circle cx={8} cy={8} r={6} fill="none" stroke="currentColor"
            strokeWidth={2} />
        )}
        {verdict === 'bad' && (
          <path d="M8 1L15 8L8 15L1 8Z" fill="currentColor" />
        )}
        {verdict === 'unsure' && (
          <path d="M8 2L15 14H1Z" fill="none" stroke="currentColor"
            strokeWidth={2} />
        )}
      </svg>
      {VERDICT_WORDS[verdict]}
    </span>
  )
}

export function ScoreSchematic({ block }: { block: BlockView | null }) {
  const score = block?.score ?? null
  const threshold = block?.threshold ?? null
  const scale = Math.max(1, score ?? 0, threshold ?? 0)
  return (
    <div className="flex w-full flex-col gap-2">
      <div className="flex items-baseline justify-between gap-2">
        <span className="truncate font-mono text-sm">
          {block?.brick ?? '-'}
        </span>
        <span className="font-mono text-xl font-bold tabular-nums">
          {fmt(score, 2)}
        </span>
      </div>
      <div className="relative h-3 border border-draw" role="meter"
        aria-label={`Score ${fmt(score, 2)}, limit ${fmt(threshold, 2)}`}
        aria-valuemin={0} aria-valuemax={scale}
        aria-valuenow={score ?? undefined}>
        {score != null && (
          <div className="h-full bg-draw-fill transition-[width]"
            style={{ width: `${(score / scale) * 100}%` }} />
        )}
        {threshold != null && (
          <div className="absolute -top-1.5 -bottom-1.5 w-0.5 bg-ink"
            style={{ left: `${(threshold / scale) * 100}%` }} />
        )}
      </div>
      <div className="flex items-baseline justify-between gap-2 text-sm">
        <VerdictMark verdict={block?.verdict ?? null} />
        <span className="font-mono text-xs text-mute tabular-nums">
          limit {fmt(threshold, 2)}
        </span>
      </div>
    </div>
  )
}

const PLATE = 100
const PLATE_R = 48
/** The squares sit in the square inside the round plate. */
const PLATE_INNER = 64
const SQUARE_FILL = 0.78
const SQUARES_SHOWN = 120
/** Brick-sized squares even on a nearly empty plate. */
const MIN_COLS = 5

/** The round plate with one square per block placed, in its brick colour
 * where this page saw it, grey before that. */
export function TraySchematic({ count, bricks }: {
  count: number
  bricks: (string | null)[]
}) {
  const n = Math.min(count, SQUARES_SHOWN)
  const cols = Math.max(MIN_COLS, Math.ceil(Math.sqrt(n)))
  const cell = PLATE_INNER / cols
  const pad = (PLATE - PLATE_INNER) / 2
  const rows = Math.ceil(n / cols)
  const top = pad + (PLATE_INNER - rows * cell) / 2
  const known = bricks.slice(-n)
  const offset = n - known.length
  return (
    <svg viewBox={`0 0 ${PLATE} ${PLATE}`} className="schematic size-full"
      role="img" aria-label={`${count} placed`}>
      <circle cx={PLATE / 2} cy={PLATE / 2} r={PLATE_R}
        className="fill-none stroke-draw" strokeWidth={1.5} />
      {Array.from({ length: n }, (_, i) => {
        const brick = i >= offset ? known[i - offset] : null
        const size = cell * SQUARE_FILL
        return (
          <rect key={i} width={size} height={size} rx={0.5}
            x={pad + (i % cols) * cell + (cell - size) / 2}
            y={top + Math.floor(i / cols) * cell + (cell - size) / 2}
            className={brick ? 'stroke-draw' : 'fill-line-strong'}
            fill={brick ? brickColour(brick) : undefined}
            strokeWidth={brick ? 1 : 0} />
        )
      })}
    </svg>
  )
}

const BOX_MARGIN = 0.12
const BOX_ASPECT = 2
const DOT = 12
const MARK = 12
/** Where a station without a surveyed pose sits in the travel box, in
 * world metres. Schematic only: taught poses are not in the snapshot. */
const FALLBACK_POSE: Record<string, { x: number, y: number }> = {
  inspect: { x: -0.1, y: 0.2 },
  home: { x: -0.16, y: 0 },
}

interface Spot {
  id: string
  label: string
  x: number
  y: number
}

function spots(stations: Station[]): Spot[] {
  return stations.flatMap((s) => {
    const pose = s.pose ?? FALLBACK_POSE[s.role]
    if (!pose) return []
    return [{ id: s.id, label: s.label, x: pose.x, y: pose.y }]
  })
}

/** A top view of the workspace: station footprints, and a dot where the
 * arm is working now (the active step's station). World x runs down the
 * box, toward the trays in front; world y runs right to left. The box is
 * stretched to a fixed shape, so distances are schematic. */
export function TravelBox({ snapshot, last }: {
  snapshot: Snapshot
  last: string | null
}) {
  const all = spots(snapshot.stations.filter((s) => s.role !== 'operator'
    && s.role !== 'gripper'))
  const xs = all.map((s) => s.x)
  const ys = all.map((s) => s.y)
  const x0 = Math.min(...xs) - BOX_MARGIN
  const x1 = Math.max(...xs) + BOX_MARGIN
  const y0 = Math.min(...ys) - BOX_MARGIN
  const y1 = Math.max(...ys) + BOX_MARGIN
  const left = (y: number) => ((y1 - y) / (y1 - y0)) * 100
  const top = (x: number) => ((x - x0) / (x1 - x0)) * 100
  const at = all.find((s) => s.id === last)
    ?? all.find((s) => s.id === 'home')
  return (
    <div className="@container relative h-full shrink-0 border border-draw"
      style={{ aspectRatio: BOX_ASPECT }}
      role="img" aria-label={`Arm at ${at?.label ?? 'unknown'}`}>
      {all.map((s) => (
        <span key={s.id} className={cn(
          'absolute flex -translate-x-1/2 flex-col items-center text-xs',
          'leading-4 whitespace-nowrap',
          s.id === at?.id ? 'text-ink' : 'text-mute',
        )} style={{ left: `${left(s.y)}%`, top: `${top(s.x)}%`,
          marginTop: -MARK / 2 }}>
          <span className="border border-draw"
            style={{ width: MARK, height: MARK }} />
          <span className="compact:hidden @max-[16rem]:hidden">
            {s.label}
          </span>
        </span>
      ))}
      {at && (
        <motion.span aria-hidden
          className="absolute rounded-full bg-accent"
          style={{ width: DOT, height: DOT, marginLeft: -DOT / 2,
            marginTop: -DOT / 2 }}
          initial={false}
          animate={{ left: `${left(at.y)}%`, top: `${top(at.x)}%` }}
          transition={{ duration: MOVE_S, ease: 'easeInOut' }} />
      )}
    </div>
  )
}

/** The station the arm works at now, for the travel box. */
export function armStation(snapshot: Snapshot): string | null {
  if (snapshot.run_state === 'idle') return 'home'
  const view = activeView(snapshot)
  if (!view) return null
  const station = snapshot.stations.find((s) => s.id === view.station_id)
  if (!station || station.role === 'gripper') return null
  return station.id
}
