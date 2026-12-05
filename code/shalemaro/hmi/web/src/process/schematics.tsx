// Station drawings, each one the real object seen from above by the
// overhead camera, with the operator at the bottom edge. One drawing per
// station, changing with its state. One small vocabulary of classes
// (index.css): sx-line, sx-soft (body), sx-full (holds something),
// sx-accent (selected or active), sx-alarm. Every drawing is an SVG with
// a viewBox, so it scales with its box.
import { motion } from 'framer-motion'
import { CircleCheck, CircleHelp, CircleX } from 'lucide-react'
import { cn } from '../lib/cn'
import { activeView } from '../lib/cycle'
import { brickColour, fmt } from '../lib/format'
import type { BlockView, Snapshot, Station, Verdict } from '../types'

const MOVE_S = 0.35

// ---------------------------------------------------------------- brick

/** One stud pitch, in drawing units. Bricks are 2 studs wide. */
const PITCH = 8
const STUD_R = 0.3

export type BrickKind = 'long' | 'short'

/** A brick type name such as red_long or green_short. */
export function brickKind(brick: string | null | undefined): BrickKind {
  return brick?.toLowerCase().includes('long') ? 'long' : 'short'
}

/** A Lego brick from above: a rounded body with its studs, 2x4 when long
 * and 2x2 when short. Centred on (x, y); `turn` in degrees. An unknown
 * brick is grey. */
export function BrickGlyph({ x, y, brick, kind, scale = 1, turn = 0,
  accent, known = true }: {
  x: number
  y: number
  brick?: string | null
  kind?: BrickKind
  scale?: number
  turn?: number
  accent?: boolean
  /** False draws a grey brick: its type is not known yet. */
  known?: boolean
}) {
  const studs = (kind ?? brickKind(brick)) === 'long' ? 4 : 2
  const w = studs * PITCH
  const h = 2 * PITCH
  const fill = known && brick ? brickColour(brick) : 'var(--brick-unknown)'
  return (
    <g transform={`translate(${x} ${y}) rotate(${turn}) scale(${scale})`}>
      <rect x={-w / 2} y={-h / 2} width={w} height={h} rx={1.6}
        fill={fill} className={cn('brick', accent && 'sx-accent')} />
      {Array.from({ length: studs * 2 }, (_, i) => (
        <circle key={i} r={PITCH * STUD_R} className="stud" fill={fill}
          cx={-w / 2 + PITCH / 2 + (i % studs) * PITCH}
          cy={-h / 2 + PITCH / 2 + Math.floor(i / studs) * PITCH} />
      ))}
    </g>
  )
}

export function BrickIcon({ brick, className }: {
  brick: string | null
  className?: string
}) {
  const long = brickKind(brick) === 'long'
  return (
    <svg viewBox={long ? '0 0 36 20' : '0 0 20 20'}
      className={cn('schematic', className)} aria-hidden>
      <BrickGlyph x={long ? 18 : 10} y={10} brick={brick} />
    </svg>
  )
}

// ------------------------------------------------------------ pick area

const TAPE = 9
const SLOT_COLS = 3
const SLOT_ROWS = 4
/** Spots in the square for the blocks left, in a fixed order. The
 * snapshot gives a count, not surveyed positions, so the spots are
 * schematic; the bricks are grey until identified. */
const SLOTS: { x: number, y: number, turn: number }[] = [
  [1, 0, 8], [0, 2, -12], [2, 3, 6], [0, 0, -4], [2, 1, 14], [1, 2, 0],
  [0, 3, 10], [2, 0, -8], [1, 3, -14], [1, 1, 4], [0, 1, 0], [2, 2, -6],
].map(([c, r, turn]) => ({
  x: TAPE + 13 + (c ?? 0) * ((100 - 2 * TAPE - 26) / (SLOT_COLS - 1)),
  y: TAPE + 10 + (r ?? 0) * ((100 - 2 * TAPE - 20) / (SLOT_ROWS - 1)),
  turn: turn ?? 0,
}))

/** The black tape square with a brick per block left. The block being
 * picked is outlined in the accent colour. */
export function PickSchematic({ count, picking, brick }: {
  count: number
  picking: boolean
  /** The brick being picked, when known. */
  brick?: string | null
}) {
  const shown = SLOTS.slice(0, Math.min(count, SLOTS.length))
  return (
    <svg viewBox="0 0 100 100" className="schematic size-full"
      preserveAspectRatio="xMidYMid meet" role="img"
      aria-label={`Black square, ${count} blocks left`}>
      <path fillRule="evenodd" className="sx-tape"
        d={`M1 1H99V99H1Z M${TAPE} ${TAPE}V${100 - TAPE}H${100 - TAPE}`
          + `V${TAPE}Z`} />
      {shown.map((slot, i) => {
        const target = picking && i === shown.length - 1
        return (
          <BrickGlyph key={i} x={slot.x} y={slot.y} turn={slot.turn}
            scale={0.85} accent={target}
            brick={target ? brick : null} kind={target ? undefined : 'short'}
            known={target} />
        )
      })}
    </svg>
  )
}

// -------------------------------------------------------------- gripper

/** Jaw angle in degrees: open, and closed on a brick. */
const JAW_OPEN = 24
const JAW_SHUT = 0
const PIVOT = { x: 62, y: 66 }

/** The SO-101 gripper from above: the wrist body with its servo, a fixed
 * finger on the left and a moving jaw on a pivot on the right. Holding,
 * the jaw closes on the brick between the fingers. */
export function GripperSchematic({ holding, brick, active }: {
  holding: boolean
  brick: string | null
  active?: boolean
}) {
  const long = brickKind(brick) === 'long'
  return (
    <svg viewBox="0 0 100 100" className="schematic size-full"
      preserveAspectRatio="xMidYMid meet" role="img"
      aria-label={holding ? 'Gripper closed on a block' : 'Gripper open'}>
      {/* wrist body and servo horn */}
      <rect x={28} y={64} width={44} height={30} rx={4} className="sx-soft" />
      <circle cx={PIVOT.x} cy={PIVOT.y + 12} r={5} className="sx-line" />
      {/* fixed finger */}
      <path d="M32 66 L32 22 Q32 16 38 16 L42 16 L42 66 Z"
        className="sx-full" />
      {holding && (
        <BrickGlyph x={49} y={long ? 36 : 40} brick={brick} turn={90}
          scale={0.82} accent={active} />
      )}
      {/* moving jaw */}
      <motion.g initial={false}
        animate={{ rotate: holding ? JAW_SHUT : JAW_OPEN }}
        transition={{ duration: MOVE_S }}
        style={{ transformOrigin: `${PIVOT.x}px ${PIVOT.y}px`,
          transformBox: 'view-box' }}>
        <path d={`M56 ${PIVOT.y} L56 22 Q56 16 62 16 L66 16 L66 ${PIVOT.y} Z`}
          className="sx-full" />
      </motion.g>
      <circle cx={PIVOT.x} cy={PIVOT.y} r={3} className="sx-soft" />
    </svg>
  )
}

// -------------------------------------------------------------- inspect

/** The RealSense from above: a bar with two round lenses, looking at the
 * held brick. The view lines turn accent while it inspects. */
export function CameraSchematic({ brick, looking }: {
  brick: string | null
  looking: boolean
}) {
  return (
    <svg viewBox="0 0 100 64" className="schematic size-full"
      preserveAspectRatio="xMidYMid meet" role="img"
      aria-label={looking ? 'Inspect camera, looking' : 'Inspect camera'}>
      <rect x={14} y={4} width={72} height={16} rx={8} className="sx-soft" />
      {[32, 68].map((cx) => (
        <g key={cx}>
          <circle cx={cx} cy={12} r={5.5} className="sx-full" />
          <circle cx={cx} cy={12} r={2} className="lens-glint" />
        </g>
      ))}
      <path d="M32 18 L22 50 M68 18 L78 50"
        className={cn('sx-line', looking && 'sx-accent')}
        strokeDasharray="3 3" />
      {brick && <BrickGlyph x={50} y={48} brick={brick} scale={0.9} />}
    </svg>
  )
}

const VERDICTS: Record<Verdict, { icon: typeof CircleCheck, word: string }> = {
  good: { icon: CircleCheck, word: 'Good' },
  bad: { icon: CircleX, word: 'Bad' },
  unsure: { icon: CircleHelp, word: 'Unsure' },
}

/** A verdict as a shape and its word, always both. Red only for Bad. */
export function VerdictMark({ verdict }: { verdict: Verdict | null }) {
  if (!verdict) return <span className="text-mute">No verdict</span>
  const { icon: Icon, word } = VERDICTS[verdict]
  return (
    <span className={cn('inline-flex items-center gap-1.5 font-semibold',
      verdict === 'bad' ? 'text-bad' : 'text-ink')}>
      <Icon size="1.125rem" strokeWidth={2.25} aria-hidden />
      {word}
    </span>
  )
}

export function ScoreBar({ block }: { block: BlockView | null }) {
  const score = block?.score ?? null
  const threshold = block?.threshold ?? null
  const scale = Math.max(1, score ?? 0, threshold ?? 0)
  return (
    <div className="flex w-full flex-col gap-1.5">
      <div className="flex items-baseline justify-between gap-2">
        <VerdictMark verdict={block?.verdict ?? null} />
        <span className="font-mono text-xl font-bold tabular-nums">
          {fmt(score, 2)}
        </span>
      </div>
      <div className="relative h-2.5 border border-draw" role="meter"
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
      <div className="flex justify-between gap-2 font-mono text-xs text-mute">
        <span className="truncate">{block?.brick ?? '-'}</span>
        <span className="tabular-nums">limit {fmt(threshold, 2)}</span>
      </div>
    </div>
  )
}

// ---------------------------------------------------------------- trays

const PLATE = 100
const PLATE_R = 46
const RIM_R = 40
const INNER = 50
const GLYPHS_SHOWN = 24
const MIN_COLS = 3
/** Where the AprilTag sits on the rim, in degrees from 12 o'clock: top
 * left, clear of the count chip in the top right corner. */
const TAG_AT = -45
const TAG = 13

/** A round plate from above with its AprilTag on the rim, labelled with
 * the id, and a brick per block placed. The plate stays grey: the role
 * comes from the tag, not the colour. Bricks this page did not see
 * placed are grey. */
export function TraySchematic({ count, bricks, tag }: {
  count: number
  bricks: (string | null)[]
  tag: number | null
}) {
  const n = Math.min(count, GLYPHS_SHOWN)
  const cols = Math.max(MIN_COLS, Math.ceil(Math.sqrt(n)))
  const rows = Math.max(1, Math.ceil(n / cols))
  const cellW = INNER / cols
  const cellH = Math.min(INNER / rows, cellW)
  const top = PLATE / 2 - (rows * cellH) / 2
  const known = bricks.slice(-n)
  const offset = n - known.length
  const rad = (TAG_AT * Math.PI) / 180
  const tx = PLATE / 2 + Math.sin(rad) * (PLATE_R - TAG / 2 - 1)
  const ty = PLATE / 2 - Math.cos(rad) * (PLATE_R - TAG / 2 - 1)
  return (
    <svg viewBox={`0 0 ${PLATE} ${PLATE}`} className="schematic size-full"
      preserveAspectRatio="xMidYMid meet" role="img"
      aria-label={`Plate, tag ${tag ?? 'none'}, ${count} placed`}>
      <circle cx={PLATE / 2} cy={PLATE / 2} r={PLATE_R} className="sx-soft" />
      <circle cx={PLATE / 2} cy={PLATE / 2} r={RIM_R} className="sx-line" />
      {Array.from({ length: n }, (_, i) => {
        const brick = i >= offset ? known[i - offset] ?? null : null
        return (
          <BrickGlyph key={i} brick={brick} known={brick != null}
            kind={brick ? undefined : 'short'}
            scale={(cellW * 0.8) / (brickKind(brick) === 'long' ? 32 : 16)}
            x={PLATE / 2 - INNER / 2 + (i % cols) * cellW + cellW / 2}
            y={top + Math.floor(i / cols) * cellH + cellH / 2} />
        )
      })}
      {tag != null && (
        <g transform={`translate(${tx} ${ty})`}>
          <rect x={-TAG / 2} y={-TAG / 2} width={TAG} height={TAG}
            className="tag-outer" />
          <rect x={-TAG / 4} y={-TAG / 4} width={TAG / 2} height={TAG / 2}
            className="tag-inner" />
          <rect x={-TAG / 4} y={-TAG / 4} width={TAG / 4} height={TAG / 4}
            className="tag-outer" />
          <text x={-TAG / 2 - 2} y={-TAG / 2 + 1} className="tag-label"
            textAnchor="end">
            {tag}
          </text>
        </g>
      )}
    </svg>
  )
}

// ------------------------------------------------------------ arm, home

const BOX_W = 200
const BOX_H = 100
const BOX_MARGIN = 0.1
/** Where a station without a surveyed pose sits, in world metres. The
 * arm base stands at the back left, as in the overhead clips. Schematic:
 * taught poses are not in the snapshot. */
const FALLBACK_POSE: Record<string, { x: number, y: number }> = {
  inspect: { x: -0.06, y: 0.24 },
  home: { x: -0.12, y: 0.14 },
}
const BASE_R = 9
const DOT_R = 5
const ELBOW_BEND = 0.18

export interface Spot {
  id: string
  label: string
  x: number
  y: number
}

export function spots(stations: Station[]): Spot[] {
  return stations
    .filter((s) => s.role !== 'operator' && s.role !== 'gripper')
    .flatMap((s) => {
      const pose = s.pose ?? FALLBACK_POSE[s.role]
      if (!pose) return []
      return [{ id: s.id, label: s.label, x: pose.x, y: pose.y }]
    })
}

/** The SO-101 from above in a top view of the cell: the base disc at
 * Home, the arm links as a line with an elbow, and the gripper as a dot
 * where it works. World x runs down toward the trays in front; world y
 * runs right to left. Stretched to a fixed box, so distances are
 * schematic. */
export function ArmView({ all, at }: { all: Spot[], at: string | null }) {
  const xs = all.map((s) => s.x)
  const ys = all.map((s) => s.y)
  const x0 = Math.min(...xs) - BOX_MARGIN
  const x1 = Math.max(...xs) + BOX_MARGIN
  const y0 = Math.min(...ys) - BOX_MARGIN
  const y1 = Math.max(...ys) + BOX_MARGIN
  const px = (s: { y: number }) => ((y1 - s.y) / (y1 - y0)) * BOX_W
  const py = (s: { x: number }) => ((s.x - x0) / (x1 - x0)) * BOX_H
  const home = all.find((s) => s.id === 'home')
  const target = all.find((s) => s.id === at) ?? home
  if (!home || !target) return null
  const base = { x: px(home), y: py(home) }
  const tip = { x: px(target), y: py(target) }
  const mid = {
    x: (base.x + tip.x) / 2 - (tip.y - base.y) * ELBOW_BEND,
    y: (base.y + tip.y) / 2 + (tip.x - base.x) * ELBOW_BEND,
  }
  const move = { duration: MOVE_S, ease: 'easeInOut' as const }
  return (
    <svg viewBox={`0 0 ${BOX_W} ${BOX_H}`} className="schematic travel size-full"
      preserveAspectRatio="xMidYMid meet" role="img"
      aria-label={`Arm at ${target.label}`}>
      <rect x={0.5} y={0.5} width={BOX_W - 1} height={BOX_H - 1}
        className="sx-line" />
      {all.filter((s) => s.id !== 'home').map((s) => (
        <g key={s.id}>
          <rect x={px(s) - 5} y={py(s) - 5} width={10} height={10}
            className={cn('sx-line', s.id === target.id && 'sx-ink')} />
          <text x={px(s)} y={py(s) + 14} className="spot-label">
            {s.label}
          </text>
        </g>
      ))}
      <circle cx={base.x} cy={base.y} r={BASE_R} className="sx-soft" />
      <motion.path initial={false} className="arm-links"
        animate={{ d: `M${base.x} ${base.y} L${mid.x} ${mid.y} `
          + `L${tip.x} ${tip.y}` }}
        transition={move} />
      <motion.circle initial={false} r={DOT_R} className="arm-dot"
        animate={{ cx: tip.x, cy: tip.y }} transition={move} />
    </svg>
  )
}

export function TravelBox({ snapshot, last }: {
  snapshot: Snapshot
  last: string | null
}) {
  return (
    <span className="@container block aspect-[2/1] h-[6.5rem] shrink-0">
      <ArmView all={spots(snapshot.stations)} at={last} />
    </span>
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
