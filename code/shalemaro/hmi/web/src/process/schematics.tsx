// Station drawings, each one the real object seen from above by the
// overhead camera, with the operator at the bottom edge. One drawing per
// station, changing with its state. One small vocabulary of classes
// (index.css): sx-line, sx-soft (body), sx-full (holds something),
// sx-accent (selected or active), sx-alarm. Every drawing is an SVG with
// a viewBox, so it scales with its box.
import { motion } from 'framer-motion'
import type { CSSProperties } from 'react'
import { CircleCheck, CircleHelp, CircleX } from 'lucide-react'
import { cn } from '../lib/cn'
import { activeView } from '../lib/cycle'
import { brickColour, fmt } from '../lib/format'
import type { BlockView, Snapshot, Station, Verdict } from '../types'

/** Short, no bounce: a jaw or the arm moving. */
const MOVE_S = 0.25

// ---------------------------------------------------------------- brick

/** One stud pitch, in drawing units. Bricks are 2 studs wide. */
const PITCH = 8

export type BrickKind = 'long' | 'short'

/** A brick type name such as red_long or green_short. */
export function brickKind(brick: string | null | undefined): BrickKind {
  return brick?.toLowerCase().includes('long') ? 'long' : 'short'
}

/** Stud radius, as a share of the pitch. */
const STUD_R = 0.3
/** A brick lighter than this relative luminance gets dark stud rings. */
const LIGHT_BRICK = 0.18
/** How much of the brick's colour a stud ring keeps. */
const RING_MIX = 30

function luminance(hex: string): number {
  const v = [1, 3, 5].map((i) => {
    const c = parseInt(hex.slice(i, i + 2), 16) / 255
    return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4
  })
  return 0.2126 * (v[0] ?? 0) + 0.7152 * (v[1] ?? 0) + 0.0722 * (v[2] ?? 0)
}

/** A stud ring with 3:1 against its brick: darker on a light brick,
 * lighter on a dark one. */
function studRing(fill: string): string {
  const toward = luminance(fill) > LIGHT_BRICK ? '#000' : '#fff'
  return `color-mix(in oklab, ${fill} ${RING_MIX}%, ${toward})`
}

/** A Lego brick from above, flat: its outline and its studs as rings, 2x4
 * when long and 2x2 when short. The outline is a darker shade of the
 * brick's colour (lighter in dark mode), so a light brick never vanishes
 * on its tile. Centred on (x, y); `turn` in degrees. An unknown brick is
 * grey. The studs are fine detail and drop out in a small drawing. */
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
    <g transform={`translate(${x} ${y}) rotate(${turn}) scale(${scale})`}
      style={{ '--brick': fill } as CSSProperties}>
      <rect x={-w / 2} y={-h / 2} width={w} height={h} rx={1.6}
        fill={fill} className={cn('brick', accent && 'sx-accent')} />
      {Array.from({ length: studs * 2 }, (_, i) => (
        <circle key={i} r={PITCH * STUD_R} className="stud detail"
          fill={fill} style={known && brick
            ? { '--stud': studRing(fill) } as CSSProperties : undefined}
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

/** Crosshair on the brick being picked: ring radius, tick gap, length. */
const AIM_R = 13
const AIM_GAP = 10
const AIM_TICK = 8

/** The black tape square with a brick per block left. The block being
 * picked gets a teal crosshair. */
export function PickSchematic({ count, picking, brick }: {
  count: number
  picking: boolean
  /** The brick being picked, when known. */
  brick?: string | null
}) {
  const shown = SLOTS.slice(0, Math.min(count, SLOTS.length))
  const aim = shown[shown.length - 1]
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
            scale={0.85} brick={target ? brick : null} accent={target}
            kind={target ? undefined : 'short'} known={target} />
        )
      })}
      {picking && aim && (
        <g className="aim">
          <circle cx={aim.x} cy={aim.y} r={AIM_R} />
          <path d={[[-1, 0], [1, 0], [0, -1], [0, 1]].map(([dx = 0, dy = 0]) =>
            `M${aim.x + dx * AIM_GAP} ${aim.y + dy * AIM_GAP}`
            + `l${dx * AIM_TICK} ${dy * AIM_TICK}`).join(' ')} />
        </g>
      )}
    </svg>
  )
}

// -------------------------------------------------------------- gripper

/** Jaw angle in degrees: open, and closed on a brick. */
const JAW_OPEN = 26
const JAW_SHUT = 0
const PIVOT = { x: 64, y: 30 }
/** The gripper is taller than wide: a portrait box, so it fills a tall
 * tile. */
const GRIPPER_BOX = '16 2 68 96'

/** The SO-101 gripper from the side, as the inspect camera sees it: the
 * servo housing, a fixed finger hooking in at the tip and a curved jaw
 * swinging on its pivot. Holding, the jaw closes on the brick. */
export function GripperSchematic({ holding, brick, active }: {
  holding: boolean
  brick: string | null
  active?: boolean
}) {
  const fill = brick ? brickColour(brick) : 'var(--brick-unknown)'
  return (
    <svg viewBox={GRIPPER_BOX} className="schematic size-full"
      preserveAspectRatio="xMidYMid meet" role="img"
      aria-label={holding ? 'Gripper closed on a block' : 'Gripper open'}>
      <rect x={26} y={6} width={48} height={26} rx={4} className="sx-soft" />
      <circle cx={PIVOT.x} cy={19} r={6} className="sx-line" />
      <circle cx={PIVOT.x} cy={19} r={1.8} className="sx-full" />
      <path d="M30 32 L30 84 Q30 90 36 90 L42 90 L42 84 L38 84 L38 32 Z"
        className="sx-full" />
      {holding && (
        <g style={{ '--brick': fill } as CSSProperties}>
          <rect x={43} y={55} width={5} height={3} fill={fill}
            className="brick detail" />
          <rect x={52} y={55} width={5} height={3} fill={fill}
            className="brick detail" />
          <rect x={41} y={58} width={18} height={20} rx={1.5} fill={fill}
            className={cn('brick', active && 'sx-accent')} />
        </g>
      )}
      <motion.g initial={false}
        animate={{ rotate: holding ? JAW_SHUT : JAW_OPEN }}
        transition={{ duration: MOVE_S }}
        style={{ transformOrigin: `${PIVOT.x}px ${PIVOT.y}px`,
          transformBox: 'view-box' }}>
        <path d={'M60 30 Q70 40 66 62 Q62 84 56 90 L50 90 Q58 74 58 60'
          + ' Q58 44 54 32 Z'} className="sx-full" />
      </motion.g>
      <circle cx={PIVOT.x} cy={PIVOT.y} r={3} className="sx-soft" />
    </svg>
  )
}

// -------------------------------------------------------------- inspect

/** The camera drawing's height: the usual one, and longer view lines
 * for a portrait tile. */
const CAM_BOX_H = { wide: 64, tall: 100 }
/** Where the view lines leave the lenses and how far they spread. */
const LENS_X = [32, 68]
const VIEW_SPREAD = 10

/** The RealSense from above: a bar with two round lenses, and dashed view
 * lines down to the held brick. Looking, the lines turn teal; the tile's
 * state word says so too. `tall` draws longer lines. */
export function CameraSchematic({ brick, looking, tall, className }: {
  brick: string | null
  looking: boolean
  tall?: boolean
  className?: string
}) {
  const h = tall ? CAM_BOX_H.tall : CAM_BOX_H.wide
  const foot = h - 14
  return (
    <svg viewBox={`0 0 100 ${h}`} className={cn('schematic size-full',
      className)}
      preserveAspectRatio="xMidYMid meet" role="img"
      aria-label={looking ? 'Inspect camera, looking' : 'Inspect camera'}>
      <rect x={14} y={4} width={72} height={16} rx={8} className="sx-soft" />
      {LENS_X.map((cx) => (
        <g key={cx}>
          <circle cx={cx} cy={12} r={5.5} className="sx-full" />
          <circle cx={cx} cy={12} r={2} className="lens-glint detail" />
        </g>
      ))}
      <path d={`M${LENS_X[0]} 18 L${(LENS_X[0] ?? 0) - VIEW_SPREAD} ${foot}`
        + ` M${LENS_X[1]} 18 L${(LENS_X[1] ?? 0) + VIEW_SPREAD} ${foot}`}
        className={cn('sx-line', looking && 'sx-accent')}
        strokeDasharray="3 3" />
      {brick && <BrickGlyph x={50} y={foot - 2} brick={brick}
        scale={tall ? 1.1 : 0.9} />}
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
            className="tag-outer tag-edge" />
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
const BASE_R = 11
const DOT_R = 5
const JOINT_R = 4
const ELBOW_BEND = 0.3
/** Context drawn at each station: the tape square, a plate, the camera. */
const SQUARE = 26
const PLATE_DOT_R = 10
const CAM_W = 16
const CAM_H = 6
const LABEL_GAP = 6

export interface Spot {
  id: string
  label: string
  role: string
  x: number
  y: number
}

export function spots(stations: Station[]): Spot[] {
  return stations
    .filter((s) => s.role !== 'operator' && s.role !== 'gripper')
    .flatMap((s) => {
      const pose = s.pose ?? FALLBACK_POSE[s.role]
      if (!pose) return []
      return [{ id: s.id, label: s.label, role: s.role, x: pose.x,
        y: pose.y }]
    })
}

/** A station's label in the travel box: under its mark, or above it
 * when the mark sits in the lower half, so it never leaves the box. */
function SpotLabel({ x, y, half, text }: {
  x: number
  y: number
  half: number
  text: string
}) {
  const below = y < BOX_H / 2
  return (
    <text x={x} y={below ? y + half + LABEL_GAP + 3 : y - half - LABEL_GAP + 3}
      className="spot-label">
      {text}
    </text>
  )
}

/** What a station looks like from above in the travel box. */
function SpotMark({ spot, x, y, here }: {
  spot: Spot
  x: number
  y: number
  here: boolean
}) {
  if (spot.role === 'pick_area' || spot.role === 'input_tray') {
    return <>
      <rect x={x - SQUARE / 2} y={y - SQUARE / 2} width={SQUARE}
        height={SQUARE} className="sx-tape" />
      <SpotLabel x={x} y={y} half={SQUARE / 2} text={spot.label} />
    </>
  }
  if (spot.role === 'inspect') {
    return <>
      <rect x={x - CAM_W / 2} y={y - CAM_H / 2} width={CAM_W} height={CAM_H}
        rx={CAM_H / 2} className={cn('sx-full', here && 'sx-accent')} />
      <SpotLabel x={x} y={y} half={CAM_H / 2} text={spot.label} />
    </>
  }
  return <>
    <circle cx={x} cy={y} r={PLATE_DOT_R}
      className={cn('sx-line', here && 'sx-ink')} />
    <SpotLabel x={x} y={y} half={PLATE_DOT_R} text={spot.label} />
  </>
}

/** The SO-101 from above in a top view of the cell: the base disc at
 * Home, the two links as white capsules with an elbow joint, and the
 * gripper as a teal dot where it works. The black square and the plates
 * give the context. World x runs down toward the trays in front; world y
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
        <SpotMark key={s.id} spot={s} x={px(s)} y={py(s)}
          here={s.id === target.id} />
      ))}
      <circle cx={base.x} cy={base.y} r={BASE_R} className="sx-soft" />
      {['capsule-edge', 'capsule'].map((cls) => (
        <motion.path key={cls} initial={false} className={cls}
          animate={{ d: `M${base.x} ${base.y} L${mid.x} ${mid.y} `
            + `L${tip.x} ${tip.y}` }}
          transition={move} />
      ))}
      <motion.circle initial={false} r={JOINT_R} className="sx-full"
        animate={{ cx: mid.x, cy: mid.y }} transition={move} />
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
