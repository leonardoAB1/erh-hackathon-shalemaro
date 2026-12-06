// Station drawings as SVG markup, one static drawing per state: nothing
// moves or tweens, a new state swaps in a new drawing (HMI convention).
// Flat 2D, ISA-101: no shading or perspective. One vocabulary of classes
// (hmi.css): sx-line, sx-soft (body), sx-full (holds something),
// sx-accent (active), sx-tape. Every drawing has a viewBox and fills its
// box. Classes marked `detail` drop out in a small drawing.
import { brickColour, escapeHtml, fmt } from './model'
import type { BlockView, Station, Verdict } from './types'

// ---------------------------------------------------------------- brick

/** One stud pitch, in drawing units. Bricks are 2 studs wide. */
const PITCH = 8
/** Stud radius, as a share of the pitch. */
const STUD_R = 0.3
/** A brick lighter than this relative luminance gets dark stud rings. */
const LIGHT_BRICK = 0.18
/** How much of the brick's colour a stud ring keeps. */
const RING_MIX = 30
const UNKNOWN = 'var(--brick-unknown)'

export type BrickKind = 'long' | 'short'

/** A brick type name such as red_long or green_short. */
export function brickKind(brick: string | null | undefined): BrickKind {
  return brick?.toLowerCase().includes('long') ? 'long' : 'short'
}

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

const r1 = (n: number) => Math.round(n * 10) / 10

export interface BrickOptions {
  brick?: string | null
  kind?: BrickKind
  scale?: number
  turn?: number
  accent?: boolean
  /** False draws a grey brick: its type is not known yet. */
  known?: boolean
}

/** A Lego brick from above, flat: its outline and studs as rings, 2x4
 * when long and 2x2 when short, centred on (x, y). The outline is a
 * darker shade of its own colour (lighter in dark mode). */
export function brick(x: number, y: number, o: BrickOptions = {}): string {
  const known = o.known ?? true
  const studs = (o.kind ?? brickKind(o.brick)) === 'long' ? 4 : 2
  const w = studs * PITCH
  const h = 2 * PITCH
  const real = known && o.brick ? brickColour(o.brick) : null
  const fill = real ?? UNKNOWN
  const ring = real ? ` style="--stud:${studRing(real)}"` : ''
  let out = `<g transform="translate(${r1(x)} ${r1(y)}) rotate(${o.turn ?? 0})`
    + ` scale(${o.scale ?? 1})" style="--brick:${fill}">`
    + `<rect x="${-w / 2}" y="${-h / 2}" width="${w}" height="${h}" rx="1.6"`
    + ` fill="${fill}" class="brick${o.accent ? ' sx-accent' : ''}"/>`
  for (let i = 0; i < studs * 2; i++) {
    const cx = -w / 2 + PITCH / 2 + (i % studs) * PITCH
    const cy = -h / 2 + PITCH / 2 + Math.floor(i / studs) * PITCH
    out += `<circle cx="${cx}" cy="${cy}" r="${PITCH * STUD_R}"`
      + ` fill="${fill}" class="stud detail"${ring}/>`
  }
  return `${out}</g>`
}

function svg(viewBox: string, label: string, body: string,
  cls = ''): string {
  return `<svg viewBox="${viewBox}" class="schematic ${cls}"`
    + ` preserveAspectRatio="xMidYMid meet" role="img"`
    + ` aria-label="${escapeHtml(label)}">${body}</svg>`
}

// ------------------------------------------------------------ pick area

const TAPE = 9
const SLOT_COLS = 3
const SLOT_ROWS = 4
/** Spots in the square for the blocks left, in a fixed order. The
 * snapshot gives a count, not surveyed positions, so the spots are
 * schematic; the bricks are grey until identified. */
const SLOTS = [
  [1, 0, 8], [0, 2, -12], [2, 3, 6], [0, 0, -4], [2, 1, 14], [1, 2, 0],
  [0, 3, 10], [2, 0, -8], [1, 3, -14], [1, 1, 4], [0, 1, 0], [2, 2, -6],
].map(([c = 0, r = 0, turn = 0]) => ({
  x: TAPE + 13 + c * ((100 - 2 * TAPE - 26) / (SLOT_COLS - 1)),
  y: TAPE + 10 + r * ((100 - 2 * TAPE - 20) / (SLOT_ROWS - 1)),
  turn,
}))
/** Crosshair on the brick being picked: ring radius, tick gap, length. */
const AIM_R = 13
const AIM_GAP = 10
const AIM_TICK = 8

/** The black tape square with a brick per block left. The brick being
 * picked has a teal crosshair and a teal outline. */
export function pickArea(count: number, picking: boolean,
  picked: string | null | undefined): string {
  const shown = SLOTS.slice(0, Math.min(count, SLOTS.length))
  let body = `<path fill-rule="evenodd" class="sx-tape" d="M1 1H99V99H1Z`
    + ` M${TAPE} ${TAPE}V${100 - TAPE}H${100 - TAPE}V${TAPE}Z"/>`
  shown.forEach((slot, i) => {
    const target = picking && i === shown.length - 1
    body += brick(slot.x, slot.y, {
      turn: slot.turn, scale: 0.85, accent: target,
      brick: target ? picked : null,
      kind: target ? undefined : 'short', known: target,
    })
  })
  const aim = shown[shown.length - 1]
  if (picking && aim) {
    const ticks = [[-1, 0], [1, 0], [0, -1], [0, 1]].map(([dx = 0, dy = 0]) =>
      `M${r1(aim.x + dx * AIM_GAP)} ${r1(aim.y + dy * AIM_GAP)}`
      + `l${dx * AIM_TICK} ${dy * AIM_TICK}`).join(' ')
    body += `<g class="aim"><circle cx="${r1(aim.x)}" cy="${r1(aim.y)}"`
      + ` r="${AIM_R}"/><path d="${ticks}"/></g>`
  }
  return svg('0 0 100 100', `Black square, ${count} blocks left`, body)
}

// -------------------------------------------------------------- gripper

/** Jaw angle in degrees: open, and closed on a brick. Two static
 * drawings, never animated between. */
const JAW_OPEN = 26
const JAW_SHUT = 0
const PIVOT = { x: 64, y: 30 }
/** The gripper is taller than wide: a portrait box, so it fills a tall
 * tile. */
const GRIPPER_BOX = '16 2 68 96'

/** The SO-101 gripper from the side, as the inspect camera sees it: the
 * servo housing, a fixed finger hooking in at the tip and a curved jaw on
 * its pivot. Holding, the jaw is shut on the brick. The only side view
 * on the deck; its tile is titled Gripper. */
export function gripper(holding: boolean, held: string | null,
  active: boolean): string {
  const fill = held ? brickColour(held) : UNKNOWN
  const angle = holding ? JAW_SHUT : JAW_OPEN
  let body = `<rect x="26" y="6" width="48" height="26" rx="4"`
    + ` class="sx-soft"/>`
    + `<circle cx="${PIVOT.x}" cy="19" r="6" class="sx-line"/>`
    + `<circle cx="${PIVOT.x}" cy="19" r="1.8" class="sx-full detail"/>`
    + `<path d="M30 32 L30 84 Q30 90 36 90 L42 90 L42 84 L38 84 L38 32 Z"`
    + ` class="sx-full"/>`
  if (holding) {
    body += `<g style="--brick:${fill}">`
      + `<rect x="43" y="55" width="5" height="3" fill="${fill}"`
      + ` class="brick detail"/>`
      + `<rect x="52" y="55" width="5" height="3" fill="${fill}"`
      + ` class="brick detail"/>`
      + `<rect x="41" y="58" width="18" height="20" rx="1.5" fill="${fill}"`
      + ` class="brick${active ? ' sx-accent' : ''}"/></g>`
  }
  body += `<g transform="rotate(${angle} ${PIVOT.x} ${PIVOT.y})">`
    + `<path d="M60 30 Q70 40 66 62 Q62 84 56 90 L50 90 Q58 74 58 60`
    + ` Q58 44 54 32 Z" class="sx-full"/></g>`
    + `<circle cx="${PIVOT.x}" cy="${PIVOT.y}" r="3" class="sx-soft"/>`
  return svg(GRIPPER_BOX,
    holding ? 'Gripper closed on a block' : 'Gripper open', body)
}

// -------------------------------------------------------------- inspect

/** The camera drawing's height: the usual one, and longer view lines
 * for a portrait tile. */
const CAM_BOX_H = { wide: 64, tall: 100 }
const LENS_X = [32, 68] as const
const VIEW_SPREAD = 10

/** The RealSense from above: a bar with two lenses and dashed view lines
 * down to the held brick. Looking, the lines turn teal; the tile's state
 * word says Inspecting too. */
export function camera(held: string | null, looking: boolean,
  tall: boolean): string {
  const h = tall ? CAM_BOX_H.tall : CAM_BOX_H.wide
  const foot = h - 14
  const [a, b] = LENS_X
  let body = `<rect x="14" y="4" width="72" height="16" rx="8"`
    + ` class="sx-soft"/>`
  for (const cx of LENS_X) {
    body += `<circle cx="${cx}" cy="12" r="5.5" class="sx-full"/>`
      + `<circle cx="${cx}" cy="12" r="2" class="lens-glint detail"/>`
  }
  body += `<path d="M${a} 18 L${a - VIEW_SPREAD} ${foot} M${b} 18`
    + ` L${b + VIEW_SPREAD} ${foot}" stroke-dasharray="3 3"`
    + ` class="sx-line${looking ? ' sx-accent' : ''}"/>`
  if (held) {
    body += brick(50, foot - 2, { brick: held, scale: tall ? 1.1 : 0.9 })
  }
  return svg(`0 0 100 ${h}`,
    looking ? 'Inspect camera, looking' : 'Inspect camera', body,
    tall ? 'cam-tall' : 'cam-wide')
}

const VERDICT_LOOK: Record<Verdict, { icon: string, word: string }> = {
  good: { icon: 'i-circle-check', word: 'Good' },
  bad: { icon: 'i-circle-x', word: 'Bad' },
  unsure: { icon: 'i-circle-help', word: 'Unsure' },
}

export function icon(id: string, cls = ''): string {
  return `<svg class="icon ${cls}" aria-hidden="true">`
    + `<use href="#${id}"/></svg>`
}

/** A verdict as an outlined shape and its word, always both. Red only
 * for Bad. */
export function verdictMark(verdict: Verdict | null): string {
  if (!verdict) return '<span class="mute">No verdict</span>'
  const look = VERDICT_LOOK[verdict]
  return `<span class="verdict v-${verdict}">${icon(look.icon)}`
    + `${look.word}</span>`
}

/** The score against its limit, as a bar with the limit marked. */
export function scoreBar(block: BlockView | null): string {
  const score = block?.score ?? null
  const limit = block?.threshold ?? null
  const scale = Math.max(1, score ?? 0, limit ?? 0)
  const fill = score != null
    ? `<span class="fill" style="width:${(score / scale) * 100}%"></span>` : ''
  const mark = limit != null
    ? `<span class="limit" style="left:${(limit / scale) * 100}%"></span>` : ''
  return `<span class="score-top">${verdictMark(block?.verdict ?? null)}`
    + `<span class="score-num">${fmt(score, 2)}</span></span>`
    + `<span class="bar" role="meter" aria-label="Score ${fmt(score, 2)},`
    + ` limit ${fmt(limit, 2)}" aria-valuemin="0" aria-valuemax="${scale}"`
    + `${score != null ? ` aria-valuenow="${score}"` : ''}>`
    + `${fill}${mark}</span>`
    + `<span class="score-foot"><span>${escapeHtml(block?.brick ?? '-')}</span>`
    + `<span>limit ${fmt(limit, 2)}</span></span>`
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
const BRICK_LONG_W = 32
const BRICK_SHORT_W = 16
const CELL_FILL = 0.8

/** A round plate from above with its AprilTag on the rim and a brick per
 * block placed, in a grid. The plate stays grey: the role comes from the
 * tag, not the colour. Bricks this page did not see placed are grey. */
export function tray(count: number, bricks: (string | null)[],
  tag: number | null): string {
  const n = Math.min(count, GLYPHS_SHOWN)
  const cols = Math.max(MIN_COLS, Math.ceil(Math.sqrt(n)))
  const rows = Math.max(1, Math.ceil(n / cols))
  const cellW = INNER / cols
  const cellH = Math.min(INNER / rows, cellW)
  const top = PLATE / 2 - (rows * cellH) / 2
  const known = bricks.slice(-n)
  const offset = n - known.length
  let body = `<circle cx="50" cy="50" r="${PLATE_R}" class="sx-soft"/>`
    + `<circle cx="50" cy="50" r="${RIM_R}" class="sx-line"/>`
  for (let i = 0; i < n; i++) {
    const b = i >= offset ? known[i - offset] ?? null : null
    const w = brickKind(b) === 'long' ? BRICK_LONG_W : BRICK_SHORT_W
    body += brick(
      PLATE / 2 - INNER / 2 + (i % cols) * cellW + cellW / 2,
      top + Math.floor(i / cols) * cellH + cellH / 2,
      { brick: b, known: b != null, kind: b ? undefined : 'short',
        scale: r1((cellW * CELL_FILL) / w * 100) / 100 })
  }
  if (tag != null) {
    const rad = (TAG_AT * Math.PI) / 180
    const tx = r1(PLATE / 2 + Math.sin(rad) * (PLATE_R - TAG / 2 - 1))
    const ty = r1(PLATE / 2 - Math.cos(rad) * (PLATE_R - TAG / 2 - 1))
    body += `<g transform="translate(${tx} ${ty})">`
      + `<rect x="${-TAG / 2}" y="${-TAG / 2}" width="${TAG}" height="${TAG}"`
      + ` class="tag-outer tag-edge"/>`
      + `<rect x="${-TAG / 4}" y="${-TAG / 4}" width="${TAG / 2}"`
      + ` height="${TAG / 2}" class="tag-inner"/>`
      + `<rect x="${-TAG / 4}" y="${-TAG / 4}" width="${TAG / 4}"`
      + ` height="${TAG / 4}" class="tag-outer"/>`
      + `<text x="${-TAG / 2 - 2}" y="${-TAG / 2 + 1}" class="tag-label"`
      + ` text-anchor="end">${tag}</text></g>`
  }
  return svg(`0 0 ${PLATE} ${PLATE}`,
    `Plate, tag ${tag ?? 'none'}, ${count} placed`, body)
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
const SQUARE = 26
const PLATE_DOT_R = 10
const CAM_W = 16
const CAM_H = 6
const LABEL_GAP = 6
const LABEL_BASELINE = 3

interface Spot {
  id: string
  label: string
  role: string
  x: number
  y: number
}

function spots(stations: Station[]): Spot[] {
  return stations
    .filter((s) => s.role !== 'operator' && s.role !== 'gripper')
    .flatMap((s) => {
      const pose = s.pose ?? FALLBACK_POSE[s.role]
      return pose ? [{ id: s.id, label: s.label, role: s.role,
        x: pose.x, y: pose.y }] : []
    })
}

/** A station's label: under its mark, or above it in the lower half, so
 * it never leaves the box. */
function spotLabel(x: number, y: number, half: number, text: string): string {
  const ty = y < BOX_H / 2 ? y + half + LABEL_GAP + LABEL_BASELINE
    : y - half - LABEL_GAP + LABEL_BASELINE
  return `<text x="${r1(x)}" y="${r1(ty)}" class="spot-label">`
    + `${escapeHtml(text)}</text>`
}

function spotMark(s: Spot, x: number, y: number, here: boolean): string {
  if (s.role === 'pick_area' || s.role === 'input_tray') {
    return `<rect x="${r1(x - SQUARE / 2)}" y="${r1(y - SQUARE / 2)}"`
      + ` width="${SQUARE}" height="${SQUARE}" class="sx-tape"/>`
  }
  if (s.role === 'inspect') {
    return `<rect x="${r1(x - CAM_W / 2)}" y="${r1(y - CAM_H / 2)}"`
      + ` width="${CAM_W}" height="${CAM_H}" rx="${CAM_H / 2}"`
      + ` class="sx-full${here ? ' sx-accent' : ''}"/>`
  }
  return `<circle cx="${r1(x)}" cy="${r1(y)}" r="${PLATE_DOT_R}"`
    + ` class="sx-line${here ? ' sx-ink' : ''}"/>`
}

/** Half the height of a station's mark, to place its label. */
function markHalf(s: Spot): number {
  if (s.role === 'pick_area' || s.role === 'input_tray') return SQUARE / 2
  if (s.role === 'inspect') return CAM_H / 2
  return PLATE_DOT_R
}

/** The SO-101 from above in a top view of the cell: the base disc at
 * Home, the two links as flat white capsules with an elbow joint, and the
 * gripper as a teal dot where it works. The black square and the plates
 * give the context. World x runs down toward the trays in front; world y
 * runs right to left. Stretched to a fixed box: distances are schematic.
 * A static drawing per station the arm is at. */
export function arm(stations: Station[], at: string | null): string {
  const all = spots(stations)
  if (!all.length) return svg(`0 0 ${BOX_W} ${BOX_H}`, 'Arm', '', 'travel')
  const xs = all.map((s) => s.x)
  const ys = all.map((s) => s.y)
  const x0 = Math.min(...xs) - BOX_MARGIN
  const x1 = Math.max(...xs) + BOX_MARGIN
  const y0 = Math.min(...ys) - BOX_MARGIN
  const y1 = Math.max(...ys) + BOX_MARGIN
  const px = (s: { y: number }) => ((y1 - s.y) / (y1 - y0)) * BOX_W
  const py = (s: { x: number }) => ((s.x - x0) / (x1 - x0)) * BOX_H
  const home = all.find((s) => s.role === 'home')
  const target = all.find((s) => s.id === at) ?? home
  let body = `<rect x="0.5" y="0.5" width="${BOX_W - 1}" height="${BOX_H - 1}"`
    + ` class="travel-bg"/>`
  const stops = all.filter((s) => s.role !== 'home')
  for (const s of stops) body += spotMark(s, px(s), py(s), s === target)
  if (home && target) {
    const base = { x: px(home), y: py(home) }
    const tip = { x: px(target), y: py(target) }
    const mid = {
      x: (base.x + tip.x) / 2 - (tip.y - base.y) * ELBOW_BEND,
      y: (base.y + tip.y) / 2 + (tip.x - base.x) * ELBOW_BEND,
    }
    const d = `M${r1(base.x)} ${r1(base.y)} L${r1(mid.x)} ${r1(mid.y)}`
      + ` L${r1(tip.x)} ${r1(tip.y)}`
    body += `<circle cx="${r1(base.x)}" cy="${r1(base.y)}" r="${BASE_R}"`
      + ` class="sx-soft"/>`
      + `<path d="${d}" class="capsule-edge"/><path d="${d}" class="capsule"/>`
      + `<circle cx="${r1(mid.x)}" cy="${r1(mid.y)}" r="${JOINT_R}"`
      + ` class="sx-full"/>`
      + `<circle cx="${r1(tip.x)}" cy="${r1(tip.y)}" r="${DOT_R}"`
      + ` class="arm-dot"/>`
  }
  // Labels go on top, each with a halo of the box's own colour, so the
  // arm never covers one in any pose.
  for (const s of stops) body += spotLabel(px(s), py(s), markHalf(s), s.label)
  return svg(`0 0 ${BOX_W} ${BOX_H}`, `Arm at ${target?.label ?? 'Home'}`,
    body, 'travel')
}
