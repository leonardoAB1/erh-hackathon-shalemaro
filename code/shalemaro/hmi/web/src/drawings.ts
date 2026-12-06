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

const TAPE = 8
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
const JAW_OPEN = 14
const JAW_SHUT = 0
/** The gripper servo's horn: the moving jaw turns on it. */
const HORN = { x: 44, y: 21 }
const HORN_R = 7
const HORN_SCREW = 4.2
/** Drawing units per millimetre, from the STS3215 case (about 45 mm). */
const MM = 1.24
/** A Duplo brick from the side: 2 studs (31.8 mm) wide, 19.2 mm high. */
const DUPLO_W = 31.8 * MM
const DUPLO_H = 19.2 * MM
const DUPLO_STUD = { w: 9.4 * MM, h: 4.5 * MM }
/** Between the jaws when they are shut on a brick. */
const GRIP = { left: 34, right: 74 }
const GRIPPER_BOX = '4 2 90 122'

/** A Duplo brick from the side, studs up, its top left corner at (x, y)
 * of the body. */
function brickSide(x: number, y: number, fill: string,
  accent: boolean): string {
  const pitch = DUPLO_W / 2
  let out = `<g style="--brick:${fill}">`
  for (const i of [0, 1]) {
    out += `<rect x="${r1(x + pitch * i + (pitch - DUPLO_STUD.w) / 2)}"`
      + ` y="${r1(y - DUPLO_STUD.h)}" width="${r1(DUPLO_STUD.w)}"`
      + ` height="${r1(DUPLO_STUD.h + 1)}" fill="${fill}"`
      + ' class="brick detail"/>'
  }
  return `${out}<rect x="${r1(x)}" y="${r1(y)}" width="${r1(DUPLO_W)}"`
    + ` height="${r1(DUPLO_H)}" rx="1.2" fill="${fill}"`
    + ` class="brick${accent ? ' sx-accent' : ''}"/></g>`
}

/** The SO-101 gripper from the side, facing the operator: the wrist
 * bracket with the STS3215 servo and its horn on the left, the moving
 * jaw turning on the horn, and the fixed jaw on the right with its lip
 * at the tip. Holding, the jaw is shut on a Duplo brick seen from the
 * side. True proportions, flat 2D. */
export function gripper(holding: boolean, held: string | null,
  active: boolean): string {
  const fill = held ? brickColour(held) : UNKNOWN
  const angle = holding ? JAW_SHUT : JAW_OPEN
  const screws = [45, 135, 225, 315].map((deg) => {
    const rad = (deg * Math.PI) / 180
    return `<circle cx="${r1(HORN.x + Math.cos(rad) * HORN_SCREW)}"`
      + ` cy="${r1(HORN.y + Math.sin(rad) * HORN_SCREW)}" r="0.9"`
      + ' class="sx-full detail"/>'
  }).join('')
  let body = '<rect x="30" y="6" width="60" height="30" rx="3"'
    + ' class="sx-soft"/>'
    + '<rect x="56" y="11" width="29" height="20" rx="1.5"'
    + ' class="sx-line detail"/>'
    + '<circle cx="80" cy="16" r="1.4" class="sx-line detail"/>'
    + '<circle cx="80" cy="26" r="1.4" class="sx-line detail"/>'
    + `<path d="M${GRIP.right} 36 H88 V54 Q86 92 80 116 Q79 120 75 120`
    + ` H70 V114 L${GRIP.right} 112 Z" class="sx-soft"/>`
  if (holding) {
    body += brickSide(GRIP.left, 112 - DUPLO_H - 8, fill, active)
  }
  body += `<g transform="rotate(${angle} ${HORN.x} ${HORN.y})">`
    + `<path d="M36 30 Q20 56 24 90 Q27 110 32 120 H38 V112 L${GRIP.left}`
    + ` 110 V66 Q35 46 46 31 Z" class="sx-soft"/>`
    + `<circle cx="${HORN.x}" cy="${HORN.y}" r="${HORN_R + 3}"`
    + ' class="sx-soft"/></g>'
    + `<circle cx="${HORN.x}" cy="${HORN.y}" r="${HORN_R}" class="sx-line"/>`
    + `<circle cx="${HORN.x}" cy="${HORN.y}" r="1.6" class="sx-full"/>`
    + screws
  return svg(GRIPPER_BOX,
    holding ? 'Gripper closed on a block' : 'Gripper open', body)
}

// -------------------------------------------------------------- inspect

/** The camera drawing's height: the usual one, and longer view lines
 * for a portrait tile. */
const CAM_BOX_H = { wide: 64, tall: 100 }
/** The RealSense D435 front, 90 x 25 mm, scaled to the bar: left
 * imager, IR projector, right imager (50 mm baseline) and the RGB
 * camera, in mm from the left edge. */
const D435 = { w: 90, h: 25, left: 17, projector: 37, right: 67, rgb: 80 }
const CAM_X = 8
/** The black glass across the front, in mm, and its height in units. */
const GLASS = { from: 7, to: 86, h: 14 }
const CAM_BAR_W = 84
const VIEW_SPREAD = 10

/** The inspect camera, a RealSense D435, from the front: its aluminum
 * bar, the black glass, the two imagers, the projector and the RGB lens,
 * with dashed view lines down to the held brick. Looking, the lines turn
 * teal; the tile's state word says Inspecting too. */
export function camera(held: string | null, looking: boolean,
  tall: boolean): string {
  const h = tall ? CAM_BOX_H.tall : CAM_BOX_H.wide
  const foot = h - 14
  const k = CAM_BAR_W / D435.w
  const barH = D435.h * k
  const mid = 4 + barH / 2
  const at = (mm: number) => r1(CAM_X + mm * k)
  const [a, b] = [at(D435.left), at(D435.right)]
  let body = `<rect x="${CAM_X}" y="4" width="${CAM_BAR_W}"`
    + ` height="${r1(barH)}" rx="${r1(barH / 2)}" class="sx-soft"/>`
    + `<rect x="${at(GLASS.from)}" y="${r1(mid - GLASS.h / 2)}"`
    + ` width="${r1((GLASS.to - GLASS.from) * k)}" height="${GLASS.h}"`
    + ` rx="${GLASS.h / 2}" class="cam-glass"/>`
  for (const cx of [a, b]) {
    body += `<circle cx="${cx}" cy="${r1(mid)}" r="4" class="cam-lens"/>`
  }
  body += `<rect x="${r1(at(D435.projector) - 3.5)}" y="${r1(mid - 2.5)}"`
    + ' width="7" height="5" rx="1" class="cam-lens detail"/>'
    + `<circle cx="${at(D435.rgb)}" cy="${r1(mid)}" r="3"`
    + ' class="cam-lens"/>'
    + `<path d="M${a} ${r1(4 + barH)} L${a - VIEW_SPREAD} ${foot}`
    + ` M${b} ${r1(4 + barH)} L${b + VIEW_SPREAD} ${foot}"`
    + ` stroke-dasharray="3 3"`
    + ` class="sx-line${looking ? ' sx-accent' : ''}"/>`
  if (held) {
    body += brick((a + b) / 2, foot - 2,
      { brick: held, scale: tall ? 1.1 : 0.9 })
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
/** Where the AprilTag lies on the plate, in degrees from 12 o'clock:
 * top left, clear of the count chip in the top right corner. */
const TAG_AT = -45
const TAG = 14
/** An AprilTag 36h11 is 10 cells across: a white quiet ring, a black
 * border and 6 x 6 data cells. */
const TAG_CELLS = 10
const TAG_DATA = 6
const LIP_R = 43
const BRICK_LONG_W = 32
const BRICK_SHORT_W = 16
const CELL_FILL = 0.8

/** The tag's data cells. A stand-in pattern seeded by the id, so each
 * tag looks like a real one and two tags differ; it does not decode. */
function tagBits(id: number): boolean[] {
  let seed = (id + 1) * 2654435761 >>> 0
  return Array.from({ length: TAG_DATA * TAG_DATA }, () => {
    seed = (seed * 1103515245 + 12345) >>> 0
    return (seed >>> 16) % 2 === 1
  })
}

/** An AprilTag from above, centred on (x, y), printed black on white. */
function aprilTag(x: number, y: number, id: number): string {
  const cell = TAG / TAG_CELLS
  const half = TAG / 2
  let out = `<g transform="translate(${r1(x)} ${r1(y)})">`
    + `<rect x="${-half}" y="${-half}" width="${TAG}" height="${TAG}"`
    + ' class="tag-inner tag-edge"/>'
    + `<rect x="${r1(-half + cell)}" y="${r1(-half + cell)}"`
    + ` width="${r1(TAG - 2 * cell)}" height="${r1(TAG - 2 * cell)}"`
    + ' class="tag-outer"/>'
  tagBits(id).forEach((on, i) => {
    if (!on) return
    const cx = -half + (2 + (i % TAG_DATA)) * cell
    const cy = -half + (2 + Math.floor(i / TAG_DATA)) * cell
    out += `<rect x="${r1(cx)}" y="${r1(cy)}" width="${r1(cell)}"`
      + ` height="${r1(cell)}" class="tag-inner detail"/>`
  })
  return `${out}</g>`
}

/** A round plate from above, as on the table: its flat rim with the lip
 * and the shallow well, its AprilTag lying on the rim, and a Duplo brick
 * per block placed, in a grid at about true size. The plate stays grey:
 * the role comes from the tag, not the color. Bricks this page did not
 * see placed are grey. */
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
    + `<circle cx="50" cy="50" r="${LIP_R}" class="sx-line detail"/>`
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
    const reach = PLATE_R - TAG * Math.SQRT1_2 - 1
    body += aprilTag(PLATE / 2 + Math.sin(rad) * reach,
      PLATE / 2 - Math.cos(rad) * reach, tag)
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
const LABEL_GAP = 3
const LABEL_BASELINE = 8
/** Room under the lowest mark for its label. */
const LABEL_ROOM = 14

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

/** A station's label, always under its mark: the bottom strip of the
 * box is kept free for the lowest ones, so a label never sits in the
 * arm's way above a plate. */
function spotLabel(x: number, y: number, half: number, text: string): string {
  const ty = y + half + LABEL_GAP + LABEL_BASELINE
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
    + ` class="sx-soft${here ? ' sx-ink' : ''}"/>`
    + `<circle cx="${r1(x)}" cy="${r1(y)}" r="${PLATE_DOT_R * RIM_R / PLATE_R}"`
    + ' class="sx-line"/>'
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
  const py = (s: { x: number }) =>
    ((s.x - x0) / (x1 - x0)) * (BOX_H - LABEL_ROOM)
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
