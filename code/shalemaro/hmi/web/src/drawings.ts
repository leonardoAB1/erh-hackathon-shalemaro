// Station drawings as SVG markup, one static drawing per state: nothing
// moves or tweens, a new state swaps in a new drawing (HMI convention).
// Flat 2D, ISA-101: no shading or perspective. One vocabulary of classes
// (hmi.css): sx-line, sx-soft (body), sx-full (holds something),
// sx-accent (active), sx-tape; so-part and so-servo for the SO-101
// outlines traced from its CAD. Every drawing has a viewBox and fills
// its box. Classes marked `detail` drop out in a small drawing.
import { brickColour, escapeHtml, fmt } from './model'
import { ARM, GRIPPER, MM } from './so101'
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

/** A Duplo brick from the side, in mm: 2 studs wide, studs up. */
const DUPLO = { w: 31.8, h: 19.2, studW: 9.4, studH: 4.5 }

type Part = { readonly servo: boolean, readonly d: string }

/** Traced parts as paths: printed parts light, servos dark, or all
 * light in one tone. */
function parts(list: readonly Part[], oneTone = false): string {
  return list.map((p) => `<path d="${p.d}" class="${p.servo && !oneTone
    ? 'so-servo' : 'so-part'}"/>`).join('')
}

/** A Duplo brick from the side between the jaws: its body centred on
 * the grip row, studs up, at the drawing's scale. */
function heldBrick(fill: string, active: boolean): string {
  const { row, left, right } = GRIPPER.hold.grip
  const k = MM.gripper
  const w = right - left
  const h = DUPLO.h * k
  const top = row - h / 2
  const sw = DUPLO.studW * k
  const sh = DUPLO.studH * k
  let out = `<g style="--brick:${fill}">`
  for (const i of [1, 3]) {
    out += `<rect x="${r1(left + (w / 4) * i - sw / 2)}" y="${r1(top - sh)}"`
      + ` width="${r1(sw)}" height="${r1(sh + 1)}" fill="${fill}"`
      + ' class="brick detail"/>'
  }
  return `${out}<rect x="${left}" y="${r1(top)}" width="${w}"`
    + ` height="${r1(h)}" rx="2" fill="${fill}"`
    + ` class="brick${active ? ' sx-accent' : ''}"/></g>`
}

/** The SO-101 gripper side-on, the servo horn and moving jaw toward the
 * operator, traced from the CAD (so101.ts). Open, or shut on a Duplo
 * brick at the true 32 mm gap. */
export function gripper(holding: boolean, held: string | null,
  active: boolean): string {
  const look = holding ? GRIPPER.hold : GRIPPER.open
  const body = parts(look.back)
    + (holding ? heldBrick(held ? brickColour(held) : UNKNOWN, active) : '')
    + parts(look.front)
  return svg(look.box,
    holding ? 'Gripper closed on a block' : 'Gripper open', body)
}

// -------------------------------------------------------------- inspect

/** The inspect camera as a concept, from the side: a camera body with
 * its lens toward the block, view lines to it, and the block side-on
 * with its studs up. Wide, it looks right; tall, it looks down. Teal
 * view lines while inspecting. */
export function camera(held: string | null, looking: boolean,
  tall: boolean): string {
  const fill = held ? brickColour(held) : UNKNOWN
  const lines = `class="sx-line sight${looking ? ' sx-accent' : ''}"`
  const block = (x: number, y: number) => `<g style="--brick:${fill}">`
    + `<rect x="${x + 4}" y="${y - 4}" width="8" height="5" fill="${fill}"`
    + ` class="brick${held ? '' : ' unseen'}"/>`
    + `<rect x="${x + 18}" y="${y - 4}" width="8" height="5" fill="${fill}"`
    + ` class="brick${held ? '' : ' unseen'}"/>`
    + `<rect x="${x}" y="${y}" width="30" height="18" rx="1.5"`
    + ` fill="${fill}" class="brick${held ? '' : ' unseen'}"/></g>`
  if (tall) {
    return svg('0 0 64 112', looking ? 'Inspect camera, looking'
      : 'Inspect camera', '<rect x="12" y="4" width="40" height="26" rx="4"'
      + ' class="sx-soft"/><rect x="18" y="8" width="10" height="5" rx="1"'
      + ' class="sx-line detail"/><rect x="23" y="30" width="18" height="10"'
      + ` rx="2" class="sx-soft"/><path d="M27 40 L14 80 M37 40 L50 80"`
      + ` ${lines}/>${block(17, 86)}`, 'cam-tall')
  }
  return svg('0 0 124 60', looking ? 'Inspect camera, looking'
    : 'Inspect camera', '<rect x="4" y="16" width="38" height="28" rx="4"'
    + ' class="sx-soft"/><rect x="10" y="10" width="14" height="6" rx="1"'
    + ' class="sx-soft"/><rect x="42" y="22" width="11" height="16" rx="2"'
    + ` class="sx-soft"/><path d="M53 25 L86 14 M53 35 L86 50" ${lines}/>`
    + block(88, 26), 'cam-wide')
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
/** The plate, a flat disc, sits off centre so its tag fits beside it in
 * the top left corner, as on the table. */
const PLATE_C = 54
const PLATE_R = 40
const INNER = 46
const GLYPHS_SHOWN = 24
const MIN_COLS = 3
const TAG = 16
const TAG_AT = 2
/** An AprilTag 36h11 is 10 cells across: a white quiet ring, a black
 * border and 6 x 6 data cells. */
const TAG_CELLS = 10
const TAG_DATA = 6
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

/** An AprilTag from above, its top left corner at (x, y), printed black
 * on white. */
function aprilTag(x: number, y: number, id: number): string {
  const cell = TAG / TAG_CELLS
  let out = `<g transform="translate(${x} ${y})">`
    + `<rect width="${TAG}" height="${TAG}" class="tag-inner tag-edge"/>`
    + `<rect x="${cell}" y="${cell}" width="${TAG - 2 * cell}"`
    + ` height="${TAG - 2 * cell}" class="tag-outer"/>`
  tagBits(id).forEach((on, i) => {
    if (!on) return
    out += `<rect x="${r1((2 + (i % TAG_DATA)) * cell)}"`
      + ` y="${r1((2 + Math.floor(i / TAG_DATA)) * cell)}"`
      + ` width="${r1(cell)}" height="${r1(cell)}"`
      + ' class="tag-inner detail"/>'
  })
  return `${out}</g>`
}

/** A plate from above as one flat disc, its AprilTag beside it, and a
 * Duplo brick per block placed in a grid. The plate stays grey: the
 * role comes from the tag, not the color. Bricks this page did not see
 * placed are grey. */
export function tray(count: number, bricks: (string | null)[],
  tag: number | null): string {
  const n = Math.min(count, GLYPHS_SHOWN)
  const cols = Math.max(MIN_COLS, Math.ceil(Math.sqrt(n)))
  const rows = Math.max(1, Math.ceil(n / cols))
  const cellW = INNER / cols
  const cellH = Math.min(INNER / rows, cellW)
  const top = PLATE_C - (rows * cellH) / 2
  const known = bricks.slice(-n)
  const offset = n - known.length
  let body = `<circle cx="${PLATE_C}" cy="${PLATE_C}" r="${PLATE_R}"`
    + ' class="sx-soft"/>'
  for (let i = 0; i < n; i++) {
    const b = i >= offset ? known[i - offset] ?? null : null
    const w = brickKind(b) === 'long' ? BRICK_LONG_W : BRICK_SHORT_W
    body += brick(
      PLATE_C - INNER / 2 + (i % cols) * cellW + cellW / 2,
      top + Math.floor(i / cols) * cellH + cellH / 2,
      { brick: b, known: b != null, kind: b ? undefined : 'short',
        scale: r1((cellW * CELL_FILL) / w * 100) / 100 })
  }
  if (tag != null) body += aprilTag(TAG_AT, TAG_AT, tag)
  return svg(`0 0 ${PLATE} ${PLATE}`,
    `Plate, tag ${tag ?? 'none'}, ${count} placed`, body)
}

// ------------------------------------------------------------ arm, home

type Pose = keyof typeof ARM

/** Which traced pose a station's step uses. */
const POSE_OF: Record<string, Pose> = {
  home: 'home',
  inspect: 'inspect',
}

/** The SO-101 side-on in one tone, traced from the CAD (so101.ts), in a
 * static pose per station: folded at Home, raised at Inspect, reaching
 * down at the pick area and the trays. A new station swaps the drawing;
 * nothing moves in between. */
export function arm(stations: Station[], at: string | null): string {
  const station = stations.find((s) => s.id === at)
  const pose: Pose = station ? POSE_OF[station.role] ?? 'pick' : 'home'
  const look = ARM[pose]
  return svg(look.box, `Arm at ${station?.label ?? 'Home'}`,
    parts(look.back, true) + parts(look.front, true), 'travel')
}
