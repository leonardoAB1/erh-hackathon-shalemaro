// Pure functions over a snapshot: the cycle rows, words for states,
// formatting and the tray memory. No DOM here.
import { CYCLE } from './fsm'
import type {
  Snapshot, Station, StationStatus, Step, StepView,
} from './types'

export const TRAY_ROLES = ['good_tray', 'bad_tray', 'defect_tray']
export const PICK_ROLES = ['pick_area', 'input_tray']

// ------------------------------------------------------------ format

export function fmt(
  value: number | null | undefined, digits = 0, unit = '',
): string {
  if (value == null || Number.isNaN(value)) return '-'
  return `${value.toFixed(digits)}${unit}`
}

/** Server time to the browser's wall clock. The server clock may be
 * monotonic, so go through the snapshot's own time and its arrival. */
export function toWall(time: number, snapshot: Snapshot,
  receivedMs: number): Date {
  return new Date(receivedMs - (snapshot.time - time) * 1000)
}

export function clock(date: Date): string {
  return date.toLocaleTimeString([], { hour12: false })
}

export function age(seconds: number): string {
  if (seconds < 60) return `${Math.max(0, Math.floor(seconds))} s`
  if (seconds < 3600) return `${Math.floor(seconds / 60)} min`
  return `${Math.floor(seconds / 3600)} h`
}

const BRICK_COLOURS: Record<string, string> = {
  red: '#c8352b',
  blue: '#2f62c9',
  baby: '#7fb6e6',
  yellow: '#e2b714',
  green: '#2f8f46',
  orange: '#e06b1f',
  black: '#26262b',
  white: '#f2f2f2',
  pink: '#e07aa8',
  purple: '#7d4fb3',
  brown: '#7a4b2a',
  tan: '#d2b48c',
  lime: '#9ccc3c',
  dark: '#3a3a40',
  grey: '#8a8a94',
  gray: '#8a8a94',
}
const UNKNOWN_COLOUR = '#8a8a94'

/** A brick's colour from its type name, for example red_long. */
export function brickColour(brick: string | null | undefined): string {
  const first = (brick ?? '').toLowerCase().split(/[_\s-]/)[0] ?? ''
  return BRICK_COLOURS[first] ?? UNKNOWN_COLOUR
}

export function escapeHtml(text: string): string {
  return text.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`)
}

// ------------------------------------------------------------- cycle

export interface CycleRow {
  step: Step
  status: StationStatus
  view?: StepView
}

/** The cycle's steps in order, merged with what the snapshot reports.
 * `ask` only shows when this cycle asks. */
export function cycleRows(snapshot: Snapshot): CycleRow[] {
  const byStep = new Map(snapshot.steps.map((v) => [v.step, v]))
  return CYCLE
    .filter((step) => step !== 'ask' || byStep.has('ask'))
    .map((step) => {
      const view = byStep.get(step)
      return { step, view, status: view?.status ?? 'upcoming' }
    })
}

export function progress(snapshot: Snapshot): {
  index: number
  total: number
} {
  const rows = cycleRows(snapshot)
  const active = rows.findIndex((r) => r.status === 'active'
    || r.status === 'held')
  const done = rows.filter((r) => r.status === 'done').length
  return { index: active >= 0 ? active + 1 : done, total: rows.length }
}

export function activeView(snapshot: Snapshot): StepView | undefined {
  return snapshot.steps.find((v) => v.step === snapshot.step)
    ?? snapshot.steps.find((v) => v.status === 'active')
}

export function stationSteps(snapshot: Snapshot, id: string): StepView[] {
  return snapshot.steps.filter((v) => v.station_id === id)
}

/** The motion step a station's strategy selector controls. */
export function motionStepFor(station: Station): Step | null {
  if (PICK_ROLES.includes(station.role)) return 'pick'
  if (TRAY_ROLES.includes(station.role)) return 'place'
  if (station.role === 'home') return 'home'
  return null
}

export function stationOf(snapshot: Snapshot, step: Step | null):
  Station | undefined {
  const view = snapshot.steps.find((v) => v.step === step)
  return snapshot.stations.find((s) => s.id === view?.station_id)
}

/** The tray the held block goes to: the one the server named, or else
 * the tray whose role matches the decided verdict (a defect tray of the
 * block's defect type first). */
export function targetTray(snapshot: Snapshot): Station | undefined {
  const block = snapshot.block
  if (!block) return undefined
  const named = snapshot.stations.find((s) => s.id === block.target_station)
  if (named) return named
  const trays = snapshot.stations.filter((s) => TRAY_ROLES.includes(s.role))
  if (block.verdict === 'good') {
    return trays.find((s) => s.role === 'good_tray')
  }
  if (block.verdict == null) return undefined
  return trays.find((s) => s.role === 'defect_tray'
    && s.defect_type != null && s.defect_type === block.defect_type)
    ?? trays.find((s) => s.role === 'bad_tray')
}

/** The station the arm works at now, for the travel box: Home when idle,
 * the target tray while placing, else the station of the running step.
 * Null keeps the last one (the gripper is on the arm). */
export function armStation(snapshot: Snapshot): string | null {
  if (snapshot.run_state === 'idle') return 'home'
  const view = activeView(snapshot)
  if (!view) return null
  if (view.step === 'place') {
    const tray = targetTray(snapshot)
    if (tray) return tray.id
  }
  const station = snapshot.stations.find((s) => s.id === view.station_id)
  if (!station || station.role === 'gripper') return null
  return station.id
}

// ------------------------------------------------------------- words

const NEAR_LIMIT = 0.05
const HOLDING: Step[] = ['check_grasp', 'identify', 'inspect', 'decide',
  'ask', 'place']

const SKILL_WORDS: Record<string, string> = {
  act_pick: 'ACT',
  act_place: 'ACT',
  act_sort: 'ACT',
  act_home: 'ACT',
  ik_pick: 'IK',
  ik_place: 'IK',
  ik_home: 'IK',
  taught_home: 'Taught',
  patchcore: 'PatchCore',
}

export function skillWord(view?: StepView): string {
  if (!view?.skill) return view?.strategy === 'vision' ? 'Vision' : ''
  return SKILL_WORDS[view.skill] ?? view.skill.replace(/_/g, ' ')
}

/** True while the gripper holds a brick: from the grasp check to the
 * place. */
export function isHolding(snapshot: Snapshot): boolean {
  return snapshot.step != null && HOLDING.includes(snapshot.step)
}

const INSPECT_WORDS: Partial<Record<Step, string>> = {
  identify: 'Identifying',
  inspect: 'Inspecting',
  decide: 'Deciding',
  ask: 'Asking',
}

export function stateWord(station: Station, snapshot: Snapshot,
  running?: StepView): string {
  if (!station.seen) return 'Not seen'
  const step = running?.step
  switch (station.role) {
    case 'pick_area':
    case 'input_tray':
      if (step === 'survey') return 'Surveying'
      if (step === 'pick') return 'Picking'
      return station.count ? 'Waiting' : 'Empty'
    case 'gripper':
      if (step === 'check_grasp') return 'Checking'
      return isHolding(snapshot) ? 'Holding' : 'Empty'
    case 'inspect':
      return (step && INSPECT_WORDS[step]) ?? 'Waiting'
    case 'home':
      if (step === 'home') return 'Homing'
      if (step === 'log') return 'Logging'
      return 'Waiting'
    default:
      if (step === 'place') return 'Placing'
      if (snapshot.block?.target_station === station.id) return 'Next'
      return 'Waiting'
  }
}

export interface Deviation {
  tone: 'warn' | 'bad'
  text: string
}

export function deviation(station: Station, snapshot: Snapshot,
  views: StepView[]): Deviation | null {
  if (!station.seen || station.status === 'missing') {
    return { tone: 'warn', text: 'Not seen' }
  }
  const mine = views.some((v) => v.status === 'active')
  if (mine && snapshot.run_state === 'faulted') {
    return { tone: 'bad', text: 'Fault' }
  }
  const noted = [...views].reverse().find((v) => v.note
    && v.status !== 'upcoming')
  if (noted) return { tone: 'warn', text: `Fallback: ${noted.note}` }
  if (station.status === 'held') return { tone: 'warn', text: 'Held' }
  const block = snapshot.block
  if (station.role === 'inspect' && block?.score != null
    && block.threshold != null
    && Math.abs(block.score - block.threshold) < NEAR_LIMIT) {
    return { tone: 'warn', text: 'Score near limit' }
  }
  return null
}

// ------------------------------------------------------------- trays

/** The brick of each placed block per tray, oldest first, as far as this
 * page has seen them. Blocks placed before the page opened are null. The
 * snapshot only carries counts, so the colours are remembered here. */
export class TrayMemory {
  private time = -1
  private counts: Record<string, number> = {}
  private last: { tray: string, brick: string | null } | null = null
  readonly bricks: Record<string, (string | null)[]> = {}

  update(snapshot: Snapshot): void {
    if (snapshot.time === this.time) return
    this.time = snapshot.time
    const block = snapshot.block
    const tray = targetTray(snapshot)
    if (block && tray) this.last = { tray: tray.id, brick: block.brick }
    for (const station of snapshot.stations) {
      if (!TRAY_ROLES.includes(station.role)) continue
      const known = this.bricks[station.id] ?? []
      const before = this.counts[station.id]
      if (before != null && station.count > before) {
        const brick = this.last?.tray === station.id ? this.last.brick
          : null
        for (let i = before; i < station.count; i++) known.push(brick)
      }
      this.bricks[station.id] = known.slice(
        Math.max(0, known.length - station.count))
      this.counts[station.id] = station.count
    }
  }
}
