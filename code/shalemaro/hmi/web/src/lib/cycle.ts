import { CYCLE } from '../fsm'
import type {
  Snapshot, Station, StationStatus, Step, StepView,
} from '../types'

export const TRAY_ROLES = ['good_tray', 'bad_tray', 'defect_tray']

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

/** The station the block is at now, and the one it came from. */
export function activeEdge(snapshot: Snapshot): {
  from?: string
  to?: string
} {
  const view = activeView(snapshot)
  if (!view) return {}
  const index = snapshot.steps.indexOf(view)
  const before = snapshot.steps.slice(0, index).reverse()
    .find((v) => v.station_id && v.station_id !== view.station_id)
  return { from: before?.station_id, to: view.station_id }
}

/** Seconds since this cycle's survey started, from the events. */
export function elapsed(snapshot: Snapshot): number | null {
  const start = [...snapshot.events].reverse().find((e) =>
    (e.kind === 'step_started' && e.step === 'survey')
    || e.kind === 'run')
  return start ? snapshot.time - start.time : null
}

export function stationSteps(snapshot: Snapshot, id: string): StepView[] {
  return snapshot.steps.filter((v) => v.station_id === id)
}

/** The motion step a station's strategy selector controls. */
export function motionStepFor(station: Station): Step | null {
  if (station.role === 'pick_area' || station.role === 'input_tray') {
    return 'pick'
  }
  if (TRAY_ROLES.includes(station.role)) return 'place'
  if (station.role === 'home') return 'home'
  return null
}

export function stationOf(snapshot: Snapshot, step: Step | null) {
  const view = snapshot.steps.find((v) => v.step === step)
  return snapshot.stations.find((s) => s.id === view?.station_id)
}
