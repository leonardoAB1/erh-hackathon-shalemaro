// What the page knows: the latest snapshot and metrics from the server,
// plus the operator's own choices (view, camera focus, open window).
import type { Metrics, Snapshot } from './types'
import type { CommandResult } from './ws'

export type View =
  'process' | 'performance' | 'tests' | 'alarms' | 'weekend'

/** A snapshot older than this greys the main panel. */
export const STALE_MS = 2000

export interface PageState {
  snapshot: Snapshot | null
  receivedMs: number
  metrics: Metrics | null
  live: boolean
  view: View
  /** The camera the operator keeps in focus; null follows the step. */
  focus: string | null
  /** The station whose window is open. */
  openStation: string | null
  allEvents: boolean
  lastResult: CommandResult | null
  /** Where the arm was drawn last; kept while the gripper works. */
  armAt: string | null
}

export const state: PageState = {
  snapshot: null,
  receivedMs: 0,
  metrics: null,
  live: false,
  view: 'process',
  focus: null,
  openStation: null,
  allEvents: false,
  lastResult: null,
  armAt: 'home',
}

export function isStale(now = Date.now()): boolean {
  return state.receivedMs === 0 || now - state.receivedMs > STALE_MS
}

/** Live link and fresh data. */
export function connected(now = Date.now()): boolean {
  return state.live && !isStale(now)
}
