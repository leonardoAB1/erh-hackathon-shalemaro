// Mirror of code/shalemaro/fsm.py: ALLOWED, WHY_NOT, SCREEN_WORDS and
// STEP_WORDS. The server is the authority and acks every command; this
// copy only hides or greys controls ahead of time. Keep it in step.
import type { Command, RunState, Step } from './types'

const ALL: RunState[] = [
  'idle', 'running', 'holding', 'held',
  'stopping', 'stopped', 'aborted', 'faulted',
]

export const ALLOWED: Record<Command, RunState[]> = {
  start: ['idle', 'stopped'],
  step: ['idle', 'stopped'],
  pause: ['running'],
  resume: ['held'],
  stop: ['running', 'holding', 'held'],
  estop: ALL.filter((s) => s !== 'aborted'),
  reset: ['aborted', 'faulted', 'stopped'],
  ack: ALL,
  answer: ['running'],
  set_strategy: ['idle', 'stopped', 'held'],
  set_device: ['idle', 'stopped'],
  swap_model: ['idle', 'stopped', 'held'],
  bind_tag: ['idle', 'stopped'],
  take_over: ['running'],
  run_test: ['idle', 'stopped'],
  recalibrate: ['idle', 'stopped'],
  install_calibration: ['idle', 'stopped'],
  set_truth: ALL,
  save_pose: ['idle', 'stopped'],
  use_best: ['idle', 'stopped', 'held'],
  reset_scores: ['idle', 'stopped', 'held'],
  set_market: ['idle', 'running', 'holding', 'held', 'stopping', 'stopped',
    'aborted', 'faulted'],
  skip_step: ['running', 'held'],
}

export const WHY_NOT: Record<Command, string> = {
  start: 'Only from Ready or Stopped',
  step: 'Only from Ready or Stopped',
  pause: 'Only while running',
  resume: 'Only while paused',
  stop: 'Nothing is running',
  estop: 'Already stopped; press Reset',
  reset: 'Only after an emergency stop, a fault or a stop',
  ack: '',
  answer: 'No question is open',
  set_strategy: 'Pause or stop the run first',
  set_device: 'Stop the run first',
  swap_model: 'Pause or stop the run first',
  bind_tag: 'Stop the run first',
  take_over: 'Only while a learned skill moves the arm',
  run_test: 'Stop the run first',
  recalibrate: 'Stop the run first',
  install_calibration: 'Stop the run first',
  set_truth: '',
  save_pose: 'Stop the run first',
  use_best: 'Pause or stop the run first',
  reset_scores: 'Pause or stop the run first',
  set_market: '',
  skip_step: 'Only while running or paused',
}

export const SCREEN_WORDS: Record<RunState, string> = {
  idle: 'Ready',
  running: 'Running',
  holding: 'Pausing',
  held: 'Paused',
  stopping: 'Stopping',
  stopped: 'Stopped',
  aborted: 'Emergency stop',
  faulted: 'Fault',
}

export const STEP_WORDS: Record<Step, string> = {
  survey: 'Survey',
  pick: 'Pick',
  check_grasp: 'Check grasp',
  identify: 'Identify',
  inspect: 'Inspect',
  decide: 'Decide',
  ask: 'Ask',
  place: 'Place',
  home: 'Home',
  log: 'Log',
}

/** The cycle in order; `ask` only runs when the verdict is unsure. */
export const CYCLE: Step[] = [
  'survey', 'pick', 'check_grasp', 'identify', 'inspect', 'decide',
  'ask', 'place', 'home', 'log',
]

/** fsm.MOTION_STEPS: steps run by the supervisor's strategy chains. */
export const MOTION_STEPS: Step[] = ['pick', 'place', 'home']

export function allowed(command: Command, state?: RunState | null): boolean {
  return state != null && ALLOWED[command].includes(state)
}
