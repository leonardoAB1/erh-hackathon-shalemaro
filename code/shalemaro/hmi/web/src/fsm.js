// Mirror of code/shalemaro/fsm.py: ALLOWED, WHY_NOT, SCREEN_WORDS,
// STATE_ICONS and STEP_WORDS. The server is the authority and answers every
// command with an ack; this copy only greys out controls ahead of time.
// Change it whenever fsm.py changes.

const ALL = [
  'idle', 'running', 'holding', 'held',
  'stopping', 'stopped', 'aborted', 'faulted',
]

export const ALLOWED = {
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
  bind_tag: ['idle', 'stopped'],
}

export const WHY_NOT = {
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
  bind_tag: 'Stop the run first',
}

export const SCREEN_WORDS = {
  idle: 'Ready',
  running: 'Running',
  holding: 'Pausing',
  held: 'Paused',
  stopping: 'Stopping',
  stopped: 'Stopped',
  aborted: 'Emergency stop',
  faulted: 'Fault',
}

export const STATE_ICONS = {
  idle: 'circle',
  running: 'play',
  holding: 'pause',
  held: 'pause',
  stopping: 'square',
  stopped: 'square',
  aborted: 'octagon-x',
  faulted: 'triangle-alert',
}

export const STEP_WORDS = {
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

// fsm.MOTION_STEPS, in the order the cycle runs them.
export const MOTION_STEPS = ['pick', 'place', 'home']

export function allowed(command, state) {
  return Boolean(state) && ALLOWED[command].includes(state)
}
