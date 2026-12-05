// Client-side stand-in for the HMI server, used with ?mock=1.
//
// It speaks the same messages as /ws: a snapshot at 10 Hz, metrics at 1 Hz,
// and an ack for every command. A scripted sequence walks a block through
// every station and, along the way, shows a learned-to-IK fallback, an
// unsure verdict with an operator question, a missing tray that holds the
// run, and alarms of all three priorities.
import { allowed, WHY_NOT } from './fsm'
import type {
  Alarm, BlockView, Command, CommandMessage, EventKind, HmiEvent, Metrics,
  RunState, ServerMessage, Snapshot, Station, StationStatus, Step, StepView,
  Strategy, StrategyMode,
} from './types'

type Listener = (message: ServerMessage) => void
interface Plan {
  brick: string
  score: number
  verdict: 'good' | 'bad' | 'unsure'
  defect?: string
  pickFails?: boolean
  trayAlarm?: boolean
  trayMissing?: boolean
}
interface StepSpec {
  station: string | null
  strategy: Strategy | null
  skill: string
  device: string | null
  latency: number | null
  seconds: number
}
type ModelName = 'detect' | 'pick' | 'identify' | 'tags'
type MotionStep = 'pick' | 'place' | 'home'

const SNAPSHOT_PERIOD_MS = 100
const METRICS_PERIOD_MS = 1000
const BLOCKS_PER_RUN = 8
const MAX_EVENTS = 40
const ASK_TIMEOUT_S = 12
const MISSING_TRAY_S = 6

const world = (x: number, y: number) => ({ frame: 'world', x, y, z: 0, yaw: 0 })

type MockStation = Omit<Station, 'seen' | 'status' | 'count' | 'tag'
  | 'defect_type'> & { tag?: number, defect_type?: string }

const STATIONS: MockStation[] = [
  { id: 'pick_area', role: 'pick_area', label: 'Pick area',
    locator: 'shape', camera: 'overhead', icon: 'square-dashed',
    pose: world(0.0, 0.2) },
  { id: 'gripper', role: 'gripper', label: 'Gripper', locator: 'live',
    camera: 'gripper', icon: 'grab', pose: world(-0.05, 0.05) },
  { id: 'inspect', role: 'inspect', label: 'Inspect', locator: 'taught',
    camera: 'inspect', icon: 'scan-search', pose: world(-0.2, 0.12) },
  { id: 'good', role: 'good_tray', label: 'Good tray', locator: 'tag',
    camera: 'overhead', icon: 'circle-check', tag: 3,
    pose: world(0.2, 0.28) },
  { id: 'bad', role: 'bad_tray', label: 'Bad tray', locator: 'tag',
    camera: 'overhead', icon: 'circle-x', tag: 7,
    pose: world(0.2, 0.14) },
  { id: 'missing_stud', role: 'defect_tray', label: 'Missing stud',
    locator: 'tag', camera: 'overhead', icon: 'tag', tag: 9,
    defect_type: 'missing_stud', pose: world(0.2, 0.0) },
  { id: 'home', role: 'home', label: 'Home', locator: 'taught',
    camera: 'overhead', icon: 'house', pose: world(-0.05, -0.05) },
]

// The blocks of one run, in order. Each shows one situation.
const SCRIPT: Plan[] = [
  { brick: 'red_2x4', score: 0.18, verdict: 'good' },
  { brick: 'blue_2x2', score: 0.71, verdict: 'bad',
    defect: 'missing_stud', pickFails: true },
  { brick: 'yellow_2x4', score: 0.47, verdict: 'unsure' },
  { brick: 'red_2x2', score: 0.64, verdict: 'bad', defect: 'scratch',
    trayAlarm: true },
  { brick: 'green_2x4', score: 0.12, verdict: 'good', trayMissing: true },
]
const THRESHOLD = 0.5

// What each step does: station, strategy, skill, device, latency, length.
const STEP_SPECS: Record<Step, StepSpec> = {
  survey: { station: 'pick_area', strategy: 'vision', skill: 'Tags + depth',
    device: 'CPU', latency: 14, seconds: 0.8 },
  pick: { station: 'pick_area', strategy: 'learned', skill: 'ACT pick',
    device: 'GPU', latency: 41, seconds: 2.4 },
  check_grasp: { station: 'gripper', strategy: 'vision',
    skill: 'Grasp check', device: 'CPU', latency: 6, seconds: 0.6 },
  identify: { station: 'inspect', strategy: 'vision', skill: 'Brick type',
    device: 'CPU', latency: 9, seconds: 0.6 },
  inspect: { station: 'inspect', strategy: 'vision', skill: 'PatchCore',
    device: 'NPU', latency: 23, seconds: 0.9 },
  decide: { station: 'inspect', strategy: null, skill: 'Threshold',
    device: null, latency: null, seconds: 0.4 },
  ask: { station: 'inspect', strategy: 'operator', skill: 'Operator',
    device: null, latency: null, seconds: ASK_TIMEOUT_S },
  // The place step's station is the tray chosen at Decide.
  place: { station: null, strategy: 'learned', skill: 'ACT place',
    device: 'GPU', latency: 38, seconds: 2.2 },
  home: { station: 'home', strategy: 'taught', skill: 'Home pose',
    device: 'CPU', latency: 2, seconds: 1.2 },
  log: { station: 'home', strategy: null, skill: 'Trial log',
    device: null, latency: null, seconds: 0.3 },
}
const IK_PICK: { strategy: Strategy, skill: string, device: string,
  latency: number } = { strategy: 'ik', skill: 'IK grasp', device: 'CPU',
  latency: 3 }

// Base latency in ms of each model per device, for the metrics.
const MODEL_LATENCY: Record<ModelName, Record<string, number>> = {
  detect: { CPU: 61, GPU: 17, NPU: 23 },
  pick: { CPU: 140, GPU: 41, NPU: 55 },
  identify: { CPU: 9, GPU: 6, NPU: 7 },
  tags: { CPU: 14, GPU: 14, NPU: 14 },
}
const MODEL_INFO: Record<ModelName,
  { precision: string, input_size: string, device: string }> = {
  detect: { precision: 'INT8', input_size: '256x256', device: 'NPU' },
  pick: { precision: 'FP16', input_size: '2x480x640', device: 'GPU' },
  identify: { precision: 'FP32', input_size: '224x224', device: 'CPU' },
  tags: { precision: 'FP32', input_size: '1280x720', device: 'CPU' },
}

const now = () => Date.now() / 1000
const jitter = (value: number, spread: number) => value * (1 + (Math.random() - 0.5) * spread)
const round = (value: number, digits = 1) => Number(value.toFixed(digits))

function quantile(values: number[], q: number): number | null {
  if (!values.length) return null
  const sorted = [...values].sort((a, b) => a - b)
  return sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))]
    ?? null
}

export class MockServer {
  listeners = new Set<Listener>()
  timers: ReturnType<typeof setInterval>[] = []
  runState: RunState = 'running'
  mode: 'auto' | 'step' = 'auto'
  cause = ''
  cycleIndex = 0
  left = BLOCKS_PER_RUN
  counts: Record<string, number> = {}
  strategyModes: Record<MotionStep, StrategyMode> = {
    pick: 'auto', place: 'auto', home: 'auto' }
  alarms: Alarm[] = []
  events: HmiEvent[] = []
  seen: Record<string, boolean> = {}
  devices = {} as Record<ModelName, string>
  history = {} as Record<ModelName, number[]>
  cycleTimes: number[] = []
  attempts: Record<MotionStep, number> = { pick: 0, place: 0, home: 0 }
  fallbacks: Record<MotionStep, number> = { pick: 0, place: 0, home: 0 }
  done = 0
  plan: Plan = SCRIPT[0]!
  block!: BlockView
  question: Snapshot['question'] = null
  steps: Step[] = []
  views: StepView[] = []
  stepIndex = 0
  stepElapsed = 0
  fellBack = false
  cycleStart = 0

  constructor() {
    this.listeners = new Set()
    this.timers = []
    this.runState = 'running'
    this.mode = 'auto'
    this.cause = ''
    this.cycleIndex = 0
    this.left = BLOCKS_PER_RUN
    this.counts = { good: 0, bad: 0, missing_stud: 0 }
    this.strategyModes = { pick: 'auto', place: 'auto', home: 'auto' }
    this.alarms = []
    this.events = []
    this.seen = Object.fromEntries(STATIONS.map((s) => [s.id, true]))
    this.devices = Object.fromEntries(
      Object.entries(MODEL_INFO).map(([m, info]) => [m, info.device]),
    ) as Record<ModelName, string>
    this.history = Object.fromEntries(
      Object.keys(MODEL_INFO).map((m) => [m, []]),
    ) as unknown as Record<ModelName, number[]>
    this.cycleTimes = []
    this.attempts = { pick: 0, place: 0, home: 0 }
    this.fallbacks = { pick: 0, place: 0, home: 0 }
    this.done = 0
    this.raise('3', 'Gripper camera has no frames',
      'Check the USB cable of the gripper camera', 'gripper_cam')
    this.log('run', 'Run started in Auto')
    this.newCycle()
  }

  // --- wiring -------------------------------------------------------------

  subscribe(listener: Listener): () => void {
    this.listeners.add(listener)
    if (!this.timers.length) {
      this.timers.push(setInterval(() => this.tick(), SNAPSHOT_PERIOD_MS))
      this.timers.push(
        setInterval(() => this.emit('metrics', this.metrics()),
          METRICS_PERIOD_MS),
      )
    }
    this.emit('snapshot', this.snapshot())
    this.emit('metrics', this.metrics())
    return () => {
      this.listeners.delete(listener)
      if (!this.listeners.size) {
        this.timers.forEach(clearInterval)
        this.timers = []
      }
    }
  }

  emit(type: string, data: unknown): void {
    const message = { type, data } as ServerMessage
    this.listeners.forEach((listener) => listener(message))
  }

  // --- the cycle ----------------------------------------------------------

  newCycle() {
    this.cycleIndex += 1
    this.plan = SCRIPT[(this.cycleIndex - 1) % SCRIPT.length]!
    this.block = { index: this.cycleIndex, brick: null, score: null,
      threshold: THRESHOLD, verdict: null, defect_type: null,
      target_station: null, grasp_attempts: 0 }
    this.question = null
    this.steps = ['survey', 'pick', 'check_grasp', 'identify', 'inspect',
      'decide']
    if (this.plan.verdict === 'unsure') this.steps.push('ask')
    this.steps.push('place', 'home', 'log')
    this.views = this.steps.map((step) => this.view(step))
    this.stepIndex = 0
    this.stepElapsed = 0
    this.fellBack = false
    this.cycleStart = now()
    this.startStep()
  }

  view(step: Step): StepView {
    const spec = STEP_SPECS[step]
    const view: StepView = { step, station_id: spec.station ?? '',
      status: 'upcoming', strategy: null, skill: null, device: null,
      latency_ms: null, note: '' }
    if (step === 'pick' && this.strategyModes.pick === 'classical_only') {
      return { ...view, ...this.ikPlan() }
    }
    return { ...view, strategy: spec.strategy, skill: spec.skill,
      device: spec.device }
  }

  ikPlan(): Pick<StepView, 'strategy' | 'skill' | 'device'> {
    return { strategy: IK_PICK.strategy, skill: IK_PICK.skill,
      device: IK_PICK.device }
  }

  get step(): Step {
    return this.steps[this.stepIndex] ?? 'survey'
  }

  startStep() {
    const view = this.views[this.stepIndex]!
    view.status = 'active'
    this.stepElapsed = 0
    if (this.step === 'survey' && this.plan.trayMissing) {
      this.seen.good = false
    }
    if (this.step === 'survey') {
      this.log('step_started', 'survey', 'survey')
    }
    if (this.step === 'pick') this.block.grasp_attempts = 1
    if (this.step === 'ask') {
      this.question = { id: `q${this.cycleIndex}`,
        text: `Block ${this.cycleIndex}: score ${this.plan.score} is close`
          + ` to the threshold ${THRESHOLD}. Is it good or bad?`,
        camera: 'inspect', answers: ['good', 'bad'] }
      this.log('question', 'Asked the operator: good or bad?', 'ask',
        'operator')
    }
    if (this.step === 'place') {
      this.block.target_station = this.target()
      view.station_id = this.block.target_station
    }
    if (this.step in this.attempts) this.attempts[this.step as MotionStep] += 1
  }

  target(): string {
    const { verdict, defect_type: defect } = this.block
    if (verdict === 'good') return 'good'
    if (defect && STATIONS.some((s) => s.id === defect)) return defect
    return 'bad'
  }

  tick() {
    if (this.runState === 'running') this.advance()
    this.emit('snapshot', this.snapshot())
  }

  advance() {
    const spec = STEP_SPECS[this.step]
    const view = this.views[this.stepIndex]!
    this.stepElapsed += SNAPSHOT_PERIOD_MS / 1000

    if (this.step === 'survey' && !this.seen.good) {
      if (this.stepElapsed > spec.seconds / 2) this.holdForTray()
      return
    }
    if (this.step === 'pick' && this.plan.pickFails && !this.fellBack
      && this.strategyModes.pick === 'auto'
      && this.stepElapsed > spec.seconds * 0.6) {
      this.fallBack(view)
      return
    }
    if (this.step === 'ask' && this.question
      && this.stepElapsed < ASK_TIMEOUT_S) return
    if (this.step === 'ask' && this.question) this.answer('good', true)
    if (this.stepElapsed < spec.seconds) return
    this.finishStep(view)
  }

  holdForTray() {
    this.runState = 'held'
    this.cause = 'Good tray (tag 3) not seen'
    this.raise('1', 'Good tray (tag 3) not seen',
      'Put it in view of the overhead camera', 'tray_good')
    this.views[this.stepIndex]!.note = 'good tray not seen'
    this.log('alarm', 'Held: Good tray (tag 3) not seen', 'survey')
    // In the mock the tray comes back by itself, then the run resumes.
    setTimeout(() => {
      this.seen.good = true
      this.plan = { ...this.plan, trayMissing: false }
      this.clear('tray_good')
      const held = this.views[this.stepIndex]
      if (held) held.note = ''
      if (this.runState === 'held') {
        this.runState = 'running'
        this.cause = ''
        this.log('run', 'Good tray seen again; resumed')
      }
    }, MISSING_TRAY_S * 1000)
  }

  fallBack(view: StepView): void {
    this.fellBack = true
    this.fallbacks.pick += 1
    this.block.grasp_attempts = 2
    this.log('step_failed', 'Pick: ACT no_grasp', 'pick', 'learned',
      'no_grasp', round(this.stepElapsed * 1000, 0))
    Object.assign(view, this.ikPlan(), { note: 'no_grasp' })
    this.log('fallback', 'Pick: ACT no_grasp -> IK grasp', 'pick', 'ik',
      'no_grasp')
    this.stepElapsed = 0
  }

  finishStep(view: StepView): void {
    const spec = STEP_SPECS[this.step]
    view.status = 'done'
    const base = view.strategy === 'ik' ? IK_PICK.latency : spec.latency
    view.latency_ms = base == null ? null : round(jitter(base, 0.2))
    const duration = round(this.stepElapsed * 1000, 0)

    if (this.step === 'identify') this.block.brick = this.plan.brick
    if (this.step === 'inspect') this.block.score = this.plan.score
    if (this.step === 'decide') {
      this.block.verdict = this.plan.verdict
      this.block.defect_type = this.plan.defect ?? null
      this.log('verdict', `Block ${this.cycleIndex}: ${this.plan.verdict}`
        + ` (${this.plan.score})`, 'decide')
    } else {
      this.log('step_done', `${view.skill} done`, this.step,
        view.strategy, null, duration)
    }
    if (this.step === 'place') {
      const tray = this.block.target_station ?? 'bad'
      this.counts[tray] = (this.counts[tray] ?? 0) + 1
      this.left -= 1
      if (this.plan.trayAlarm) {
        this.raise('2', 'Bad tray almost full (9 of 10)',
          'Empty the bad tray at the next pause', 'tray_full')
      }
    }

    if (this.stepIndex + 1 < this.steps.length) {
      this.stepIndex += 1
      this.startStep()
      return
    }
    this.cycleTimes.push(now() - this.cycleStart)
    this.done += 1
    if (this.left <= 0) this.left = BLOCKS_PER_RUN
    if (this.mode === 'step') {
      this.runState = 'idle'
      this.log('run', 'One cycle done; Ready')
    }
    this.newCycle()
    if (this.runState === 'idle') this.views[0]!.status = 'upcoming'
  }

  answer(answer: 'good' | 'bad', timedOut = false): void {
    this.block.verdict = answer
    this.question = null
    const who = timedOut ? 'mock answered' : 'operator answered'
    this.log('verdict', `Block ${this.cycleIndex}: ${answer} (${who})`,
      'ask', 'operator')
    this.stepElapsed = STEP_SPECS.ask.seconds
  }

  // --- alarms and events --------------------------------------------------

  raise(priority: Alarm['priority'], text: string, action: string,
    key: string): void {
    if (this.alarms.some((a) => a.id === key && a.active)) return
    this.alarms = this.alarms.filter((a) => a.id !== key)
    this.alarms.push({ id: key, priority, text, action, since: now(),
      active: true, acked: false })
    this.log('alarm', `Alarm ${priority}: ${text}`)
  }

  clear(key: string): void {
    this.alarms = this.alarms
      .map((a) => (a.id === key ? { ...a, active: false } : a))
      .filter((a) => a.active || !a.acked)
  }

  log(kind: EventKind, text: string, step: Step | null = null,
    strategy: Strategy | null = null, reason: string | null = null,
    duration: number | null = null): void {
    this.events.push({ time: now(), kind, text, step, strategy, reason,
      duration_ms: duration })
    this.events = this.events.slice(-MAX_EVENTS)
  }

  // --- commands -----------------------------------------------------------

  command({ id, name, args = {} }: CommandMessage): void {
    const a = args as Record<string, string>
    const reply = (ok: boolean, why = '') => {
      setTimeout(() => this.emit('ack', { id, ok, why }), 0)
    }
    if (!(name in WHY_NOT)) return reply(false, `Unknown command ${name}`)
    if (!allowed(name as Command, this.runState)) {
      return reply(false, WHY_NOT[name as Command])
    }

    switch (name) {
      case 'start':
      case 'step':
        this.mode = name === 'start' ? 'auto' : 'step'
        this.runState = 'running'
        this.cause = ''
        this.newCycle()
        this.log('command', name === 'start' ? 'Start auto' : 'One cycle')
        break
      case 'pause':
        this.runState = 'held'
        this.cause = 'Paused by the operator'
        this.log('command', 'Pause')
        break
      case 'resume':
        if (!this.seen.good) return reply(false, 'Good tray still not seen')
        this.runState = 'running'
        this.cause = ''
        this.log('command', 'Resume')
        break
      case 'stop':
        this.runState = 'stopped'
        this.cause = 'Cycle stopped by the operator'
        this.abortSteps()
        this.log('command', 'Stop cycle')
        break
      case 'estop':
        this.runState = 'aborted'
        this.cause = 'Emergency stop pressed; torque released'
        this.abortSteps()
        this.raise('1', 'Emergency stop pressed',
          'Check the cell is safe, then press Reset', 'estop')
        this.log('command', 'Emergency stop')
        break
      case 'reset':
        this.runState = 'idle'
        this.cause = ''
        this.clear('estop')
        this.newCycle()
        this.views[0]!.status = 'upcoming'
        this.log('command', 'Reset')
        break
      case 'ack':
        this.alarms = this.alarms
          .map((alarm) => (!a.alarm_id || alarm.id === a.alarm_id
            ? { ...alarm, acked: true } : alarm))
          .filter((a) => a.active || !a.acked)
        break
      case 'answer':
        if (!this.question) return reply(false, WHY_NOT.answer)
        this.answer(a.answer as 'good' | 'bad')
        break
      case 'set_strategy':
        this.strategyModes[a.step as MotionStep] = a.mode as StrategyMode
        this.log('command', `Strategy for ${a.step}: ${a.mode}`)
        break
      case 'set_device':
        this.devices[a.model as ModelName] = a.device ?? 'CPU'
        this.history[a.model as ModelName] = []
        this.log('command', `${a.model} now runs on ${a.device}`)
        break
      case 'bind_tag':
        this.log('command', `Tag ${a.tag} bound to ${a.role}`)
        break
      default:
        break
    }
    this.emit('snapshot', this.snapshot())
    reply(true)
  }

  abortSteps(): void {
    this.question = null
    this.views.forEach((v) => {
      if (v.status === 'active') v.status = 'held'
    })
  }

  // --- messages -----------------------------------------------------------

  stationStatus(station: { id: string, role: string }): StationStatus {
    if (!this.seen[station.id]) return 'missing'
    const mine = this.views.filter((v) => v.station_id === station.id)
    const isTray = ['good_tray', 'bad_tray', 'defect_tray']
      .includes(station.role)
    const chosen = this.block.target_station
    if (isTray && chosen && chosen !== station.id) return 'skipped'
    if (!mine.length) return 'upcoming'
    if (mine.some((v) => v.status === 'held')) return 'held'
    if (mine.some((v) => v.status === 'active')) {
      return this.runState === 'held' ? 'held' : 'active'
    }
    if (mine.every((v) => v.status === 'done')) return 'done'
    if (mine.some((v) => v.status === 'done')) return 'active'
    return 'upcoming'
  }

  snapshot(): Snapshot {
    const active = STATIONS.find((s) => s.id === this.views[this.stepIndex]
      ?.station_id)
    const stations = STATIONS.map((s) => {
      const station: Station = { tag: null, defect_type: null, ...s,
        seen: this.seen[s.id], status: this.stationStatus(s),
        count: s.role === 'pick_area' ? this.left : this.counts[s.id] ?? 0,
      } as Station
      if (s.id === 'gripper' && active) station.pose = active.pose
      return station
    })
    const running = this.runState !== 'idle'
    return {
      time: now(),
      run_state: this.runState,
      mode: this.mode,
      cause: this.cause,
      cycle_index: this.cycleIndex,
      step: running ? this.step : null,
      stations,
      steps: this.views.map((v) => ({ ...v })),
      block: running ? { ...this.block } : null,
      question: this.question,
      alarms: this.alarms.map((a) => ({ ...a })),
      events: [...this.events],
      counts: { ...this.counts, left: this.left },
      strategy_modes: { ...this.strategyModes },
      devices: [
        { name: 'Arm', health: 'ok', text: 'SO-101, torque on' },
        { name: 'Overhead cam', health: 'ok', text: '15 fps' },
        { name: 'Inspect cam', health: 'ok', text: '15 fps' },
        { name: 'Gripper cam', health: 'out_of_spec',
          text: 'No frames for 5 s' },
        { name: 'Studio', health: 'ok', text: 'erh2026' },
        { name: 'Detector', health: this.runState === 'aborted'
          ? 'check' : 'ok', text: `PatchCore on ${this.devices.detect}` },
        { name: 'Pick policy', health: 'maintenance',
          text: 'Retrain due: 2 fallbacks' },
      ],
      metrics: null,
      version: 1,
    }
  }

  metrics(): Metrics {
    const busy = this.runState === 'running'
    const models = (Object.entries(MODEL_INFO) as [ModelName,
      typeof MODEL_INFO.detect][]).map(([model, info]) => {
      const device = this.devices[model]
      const history = this.history[model]
      if (busy || !history.length) {
        history.push(jitter(MODEL_LATENCY[model][device] ?? 50, 0.3))
      }
      this.history[model] = history.slice(-200)
      return { model, device, precision: info.precision,
        input_size: info.input_size, last_ms: round(history.at(-1) ?? 0),
        p50_ms: round(quantile(history, 0.5) ?? 0),
        p95_ms: round(quantile(history, 0.95) ?? 0),
        count: history.length }
    })
    const power = busy ? jitter(27, 0.15) : jitter(9, 0.1)
    const cycle = this.cycleTimes
    const p50 = quantile(cycle, 0.5)
    const steps = Object.keys(this.attempts) as MotionStep[]
    const fallback = Object.fromEntries(steps.map(
      (s) => [s, this.attempts[s] ? this.fallbacks[s] / this.attempts[s]
        : 0]))
    return {
      power_w: round(power),
      energy_per_block_j: p50 ? round(power * p50) : null,
      cpu_pct: round(jitter(busy ? 38 : 8, 0.3)),
      gpu_pct: round(jitter(busy ? 55 : 3, 0.3)),
      gpu_freq_mhz: Math.round(jitter(busy ? 1950 : 600, 0.1)),
      npu_pct: round(jitter(busy ? 22 : 0.5, 0.4)),
      mem_used_gb: round(jitter(7.4, 0.02)),
      temps_c: { cpu_package: round(jitter(busy ? 71 : 48, 0.05)),
        gpu: round(jitter(busy ? 66 : 45, 0.05)) },
      cycle_p50_s: p50 ? round(p50) : null,
      cycle_p95_s: cycle.length ? round(quantile(cycle, 0.95) ?? 0) : null,
      blocks_per_min: p50 ? round(60 / p50) : null,
      success_rate: this.done ? 1 : null,
      fallback_rate: fallback,
      models,
      software: { openvino: '2025.4.0', anomalib: '2.2.0',
        studio: 'erh2026', devices: 'CPU, GPU, NPU' },
    }
  }
}

let server: MockServer | null = null

export function mockServer(): MockServer {
  server ??= new MockServer()
  return server
}
