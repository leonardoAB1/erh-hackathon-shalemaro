// Hand-written from code/shalemaro/contracts.py and code/shalemaro/fsm.py
// (SCHEMA_VERSION 1). JSON keys are the dataclass field names, enums are
// their string values, and each station also carries `icon`. Keep in step
// with those files.

export type RunState =
  | 'idle' | 'running' | 'holding' | 'held'
  | 'stopping' | 'stopped' | 'aborted' | 'faulted'
export type Mode = 'auto' | 'step'
export type Step =
  | 'survey' | 'pick' | 'check_grasp' | 'identify' | 'inspect'
  | 'decide' | 'ask' | 'place' | 'home' | 'log'
export type Command =
  | 'start' | 'step' | 'pause' | 'resume' | 'stop' | 'estop' | 'reset'
  | 'ack' | 'answer' | 'set_strategy' | 'set_device' | 'swap_model'
  | 'bind_tag' | 'take_over' | 'run_test' | 'recalibrate'
  | 'install_calibration' | 'set_truth' | 'save_pose' | 'use_best'
  | 'reset_scores' | 'set_market' | 'skip_step'

export interface Pose {
  frame: string
  x: number
  y: number
  z: number
  yaw: number
}

export type StationRole =
  | 'pick_area' | 'input_tray' | 'gripper' | 'inspect' | 'good_tray'
  | 'bad_tray' | 'defect_tray' | 'home' | 'operator'
export type Locator = 'shape' | 'tag' | 'taught' | 'live'
export type StationStatus =
  | 'upcoming' | 'active' | 'done' | 'held' | 'skipped' | 'missing'

export interface Station {
  id: string
  role: StationRole
  label: string
  locator: Locator
  camera: string
  tag: number | null
  defect_type: string | null
  pose: Pose | null
  seen: boolean
  status: StationStatus
  count: number
  icon: string
}

export type Strategy = 'learned' | 'ik' | 'taught' | 'vision' | 'operator'
export type StrategyMode = 'auto' | 'learned_only' | 'classical_only'
export type Verdict = 'good' | 'bad' | 'unsure'

export interface BlockView {
  index: number
  brick: string | null
  score: number | null
  threshold: number | null
  verdict: Verdict | null
  defect_type: string | null
  target_station: string | null
  grasp_attempts: number
}

export interface StepView {
  step: Step
  station_id: string
  status: StationStatus
  strategy: Strategy | null
  skill: string | null
  device: string | null
  latency_ms: number | null
  note: string
}

export type Priority = '1' | '2' | '3'

export interface Alarm {
  id: string
  priority: Priority
  text: string
  action: string
  since: number
  active: boolean
  acked: boolean
}

export type EventKind =
  | 'run' | 'step_started' | 'step_done' | 'step_failed' | 'fallback'
  | 'verdict' | 'question' | 'alarm' | 'command'

export interface HmiEvent {
  time: number
  kind: EventKind
  text: string
  step: Step | null
  strategy: Strategy | null
  reason: string | null
  duration_ms: number | null
}

export interface Question {
  id: string
  text: string
  camera: string
  answers: string[]
}

export type Health =
  | 'ok' | 'check' | 'out_of_spec' | 'maintenance' | 'failure'

export interface DeviceHealth {
  name: string
  health: Health
  text: string
}

export interface ModelMetric {
  model: string
  device: string
  precision: string
  input_size: string
  last_ms: number | null
  p50_ms: number | null
  p95_ms: number | null
  count: number
}

export interface ModelCandidate {
  name: string
  /** studio, openvino, fusion or ik (classical, no model). */
  kind: string
  device: string
  /** Scoreboard: finished attempts, successes, mean time of successes. */
  tries?: number
  wins?: number
  mean_s?: number | null
}

export interface ModelView {
  task: string
  active: string
  device: string
  kind: string
  loaded: boolean
  candidates: ModelCandidate[]
  error: string
}

export interface Metrics {
  power_w: number | null
  energy_per_block_j: number | null
  cpu_pct: number | null
  gpu_pct: number | null
  gpu_freq_mhz: number | null
  npu_pct: number | null
  mem_used_gb: number | null
  temps_c: Record<string, number>
  cycle_p50_s: number | null
  cycle_p95_s: number | null
  blocks_per_min: number | null
  success_rate: number | null
  fallback_rate: Record<string, number>
  models: ModelMetric[]
  software: Record<string, string>
  trials: number
  escape_rate: number | null
  overkill_rate: number | null
  type_accuracy: number | null
  first_grasp_rate: number | null
  accel_share: number | null
  openvino_share: number | null
  detect_p50_ms: number | null
  thermal_headroom_c: number | null
  scorecard: Scorecard | null
}

/** Mirror of bench/scorecard.py. */
export interface KpiScore {
  key: string
  title: string
  unit: string
  value: number | null
  target: number
  /** Share of full marks, 0 to 1, or null when not measured. */
  points: number | null
}

export interface CriterionScore {
  criterion: string
  title: string
  /** Out of 25, or null when nothing is measured. */
  score: number | null
  kpis: KpiScore[]
}

export interface Scorecard {
  criteria: CriterionScore[]
  /** Out of 100, over the criteria with a score. */
  total: number | null
  measured: number
  of: number
}

export interface Snapshot {
  /** Server clock in seconds; may be monotonic, so only differences
   * between it and other times in the snapshot mean anything. */
  time: number
  run_state: RunState
  mode: Mode
  cause: string
  cycle_index: number
  step: Step | null
  stations: Station[]
  steps: StepView[]
  block: BlockView | null
  question: Question | null
  alarms: Alarm[]
  events: HmiEvent[]
  counts: Record<string, number>
  strategy_modes: Record<string, StrategyMode>
  devices: DeviceHealth[]
  metrics: Metrics | null
  models: ModelView[]
  /** The market switches models between blocks. */
  market?: boolean
  tests: TestsView
  /** What the blocks now in the pick area are, as trials.csv logs them;
   * null when unknown. */
  truth: 'good' | 'bad' | null
  version: number
}

export interface CalibrationView {
  present: boolean
  source: string
  created_unix: number
  fit_median_px: number | null
  rms_mm: number | null
}

export interface TestResult {
  name: string
  ok: boolean
  message: string
  time_unix: number
  duration_s: number | null
  reach_error_mm: number | null
  tag_gap_mm: number | null
}

export interface EpisodeView {
  episode: number
  frames: number
  held_out_median_px: number
  base_shift_mm: number
}

export interface RecalView {
  stage: 'idle' | 'running' | 'done' | 'failed'
  detail: string
  dataset: string
  frames: number
  median_px: number | null
  p90_px: number | null
  episodes: EpisodeView[]
  base_shift_mm: number | null
  base_turn_deg: number | null
  installable: boolean
}

export interface TestsView {
  calibration: CalibrationView
  last: TestResult | null
  recal: RecalView
  running: string
  available: boolean
}

export interface Ack {
  id: string
  ok: boolean
  why: string
}

export type ServerMessage =
  | { type: 'snapshot'; data: Snapshot }
  | { type: 'metrics'; data: Metrics }
  | ({ type: 'ack' } & Ack)
  | { type: 'ack'; data: Ack }

export interface CommandMessage {
  type: 'command'
  id: string
  name: Command
  args: Record<string, unknown>
}
