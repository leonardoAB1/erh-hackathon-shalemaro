// The Weekend view: how the station's metrics changed over the hackathon,
// from /api/weekend (bench/weekend.py). Fetched when the view opens and
// every minute while it stays open. Plain SVG, sized to the container
// when drawn; a hover crosshair runs across all timeline charts at once.
import { $, fieldHtml, setHidden } from './dom'
import { escapeHtml, fmt } from './model'
import { state } from './state'

const REFRESH_MS = 60_000
const MINUTE_S = 60
/** Buckets further apart than this break the line: the monitor was off. */
const GAP_S = 3 * MINUTE_S
const CHART_H = 132
const PHASE_H = 84
const PAD_L = 52
const PAD_R = 16
const PAD_T = 10
const PAD_B = 22
const SMALL_W = 300
const SMALL_H = 120
const SMALL_PAD = 6
const SMALL_PAD_L = 40
/** Loss falling more than this many times is drawn on a log scale. */
const LOG_RATIO = 10
const TICK_TARGET_PX = 110
const Y_TICKS = 3
const RING_R = 30
const RING_STROKE = 7
const CRITERION_POINTS = 25
const TOTAL_POINTS = 100
const CHANCE_AUROC = 0.5
const BAR_H = 22
const BAR_GAP = 8
const BAR_LABEL_W = 340
const AXIS_TOP = 18
const HOUR_S = 3600
const MS_PER_S = 1000
const TIP_OFFSET_PX = 14
const MIN_WIDTH_PX = 320
const DELTA_EPS = 0.05
const TIME_STEPS_H = [1, 2, 3, 6, 12, 24]
const RESIZE_MS = 250
/** Rough width of a phase label character, to skip labels that clip. */
const LABEL_CHAR_PX = 6.5
const LABEL_PAD_PX = 4

type Stats = { mean: (number | null)[], min: (number | null)[],
  max: (number | null)[] }

interface Phase {
  kind: 'recording' | 'training' | 'cloud' | 'policy' | 'loop'
  label: string
  start: number
  end: number
  detail: string
  count: number
}

interface Kpi {
  key: string, title: string, unit: string, value: number | null,
  target: number, points: number | null
}

interface Criterion {
  criterion: string, title: string, score: number | null, kpis: Kpi[]
}

interface Window {
  key: string
  title: string
  start: number | null
  end: number | null
  story: Record<string, number | null>
  kpis: Record<string, number | null>
  scorecard: { criteria: Criterion[], total: number | null,
    measured: number, of: number }
}

interface Curve {
  id: string, name: string, policy: string, created: number | null,
  source: string, train: [number, number][], val: [number, number][],
  final_loss: number | null
}

interface Anomaly {
  source: string, camera: string, model: string, train: string,
  test: string, auroc_mean: number, auroc_min: number, auroc_max: number,
  f1_mean: number | null, bricks: number
}

interface Latency {
  model: string, device: string, precision: string, p50_ms: number,
  p95_ms: number, n: number
}

interface ModalRun {
  name: string, source: string, policy: string, gpu: string, start: number,
  end: number, measured: boolean, outcome: string, steps: number | null,
  epochs: number | null, best_action_error: number | null,
  best_epoch: number | null, curve: [number, number][], wall_h: number,
  cost_usd: number
}

interface ModalSummary {
  gpu: string
  usd_per_gpu_hour: number
  runs: ModalRun[]
  baseline: { name: string, best_action_error: number,
    curve: [number, number][] } | null
  helped: {
    gpu_hours: number | null, cost_usd: number | null,
    laptop_hours: number | null, best_run: string | null,
    best_action_error: number | null, improvement_pct: number | null,
    usd_per_pct: number | null, deployed_ms: number | null,
    deployed_device: string, deployed_timed: boolean, laptop_runs: number,
    laptop_run_hours: number | null
  }
}

export interface Weekend {
  schema: number
  generated_utc: string
  build_s: number
  range: { start: number | null, end: number | null }
  tjmax_c: number
  /** Where the days end at midnight, e.g. Europe/Zurich. */
  timezone?: string
  series: { t: number[], kwh: number[] } & Partial<Record<string, Stats>>
  phases: Phase[]
  windows: Window[]
  models: Curve[]
  anomaly: Anomaly[]
  latency: Latency[]
  modal?: ModalSummary
}

const PHASE_NAMES: Record<Phase['kind'], string> = {
  recording: 'Recording demos',
  training: 'Training on the station',
  cloud: 'Cloud training (Modal)',
  policy: 'Policy runs',
  loop: 'Closed loop',
}

const LANE_NAMES: Record<Phase['kind'], string> = {
  recording: 'Recording',
  training: 'Training',
  cloud: 'Cloud',
  policy: 'Policy',
  loop: 'Loop',
}

interface ChartSpec {
  title: string
  unit: string
  lines: { key: string, name: string, cls: string, band?: boolean }[]
  /** Fixed y range; otherwise from the data. */
  y?: [number, number]
  /** A dashed reference line with its label. */
  ref?: { value: number, label: string }
  digits: number
}

const CHARTS: ChartSpec[] = [
  { title: 'Package power', unit: 'W', digits: 1,
    lines: [{ key: 'power_w', name: 'Power', cls: 'l1', band: true }] },
  { title: 'Package temperature', unit: '°C', digits: 0,
    lines: [{ key: 'temp_c', name: 'Temperature', cls: 'l1', band: true }],
    ref: { value: 100, label: 'TjMax, throttles' } },
  { title: 'CPU and NPU busy', unit: '%', digits: 0, y: [0, 100],
    lines: [
      { key: 'cpu_pct', name: 'CPU', cls: 'l2' },
      { key: 'npu_pct', name: 'NPU', cls: 'l1' },
    ] },
  { title: 'Energy used, cumulative', unit: 'kWh', digits: 3,
    lines: [{ key: 'kwh', name: 'Energy', cls: 'l1' }] },
]

const STORY: { key: string, title: string, unit?: string, digits?: number,
  sum?: (s: Record<string, number | null>) => number | null }[] = [
  { key: 'hours_monitored', title: 'Hours on the station', unit: 'h',
    digits: 1 },
  { key: 'episodes', title: 'Demos recorded' },
  { key: 'models_trained', title: 'Models trained' },
  { key: 'training_hours', title: 'Training', unit: 'h', digits: 1,
    sum: (s) => (s.training_hours_station ?? 0)
      + (s.training_hours_cloud ?? 0) },
  { key: 'policy_runs', title: 'Policy runs' },
  { key: 'blocks_sorted', title: 'Blocks sorted' },
  { key: 'energy_kwh', title: 'Energy', unit: 'kWh', digits: 2 },
  { key: 'mean_power_w', title: 'Mean power', unit: 'W', digits: 1 },
  { key: 'peak_temp_c', title: 'Peak temperature', unit: '°C' },
  { key: 'npu_busy_hours', title: 'NPU busy', unit: 'h', digits: 2 },
]

let data: Weekend | null = null
let loading = false
let error = ''
let timer = 0
/** The x scale of the drawn timeline, for the crosshair. */
let scale: { t0: number, t1: number, x0: number, x1: number } | null = null

function storyValue(w: Window, item: typeof STORY[number]): number | null {
  return item.sum ? item.sum(w.story) : w.story[item.key] ?? null
}

async function load(): Promise<void> {
  if (loading) return
  loading = true
  try {
    const response = await fetch('/api/weekend')
    if (!response.ok) throw new Error(`HTTP ${response.status}`)
    data = await response.json() as Weekend
    zone = data.timezone
    error = ''
  } catch (e) {
    error = `Cannot load the weekend: ${(e as Error).message}`
  } finally {
    loading = false
  }
  renderWeekend()
}

/** Called when the view changes: fetch now and every minute while open. */
export function weekendView(open: boolean): void {
  if (!open) {
    if (timer) clearInterval(timer)
    timer = 0
    return
  }
  if (!timer) timer = window.setInterval(() => void load(), REFRESH_MS)
  void load()
}

// ------------------------------------------------------------- helpers

/** Times read in the event's time zone, whatever the browser's. */
let zone: string | undefined

function clockTime(t: number): string {
  return new Date(t * MS_PER_S).toLocaleTimeString([], { timeZone: zone,
    hour: '2-digit', minute: '2-digit', hourCycle: 'h23' })
}

function dayTime(t: number): string {
  return new Date(t * MS_PER_S).toLocaleString([], { timeZone: zone,
    weekday: 'short', hour: '2-digit', minute: '2-digit',
    hourCycle: 'h23' })
}

function niceStep(span: number, ticks: number): number {
  const raw = span / ticks
  const power = 10 ** Math.floor(Math.log10(raw))
  const unit = raw / power
  const nice = unit <= 1 ? 1 : unit <= 2 ? 2 : unit <= 5 ? 5 : 10
  return nice * power
}

function extent(values: (number | null)[]): [number, number] | null {
  let lo = Infinity
  let hi = -Infinity
  for (const v of values) {
    if (v == null) continue
    if (v < lo) lo = v
    if (v > hi) hi = v
  }
  return lo <= hi ? [lo, hi] : null
}

function pathOf(times: number[], values: (number | null)[],
  x: (t: number) => number, y: (v: number) => number): string {
  let d = ''
  let prev: number | null = null
  values.forEach((v, i) => {
    const t = times[i]!
    if (v == null) {
      prev = null
      return
    }
    const move = prev == null || t - prev > GAP_S
    d += `${move ? 'M' : 'L'}${x(t).toFixed(1)} ${y(v).toFixed(1)}`
    prev = t
  })
  return d
}

/** The min-max band as closed polygons, one per unbroken run. */
function bandOf(times: number[], lo: (number | null)[],
  hi: (number | null)[], x: (t: number) => number,
  y: (v: number) => number): string {
  const runs: number[][] = []
  let run: number[] = []
  times.forEach((t, i) => {
    const gap = run.length && t - times[run[run.length - 1]!]! > GAP_S
    if (lo[i] == null || hi[i] == null || gap) {
      if (run.length) runs.push(run)
      run = []
    }
    if (lo[i] != null && hi[i] != null) run.push(i)
  })
  if (run.length) runs.push(run)
  return runs.map((r) => {
    const top = r.map((i) => `${x(times[i]!).toFixed(1)} `
      + `${y(hi[i]!).toFixed(1)}`)
    const bottom = r.slice().reverse().map((i) =>
      `${x(times[i]!).toFixed(1)} `
      + `${y(lo[i]!).toFixed(1)}`)
    return `M${top.join('L')}L${bottom.join('L')}Z`
  }).join('')
}

function timeTicks(t0: number, t1: number, width: number): number[] {
  const want = Math.max(2, width / TICK_TARGET_PX)
  const hours = TIME_STEPS_H.find((h) => (t1 - t0) / (h * HOUR_S) <= want)
    ?? TIME_STEPS_H[TIME_STEPS_H.length - 1]!
  const step = hours * HOUR_S
  const ticks = []
  for (let t = Math.ceil(t0 / step) * step; t <= t1; t += step) ticks.push(t)
  return ticks
}

// ------------------------------------------------------------ scorecard

function ring(score: number | null, title: string): string {
  const c = 2 * Math.PI * RING_R
  const share = score == null ? 0 : score / CRITERION_POINTS
  const size = 2 * (RING_R + RING_STROKE)
  const mid = RING_R + RING_STROKE
  return `<div class="wk-ring"><svg viewBox="0 0 ${size} ${size}"`
    + ` aria-hidden="true"><circle class="track" cx="${mid}" cy="${mid}"`
    + ` r="${RING_R}"/><circle class="fill" cx="${mid}" cy="${mid}"`
    + ` r="${RING_R}" stroke-dasharray="${(share * c).toFixed(1)} ${c}"`
    + ` transform="rotate(-90 ${mid} ${mid})"/>`
    + `<text x="${mid}" y="${mid}" dy="0.35em">${fmt(score, 0)}</text>`
    + `</svg><span>${escapeHtml(title)}</span>`
    + `<span class="mute small">${score == null ? 'not measured'
      : `of ${CRITERION_POINTS}`}</span></div>`
}

function delta(now: number | null, before: number | null | undefined,
  digits: number, higherIsBetter = true): string {
  if (now == null || before == null) return ''
  const d = now - before
  if (Math.abs(d) < DELTA_EPS) return '<span class="wk-delta">=</span>'
  const up = d > 0
  const good = up === higherIsBetter
  return `<span class="wk-delta ${good ? 'up' : 'down'}">`
    + `${up ? '▲' : '▼'} ${fmt(Math.abs(d), digits)}</span>`
}

function dayCard(w: Window, prev: Window | undefined): string {
  const card = w.scorecard
  const rows = card.criteria.map((c, i) => {
    const before = prev?.scorecard.criteria[i]?.score
    const width = c.score == null ? 0 : c.score / CRITERION_POINTS * 100
    return `<tr><td>${escapeHtml(c.title)}</td>`
      + `<td class="wk-meter"><span style="width:${width.toFixed(0)}%">`
      + `</span></td><td class="num">${fmt(c.score, 1)}</td>`
      + `<td class="num">${prev ? delta(c.score, before, 1) : ''}</td></tr>`
  }).join('')
  return `<section class="card wk-day"><div class="card-head">`
    + `<h2 class="card-title">${escapeHtml(w.title)}</h2>`
    + `<span class="wk-total"><b>${fmt(card.total, 0)}</b>`
    + `<span class="mute"> / ${TOTAL_POINTS}</span> ${prev
      ? delta(card.total, prev.scorecard.total, 1) : ''}</span></div>`
    + `<table class="wk-crit">${rows}</table>`
    + `<p class="mute small">${card.measured} of ${card.of} KPIs measured`
    + `${prev ? `, change from ${escapeHtml(prev.title)}` : ''}</p>`
    + '</section>'
}

function scoreHtml(windows: Window[]): string {
  const whole = windows[0]!
  const days = windows.slice(1)
  const kpis = whole.scorecard.criteria.flatMap((c) => c.kpis)
    .filter((k) => k.value != null)
  const kpiText = kpis.map((k) => `<span><b>${escapeHtml(k.title)}</b> `
    + `${fmt(k.value, k.value != null && Math.abs(k.value) < 10 ? 1 : 0)}`
    + `${k.unit ? ` ${escapeHtml(k.unit)}` : ''}</span>`).join('')
  return `<section class="card wk-score"><div class="card-head">`
    + `<h2 class="card-title">Weekend scorecard</h2>`
    + `<span class="wk-total"><b>${fmt(whole.scorecard.total, 0)}</b>`
    + `<span class="mute"> / ${TOTAL_POINTS}</span></span></div>`
    + `<div class="wk-rings">${whole.scorecard.criteria.map((c) =>
      ring(c.score, c.title)).join('')}</div>`
    + `<p class="wk-kpis mute small">${kpiText}</p></section>`
    + days.map((w, i) => dayCard(w, i ? days[i - 1] : undefined)).join('')
}

function storyHtml(windows: Window[]): string {
  const whole = windows[0]!
  const days = windows.slice(1)
  return STORY.map((item) => {
    const value = storyValue(whole, item)
    const per = days.map((d) => `${escapeHtml(d.title.split(' ')[0] ?? '')} `
      + `${fmt(storyValue(d, item), item.digits ?? 0)}`).join(' · ')
    return '<section class="card wk-stat">'
      + `<span class="t">${escapeHtml(item.title)}</span>`
      + `<span class="v"><b>${fmt(value, item.digits ?? 0)}</b>${item.unit
        ? `<span class="u">${item.unit}</span>` : ''}</span>`
      + `<span class="s">${per}</span></section>`
  }).join('')
}

// ------------------------------------------------------------- timeline

function phaseRects(phases: Phase[], x: (t: number) => number,
  top: number, height: number, labels: boolean): string {
  return phases.map((p) => {
    const a = x(p.start)
    const w = Math.max(1.5, x(p.end) - a)
    const tip = `${PHASE_NAMES[p.kind]}: ${p.label}${p.detail
      ? `, ${p.detail}` : ''}, ${dayTime(p.start)} to ${clockTime(p.end)}`
    const name = p.label
    const fits = name.length * LABEL_CHAR_PX + 2 * LABEL_PAD_PX < w
    const text = labels && fits
      ? `<text x="${(a + LABEL_PAD_PX).toFixed(1)}" y="${top + height / 2}"`
        + ` dy="0.35em">${escapeHtml(name)}</text>` : ''
    return `<g class="ph ph-${p.kind}">`
      + `<rect x="${a.toFixed(1)}" y="${top}" width="${w.toFixed(1)}"`
      + ` height="${height}"><title>${escapeHtml(tip)}</title></rect>`
      + `${text}</g>`
  }).join('')
}

function dayLines(windows: Window[], x: (t: number) => number,
  top: number, bottom: number, t0: number, t1: number): string {
  return windows.slice(2).map((w) => w.start != null && w.start > t0
    && w.start < t1
    ? `<line class="wk-day-line" x1="${x(w.start)}" x2="${x(w.start)}"`
      + ` y1="${top}" y2="${bottom}"/><text class="wk-day-label"`
      + ` x="${x(w.start) + 4}" y="${top + 10}">${escapeHtml(w.title)}</text>`
    : '').join('')
}

function phaseLane(d: Weekend, width: number, t0: number, t1: number):
  string {
  const x = (t: number) => PAD_L + (t - t0) / (t1 - t0)
    * (width - PAD_L - PAD_R)
  const kinds = Object.keys(PHASE_NAMES) as Phase['kind'][]
  const lane = (PHASE_H - 4) / kinds.length
  const rows = kinds.map((kind, i) => phaseRects(
    d.phases.filter((p) => p.kind === kind), x, 2 + i * lane, lane - 2,
    true)).join('')
  const names = kinds.map((kind, i) => `<text class="wk-lane"`
    + ` x="${PAD_L - 6}" y="${2 + i * lane + lane / 2}" dy="0.35em">`
    + `${LANE_NAMES[kind]}</text>`).join('')
  return `<svg class="wk-chart" width="${width}" height="${PHASE_H}"`
    + ` role="img" aria-label="What the station did, over time">`
    + `${rows}${names}<line class="wk-cross" y1="0" y2="${PHASE_H}"/>`
    + '</svg>'
}

function chart(d: Weekend, spec: ChartSpec, width: number, t0: number,
  t1: number): string {
  const times = d.series.t
  const x = (t: number) => PAD_L + (t - t0) / (t1 - t0)
    * (width - PAD_L - PAD_R)
  const all: (number | null)[] = []
  for (const line of spec.lines) {
    if (line.key === 'kwh') {
      all.push(...d.series.kwh)
      continue
    }
    const s = d.series[line.key]
    if (!s) continue
    all.push(...(line.band ? [...s.min, ...s.max] : s.mean))
  }
  if (spec.ref) all.push(spec.ref.value)
  const range = spec.y ?? extent(all) ?? [0, 1]
  const lo = spec.y ? range[0] : Math.min(0, range[0])
  const step = niceStep(Math.max(range[1] - lo, 1e-6), Y_TICKS)
  const hi = spec.y ? range[1] : Math.ceil(range[1] / step) * step
  const bottom = CHART_H - PAD_B
  const y = (v: number) => bottom - (v - lo) / (hi - lo || 1)
    * (bottom - PAD_T)
  let grid = ''
  for (let v = lo; v <= hi + step / 2; v += step) {
    grid += `<line class="wk-grid" x1="${PAD_L}" x2="${width - PAD_R}"`
      + ` y1="${y(v)}" y2="${y(v)}"/><text class="wk-axis" x="${PAD_L - 6}"`
      + ` y="${y(v)}" dy="0.35em" text-anchor="end">${fmt(v,
        step < 1 ? Math.min(3, -Math.floor(Math.log10(step))) : 0)}</text>`
  }
  const ticks = timeTicks(t0, t1, width).map((t) => `<text class="wk-axis"`
    + ` x="${x(t)}" y="${CHART_H - 6}" text-anchor="middle">`
    + `${clockTime(t)}</text>`).join('')
  // Cloud training does not load the station: only its lane shows it.
  const local = d.phases.filter((p) => p.kind !== 'cloud')
  const bands = phaseRects(local, x, PAD_T, bottom - PAD_T, false)
  let marks = ''
  for (const line of spec.lines) {
    if (line.key === 'kwh') {
      marks += `<path class="wk-line ${line.cls}"`
        + ` d="${pathOf(times, d.series.kwh, x, y)}"/>`
      continue
    }
    const s = d.series[line.key]
    if (!s) continue
    if (line.band) {
      marks += `<path class="wk-band ${line.cls}"`
        + ` d="${bandOf(times, s.min, s.max, x, y)}"/>`
    }
    marks += `<path class="wk-line ${line.cls}"`
      + ` d="${pathOf(times, s.mean, x, y)}"/>`
  }
  const ref = spec.ref ? `<line class="wk-ref" x1="${PAD_L}"`
    + ` x2="${width - PAD_R}" y1="${y(spec.ref.value)}"`
    + ` y2="${y(spec.ref.value)}"/><text class="wk-ref-label"`
    + ` x="${width - PAD_R - 4}" y="${y(spec.ref.value) - 4}"`
    + ` text-anchor="end">${escapeHtml(spec.ref.label)}</text>` : ''
  const legend = spec.lines.length > 1 ? spec.lines.map((l) =>
    `<span class="wk-key ${l.cls}">${escapeHtml(l.name)}</span>`).join('')
    : ''
  return `<div class="wk-chart-head"><h3>${escapeHtml(spec.title)}`
    + ` <span class="mute">${escapeHtml(spec.unit)}</span></h3>${legend}`
    + `<span class="wk-read" data-chart="${CHARTS.indexOf(spec)}"></span>`
    + `</div><svg class="wk-chart" width="${width}" height="${CHART_H}"`
    + ` role="img" aria-label="${escapeHtml(spec.title)} over the weekend">`
    + `${bands}${grid}${dayLines(d.windows, x, PAD_T, bottom, t0, t1)}`
    + `${ref}${marks}${ticks}<line class="wk-cross" y1="${PAD_T}"`
    + ` y2="${bottom}"/></svg>`
}

function timelineHtml(d: Weekend, width: number): string {
  const times = d.series.t
  const t0 = d.range.start ?? times[0]
  const t1 = d.range.end ?? times[times.length - 1]
  if (t0 == null || t1 == null || t1 <= t0) {
    scale = null
    return '<p class="mute">No monitor log yet.</p>'
  }
  scale = { t0, t1, x0: PAD_L, x1: width - PAD_R }
  const kinds = Object.keys(PHASE_NAMES) as Phase['kind'][]
  const legend = kinds.map((k) => `<span class="wk-key ph-${k}">`
    + `${PHASE_NAMES[k]}</span>`).join('')
  return `<div class="wk-chart-head"><h3>What the station did</h3>`
    + `${legend}</div>${phaseLane(d, width, t0, t1)}`
    + CHARTS.map((spec) => chart(d, spec, width, t0, t1)).join('')
}

// -------------------------------------------------------------- hover

function nearest(times: number[], t: number): number {
  let lo = 0
  let hi = times.length - 1
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1
    if (times[mid]! < t) lo = mid
    else hi = mid
  }
  return Math.abs(times[lo]! - t) <= Math.abs(times[hi]! - t) ? lo : hi
}

function valueAt(spec: ChartSpec, i: number): string {
  if (!data) return ''
  return spec.lines.map((l) => {
    const v = l.key === 'kwh' ? data!.series.kwh[i]
      : data!.series[l.key]?.mean[i]
    const name = spec.lines.length > 1 ? `${l.name} ` : ''
    return `${name}<b>${fmt(v, spec.digits)}</b> ${spec.unit}`
  }).join(' · ')
}

function hover(event: PointerEvent): void {
  const box = $('[data-f="wk-timeline"]')
  if (!data || !scale || !data.series.t.length) return
  const svg = box.querySelector('svg')
  if (!svg) return
  const left = svg.getBoundingClientRect().left
  const px = event.clientX - left
  const outside = px < scale.x0 || px > scale.x1
  box.classList.toggle('hovering', !outside)
  if (outside) return
  const t = scale.t0 + (px - scale.x0) / (scale.x1 - scale.x0)
    * (scale.t1 - scale.t0)
  const i = nearest(data.series.t, t)
  const near = Math.abs(data.series.t[i]! - t) <= GAP_S
  for (const line of box.querySelectorAll<SVGLineElement>('.wk-cross')) {
    line.setAttribute('x1', String(px))
    line.setAttribute('x2', String(px))
  }
  for (const el of box.querySelectorAll<HTMLElement>('.wk-read')) {
    const spec = CHARTS[Number(el.dataset.chart)]
    el.innerHTML = spec && near ? valueAt(spec, i) : 'no data'
  }
  const doing = data.phases.filter((p) => p.start <= t && p.end >= t)
    .map((p) => `${PHASE_NAMES[p.kind]}: ${escapeHtml(p.label)}`)
  const tip = $('[data-f="wk-tip"]')
  tip.innerHTML = `<b>${dayTime(t)}</b>${doing.length
    ? `<br>${doing.join('<br>')}` : ''}`
  const room = box.clientWidth - px
  tip.style.left = `${room < tip.offsetWidth + 2 * TIP_OFFSET_PX
    ? px - tip.offsetWidth - TIP_OFFSET_PX : px + TIP_OFFSET_PX}px`
}

function leave(): void {
  const box = $('[data-f="wk-timeline"]')
  box.classList.remove('hovering')
  for (const el of box.querySelectorAll<HTMLElement>('.wk-read')) {
    el.textContent = ''
  }
}

// ---------------------------------------------------------- small charts

/** Loss often falls by orders of magnitude: then a log scale shows the
 * whole run instead of a cliff and a flat line. */
function logScale(c: Curve): boolean {
  const ys = extent([...c.train, ...c.val].map((p) => p[1]))
  return ys != null && ys[0] > 0 && ys[1] / ys[0] > LOG_RATIO
}

function curveSvg(c: Curve): string {
  const points = [...c.train, ...c.val]
  const xs = extent(points.map((p) => p[0])) ?? [0, 1]
  const ys = extent(points.map((p) => p[1])) ?? [0, 1]
  const log = logScale(c)
  const f = (v: number) => log ? Math.log10(v) : v
  const lo = log ? f(ys[0]) : Math.min(0, ys[0])
  const hi = f(ys[1])
  const left = SMALL_PAD_L
  const pad = SMALL_PAD
  const x = (v: number) => left + (v - xs[0]) / (xs[1] - xs[0] || 1)
    * (SMALL_W - left - pad)
  const y = (v: number) => SMALL_H - pad - (f(v) - lo) / (hi - lo || 1)
    * (SMALL_H - 2 * pad)
  const line = c.train.map((p, i) => `${i ? 'L' : 'M'}${x(p[0]).toFixed(1)}`
    + ` ${y(p[1]).toFixed(1)}`).join('')
  const dots = c.val.map((p) => `<circle cx="${x(p[0]).toFixed(1)}"`
    + ` cy="${y(p[1]).toFixed(1)}" r="3"><title>step ${p[0]}: val loss`
    + ` ${p[1]}</title></circle>`).join('')
  const bottom = log ? ys[0] : Math.min(0, ys[0])
  const digits = (v: number) => v === 0 ? 0 : v < 1 ? 3 : 1
  const axis = [bottom, ys[1]].map((v) => `<line class="wk-grid"`
    + ` x1="${left}" x2="${SMALL_W - pad}" y1="${y(v).toFixed(1)}"`
    + ` y2="${y(v).toFixed(1)}"/><text class="wk-axis" x="${left - 4}"`
    + ` y="${y(v).toFixed(1)}" dy="0.35em" text-anchor="end">`
    + `${fmt(v, digits(v))}</text>`).join('')
  return `<svg class="wk-small" viewBox="0 0 ${SMALL_W} ${SMALL_H}"`
    + ` role="img" aria-label="Loss of ${escapeHtml(c.name)}">${axis}`
    + `<path class="wk-line l1" d="${line}"/><g class="wk-val">${dots}</g>`
    + '</svg>'
}

function modelsHtml(models: Curve[]): string {
  if (!models.length) return '<p class="mute">No trained models found.</p>'
  return models.map((c) => {
    const first = c.train[0]?.[1]
    const drop = first && c.final_loss != null
      ? `, ${fmt((1 - c.final_loss / first) * 100, 0)} % lower` : ''
    return '<section class="wk-model">'
      + `<h3>${escapeHtml(c.name)} <span class="mute">`
      + `${escapeHtml(c.policy)}</span></h3>`
      + `${c.train.length || c.val.length ? curveSvg(c)
        : '<p class="mute small">No loss logged.</p>'}`
      + `<p class="mute small">${c.created ? dayTime(c.created) : ''}`
      + `${c.final_loss != null ? ` · final loss ${fmt(c.final_loss, 3)}`
        : ''}${drop}${logScale(c) ? ' · log scale' : ''}</p></section>`
  }).join('')
}

function anomalyHtml(rows: Anomaly[], width: number): string {
  if (!rows.length) return '<p class="mute">No Anomalib results found.</p>'
  const plot = Math.max(120, width - BAR_LABEL_W - PAD_R)
  const x = (v: number) => BAR_LABEL_W + v * plot
  let yAt = AXIS_TOP
  let svg = ''
  let source = ''
  for (const r of rows) {
    if (r.source !== source) {
      source = r.source
      yAt += source === rows[0]!.source ? 0 : BAR_GAP * 2
      svg += `<text class="wk-group" x="0" y="${yAt + 12}">`
        + `${escapeHtml(source)}</text>`
      yAt += BAR_H
    }
    const run = r.train || r.test ? ` (${r.train || '?'} → ${r.test || '?'})`
      : ''
    const label = `${r.camera} · ${r.model}${run}`
    const tip = `${label}: AUROC ${r.auroc_mean} (min ${r.auroc_min}, max`
      + ` ${r.auroc_max}) over ${r.bricks} brick${r.bricks === 1 ? '' : 's'}`
    const weak = r.auroc_mean <= CHANCE_AUROC + 0.1 ? ' weak' : ''
    svg += `<g class="wk-bar${weak}"><title>${escapeHtml(tip)}</title>`
      + `<text class="wk-axis" x="${BAR_LABEL_W - 8}" y="${yAt + BAR_H / 2}"`
      + ` dy="0.35em" text-anchor="end">${escapeHtml(label)}</text>`
      + `<rect x="${BAR_LABEL_W}" y="${yAt + 3}" rx="2"`
      + ` width="${(r.auroc_mean * plot).toFixed(1)}" height="${BAR_H - 6}"/>`
      + (r.bricks > 1 ? `<line class="wk-whisker" x1="${x(r.auroc_min)}"`
        + ` x2="${x(r.auroc_max)}" y1="${yAt + BAR_H - 1}"`
        + ` y2="${yAt + BAR_H - 1}"/>` : '')
      + `<text class="wk-bar-value" x="${x(r.auroc_mean) - 6}"`
      + ` y="${yAt + BAR_H / 2}" dy="0.35em" text-anchor="end">`
      + `${fmt(r.auroc_mean, 2)}</text></g>`
    yAt += BAR_H + BAR_GAP / 2
  }
  const top = AXIS_TOP
  const axis = [0, 0.25, 0.5, 0.75, 1].map((v) => `<line class="wk-grid"`
    + ` x1="${x(v)}" x2="${x(v)}" y1="${top}" y2="${yAt}"/>`
    + `<text class="wk-axis" x="${x(v)}" y="${yAt + 14}"`
    + ` text-anchor="middle">${v}</text>`).join('')
  const chance = `<line class="wk-ref" x1="${x(CHANCE_AUROC)}"`
    + ` x2="${x(CHANCE_AUROC)}" y1="${top}" y2="${yAt}"/>`
    + `<text class="wk-ref-label" x="${x(CHANCE_AUROC)}"`
    + ` y="${AXIS_TOP - 6}" text-anchor="middle">chance</text>`
  return `<svg class="wk-chart" width="${width}" height="${yAt + 22}"`
    + ` role="img" aria-label="Image AUROC per camera and model">`
    + `${axis}${svg}${chance}</svg>`
}

// --------------------------------------------------------------- modal

const KEPT = 'model kept'
/** Categorical slots for the runs' curves, in fixed order. */
const RUN_SLOTS = 8
const CURVE_W = 640
const CURVE_H = 220
const CURVE_PAD_L = 44
const CURVE_PAD_R = 120
const CURVE_PAD_T = 12
const CURVE_PAD_B = 28
const EPOCH_LABEL_GAP = 18

function stat(title: string, value: string, unit: string, sub: string):
  string {
  return '<section class="card wk-stat">'
    + `<span class="t">${escapeHtml(title)}</span>`
    + `<span class="v"><b>${value}</b><span class="u">${escapeHtml(unit)}`
    + `</span></span><span class="s wrap">${sub}</span></section>`
}

function runCard(r: ModalRun, slot: number | null): string {
  const kept = r.outcome === KEPT
  const swatch = slot == null ? '' : `<span class="wk-swatch c${slot}">`
    + '</span>'
  const rows: [string, string][] = [
    ['GPU', r.gpu],
    ['Wall time', `${fmt(r.wall_h, 1)} h${r.measured ? '' : ' (est.)'}`],
    ['Steps', r.steps == null ? '-' : r.steps.toLocaleString()],
    ['Epochs', fmt(r.epochs, 0)],
    ['Cost', `≈ ${fmt(r.cost_usd, 0)} USD`],
    ['Best action error', r.best_action_error == null ? '-'
      : `${fmt(r.best_action_error, 2)} (epoch ${r.best_epoch})`],
  ]
  return `<section class="wk-run${kept ? '' : ' dropped'}">`
    + `<h3>${swatch}${escapeHtml(r.name)} <span class="mute">`
    + `${escapeHtml(r.policy)}</span></h3>`
    + `<span class="wk-outcome${kept ? ' kept' : ''}">`
    + `${escapeHtml(r.outcome)}</span>`
    + `<dl>${rows.map(([k, v]) => `<dt>${k}</dt><dd>${escapeHtml(v)}</dd>`)
      .join('')}</dl>`
    + `<p class="mute small">${dayTime(r.start)} to ${clockTime(r.end)}`
    + `${r.source === 'studio' ? ', from Studio' : ', our script'}</p>`
    + '</section>'
}

function curvesSvg(m: ModalSummary, curved: ModalRun[]): string {
  const base = m.baseline
  const lines = curved.map((r) => r.curve)
  if (base) lines.push(base.curve)
  const points = lines.flat()
  if (!points.length) return ''
  const xs = extent(points.map((p) => p[0])) ?? [0, 1]
  const ys = extent(points.map((p) => p[1])) ?? [0, 1]
  const step = niceStep(ys[1], Y_TICKS)
  const hi = Math.ceil(ys[1] / step) * step
  const right = CURVE_W - CURVE_PAD_R
  const bottom = CURVE_H - CURVE_PAD_B
  const x = (v: number) => CURVE_PAD_L + (v - xs[0]) / (xs[1] - xs[0] || 1)
    * (right - CURVE_PAD_L)
  const y = (v: number) => bottom - v / hi * (bottom - CURVE_PAD_T)
  let grid = ''
  for (let v = 0; v <= hi + step / 2; v += step) {
    grid += `<line class="wk-grid" x1="${CURVE_PAD_L}" x2="${right}"`
      + ` y1="${y(v)}" y2="${y(v)}"/><text class="wk-axis"`
      + ` x="${CURVE_PAD_L - 6}" y="${y(v)}" dy="0.35em"`
      + ` text-anchor="end">${fmt(v, 0)}</text>`
  }
  for (let e = xs[0]; e <= xs[1]; e += Math.max(1, Math.ceil(
    (xs[1] - xs[0]) / 8))) {
    grid += `<text class="wk-axis" x="${x(e)}" y="${CURVE_H - 8}"`
      + ` text-anchor="middle">${e}</text>`
  }
  const path = (c: [number, number][]) => c.map((p, i) =>
    `${i ? 'L' : 'M'}${x(p[0]).toFixed(1)} ${y(p[1]).toFixed(1)}`).join('')
  const end = (c: [number, number][], name: string, cls: string) => {
    const last = c[c.length - 1]
    return last ? `<text class="wk-end ${cls}" x="${x(last[0]) + 6}"`
      + ` y="${y(last[1])}" dy="0.35em">${escapeHtml(name)}</text>` : ''
  }
  let marks = ''
  if (base) {
    marks += `<path class="wk-base" d="${path(base.curve)}"/>`
      + end(base.curve, `${base.name} baseline`, 'base')
  }
  curved.forEach((r, i) => {
    const slot = i % RUN_SLOTS + 1
    marks += `<path class="wk-run-line c${slot}" d="${path(r.curve)}"/>`
      + r.curve.map((p) => `<circle class="wk-run-dot c${slot}"`
        + ` cx="${x(p[0]).toFixed(1)}" cy="${y(p[1]).toFixed(1)}" r="4">`
        + `<title>${escapeHtml(r.name)}, epoch ${p[0]}: ${p[1]}</title>`
        + '</circle>').join('')
      + end(r.curve, r.name, '')
  })
  return `<svg class="wk-curves" viewBox="0 0 ${CURVE_W} ${CURVE_H}"`
    + ' role="img" aria-label="Validation action error per epoch">'
    + `${grid}${marks}<text class="wk-axis" x="${right + EPOCH_LABEL_GAP}"`
    + ` y="${CURVE_H - 8}">epoch</text></svg>`
}

function modalHtml(m: ModalSummary | undefined): string {
  if (!m || !m.runs.length) {
    return '<p class="mute">No Modal runs found.</p>'
  }
  const h = m.helped
  const base = m.baseline
  const curved = m.runs.filter((r) => r.curve.length
    && r.policy !== 'act')
  const slots = new Map(curved.map((r, i) => [r, i % RUN_SLOTS + 1]))
  const tiles = [
    stat('GPU hours offloaded', fmt(h.gpu_hours, 1), 'h',
      `on an ${escapeHtml(m.gpu)}; the same steps take ≈ `
      + `${fmt(h.laptop_hours, 0)} h on the laptop iGPU`),
    stat('Action error vs ACT', h.improvement_pct == null ? '-'
      : `−${fmt(h.improvement_pct, 0)}`, '%',
      base && h.best_run ? `${escapeHtml(h.best_run)} `
        + `${fmt(h.best_action_error, 2)} vs ${escapeHtml(base.name)} `
        + `${fmt(base.best_action_error, 2)}` : 'no baseline'),
    stat('Cost per % better', fmt(h.usd_per_pct, 2), 'USD',
      `${fmt(h.cost_usd, 0)} USD in all, at ${fmt(m.usd_per_gpu_hour, 0)}`
      + ' USD per GPU hour'),
    stat('Runs on the Intel iGPU', fmt(h.deployed_ms, 0), 'ms',
      `per 50-action chunk, OpenVINO on ${escapeHtml(h.deployed_device)}`
      + `${h.deployed_timed ? '' : ' (measured, see vla-training.md)'}`
      + ` · ${h.laptop_runs} runs, ${fmt(h.laptop_run_hours, 1)} h`),
  ].join('')
  const legend = curved.map((r) => `<span class="wk-key run c${slots.get(r)}">`
    + `${escapeHtml(r.name)}</span>`).join('')
    + (base ? `<span class="wk-key base">${escapeHtml(base.name)}`
      + ' baseline</span>' : '')
  return `<div class="wk-story">${tiles}</div>`
    + '<div class="wk-modal-grid"><div>'
    + `<div class="wk-chart-head"><h3>Validation action error per epoch`
    + ' <span class="mute">lower is better</span></h3>'
    + `${legend}</div>${curvesSvg(m, curved)}`
    + '<p class="mute small">Each run is scored on its own dataset\'s'
    + ' validation episodes, so compare trends, not decimals.</p></div>'
    + `<div class="wk-runs">${m.runs.map((r) =>
      runCard(r, slots.get(r) ?? null)).join('')}</div></div>`
}

function latencyHtml(rows: Latency[]): string {
  if (!rows.length) {
    return '<p class="mute">No timed steps yet (steps.csv).</p>'
  }
  return '<table class="table"><thead><tr><th>Model</th><th>Device</th>'
    + '<th>Precision</th><th class="num">p50 ms</th><th class="num">p95 ms'
    + '</th><th class="num">Runs</th></tr></thead><tbody>'
    + rows.map((r) => `<tr><td>${escapeHtml(r.model)}</td>`
      + `<td>${escapeHtml(r.device)}</td><td>${escapeHtml(r.precision)}</td>`
      + `<td class="num">${fmt(r.p50_ms, 1)}</td>`
      + `<td class="num">${fmt(r.p95_ms, 1)}</td>`
      + `<td class="num">${r.n}</td></tr>`).join('')
    + '</tbody></table>'
}

// ------------------------------------------------------------- render

let bound = false

export function renderWeekend(): void {
  if (state.view !== 'weekend') return
  const ready = data != null
  setHidden($('[data-f="wk-wait"]'), ready && !error)
  fieldHtml('wk-wait', error || (loading ? 'Loading the weekend'
    : 'Waiting for the weekend'))
  setHidden($('[data-f="wk-body"]'), !ready)
  if (!data) return
  const timeline = $('[data-f="wk-timeline"]')
  const width = Math.max(MIN_WIDTH_PX, timeline.clientWidth)
  fieldHtml('wk-score', data.windows.length ? scoreHtml(data.windows) : '')
  fieldHtml('wk-story', data.windows.length ? storyHtml(data.windows) : '')
  fieldHtml('wk-charts', timelineHtml(data, width))
  fieldHtml('wk-models', modelsHtml(data.models))
  fieldHtml('wk-anomaly', anomalyHtml(data.anomaly,
    Math.max(MIN_WIDTH_PX, $('[data-f="wk-anomaly"]').clientWidth)))
  fieldHtml('wk-modal', modalHtml(data.modal))
  fieldHtml('wk-latency', latencyHtml(data.latency))
  fieldHtml('wk-built', `Built from the station logs at `
    + `${escapeHtml(new Date(data.generated_utc).toLocaleString([],
      { timeZone: zone }))} in `
    + `${fmt(data.build_s, 2)} s. Times and days in `
    + `${escapeHtml(zone ?? 'local time')}.`
    + ' Hover a chart to read it.')
  if (!bound) {
    bound = true
    timeline.addEventListener('pointermove', hover)
    timeline.addEventListener('pointerleave', leave)
    let resize = 0
    window.addEventListener('resize', () => {
      clearTimeout(resize)
      resize = window.setTimeout(renderWeekend, RESIZE_MS)
    })
  }
}
