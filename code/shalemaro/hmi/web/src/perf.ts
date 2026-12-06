// The Performance view, in ISA-101 order of importance: large inference
// panels (latency per model against its target, the devices compared, a
// five minute trend), a medium process row, a small machine row, then the
// scorecard strip and the detail tables. Grey by default; amber or red
// with a priority shape only when a value is abnormal. Rendered on the
// 1 Hz metrics while the view is shown; history is kept always.
import { fieldHtml, setHidden, $ } from './dom'
import { allowed, STEP_WORDS, WHY_NOT } from './fsm'
import { deviceChip, prioBadge } from './marks'
import { escapeHtml, fmt } from './model'
import { renderScorecard } from './scorecard'
import { state } from './state'
import type { Metrics, ModelMetric, Step } from './types'

const DEVICES = ['CPU', 'GPU', 'NPU'] as const
/** Core Ultra parts throttle near 100 C (TjMax). */
const THROTTLE_C = 100
/** From here up to TjMax the temperature bar shows a red zone. */
const TEMP_WARN_C = 90
const PERCENT = 100
/** About five minutes of 1 Hz metrics per trend. */
const TREND_SAMPLES = 300
/** A latency scale reaches this many times its target, or the max seen. */
const HERO_SCALE_FACTOR = 3
/** A higher-is-better scale reaches this many times its target. */
const RISE_SCALE_FACTOR = 2
/** Lower is better: amber over target, red over this many times it. */
const BAD_FACTOR = 2
/** One action chunk period at 30 Hz: a policy step should fit in it. */
const POLICY_TARGET_MS = 33
const DETECT_TARGET_MS = 30
const CYCLE_TARGET_S = 20
const RATE_TARGET_BPM = 3
const SUCCESS_TARGET_PCT = 95
const SUCCESS_LIMIT_PCT = 80
const FALLBACK_TARGET_PCT = 10
const FALLBACK_LIMIT_PCT = 30
const ENERGY_TARGET_J = 300
const POWER_TARGET_W = 15
/** Package power at which the scorecard gives no marks. */
const POWER_LIMIT_W = 45
const POWER_SCALE_W = 60
const MEM_SCALE_GB = 32
const TREND_W = 300
const TREND_H = { hero: 64, mid: 40 } as const
/** Head room over the highest of value and target in a trend. */
const TREND_TOP = 1.15
const DETECT_NAMES = ['detect', 'patchcore', 'padim', 'efficient',
  'fastflow', 'stfpm', 'dinomaly', 'anomalib']
const POLICY_NAMES = ['pick', 'place', 'sort', 'act', 'smolvla', 'pi0']

type Status = 'ok' | 'warn' | 'bad'
type Size = 'hero' | 'mid' | 'small'

/** The detector's timing on the device it runs on now. */
export function detectModel(metrics: Metrics | null):
  ModelMetric | undefined {
  const found = (metrics?.models ?? []).filter((m) => isDetector(m.model))
  return found.length ? current(found[0]!.model, found) : undefined
}

const isDetector = (name: string) =>
  DETECT_NAMES.some((n) => name.toLowerCase().includes(n))
const isPolicy = (name: string) =>
  POLICY_NAMES.some((n) => name.toLowerCase().includes(n))

const modelKey = (m: ModelMetric) => `${m.model}/${m.device}/${m.precision}`

const history: Record<string, number[]> = {}
/** The last numbers seen per model and device, to compare devices. */
const compare: Record<string, Partial<Record<string, ModelMetric>>> = {}

function maxTemp(metrics: Metrics): number | null {
  const temps = Object.values(metrics.temps_c)
  return temps.length ? Math.max(...temps) : null
}

function worstFallback(m: Metrics): number | null {
  const rates = Object.values(m.fallback_rate)
  return rates.length ? Math.max(...rates) * PERCENT : null
}

const pct = (rate: number | null) => rate == null ? null : rate * PERCENT

/** The figures with a trend: models and the process row. */
function trended(m: Metrics): Record<string, number | null> {
  const values: Record<string, number | null> = {
    cycle: m.cycle_p50_s,
    rate: m.blocks_per_min,
    success: pct(m.success_rate),
    fallback: worstFallback(m),
    energy: m.energy_per_block_j,
  }
  for (const model of m.models) values[modelKey(model)] = model.last_ms
  return values
}

/** Adds a metrics message to the history and the comparison. */
export function recordMetrics(m: Metrics): void {
  for (const [key, value] of Object.entries(trended(m))) {
    if (value == null) continue
    const list = (history[key] ??= [])
    list.push(value)
    if (list.length > TREND_SAMPLES) list.shift()
  }
  // Entries without a precision are step timings, not model runs.
  for (const model of m.models.filter((x) => x.precision)) {
    ;(compare[model.model] ??= {})[model.device] = model
  }
}

/** A KPI target from the scorecard (one source with bench/scorecard.py),
 * else the local fallback. */
function target(m: Metrics, key: string, fallback: number): number {
  for (const c of m.scorecard?.criteria ?? []) {
    const kpi = c.kpis.find((k) => k.key === key)
    if (kpi) return kpi.target
  }
  return fallback
}

function status(value: number | null, goal: number | null | undefined,
  limit: number | null | undefined, higherIsBetter = false): Status {
  if (value == null || goal == null) return 'ok'
  if (higherIsBetter) {
    if (value >= goal) return 'ok'
    return value >= (limit ?? goal / BAD_FACTOR) ? 'warn' : 'bad'
  }
  if (value <= goal) return 'ok'
  return value <= (limit ?? goal * BAD_FACTOR) ? 'warn' : 'bad'
}

const STATUS_WORDS: Record<Status, string> = {
  ok: '',
  warn: 'Off target',
  bad: 'Far off target',
}

function statusMark(s: Status): string {
  if (s === 'ok') return ''
  return `<span class="pp-mark" title="${STATUS_WORDS[s]}">`
    + `${prioBadge(s === 'bad' ? '1' : '2')}</span>`
}

interface Gauge {
  title: string
  value: number | null
  digits: number
  unit?: string
  device?: string | null
  goal?: number | null
  limit?: number | null
  higherIsBetter?: boolean
  /** p50 and p95: the normal band on the bar. */
  range?: [number | null, number | null]
  scaleMax: number
  /** A zone on the bar that is abnormal, such as near TjMax. */
  zone?: [number, number]
  /** History key for the trend. */
  key?: string
  sub?: string
  /** Extra HTML under the bar, such as the device comparison. */
  extra?: string
}

const share = (v: number, max: number) =>
  `${Math.min(PERCENT, Math.max(0, (v / max) * PERCENT)).toFixed(1)}%`

/** A horizontal analog indicator: track, normal band, target tick and a
 * marker for the value, all on one scale from 0 to ``scaleMax``. */
function analogBar(g: Gauge, labels: boolean): string {
  const max = g.scaleMax
  const parts: string[] = []
  if (g.zone) {
    parts.push(`<span class="ab-zone" style="left:${share(g.zone[0], max)};`
      + `width:${share(g.zone[1] - g.zone[0], max)}"></span>`)
  }
  const [lo, hi] = g.range ?? [null, null]
  if (lo != null && hi != null) {
    parts.push(`<span class="ab-band" style="left:${share(lo, max)};`
      + `width:${share(hi - lo, max)}"></span>`)
  }
  if (g.goal != null) {
    parts.push(`<span class="ab-goal" style="left:${share(g.goal, max)}">`
      + '</span>')
  }
  if (g.value != null) {
    parts.push(`<span class="ab-val" style="left:${share(g.value, max)}">`
      + '</span>')
  }
  const unit = g.unit ? ` ${g.unit}` : ''
  const scale = labels
    ? '<span class="ab-scale"><span>0</span>'
      + (g.goal != null ? `<span class="ab-goal-label" style="left:`
        + `${share(g.goal, max)}">target ${fmt(g.goal, 0)}</span>` : '')
      + `<span>${fmt(max, 0)}${unit}</span></span>`
    : ''
  const aria = `${g.title} ${fmt(g.value, g.digits)}${unit}`
    + (g.goal != null ? `, target ${fmt(g.goal, g.digits)}${unit}` : '')
  return `<span class="abar" role="img" aria-label="${escapeHtml(aria)}">`
    + `${parts.join('')}</span>${scale}`
}

/** A trend of the history with a dashed target line, from 0 up. */
function trend(key: string, goal: number | null | undefined,
  size: 'hero' | 'mid', digits: number, percent: boolean): string {
  const values = history[key] ?? []
  const h = TREND_H[size]
  const top = percent ? PERCENT
    : Math.max(...values, goal ?? 0, 1) * TREND_TOP
  const y = (v: number) => (h - (v / top) * h).toFixed(1)
  // Right-aligned: now is at the right edge, five minutes ago at the left.
  const first = TREND_SAMPLES - values.length
  const x = (i: number) => (((first + i) / (TREND_SAMPLES - 1)) * TREND_W)
    .toFixed(1)
  const line = values.length < 2 ? '' : `<path class="tr-line" d="${values
    .map((v, i) => `${i ? 'L' : 'M'}${x(i)} ${y(v)}`).join('')}"/>`
  const goalLine = goal == null ? ''
    : `<line class="tr-goal" x1="0" x2="${TREND_W}" y1="${y(goal)}"`
      + ` y2="${y(goal)}"/>`
  const seen = values.length
    ? `min ${fmt(Math.min(...values), digits)} · max `
      + `${fmt(Math.max(...values), digits)}` : 'No data yet'
  return `<span class="trend ${size}"><span class="tr-axis">`
    + `<span>${fmt(top, 0)}</span><span>0</span></span>`
    + `<svg viewBox="0 0 ${TREND_W} ${h}" preserveAspectRatio="none"`
    + ` aria-hidden="true">${goalLine}${line}</svg>`
    + `<span class="tr-foot"><span>5 min</span><span>${seen}</span>`
    + '<span>now</span></span></span>'
}

function panel(size: Size, g: Gauge): string {
  const s = status(g.value, g.goal, g.limit, g.higherIsBetter)
  const unit = g.unit ? `<span class="u">${g.unit}</span>` : ''
  const goal = g.goal == null || size === 'small' ? ''
    : `<span class="pp-goal">target ${g.higherIsBetter ? '≥' : '≤'} `
      + `${fmt(g.goal, Number.isInteger(g.goal) ? 0 : g.digits)}`
      + `${g.unit ? ` ${g.unit}` : ''}</span>`
  return `<section class="perf-panel ${size} ps-${s}">`
    + `<header class="pp-head"><span class="pp-title">`
    + `${escapeHtml(g.title)}</span>${deviceChip(g.device)}`
    + `${statusMark(s)}</header>`
    + `<span class="pp-value"><b>${fmt(g.value, g.digits)}</b>${unit}`
    + `${goal}</span>`
    + analogBar(g, size === 'hero')
    + (g.sub ? `<span class="pp-sub">${escapeHtml(g.sub)}</span>` : '')
    + (g.extra ?? '')
    + (size !== 'small' && g.key
      ? trend(g.key, g.goal, size, g.digits, g.unit === '%') : '')
    + '</section>'
}

/** The device each model runs on now: the registry's choice, else the
 * first one measured. */
function current(name: string, entries: ModelMetric[]): ModelMetric {
  const view = state.snapshot?.models.find((v) => v.active === name)
  return entries.find((e) => e.device === view?.device) ?? entries[0]!
}

/** CPU, GPU and NPU p50 side by side; the active device filled. */
function compareBars(name: string, active: string): string {
  const seen = DEVICES.map((d) => [d, compare[name]?.[d]?.p50_ms] as const)
  const known = seen.filter(([, v]) => v != null).map(([, v]) => v!)
  if (known.length < 2) return ''
  const max = Math.max(...known)
  const rows = seen.map(([d, v]) => `<span class="cmp-dev">${d}</span>`
    + `<span class="cmp-bar">${v == null ? '' : `<span class="cmp-fill${
      d === active ? ' on' : ''}" style="width:${share(v, max)}"></span>`}`
    + `</span><span class="cmp-v">${v == null ? '-'
      : `${fmt(v, 0)} ms`}</span>`).join('')
  const cpu = compare[name]?.CPU?.p50_ms
  const now = compare[name]?.[active]?.p50_ms
  const speedup = cpu != null && now != null && active !== 'CPU' && now > 0
    ? `<span class="cmp-gain">${fmt(cpu / now, 1)}× faster than CPU`
      + '</span>' : ''
  return `<span class="cmp" aria-label="p50 per device">${rows}</span>`
    + speedup
}

function modelTitle(name: string): string {
  if (isDetector(name)) return 'Anomaly detector'
  const low = name.toLowerCase()
  if (low.includes('pick')) return 'Pick policy'
  if (low.includes('place') || low.includes('sort')) return 'Place policy'
  return name
}

function modelGauge(m: Metrics, entries: ModelMetric[],
  size: Size): Gauge {
  const x = current(entries[0]!.model, entries)
  const goal = isDetector(x.model)
    ? target(m, 'detect_p50_ms', DETECT_TARGET_MS)
    : isPolicy(x.model) ? POLICY_TARGET_MS : null
  const key = modelKey(x)
  const seen = Math.max(...(history[key] ?? []), x.p95_ms ?? 0)
  return {
    title: size === 'hero' ? modelTitle(x.model) : x.model,
    value: x.last_ms,
    digits: 1,
    unit: 'ms',
    device: x.device,
    goal,
    range: [x.p50_ms, x.p95_ms],
    scaleMax: Math.max(goal != null ? goal * HERO_SCALE_FACTOR : 0, seen),
    key,
    sub: `${size === 'hero' ? `${x.model} · ` : ''}p50 ${fmt(x.p50_ms, 1)}`
      + ` · p95 ${fmt(x.p95_ms, 1)} · ${x.precision} ${x.input_size}`,
    extra: size === 'hero' ? compareBars(x.model, x.device) : undefined,
  }
}

function renderInference(m: Metrics, models: ModelMetric[]): void {
  const byName = new Map<string, ModelMetric[]>()
  for (const x of models) {
    byName.set(x.model, [...(byName.get(x.model) ?? []), x])
  }
  const names = [...byName.keys()]
  const order = (n: string) => isDetector(n) ? 1 : 0
  const heroes = names.filter((n) => isDetector(n) || isPolicy(n))
    .sort((a, b) => order(a) - order(b))
  const rest = names.filter((n) => !heroes.includes(n))
  fieldHtml('perf-infer', heroes.map((n) =>
    panel('hero', modelGauge(m, byName.get(n)!, 'hero'))).join('')
    || '<p class="mute">No model timed yet</p>')
  fieldHtml('perf-infer-more', rest.map((n) =>
    panel('small', modelGauge(m, byName.get(n)!, 'small'))).join(''))
}

function renderProcess(m: Metrics): void {
  const cycleGoal = target(m, 'cycle_p50_s', CYCLE_TARGET_S)
  const rateGoal = target(m, 'throughput_bpm', RATE_TARGET_BPM)
  const successGoal = target(m, 'success_pct', SUCCESS_TARGET_PCT)
  const energyGoal = target(m, 'energy_j_per_block', ENERGY_TARGET_J)
  const fallback = Object.entries(m.fallback_rate)
  fieldHtml('perf-process', [
    panel('mid', { title: 'Cycle p50', value: m.cycle_p50_s, digits: 1,
      unit: 's', goal: cycleGoal, key: 'cycle',
      range: [m.cycle_p50_s, m.cycle_p95_s],
      scaleMax: Math.max(cycleGoal * HERO_SCALE_FACTOR,
        m.cycle_p95_s ?? 0),
      sub: `p95 ${fmt(m.cycle_p95_s, 1)} s` }),
    panel('mid', { title: 'Blocks per minute', value: m.blocks_per_min,
      digits: 1, goal: rateGoal, higherIsBetter: true, key: 'rate',
      scaleMax: Math.max(rateGoal * RISE_SCALE_FACTOR,
        m.blocks_per_min ?? 0) }),
    panel('mid', { title: 'Sort success', value: pct(m.success_rate),
      digits: 0, unit: '%', goal: successGoal, limit: SUCCESS_LIMIT_PCT,
      higherIsBetter: true, key: 'success', scaleMax: PERCENT,
      sub: m.trials ? `${m.trials} blocks with a known truth`
        : 'Set the truth on the Process view' }),
    panel('mid', { title: 'Fallback, worst step', value: worstFallback(m),
      digits: 0, unit: '%', goal: FALLBACK_TARGET_PCT,
      limit: FALLBACK_LIMIT_PCT, key: 'fallback', scaleMax: PERCENT,
      sub: fallback.map(([step, r]) => `${STEP_WORDS[step as Step] ?? step}`
        + ` ${fmt(r * PERCENT, 0)} %`).join(' · ') }),
    panel('mid', { title: 'Energy per block', value: m.energy_per_block_j,
      digits: 0, unit: 'J', goal: energyGoal, key: 'energy',
      scaleMax: Math.max(energyGoal * HERO_SCALE_FACTOR,
        m.energy_per_block_j ?? 0) }),
  ].join(''))
}

function renderMachine(m: Metrics): void {
  const temp = maxTemp(m)
  fieldHtml('perf-machine', [
    panel('small', { title: 'Package power', value: m.power_w, digits: 1,
      unit: 'W', goal: target(m, 'power_w', POWER_TARGET_W),
      limit: POWER_LIMIT_W, scaleMax: POWER_SCALE_W, sub: 'RAPL' }),
    panel('small', { title: 'Max temperature', value: temp, digits: 0,
      unit: '°C', goal: TEMP_WARN_C, limit: THROTTLE_C,
      scaleMax: THROTTLE_C, zone: [TEMP_WARN_C, THROTTLE_C],
      sub: temp != null ? `${fmt(THROTTLE_C - temp, 0)} °C to throttle`
        : '' }),
    panel('small', { title: 'CPU', value: m.cpu_pct, digits: 0,
      unit: '%', scaleMax: PERCENT }),
    panel('small', { title: 'GPU busy', value: m.gpu_pct, digits: 0,
      unit: '%', scaleMax: PERCENT, sub: fmt(m.gpu_freq_mhz, 0, ' MHz') }),
    panel('small', { title: 'NPU busy', value: m.npu_pct, digits: 0,
      unit: '%', scaleMax: PERCENT }),
    panel('small', { title: 'Memory', value: m.mem_used_gb, digits: 1,
      unit: 'GB', scaleMax: MEM_SCALE_GB }),
  ].join(''))
}

export function renderPerformance(): void {
  const m = state.metrics
  setHidden($('[data-f="perf-wait"]'), m != null)
  if (!m) return
  const models = m.models.filter((x) => x.precision)
  renderInference(m, models)
  renderProcess(m)
  renderMachine(m)
  renderScorecard(m.scorecard)

  const canSwitch = allowed('set_device', state.snapshot?.run_state)
  const names = [...new Set(models.map((x) => x.model))]
  fieldHtml('compare', names.map((name) => {
    const current = models.find((x) => x.model === name)?.device ?? 'CPU'
    const cells = DEVICES.map((d) => {
      const seen = compare[name]?.[d]
      return `<td class="mono${current === d ? ' strong' : ''}">${seen
        ? `${fmt(seen.p50_ms, 1)} / ${fmt(seen.p95_ms, 1)} ms` : '-'}</td>`
    }).join('')
    const seg = DEVICES.map((d) => `<button type="button" role="radio"`
      + ` aria-checked="${current === d}" data-act="device"`
      + ` data-model="${escapeHtml(name)}" data-device="${d}"`
      + `${canSwitch ? '' : ' disabled'}>${d}</button>`).join('')
    return `<tr><td class="strong">${escapeHtml(name)}</td>${cells}`
      + `<td><span class="seg" role="radiogroup"`
      + ` aria-label="Device for ${escapeHtml(name)}">${seg}</span></td></tr>`
  }).join(''))
  fieldHtml('compare-why', canSwitch ? '' : WHY_NOT.set_device)
  fieldHtml('software', Object.entries(m.software).map(([name, version]) =>
    `<span><b>${escapeHtml(name)}</b> ${escapeHtml(version)}</span>`)
    .join(''))
}
