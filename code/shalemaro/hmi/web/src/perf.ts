// The Performance view: a tile per model and per machine figure with its
// last minute as a sparkline, and the device comparison. Rendered on the
// 1 Hz metrics while the view is shown; history is kept always.
import { fieldHtml, setHidden, $ } from './dom'
import { allowed, STEP_WORDS, WHY_NOT } from './fsm'
import { deviceChip } from './marks'
import { escapeHtml, fmt } from './model'
import { renderScorecard } from './scorecard'
import { state } from './state'
import type { Metrics, ModelMetric, Step } from './types'

const DEVICES = ['CPU', 'GPU', 'NPU'] as const
/** Core Ultra parts throttle near 100 C (TjMax). */
const THROTTLE_C = 100
const PERCENT = 100
const HISTORY = 60
const SPARK_W = 120
const SPARK_H = 28
const SPARK_PAD = 2
const DETECT_NAMES = ['detect', 'patchcore', 'padim', 'efficient',
  'fastflow', 'stfpm', 'dinomaly', 'anomalib']

export function detectModel(metrics: Metrics | null):
  ModelMetric | undefined {
  return (metrics?.models ?? []).find((m) =>
    DETECT_NAMES.some((name) => m.model.toLowerCase().includes(name)))
}

const modelKey = (m: ModelMetric) => `${m.model}/${m.device}/${m.precision}`

const history: Record<string, number[]> = {}
/** The last numbers seen per model and device, to compare devices. */
const compare: Record<string, Partial<Record<string, ModelMetric>>> = {}

function maxTemp(metrics: Metrics): number | null {
  const temps = Object.values(metrics.temps_c)
  return temps.length ? Math.max(...temps) : null
}

function figures(m: Metrics): Record<string, number | null> {
  const values: Record<string, number | null> = {
    power: m.power_w,
    energy: m.energy_per_block_j,
    npu: m.npu_pct,
    gpu: m.gpu_pct,
    cpu: m.cpu_pct,
    mem: m.mem_used_gb,
    temp: maxTemp(m),
    cycle: m.cycle_p50_s,
    rate: m.blocks_per_min,
  }
  for (const model of m.models) values[modelKey(model)] = model.last_ms
  return values
}

/** Adds a metrics message to the history and the comparison. */
export function recordMetrics(m: Metrics): void {
  for (const [key, value] of Object.entries(figures(m))) {
    if (value == null) continue
    const list = (history[key] ??= [])
    list.push(value)
    if (list.length > HISTORY) list.shift()
  }
  // Entries without a precision are step timings, not model runs.
  for (const model of m.models.filter((x) => x.precision)) {
    ;(compare[model.model] ??= {})[model.device] = model
  }
}

function spark(values: number[] | undefined): string {
  if (!values || values.length < 2) {
    return `<svg class="spark" viewBox="0 0 ${SPARK_W} ${SPARK_H}"`
      + ' aria-hidden="true"></svg>'
  }
  const max = Math.max(...values)
  const min = Math.min(...values)
  const span = max - min || 1
  const d = values.map((v, i) => {
    const x = (i / (values.length - 1)) * SPARK_W
    const y = SPARK_H - SPARK_PAD
      - ((v - min) / span) * (SPARK_H - 2 * SPARK_PAD)
    return `${i ? 'L' : 'M'}${x.toFixed(1)} ${y.toFixed(1)}`
  }).join('')
  return `<svg class="spark" viewBox="0 0 ${SPARK_W} ${SPARK_H}"`
    + ` preserveAspectRatio="none" aria-hidden="true"><path d="${d}"/></svg>`
}

function tile(title: string, value: string, o: {
  unit?: string, sub?: string, key?: string, device?: string,
} = {}): string {
  return '<section class="card perf-tile">'
    + `<span class="t">${escapeHtml(title)} ${deviceChip(o.device)}</span>`
    + `<span class="v"><b>${value}</b>${o.unit
      ? `<span class="u">${o.unit}</span>` : ''}</span>`
    + `<span class="s">${escapeHtml(o.sub ?? '')}</span>`
    + `${o.key ? spark(history[o.key]) : spark(undefined)}</section>`
}

export function renderPerformance(): void {
  const m = state.metrics
  setHidden($('[data-f="perf-wait"]'), m != null)
  if (!m) return
  renderScorecard(m.scorecard)
  const temp = maxTemp(m)
  const fallback = Object.entries(m.fallback_rate)
  const worst = fallback.length ? Math.max(...fallback.map(([, r]) => r))
    : null
  const models = m.models.filter((x) => x.precision)
  fieldHtml('perf-tiles', [
    ...models.map((x) => tile(x.model, fmt(x.last_ms, 1), {
      unit: 'ms', device: x.device, key: modelKey(x),
      sub: `p50 ${fmt(x.p50_ms, 1)} · p95 ${fmt(x.p95_ms, 1)} · `
        + `${x.precision} ${x.input_size}`,
    })),
    tile('Package power', fmt(m.power_w, 1), { unit: 'W', sub: 'RAPL',
      key: 'power' }),
    tile('Energy per block', fmt(m.energy_per_block_j, 0), { unit: 'J',
      key: 'energy' }),
    tile('NPU busy', fmt(m.npu_pct, 0), { unit: '%', key: 'npu' }),
    tile('GPU busy', fmt(m.gpu_pct, 0), { unit: '%', key: 'gpu',
      sub: fmt(m.gpu_freq_mhz, 0, ' MHz') }),
    tile('CPU', fmt(m.cpu_pct, 0), { unit: '%', key: 'cpu' }),
    tile('Memory', fmt(m.mem_used_gb, 1), { unit: 'GB', key: 'mem' }),
    tile('Max temperature', fmt(temp, 0), { unit: '°C', key: 'temp',
      sub: temp != null ? `${fmt(THROTTLE_C - temp, 0)} °C to throttle`
        : '' }),
    tile('Cycle p50', fmt(m.cycle_p50_s, 1), { unit: 's', key: 'cycle',
      sub: `p95 ${fmt(m.cycle_p95_s, 1)} s` }),
    tile('Blocks per minute', fmt(m.blocks_per_min, 1), { key: 'rate' }),
    tile('Success', fmt(m.success_rate == null ? null
      : m.success_rate * PERCENT, 0), { unit: '%' }),
    tile('Fallback, worst step', fmt(worst == null ? null
      : worst * PERCENT, 0), { unit: '%', sub: fallback.map(([step, r]) =>
      `${STEP_WORDS[step as Step] ?? step} ${fmt(r * PERCENT, 0)} %`)
      .join(' · ') }),
  ].join(''))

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
