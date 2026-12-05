import { useEffect, useRef } from 'react'
import { Card, DeviceChip, Sparkline } from '../components/ui'
import type { Hmi } from '../connection'
import { allowed, STEP_WORDS, WHY_NOT } from '../fsm'
import { cn } from '../lib/cn'
import { fmt } from '../lib/format'
import { useHistory } from '../lib/useHistory'
import { Segmented } from '../process/StationWindow'
import type { Metrics, ModelMetric, Step } from '../types'

const DEVICES = ['CPU', 'GPU', 'NPU'] as const
type Device = (typeof DEVICES)[number]
// Core Ultra parts throttle near 100 C (TjMax).
const THROTTLE_C = 100
const PERCENT = 100
const DETECT_NAMES = ['detect', 'patchcore', 'padim', 'efficient',
  'fastflow', 'stfpm', 'dinomaly', 'anomalib']

export function detectModel(metrics: Metrics | null):
  ModelMetric | undefined {
  return (metrics?.models ?? []).find((m) =>
    DETECT_NAMES.some((name) => m.model.toLowerCase().includes(name)))
}

const modelKey = (m: ModelMetric) =>
  `${m.model}/${m.device}/${m.precision}`

function Tile({ title, value, unit, sub, history, device }: {
  title: string
  value: string
  unit?: string
  sub?: string
  history?: number[]
  device?: string
}) {
  return (
    <Card>
      <span className="flex items-center gap-1.5 text-sm text-mute">
        {title} <DeviceChip device={device} />
      </span>
      <span className="mt-1 flex items-baseline gap-1">
        <span className="text-big font-bold tabular-nums">{value}</span>
        {unit && <span className="text-sm text-mute">{unit}</span>}
      </span>
      <span className="truncate text-xs text-mute">{sub ?? ' '}</span>
      <Sparkline values={history} className="mt-1" />
    </Card>
  )
}

function maxTemp(metrics: Metrics): number | null {
  const temps = Object.values(metrics.temps_c)
  return temps.length ? Math.max(...temps) : null
}

export function PerformanceView({ hmi }: { hmi: Hmi }) {
  const { metrics, snapshot, send } = hmi
  const compare = useRef<Record<string, Partial<Record<string,
    ModelMetric>>>>({})
  const values: Record<string, number | null> = {
    power: metrics?.power_w ?? null,
    energy: metrics?.energy_per_block_j ?? null,
    npu: metrics?.npu_pct ?? null,
    gpu: metrics?.gpu_pct ?? null,
    cpu: metrics?.cpu_pct ?? null,
    mem: metrics?.mem_used_gb ?? null,
    temp: metrics ? maxTemp(metrics) : null,
    cycle: metrics?.cycle_p50_s ?? null,
    rate: metrics?.blocks_per_min ?? null,
  }
  for (const m of metrics?.models ?? []) values[modelKey(m)] = m.last_ms
  const history = useHistory(values, metrics)

  useEffect(() => {
    // Entries without a precision are step timings, not model runs.
    for (const m of (metrics?.models ?? []).filter((x) => x.precision)) {
      const row = (compare.current[m.model] ??= {})
      row[m.device] = m
    }
  }, [metrics])

  if (!metrics) {
    return <p className="p-4 text-sm text-mute">Waiting for metrics</p>
  }
  const canSwitch = allowed('set_device', snapshot?.run_state)
  const fallback = Object.entries(metrics.fallback_rate)
  const worst = fallback.length
    ? Math.max(...fallback.map(([, r]) => r)) : null
  const models = metrics.models.filter((m) => m.precision)
  const names = [...new Set(models.map((m) => m.model))]

  return (
    <div className="flex flex-col gap-4">
      <div className="grid grid-cols-[repeat(auto-fill,minmax(13rem,1fr))] gap-4">
        {models.map((m) => (
          <Tile key={modelKey(m)} title={m.model} device={m.device}
            value={fmt(m.last_ms, 1)} unit="ms"
            sub={`p50 ${fmt(m.p50_ms, 1)} · p95 ${fmt(m.p95_ms, 1)} · `
              + `${m.precision} ${m.input_size}`}
            history={history[modelKey(m)]} />
        ))}
        <Tile title="Package power" value={fmt(metrics.power_w, 1)}
          unit="W" sub="RAPL" history={history.power} />
        <Tile title="Energy per block"
          value={fmt(metrics.energy_per_block_j, 0)} unit="J"
          history={history.energy} />
        <Tile title="NPU busy" value={fmt(metrics.npu_pct, 0)} unit="%"
          history={history.npu} />
        <Tile title="GPU busy" value={fmt(metrics.gpu_pct, 0)} unit="%"
          sub={fmt(metrics.gpu_freq_mhz, 0, ' MHz')} history={history.gpu} />
        <Tile title="CPU" value={fmt(metrics.cpu_pct, 0)} unit="%"
          history={history.cpu} />
        <Tile title="Memory" value={fmt(metrics.mem_used_gb, 1)} unit="GB"
          history={history.mem} />
        <Tile title="Max temperature" value={fmt(values.temp, 0)} unit="°C"
          sub={values.temp != null
            ? `${fmt(THROTTLE_C - values.temp, 0)} °C to throttle` : ''}
          history={history.temp} />
        <Tile title="Cycle p50" value={fmt(metrics.cycle_p50_s, 1)}
          unit="s" sub={`p95 ${fmt(metrics.cycle_p95_s, 1)} s`}
          history={history.cycle} />
        <Tile title="Blocks per minute"
          value={fmt(metrics.blocks_per_min, 1)} history={history.rate} />
        <Tile title="Success" unit="%"
          value={fmt(metrics.success_rate == null ? null
            : metrics.success_rate * PERCENT, 0)} />
        <Tile title="Fallback, worst step" unit="%"
          value={fmt(worst == null ? null : worst * PERCENT, 0)}
          sub={fallback.map(([step, r]) =>
            `${STEP_WORDS[step as Step] ?? step} ${fmt(r * PERCENT, 0)} %`)
            .join(' · ')} />
      </div>

      <Card title="Compare devices">
        <div className="min-w-0 overflow-x-auto">
        <table className="w-full min-w-[40rem] text-left text-sm">
          <thead className="text-xs text-mute">
            <tr className="border-b border-line">
              <th className="py-2 font-medium">Model</th>
              {DEVICES.map((d) => (
                <th key={d} className="py-2 font-medium">{d} p50 / p95</th>
              ))}
              <th className="py-2 font-medium">Run on</th>
            </tr>
          </thead>
          <tbody>
            {names.map((name) => {
              const current = models.find((m) => m.model === name)
              return (
                <tr key={name} className="border-b border-line">
                  <td className="py-2 font-semibold">{name}</td>
                  {DEVICES.map((d) => {
                    const seen = compare.current[name]?.[d]
                    return (
                      <td key={d} className={cn('py-2 font-mono',
                        current?.device === d && 'font-bold')}>
                        {seen ? `${fmt(seen.p50_ms, 1)} / `
                          + `${fmt(seen.p95_ms, 1)} ms` : '-'}
                      </td>
                    )
                  })}
                  <td className="py-2">
                    <Segmented<Device> label={`Device for ${name}`}
                      value={(current?.device ?? 'CPU') as Device}
                      options={DEVICES.map((d) => [d, d])}
                      disabled={!canSwitch}
                      onChange={(device) => send('set_device',
                        { model: name, device })} />
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
        </div>
        {!canSwitch && (
          <p className="mt-2 text-xs text-mute">{WHY_NOT.set_device}</p>
        )}
      </Card>

      <p className="flex flex-wrap gap-x-5 text-xs text-mute">
        {Object.entries(metrics.software).map(([name, version]) => (
          <span key={name}><b className="font-semibold">{name}</b> {version}</span>
        ))}
      </p>
    </div>
  )
}
