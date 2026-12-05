import { useEffect, useRef, useState } from 'react'
import { DeviceChip, fmt, pct } from './common.jsx'
import { allowed, STEP_WORDS, WHY_NOT } from './fsm.js'

const DEVICES = ['CPU', 'GPU', 'NPU']
const HISTORY = 60
// Throttle point used for the headroom; Core Ultra parts throttle near
// 100 C (TjMax). The server may send its own later.
const THROTTLE_C = 100
const SPARK_W = 120
const SPARK_H = 32

// Keeps the last HISTORY latencies per model and the latest p50 and p95
// seen for each model on each device, for the sparklines and Compare.
function useHistory(metrics) {
  const history = useRef({})
  const compare = useRef({})
  const [, bump] = useState(0)
  useEffect(() => {
    for (const m of metrics?.models ?? []) {
      const key = `${m.model}/${m.device}`
      if (m.last_ms != null) {
        history.current[key] = [...(history.current[key] ?? []), m.last_ms]
          .slice(-HISTORY)
      }
      compare.current[m.model] ??= {}
      compare.current[m.model][m.device] = m
    }
    bump((n) => n + 1)
  }, [metrics])
  return [history.current, compare.current]
}

function Sparkline({ values }) {
  if (!values || values.length < 2) {
    return <svg className="spark" width={SPARK_W} height={SPARK_H}
      aria-hidden="true" />
  }
  const max = Math.max(...values)
  const min = Math.min(...values)
  const span = max - min || 1
  const points = values.map((v, i) => [
    (i / (values.length - 1)) * SPARK_W,
    SPARK_H - 2 - ((v - min) / span) * (SPARK_H - 4),
  ])
  const d = points.map(([x, y], i) => `${i ? 'L' : 'M'}${x} ${y}`).join('')
  return (
    <svg className="spark" width={SPARK_W} height={SPARK_H}
      viewBox={`0 0 ${SPARK_W} ${SPARK_H}`} aria-hidden="true">
      <path d={d} />
    </svg>
  )
}

function Tile({ label, value, detail, wide = false }) {
  return (
    <div className={`perf-tile${wide ? ' wide' : ''}`}>
      <span className="perf-label">{label}</span>
      <span className="perf-value">{value}</span>
      {detail && <span className="perf-detail">{detail}</span>}
    </div>
  )
}

function ModelTile({ model, values }) {
  return (
    <div className="perf-tile model-tile">
      <span className="perf-label">
        {model.model} <DeviceChip device={model.device} />
      </span>
      <span className="perf-detail">
        {model.precision} · {model.input_size}
      </span>
      <span className="perf-value">{fmt(model.last_ms, 1, ' ms')}</span>
      <span className="perf-detail">
        p50 {fmt(model.p50_ms, 1)} · p95 {fmt(model.p95_ms, 1)} ms
      </span>
      <Sparkline values={values} />
    </div>
  )
}

function Compare({ metrics, compare, snapshot, send }) {
  const ok = allowed('set_device', snapshot?.run_state)
  return (
    <section className="panel compare" aria-label="Compare devices">
      <h2>Compare: p50 / p95 latency (ms) per device</h2>
      <table>
        <thead>
          <tr>
            <th scope="col">Model</th>
            {DEVICES.map((d) => <th key={d} scope="col">{d}</th>)}
            <th scope="col">Run on</th>
          </tr>
        </thead>
        <tbody>
          {(metrics?.models ?? []).map((m) => (
            <tr key={m.model}>
              <th scope="row">{m.model}<small>{m.precision}</small></th>
              {DEVICES.map((d) => {
                const seen = compare[m.model]?.[d]
                return (
                  <td key={d} className={d === m.device ? 'current' : ''}>
                    {seen ? `${fmt(seen.p50_ms, 1)} / ${fmt(seen.p95_ms, 1)}`
                      : '-'}
                  </td>
                )
              })}
              <td>
                <div className="segmented" role="radiogroup"
                  aria-label={`Device for ${m.model}`}>
                  {DEVICES.map((d) => (
                    <button key={d} type="button" role="radio"
                      aria-checked={d === m.device} disabled={!ok}
                      className={d === m.device ? 'selected' : ''}
                      onClick={() => send('set_device',
                        { model: m.model, device: d })}>
                      {d}
                    </button>
                  ))}
                </div>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <small className="why">{ok ? ' ' : WHY_NOT.set_device}</small>
    </section>
  )
}

export function PerformanceTab({ hmi }) {
  const { metrics, snapshot, send } = hmi
  const [history, compare] = useHistory(metrics)
  if (!metrics) return <p className="empty">Waiting for metrics...</p>
  const temps = Object.entries(metrics.temps_c ?? {})
  const fallback = Object.entries(metrics.fallback_rate ?? {})
  const software = Object.entries(metrics.software ?? {})
  return (
    <div className="performance">
      <div className="perf-grid">
        {(metrics.models ?? []).map((m) => (
          <ModelTile key={m.model} model={m}
            values={history[`${m.model}/${m.device}`]} />
        ))}
        <Tile label="Package power" value={fmt(metrics.power_w, 1, ' W')}
          detail="RAPL" />
        <Tile label="Energy per block"
          value={fmt(metrics.energy_per_block_j, 0, ' J')} />
        <Tile label="NPU busy" value={pct(metrics.npu_pct)} />
        <Tile label="GPU busy" value={pct(metrics.gpu_pct)}
          detail={`${fmt(metrics.gpu_freq_mhz, 0, ' MHz')}`} />
        <Tile label="CPU" value={pct(metrics.cpu_pct)} />
        <Tile label="Memory used" value={fmt(metrics.mem_used_gb, 1, ' GB')} />
        <Tile label="Temperatures" value={temps.length
          ? fmt(Math.max(...temps.map(([, t]) => t)), 0, ' °C') : '-'}
          detail={temps.map(([name, t]) => `${name} ${fmt(t, 0)} °C `
            + `(${fmt(THROTTLE_C - t, 0)} to throttle)`).join(' · ')} />
        <Tile label="Cycle p50 / p95" value={`${fmt(metrics.cycle_p50_s, 1)}`
          + ` / ${fmt(metrics.cycle_p95_s, 1)} s`} />
        <Tile label="Blocks per minute"
          value={fmt(metrics.blocks_per_min, 1)} />
        <Tile label="Success rate" value={metrics.success_rate == null
          ? '-' : pct(metrics.success_rate * 100)} />
        <Tile label="Fallback rate, highest step" wide
          value={fallback.length
            ? pct(Math.max(...fallback.map(([, r]) => r)) * 100) : '-'}
          detail={fallback.map(([step, r]) =>
            `${STEP_WORDS[step] ?? step} ${pct(r * 100)}`).join(' · ')} />
      </div>
      <Compare metrics={metrics} compare={compare} snapshot={snapshot}
        send={send} />
      <footer className="software">
        {software.map(([name, version]) => (
          <span key={name}><strong>{name}</strong> {version}</span>
        ))}
      </footer>
    </div>
  )
}
