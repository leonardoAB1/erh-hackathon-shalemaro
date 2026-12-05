// Small shared pieces: device chips, NE 107 symbols, alarm shapes, formats.
import { Icon } from './icons.jsx'

export const PRIORITY_WORDS = { 1: 'High', 2: 'Medium', 3: 'Low' }

// NAMUR NE 107: the letter and colour of each status symbol.
export const NE107 = {
  ok: { letter: '', word: 'OK' },
  check: { letter: 'C', word: 'Function check' },
  out_of_spec: { letter: 'S', word: 'Out of spec' },
  maintenance: { letter: 'M', word: 'Maintenance' },
  failure: { letter: 'F', word: 'Failure' },
}

export function DeviceChip({ device }) {
  if (!device) return null
  return <span className="chip device-chip">{device}</span>
}

export function Ne107({ health }) {
  const symbol = NE107[health] ?? NE107.failure
  return (
    <span className={`ne107 ne107-${health}`} role="img"
      aria-label={symbol.word} title={symbol.word}>
      {symbol.letter || <Icon name="check" size="0.9em" strokeWidth={3} />}
    </span>
  )
}

// ISA-18.2 shapes: 1 red diamond, 2 orange triangle, 3 yellow square.
export function PriorityShape({ priority, size = '1.6rem' }) {
  const p = String(priority)
  const shape = {
    1: <polygon points="12,1 23,12 12,23 1,12" />,
    2: <polygon points="12,2 23,22 1,22" />,
    3: <rect x="2" y="2" width="20" height="20" rx="1" />,
  }[p]
  const textY = p === '2' ? 19 : 16.5
  return (
    <svg className={`prio prio-${p}`} viewBox="0 0 24 24" width={size}
      height={size} role="img"
      aria-label={`Priority ${p} (${PRIORITY_WORDS[p] ?? ''})`}>
      {shape}
      <text x="12" y={textY} textAnchor="middle">{p}</text>
    </svg>
  )
}

export const fmt = (value, digits = 0, unit = '') =>
  value == null || Number.isNaN(value)
    ? '-'
    : `${Number(value).toFixed(digits)}${unit}`

export const pct = (value) => (value == null ? '-' : `${Math.round(value)} %`)

export function clockTime(seconds) {
  return new Date(seconds * 1000).toLocaleTimeString([], { hour12: false })
}

export function age(seconds) {
  if (seconds == null || seconds < 0) return '-'
  if (seconds < 60) return `${Math.floor(seconds)} s`
  if (seconds < 3600) return `${Math.floor(seconds / 60)} min`
  return `${Math.floor(seconds / 3600)} h`
}

export function activeAlarms(snapshot) {
  return (snapshot?.alarms ?? []).filter((a) => a.active || !a.acked)
}

export function topPriority(alarms) {
  return alarms.reduce(
    (best, a) => (best == null || Number(a.priority) < best
      ? Number(a.priority) : best),
    null,
  )
}

export function modelByName(metrics, name) {
  return (metrics?.models ?? []).find((m) => m.model === name)
}

// Anomalib model names the detector may report under, besides "detect".
const DETECT_NAMES = ['detect', 'patchcore', 'padim', 'efficient', 'fastflow',
  'stfpm', 'dinomaly', 'anomalib']

export function detectModel(metrics) {
  return (metrics?.models ?? []).find((m) =>
    DETECT_NAMES.some((name) => m.model.toLowerCase().includes(name)))
}

export function maxTemp(metrics) {
  const temps = Object.values(metrics?.temps_c ?? {})
  return temps.length ? Math.max(...temps) : null
}
