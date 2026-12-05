import { useEffect, useState } from 'react'
import { AlarmsTab } from './alarms.jsx'
import { CameraColumn } from './cameras.jsx'
import {
  activeAlarms, detectModel, DeviceChip, fmt, maxTemp, modelByName, Ne107,
  PriorityShape,
} from './common.jsx'
import { useHmi } from './connection.js'
import { allowed, SCREEN_WORDS, STATE_ICONS, STEP_WORDS } from './fsm.js'
import { Icon } from './icons.jsx'
import { PerformanceTab } from './performance.jsx'
import { ProcessTab } from './process.jsx'

const TABS = ['Process', 'Performance', 'Alarms']
const MODE_WORDS = { auto: 'Auto', step: 'One cycle' }
const THEME_KEY = 'shalemaro-hmi-theme'

function useTheme() {
  const [theme, setTheme] = useState(
    () => localStorage.getItem(THEME_KEY) ?? 'dark',
  )
  useEffect(() => {
    document.documentElement.dataset.theme = theme
    localStorage.setItem(THEME_KEY, theme)
  }, [theme])
  return [theme, () => setTheme(theme === 'dark' ? 'light' : 'dark')]
}

function MachineState({ snapshot, connected }) {
  if (!connected) {
    return (
      <div className="field machine state-lost" role="status">
        <span className="field-label">Machine</span>
        <span className="state-word">
          <Icon name="wifi-off" /> No connection
        </span>
        <span className="cause">Waiting for the HMI server</span>
      </div>
    )
  }
  const state = snapshot.run_state
  const step = snapshot.step ? STEP_WORDS[snapshot.step] : ''
  const cause = snapshot.cause
    || (step ? `Block ${snapshot.cycle_index} · ${step}` : '')
  return (
    <div className={`field machine state-${state}`} role="status">
      <span className="field-label">Machine</span>
      <span className="state-word">
        <Icon name={STATE_ICONS[state]} /> {SCREEN_WORDS[state] ?? state}
      </span>
      <span className="cause" title={cause}>{cause || ' '}</span>
    </div>
  )
}

function StatusBar({ hmi, theme, toggleTheme, openAlarms }) {
  const { snapshot, connected, send, mock } = hmi
  const alarms = activeAlarms(snapshot)
  const top = alarms.reduce(
    (best, a) => Math.min(best, Number(a.priority)), Infinity,
  )
  const unacked = alarms.some((a) => !a.acked)
  const state = snapshot?.run_state
  const canStop = allowed('estop', state)
  return (
    <header className="status-bar">
      <div className="brand">
        shalemaro
        {mock && <span className="chip mock-chip">Mock</span>}
      </div>
      <MachineState snapshot={snapshot} connected={connected} />
      <div className="field">
        <span className="field-label">Mode</span>
        <span className="field-value">
          {MODE_WORDS[snapshot?.mode] ?? '-'}
        </span>
      </div>
      <button type="button" className={`field alarm-field${
        unacked ? ' unacked' : ''}`} onClick={openAlarms}
        aria-label={`Alarms: ${alarms.length}. Open the alarm list`}>
        <span className="field-label">Alarms</span>
        <span className="field-value">
          {alarms.length ? (
            <>
              <PriorityShape priority={top} size="1.4rem" />
              {alarms.length} active
            </>
          ) : 'None'}
        </span>
      </button>
      <div className="field devices">
        <span className="field-label">Devices</span>
        <ul className="device-list">
          {(snapshot?.devices ?? []).map((d) => (
            <li key={d.name} title={`${d.name}: ${d.text}`}>
              <Ne107 health={d.health} />
              <span>{d.name}</span>
            </li>
          ))}
        </ul>
      </div>
      <button type="button" className="icon-button theme-toggle"
        onClick={toggleTheme}
        aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}>
        <Icon name={theme === 'dark' ? 'sun' : 'moon'} />
      </button>
      <button type="button" className="stop-button"
        onClick={() => send('estop')} disabled={!canStop && connected}
        aria-label="Emergency stop (Escape key)"
        aria-keyshortcuts="Escape">
        <Icon name="octagon-x" size="1.8rem" />
        <span>STOP</span>
        <small>Esc</small>
      </button>
    </header>
  )
}

function Kpi({ label, value, detail }) {
  return (
    <div className="kpi">
      <span className="kpi-label">{label}</span>
      <span className="kpi-value">{value}</span>
      {detail && <span className="kpi-detail">{detail}</span>}
    </div>
  )
}

function KpiStrip({ metrics, snapshot }) {
  // Without a detector entry in the metrics, use the last inspect step.
  const inspect = snapshot?.steps?.find((s) => s.step === 'inspect')
  const detect = detectModel(metrics) ?? (inspect?.latency_ms != null
    ? { last_ms: inspect.latency_ms, device: inspect.device, precision: '' }
    : null)
  const pick = modelByName(metrics, 'pick')
  return (
    <footer className="kpi-strip" aria-label="Key figures">
      <Kpi label="Detect" value={fmt(detect?.last_ms, 0, ' ms')}
        detail={detect && <><DeviceChip device={detect.device} />
          {detect.precision}</>} />
      <Kpi label="Pick" value={fmt(pick?.last_ms, 0, ' ms')}
        detail={pick && <><DeviceChip device={pick.device} />
          {pick.precision}</>} />
      <Kpi label="Package power" value={fmt(metrics?.power_w, 1, ' W')} />
      <Kpi label="Energy per block"
        value={fmt(metrics?.energy_per_block_j, 0, ' J')} />
      <Kpi label="Max temperature" value={fmt(maxTemp(metrics), 0, ' °C')} />
      <Kpi label="Blocks per minute"
        value={fmt(metrics?.blocks_per_min, 1)} />
    </footer>
  )
}

export default function App() {
  const hmi = useHmi()
  const [theme, toggleTheme] = useTheme()
  const [tab, setTab] = useState('Process')
  const [focus, setFocus] = useState(null)
  const { snapshot, send } = hmi

  useEffect(() => {
    const onKey = (e) => {
      if (e.key === 'Escape') send('estop')
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [send])

  const alarmCount = activeAlarms(snapshot).length
  return (
    <div className="app">
      <StatusBar hmi={hmi} theme={theme} toggleTheme={toggleTheme}
        openAlarms={() => setTab('Alarms')} />
      <main className="main">
        <section className="work" aria-label="Main area">
          <div className="tabs" role="tablist">
            {TABS.map((name) => (
              <button key={name} type="button" role="tab"
                aria-selected={tab === name} id={`tab-${name}`}
                aria-controls={`panel-${name}`}
                className={tab === name ? 'tab selected' : 'tab'}
                onClick={() => setTab(name)}>
                {name}
                {name === 'Alarms' && alarmCount > 0 && (
                  <span className="tab-count">{alarmCount}</span>
                )}
              </button>
            ))}
          </div>
          <div className="tab-panel" role="tabpanel" id={`panel-${tab}`}
            aria-labelledby={`tab-${tab}`}>
            {!snapshot && (
              <p className="empty">Waiting for the first snapshot...</p>
            )}
            {snapshot && tab === 'Process' && (
              <ProcessTab hmi={hmi} onFocus={setFocus} />
            )}
            {tab === 'Performance' && <PerformanceTab hmi={hmi} />}
            {snapshot && tab === 'Alarms' && <AlarmsTab hmi={hmi} />}
          </div>
        </section>
        <CameraColumn hmi={hmi} focus={focus} setFocus={setFocus} />
      </main>
      <KpiStrip metrics={hmi.metrics} snapshot={snapshot} />
    </div>
  )
}
