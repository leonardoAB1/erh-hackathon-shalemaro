import { clockTime, DeviceChip, fmt } from './common.jsx'
import { allowed, MOTION_STEPS, STEP_WORDS, WHY_NOT } from './fsm.js'
import {
  Icon, STRATEGY_ICONS, STRATEGY_WORDS, VERDICT_ICONS, VERDICT_WORDS,
} from './icons.jsx'

const TRAY_ROLES = ['good_tray', 'bad_tray', 'defect_tray']
const START_ROLES = ['pick_area', 'input_tray']
const HOLDING_STEPS = ['check_grasp', 'identify', 'inspect', 'decide', 'ask',
  'place']
const GRASP_TRIES = 3
const EVENTS_SHOWN = 7
const STATUS_WORDS = {
  upcoming: 'Next',
  active: 'Active',
  done: 'Done',
  held: 'Held',
  skipped: 'Not used',
  missing: 'Not seen',
}
const STRATEGY_MODES = [
  ['auto', 'Auto'],
  ['learned_only', 'Learned'],
  ['classical_only', 'Classical'],
]

// --- station map ------------------------------------------------------------

function stepFor(snapshot, stationId) {
  const mine = snapshot.steps.filter((s) => s.station_id === stationId)
  return mine.find((s) => s.status === 'active' || s.status === 'held')
    ?? mine.filter((s) => s.status === 'done').at(-1)
    ?? mine.find((s) => MOTION_STEPS.includes(s.step))
    ?? mine[0]
}

function StrategyLine({ view }) {
  if (!view?.skill) {
    return <div className="strategy-line muted">{' '}</div>
  }
  const strategy = view.strategy
  const fallback = Boolean(view.note)
  return (
    <div className={`strategy-line${fallback ? ' fallback' : ''}`}
      title={`${STEP_WORDS[view.step]}: ${view.skill}`}>
      <span className="strategy-skill">
        {strategy && (
          <Icon name={STRATEGY_ICONS[strategy]}
            aria-label={STRATEGY_WORDS[strategy]} />
        )}
        <span className="skill">{view.skill}</span>
      </span>
      <DeviceChip device={view.device} />
      {fallback ? (
        <span className="note">
          <Icon name="shuffle" /> {view.note}
        </span>
      ) : (
        view.latency_ms != null && (
          <span className="latency">{fmt(view.latency_ms, 0, ' ms')}</span>
        )
      )}
    </div>
  )
}

function tileDetail(station, snapshot) {
  const block = snapshot.block
  switch (station.role) {
    case 'pick_area':
    case 'input_tray':
      return `${station.count} left`
    case 'gripper': {
      const holding = HOLDING_STEPS.includes(snapshot.step)
      const tries = block?.grasp_attempts ?? 0
      return holding ? `Holding · ${tries}/${GRASP_TRIES}`
        : tries ? `Grasp ${tries}/${GRASP_TRIES}` : 'Empty'
    }
    case 'inspect':
      return block?.score != null
        ? `${fmt(block.score, 2)} / ${fmt(block.threshold, 2)}`
        : block?.brick ?? 'Waiting'
    case 'home':
      return station.status === 'done' || !snapshot.step
        ? 'At rest' : 'Arm away'
    default:
      return `${station.count} placed`
  }
}

function StatusMark({ status }) {
  const icon = {
    done: 'check',
    held: 'triangle-alert',
    missing: 'triangle-alert',
  }[status]
  return (
    <span className={`status-mark status-${status}`}>
      {status === 'active' && <span className="token" aria-hidden="true" />}
      {icon && <Icon name={icon} />}
      {STATUS_WORDS[status] ?? status}
    </span>
  )
}

function Tile({ station, snapshot, onFocus, chosen }) {
  const status = station.status
  return (
    <div className="tile-cell">
      <button type="button"
        className={`tile tile-${status}${chosen ? ' chosen' : ''}`}
        onClick={() => onFocus(station.camera)}
        aria-label={`${station.label}: ${STATUS_WORDS[status]}. `
          + `Show the ${station.camera} camera`}>
        <span className="tile-head">
          <Icon name={station.icon} size="1.4em" />
          <span className="tile-label">{station.label}</span>
          {station.locator === 'shape' && (
            <Icon name="lock" className="lock" aria-label="Fixed" />
          )}
        </span>
        <span className="tile-meta">
          {station.tag != null && (
            <span className="chip tag-chip">tag {station.tag}</span>
          )}
          <span className="tile-detail">{tileDetail(station, snapshot)}</span>
        </span>
        <StatusMark status={status} />
      </button>
      <StrategyLine view={stepFor(snapshot, station.id)} />
    </div>
  )
}

function Arrow() {
  return (
    <svg className="arrow" viewBox="0 0 24 24" aria-hidden="true">
      <path d="M2 12h17M14 6l6 6-6 6" />
    </svg>
  )
}

// Station map geometry in rem, shared with the CSS through variables so
// the branch lines meet the middle of each tray tile.
const TILE_REM = 7.6
const LINE_REM = 2.6
const ROW_GAP_REM = 0.4

// Lines from the inspect tile to n stacked trays (branch) or back (merge).
function Branch({ count, chosenIndex, merge = false }) {
  const rows = Math.max(count, 1)
  const height = rows * TILE_REM + (rows - 1) * ROW_GAP_REM
  const middle = (TILE_REM - LINE_REM) / 2
  const hub = height / 2 - TILE_REM / 2 + middle
  return (
    <svg className="branch" viewBox={`0 0 10 ${height}`}
      preserveAspectRatio="none" aria-hidden="true">
      {Array.from({ length: count }, (_, i) => {
        const y = i * (TILE_REM + ROW_GAP_REM) + middle
        const [y1, y2] = merge ? [y, hub] : [hub, y]
        return (
          <line key={i} x1={0} y1={y1} x2={10} y2={y2}
            className={i === chosenIndex ? 'lit' : ''}
            vectorEffect="non-scaling-stroke" />
        )
      })}
    </svg>
  )
}

function StationMap({ snapshot, onFocus }) {
  const stations = snapshot.stations
  const starts = stations.filter((s) => START_ROLES.includes(s.role))
  const gripper = stations.filter((s) => s.role === 'gripper')
  const inspect = stations.filter((s) => s.role === 'inspect')
  const trays = stations.filter((s) => TRAY_ROLES.includes(s.role))
  const home = stations.filter((s) => s.role === 'home')
  const chosen = snapshot.block?.target_station
  const chosenIndex = trays.findIndex((s) => s.id === chosen)
  const tile = (s) => (
    <Tile key={s.id} station={s} snapshot={snapshot} onFocus={onFocus}
      chosen={s.id === chosen} />
  )
  return (
    <div className="station-map" aria-label="Station map"
      style={{
        '--rows': Math.max(trays.length, 1),
        '--tile-h': `${TILE_REM}rem`,
        '--line-h': `${LINE_REM}rem`,
        '--row-gap': `${ROW_GAP_REM}rem`,
      }}>
      <div className="map-col">{starts.map(tile)}</div>
      <Arrow />
      <div className="map-col">{gripper.map(tile)}</div>
      <Arrow />
      <div className="map-col">{inspect.map(tile)}</div>
      <Branch count={trays.length} chosenIndex={chosenIndex} />
      <div className="map-col trays">{trays.map(tile)}</div>
      <Branch count={trays.length} chosenIndex={chosenIndex} merge />
      <div className="map-col">{home.map(tile)}</div>
    </div>
  )
}

// --- mini top view ----------------------------------------------------------

const VIEW_MARGIN_M = 0.08
const TRAY_M = 0.09
const PICK_M = 0.12
const BLOCK_M = 0.016
const SCALE_M = 0.1

// Spread n dots over the pick area without a random generator, so they
// stay put between snapshots.
function dotOffsets(count) {
  const golden = 2.39996
  return Array.from({ length: count }, (_, i) => {
    const r = (PICK_M / 2.6) * Math.sqrt((i + 0.5) / Math.max(count, 1))
    return [r * Math.cos(i * golden), r * Math.sin(i * golden)]
  })
}

function TopView({ snapshot }) {
  const placed = snapshot.stations.filter((s) => s.pose)
  if (!placed.length) {
    return <div className="top-view empty">No station poses yet</div>
  }
  const xs = placed.map((s) => s.pose.x)
  const ys = placed.map((s) => -s.pose.y)
  const minX = Math.min(...xs) - VIEW_MARGIN_M
  const minY = Math.min(...ys) - VIEW_MARGIN_M
  const w = Math.max(...xs) - minX + VIEW_MARGIN_M
  const h = Math.max(...ys) - minY + VIEW_MARGIN_M
  const chosen = snapshot.block?.target_station
  const activeStep = snapshot.steps.find((s) => s.status === 'active')
  const activeStation = placed.find((s) => s.id === activeStep?.station_id)
  const fontSize = Math.max(w, h) / 16

  return (
    <svg className="top-view" viewBox={`${minX} ${minY} ${w} ${h}`}
      role="img" aria-label="Top view of the cell in world coordinates"
      style={{ '--fs': `${fontSize}px` }}>
      {placed.map((s) => {
        const x = s.pose.x
        const y = -s.pose.y
        if (s.role === 'pick_area' || s.role === 'input_tray') {
          return (
            <g key={s.id}>
              <rect className="tv-pick" x={x - PICK_M / 2} y={y - PICK_M / 2}
                width={PICK_M} height={PICK_M} />
              {dotOffsets(s.count).map(([dx, dy], i) => (
                <rect key={i} className="tv-block"
                  x={x + dx - BLOCK_M / 2} y={y + dy - BLOCK_M / 2}
                  width={BLOCK_M} height={BLOCK_M} />
              ))}
              <text x={x} y={y + PICK_M / 2 + fontSize}
                fontSize={fontSize}>{s.label}</text>
            </g>
          )
        }
        if (TRAY_ROLES.includes(s.role)) {
          return (
            <g key={s.id} className={s.id === chosen ? 'tv-chosen' : ''}>
              <rect className={`tv-tray${s.seen ? '' : ' unseen'}`}
                x={x - TRAY_M / 2} y={y - TRAY_M / 3} width={TRAY_M}
                height={(TRAY_M * 2) / 3} />
              <text x={x} y={y + fontSize / 3} fontSize={fontSize}>
                {s.tag != null ? `t${s.tag}` : s.label}
              </text>
            </g>
          )
        }
        if (s.role === 'gripper') return null
        return (
          <g key={s.id}>
            <circle className="tv-point" cx={x} cy={y} r={fontSize / 3} />
            <text x={x} y={y + fontSize * 1.3} fontSize={fontSize}>
              {s.label}
            </text>
          </g>
        )
      })}
      {placed.filter((s) => s.role === 'gripper').map((s) => (
        <g key={s.id} className="tv-gripper">
          <circle cx={s.pose.x} cy={-s.pose.y} r={fontSize / 1.6} />
          <path d={`M${s.pose.x - fontSize} ${-s.pose.y}h${fontSize * 2}`
            + `M${s.pose.x} ${-s.pose.y - fontSize}v${fontSize * 2}`} />
        </g>
      ))}
      {activeStation && snapshot.block && (
        <rect className="tv-token"
          x={activeStation.pose.x - BLOCK_M}
          y={-activeStation.pose.y - BLOCK_M}
          width={BLOCK_M * 2} height={BLOCK_M * 2} />
      )}
      <g className="tv-scale">
        <path d={`M${minX + fontSize} ${minY + h - fontSize}h${SCALE_M}`} />
        <text x={minX + fontSize + SCALE_M / 2}
          y={minY + h - fontSize * 1.4} fontSize={fontSize}>10 cm</text>
      </g>
    </svg>
  )
}

// --- block, question, events ------------------------------------------------

const SCORE_SCALE = 1

function BlockCard({ block }) {
  const score = block?.score
  const threshold = block?.threshold
  const scale = Math.max(SCORE_SCALE, score ?? 0, threshold ?? 0)
  const verdict = block?.verdict
  return (
    <section className="panel block-card" aria-label="Current block">
      <h2>Block {block?.index ?? '-'}</h2>
      <div className="brick">{block?.brick ?? 'Type not known yet'}</div>
      <div className="score">
        <span className="score-label">Score</span>
        <div className="score-bar" role="meter" aria-valuemin={0}
          aria-valuemax={scale} aria-valuenow={score ?? undefined}
          aria-label={`Anomaly score ${fmt(score, 2)}, threshold `
            + `${fmt(threshold, 2)}`}>
          {score != null && (
            <div className={`score-fill${
              threshold != null && score >= threshold ? ' over' : ''}`}
            style={{ width: `${(score / scale) * 100}%` }} />
          )}
          {threshold != null && (
            <div className="threshold"
              style={{ left: `${(threshold / scale) * 100}%` }} />
          )}
        </div>
        <span className="score-value">
          {fmt(score, 2)} / {fmt(threshold, 2)}
        </span>
      </div>
      <div className={`verdict verdict-${verdict ?? 'none'}`}>
        {verdict ? (
          <>
            <Icon name={VERDICT_ICONS[verdict]} size="1.6em" />
            <span>{VERDICT_WORDS[verdict]}</span>
            {block.defect_type && (
              <span className="defect">{block.defect_type}</span>
            )}
          </>
        ) : <span className="muted">No verdict yet</span>}
      </div>
    </section>
  )
}

function Banner({ snapshot, send }) {
  const question = snapshot.question
  if (!question) {
    const why = snapshot.cause
    return (
      <div className={`banner${why ? ' cause' : ' quiet'}`} role="status">
        {why ? <><Icon name="triangle-alert" /> {why}</>
          : 'No question for the operator'}
      </div>
    )
  }
  const canAnswer = allowed('answer', snapshot.run_state)
  return (
    <div className="banner question" role="alert">
      <Icon name="circle-help" size="1.6em" />
      <div className="question-text">
        <span>{question.text}</span>
        <small>Look at the <strong>{question.camera}</strong> camera</small>
      </div>
      <div className="answers">
        {question.answers.map((answer) => (
          <button key={answer} type="button" className="button primary"
            disabled={!canAnswer}
            onClick={() => send('answer', { answer })}>
            {VERDICT_ICONS[answer] && <Icon name={VERDICT_ICONS[answer]} />}
            {VERDICT_WORDS[answer] ?? answer}
          </button>
        ))}
      </div>
    </div>
  )
}

const EVENT_ICONS = {
  fallback: 'shuffle',
  step_failed: 'triangle-alert',
  verdict: 'scan-search',
  question: 'circle-help',
  alarm: 'triangle-alert',
  command: 'user-round',
  run: 'play',
}

function Events({ events }) {
  const recent = events.slice(-EVENTS_SHOWN).reverse()
  return (
    <section className="panel events" aria-label="Last events">
      <h2>Last events</h2>
      <ol>
        {recent.map((e, i) => (
          <li key={`${e.time}-${i}`} className={`event event-${e.kind}`}>
            <time>{clockTime(e.time)}</time>
            <Icon name={EVENT_ICONS[e.kind] ?? 'check'} />
            {e.kind === 'fallback' && <span className="chip">Fallback</span>}
            <span className="event-text">{e.text}</span>
            {e.duration_ms != null && (
              <span className="muted">{fmt(e.duration_ms / 1000, 1, ' s')}</span>
            )}
          </li>
        ))}
      </ol>
    </section>
  )
}

// --- controls ---------------------------------------------------------------

const RUN_CONTROLS = [
  ['start', 'Start auto', 'play'],
  ['step', 'One cycle', 'circle'],
  ['pause', 'Pause', 'pause'],
  ['resume', 'Resume', 'play'],
  ['stop', 'Stop cycle', 'square'],
  ['reset', 'Reset', 'wrench'],
]

function RunRow({ snapshot, send, lastAck }) {
  const state = snapshot.run_state
  return (
    <section className="run-row" aria-label="Run controls">
      {RUN_CONTROLS.map(([command, label, icon]) => {
        const ok = allowed(command, state)
        return (
          <div key={command} className="control">
            <button type="button" className="button" disabled={!ok}
              onClick={() => send(command)}
              aria-describedby={ok ? undefined : `why-${command}`}>
              <Icon name={icon} /> {label}
            </button>
            <small id={`why-${command}`} className="why">
              {ok ? ' ' : WHY_NOT[command]}
            </small>
          </div>
        )
      })}
      <div className="ack" role="status">
        {lastAck && !lastAck.ok && (
          <><Icon name="triangle-alert" /> {lastAck.name}: {lastAck.why}</>
        )}
      </div>
    </section>
  )
}

function StrategySelector({ snapshot, send }) {
  const ok = allowed('set_strategy', snapshot.run_state)
  return (
    <section className="panel strategies" aria-label="Strategy per step">
      <h2>Strategy</h2>
      {MOTION_STEPS.map((step) => {
        const current = snapshot.strategy_modes?.[step] ?? 'auto'
        return (
          <div key={step} className="strategy-row" role="radiogroup"
            aria-label={`Strategy for ${STEP_WORDS[step]}`}>
            <span className="strategy-step">{STEP_WORDS[step]}</span>
            <div className="segmented">
              {STRATEGY_MODES.map(([mode, label]) => (
                <button key={mode} type="button" role="radio"
                  aria-checked={current === mode} disabled={!ok}
                  className={current === mode ? 'selected' : ''}
                  onClick={() => send('set_strategy', { step, mode })}>
                  {label}
                </button>
              ))}
            </div>
          </div>
        )
      })}
      <small className="why">{ok ? ' ' : WHY_NOT.set_strategy}</small>
    </section>
  )
}

export function ProcessTab({ hmi, onFocus }) {
  const { snapshot, send, lastAck } = hmi
  return (
    <div className="process">
      <div className="area-map"><StationMap snapshot={snapshot}
        onFocus={onFocus} /></div>
      <section className="panel area-top" aria-label="Top view">
        <h2>Top view</h2>
        <TopView snapshot={snapshot} />
      </section>
      <div className="area-banner"><Banner snapshot={snapshot} send={send} />
      </div>
      <div className="area-block"><BlockCard block={snapshot.block} /></div>
      <div className="area-events"><Events events={snapshot.events} /></div>
      <div className="area-strategy">
        <StrategySelector snapshot={snapshot} send={send} />
      </div>
      <div className="area-run">
        <RunRow snapshot={snapshot} send={send} lastAck={lastAck} />
      </div>
    </div>
  )
}
