// One pass per snapshot, in a requestAnimationFrame: every value goes
// through the dom.ts writers, which skip what did not change. Drawings
// are SVG strings swapped in whole only when their string changed.
import {
  $, $$, fieldHtml, fieldText, setAttr, setClass, setHidden, setHtml,
  setText,
} from './dom'
import {
  arm, camera, gripper, icon, pickArea, scoreBar, tray,
} from './drawings'
import { allowed, MOTION_STEPS, STEP_WORDS } from './fsm'
import { deviceChip, ne107, prioBadge, stateLabel } from './marks'
import {
  activeView, age, armStation, clock, cycleRows, deviation, escapeHtml,
  fmt, isHolding, PICK_ROLES, progress, skillWord, stateWord,
  stationSteps, toWall, TRAY_ROLES, TrayMemory,
} from './model'
import { detectModel } from './perf'
import { connected, isStale, state } from './state'
import type { Alarm, Command, Snapshot, Station, Verdict } from './types'

const GRASP_TRIES = 3
/** Steps in which the chosen tray says it is next or being placed. */
const SORTING = ['decide', 'ask', 'place']
const TRAY_ORDER: Record<string, number> = {
  good_tray: 0,
  bad_tray: 1,
  defect_tray: 2,
}
const EVENTS_SHOWN = 12
const HIDDEN_EVENTS = ['step_started']
/** Short step names for a narrow track; words are never cut. */
const SHORT_WORDS: Record<string, string> = {
  check_grasp: 'Grasp',
  identify: 'ID',
}
const FAST_MS = 10
const PERCENT = 100
const RUN_BUTTONS: Command[] = ['pause', 'resume', 'start', 'step', 'stop',
  'skip_step',
  'reset']
const ANSWER_WORDS: Record<Verdict, string> = {
  good: 'Good',
  bad: 'Bad',
  unsure: 'Unsure',
}

const trays = new TrayMemory()

/** Alarms still in the list: active, or solved but not seen yet. */
export function openAlarms(snapshot: Snapshot | null): Alarm[] {
  return (snapshot?.alarms ?? []).filter((a) => a.active || !a.acked)
    .sort((a, b) => Number(a.priority) - Number(b.priority)
      || b.since - a.since)
}

/** The most urgent alarm nobody has seen yet. */
export function bannerAlarm(snapshot: Snapshot | null): Alarm | undefined {
  return openAlarms(snapshot).find((a) => !a.acked)
}

// ------------------------------------------------------ operator truth

const TRUTHS = ['good', 'bad', 'unknown'] as const
const TRUTH_WORDS: Record<(typeof TRUTHS)[number], string> = {
  good: 'Good',
  bad: 'Bad',
  unknown: '?',
}

/** What the blocks now in the pick area really are. It writes truth.txt,
 * which the cycle logger reads for trials.csv and the scorecard. */
function renderTruth(snapshot: Snapshot): void {
  const now = snapshot.truth ?? 'unknown'
  const seg = TRUTHS.map((truth) =>
    `<button type="button" role="radio" data-act="truth"`
    + ` data-truth="${truth}" aria-checked="${now === truth}"`
    + `${truth === 'unknown' ? ' title="Unknown: no trials logged"' : ''}>`
    + `${TRUTH_WORDS[truth]}</button>`).join('')
  fieldHtml('truth', '<span class="mute" title="Logged as the truth of'
    + ' every block from now on">Blocks are</span>'
    + '<span class="seg seg-sm" role="radiogroup"'
    + ` aria-label="What the blocks really are">${seg}</span>`)
}

// ---------------------------------------------------------- status bar

function renderStatus(snapshot: Snapshot | null, now: number): void {
  const live = connected(now)
  fieldHtml('machine', stateLabel(snapshot?.run_state, !live))
  const step = snapshot?.step ? STEP_WORDS[snapshot.step] : null
  fieldText('machine-sub', !live
    ? state.receivedMs
      ? `Data ${age((now - state.receivedMs) / 1000)} old`
      : 'Waiting for the server'
    : snapshot?.cause
      || (step ? `${step}, block ${snapshot?.cycle_index}` : 'Waiting'))
  if (!snapshot) return

  const once = snapshot.mode === 'step'
  fieldText('mode', once ? 'One cycle' : 'Auto')
  fieldText('mode-sub', once ? 'Then stop' : 'Until empty')
  const block = snapshot.block
  const pick = snapshot.stations.find((s) => PICK_ROLES.includes(s.role))
  fieldText('block', block ? `Block ${block.index}` : '-')
  fieldText('block-sub', `${block?.brick ?? 'No block'}`
    + `${pick ? `, ${pick.count} left` : ''}`)

  const alarms = openAlarms(snapshot)
  const top = alarms[0]
  fieldHtml('alarms', top
    ? `${prioBadge(top.priority)}${alarms.length} active` : 'None')
  fieldText('alarms-sub', top?.text ?? 'Nothing needs attention')
  for (const el of $$('[data-f="rail-alarms"]')) {
    setText(el, String(alarms.length))
    setHidden(el, alarms.length === 0)
  }

  const off = snapshot.devices.filter((d) => d.health !== 'ok')
  fieldText('devices', off.length ? `${off.length} to check` : 'All OK')
  // ISA-101: healthy devices draw nothing; only those to check get their
  // NE 107 symbol. One gets its short name too; several fit only as
  // symbols, each with its full name in the tooltip.
  const named = off.length === 1
  fieldHtml('device-marks', off.length
    ? off.map((d) => `<span class="ne-item">${ne107(d.health, d.name, d.text)}`
      + `${named ? escapeHtml(d.name.replace(/^\w+:/, '')) : ''}</span>`)
      .join('')
    : `${snapshot.devices.length} devices`)

  const stop = $('.status .stop') as HTMLButtonElement
  const canStop = allowed('estop', snapshot.run_state)
  if (stop.disabled === canStop) stop.disabled = !canStop
}

function renderBanner(snapshot: Snapshot | null): void {
  const banner = $('.banner')
  const alarm = bannerAlarm(snapshot)
  setHidden(banner, !alarm)
  if (!alarm) return
  for (const p of ['1', '2', '3']) {
    setClass(banner, `p${p}`, alarm.priority === p)
  }
  setAttr(banner, 'data-alarm', alarm.id)
  fieldHtml('banner-badge', prioBadge(alarm.priority))
  fieldText('banner-text', alarm.text)
  fieldText('banner-action', alarm.action)
}

function renderQuestion(snapshot: Snapshot): void {
  const box = $('.question')
  const question = snapshot.question
  setHidden(box, !question)
  if (!question) return
  fieldText('q-text', question.text)
  const hint = `Look at the ${question.camera} camera`
  fieldText('q-sub', question.text.toLowerCase()
    .includes(hint.toLowerCase()) ? '' : hint)
  const can = allowed('answer', snapshot.run_state)
  const answers = [...question.answers].sort((a) => (a === 'bad' ? -1 : 1))
  fieldHtml('q-answers', answers.map((answer) => {
    const word = ANSWER_WORDS[answer as Verdict] ?? answer
    return `<button type="button" class="btn${answer === 'good'
      ? ' primary' : ''}" data-act="answer"`
      + ` data-answer="${escapeHtml(answer)}"${can ? '' : ' disabled'}>`
      + `${escapeHtml(word)}</button>`
  }).join(''))
}

// ------------------------------------------------------------- run bar

/** A learned skill moves the arm now, so IK can take over. */
function learnedDrives(snapshot: Snapshot | null): boolean {
  const step = snapshot?.step
  if (!snapshot || !step || !allowed('take_over', snapshot.run_state)) {
    return false
  }
  if (!MOTION_STEPS.includes(step)) return false
  const view = snapshot.steps.find((s) => s.step === step)
  return view?.status === 'active' && view.strategy === 'learned'
}

function renderRunBar(snapshot: Snapshot | null, now: number): void {
  const run = snapshot?.run_state
  for (const command of RUN_BUTTONS) {
    for (const el of $$(`.runbar [data-cmd="${command}"]`)) {
      setHidden(el, !allowed(command, run))
    }
  }
  setHidden($('.runbar [data-cmd="take_over"]'), !learnedDrives(snapshot))
  setHidden($('.runbar [data-show-process]'), state.view === 'process')
  fieldHtml('run-state', stateLabel(run, !connected(now)))
  if (!snapshot) return
  fieldText('run-block', `Block ${snapshot.cycle_index}`)
  const { index, total } = progress(snapshot)
  const share = total ? Math.min(1, Math.max(0, index / total)) : 0
  for (const el of $$('[data-f="run-progress"]')) {
    setAttr(el, 'style', `width:${Math.round(share * PERCENT)}%`)
    setAttr(el.parentElement as Element, 'aria-valuenow',
      String(Math.round(share * PERCENT)))
  }
  fieldText('run-step', `Step ${index} of ${total}`)
  const result = state.lastResult
  fieldText('run-msg', result && !result.ok
    ? `${result.name}: ${result.why}` : '')
  const detect = detectModel(state.metrics)
  fieldHtml('run-kpi', detect
    ? `Detect ${fmt(detect.last_ms, 0, ' ms')} ${deviceChip(detect.device)}`
      + ` · ${fmt(state.metrics?.power_w, 1, ' W')}`
      + ` · ${fmt(state.metrics?.energy_per_block_j, 0, ' J/block')}`
    : '')
}

// --------------------------------------------------------------- deck

type Tone = 'active' | 'alert' | 'plain'

function toneOf(station: Station, snapshot: Snapshot): Tone {
  if (deviation(station, snapshot, stationSteps(snapshot, station.id))) {
    return 'alert'
  }
  const active = station.status === 'active' || station.status === 'held'
  return snapshot.run_state !== 'idle' && active ? 'active' : 'plain'
}

/** The tile frame: which station, its tone, and selected while its
 * window is open. */
function frame(el: HTMLElement, station: Station, tone: Tone): void {
  setHidden(el, false)
  setAttr(el, 'data-station', station.id)
  setAttr(el, 'aria-label', `${station.label}. Open its window`)
  setClass(el, 'active', tone === 'active')
  setClass(el, 'alert', tone === 'alert')
  setClass(el, 'selected', state.openStation === station.id)
}

function lines(...items: [string, string?][]): string {
  return items.map(([text, cls]) =>
    `<span${cls ? ` class="${cls}"` : ''}>${escapeHtml(text)}</span>`)
    .join('')
}

function part(tile: HTMLElement, name: string): HTMLElement {
  return $(`[data-t="${name}"]`, tile)
}

function renderPick(snapshot: Snapshot, station: Station | undefined): void {
  const tile = $('[data-tile="pick"]')
  if (!station) return setHidden(tile, true)
  const tone = toneOf(station, snapshot)
  frame(tile, station, tone)
  setText($('.t-title', tile), station.label)
  setHtml(part(tile, 'draw'), pickArea(station.count,
    snapshot.step === 'pick', snapshot.block?.brick))
  setText(part(tile, 'chip'), String(station.count))
  const views = stationSteps(snapshot, station.id)
  const issue = deviation(station, snapshot, views)
  const running = views.find((v) => v.status === 'active')
  setHtml(part(tile, 'state'), issue ? lines([issue.text, issue.tone])
    : lines([stateWord(station, snapshot, running)]))
}

function renderGripper(snapshot: Snapshot, station: Station | undefined):
  void {
  const tile = $('[data-tile="gripper"]')
  if (!station) return setHidden(tile, true)
  const tone = toneOf(station, snapshot)
  frame(tile, station, tone)
  const block = snapshot.block
  const live = snapshot.run_state !== 'idle'
  setHtml(part(tile, 'draw'), gripper(isHolding(snapshot),
    block?.brick ?? null, tone === 'active'))
  setHidden(part(tile, 'chip-box'), !(live && block))
  if (block) setText(part(tile, 'chip'), String(block.index))
  const views = stationSteps(snapshot, station.id)
  const issue = deviation(station, snapshot, views)
  const running = views.find((v) => v.status === 'active')
  const word = stateWord(station, snapshot, running)
  const tries = block?.grasp_attempts ?? 0
  setHtml(part(tile, 'state'), issue ? lines([issue.text, issue.tone])
    : lines([tries && word !== 'Empty'
      ? `Try ${tries} of ${GRASP_TRIES}, ${word.toLowerCase()}` : word]))
}

function renderInspect(snapshot: Snapshot, station: Station | undefined):
  void {
  const tile = $('[data-tile="inspect"]')
  if (!station) return setHidden(tile, true)
  frame(tile, station, toneOf(station, snapshot))
  const views = stationSteps(snapshot, station.id)
  const running = views.find((v) => v.status === 'active')
  const held = isHolding(snapshot) ? snapshot.block?.brick ?? null : null
  const looking = running != null
  setHtml(part(tile, 'draw'), camera(held, looking, false)
    + camera(held, looking, true))
  setHtml(part(tile, 'score'), scoreBar(snapshot.block))
  const issue = deviation(station, snapshot, views)
  const word = stateWord(station, snapshot, running)
  setHtml(part(tile, 'state'), (issue ? lines([issue.text, issue.tone])
    : lines([word])) + lines([snapshot.block?.defect_type ?? '']))
}

/** Tray tiles are built once per set of trays, then updated in place. */
let trayIds = ''

function trayTile(station: Station): string {
  return `<button type="button" class="tile" data-station="${station.id}">`
    + '<span class="t-title"></span><span class="t-body">'
    + '<span class="draw" data-t="draw"></span>'
    + '<span class="chip"><b data-t="chip">0</b><small>placed</small></span>'
    + '</span><span class="t-state" data-t="state"></span></button>'
}

function renderTrays(snapshot: Snapshot, list: Station[]): void {
  const box = $('[data-f="trays"]')
  const ids = list.map((s) => s.id).join(' ')
  if (ids !== trayIds) {
    trayIds = ids
    box.innerHTML = list.map(trayTile).join('')
  }
  setHidden(box, list.length === 0)
  const block = snapshot.block
  const live = snapshot.run_state !== 'idle'
  list.forEach((station, i) => {
    const tile = box.children[i] as HTMLElement
    frame(tile, station, toneOf(station, snapshot))
    setText($('.t-title', tile), station.tag != null
      ? `${station.label}, tag ${station.tag}` : station.label)
    setHtml(part(tile, 'draw'), tray(station.count,
      trays.bricks[station.id] ?? [], station.tag))
    setText(part(tile, 'chip'), String(station.count))
    const views = stationSteps(snapshot, station.id)
    const issue = deviation(station, snapshot, views)
    const running = views.find((v) => v.status === 'active')
    const sorting = block?.target_station === station.id && live
      && SORTING.includes(snapshot.step ?? '')
    setHtml(part(tile, 'state'), issue ? lines([issue.text, issue.tone])
      : lines([sorting ? stateWord(station, snapshot, running)
        : 'Waiting']))
  })
}

function stepTrack(snapshot: Snapshot): string {
  return cycleRows(snapshot).map(({ step, status, view }) => {
    const active = status === 'active' || status === 'held'
    const time = view?.latency_ms != null
      ? fmt(view.latency_ms, view.latency_ms < FAST_MS ? 1 : 0, ' ms') : ''
    const tip = [STEP_WORDS[step], time, view?.device]
      .filter(Boolean).join(', ')
    const mark = status === 'done' ? ['i-check', 'Done']
      : active ? ['i-play', 'Running'] : ['i-circle', 'Next']
    const cls = active ? 'active' : status === 'done' ? 'done' : 'upcoming'
    return `<span role="listitem" class="step ${cls}"`
      + ` title="${escapeHtml(tip)}"><span class="step-name">`
      + `<svg class="icon" role="img" aria-label="${mark[1]}">`
      + `<use href="#${mark[0]}"/></svg>`
      + `<span class="full">${STEP_WORDS[step]}</span>`
      + `<span class="short">${SHORT_WORDS[step] ?? STEP_WORDS[step]}`
      + `</span></span><span class="step-time">${time}`
      + `${deviceChip(view?.device)}</span>`
      + (view?.note ? `<span class="step-note">${escapeHtml(view.note)}`
        + '</span>' : '')
      + '</span>'
  }).join('')
}

function renderHome(snapshot: Snapshot, station: Station | undefined): void {
  const tile = $('[data-tile="home"]')
  if (!station) return setHidden(tile, true)
  frame(tile, station, toneOf(station, snapshot))
  state.armAt = armStation(snapshot) ?? state.armAt
  setHtml(part(tile, 'draw'), arm(snapshot.stations, state.armAt))
  const view = activeView(snapshot)
  const away = snapshot.step != null
    && !['home', 'log'].includes(snapshot.step)
  const mode = snapshot.strategy_modes[view?.step ?? 'pick']
  const skill = skillWord(view)
  setHtml(part(tile, 'state'),
    `<span class="at">${away ? 'Away' : 'Home'}</span>`
    + lines([view ? `${STEP_WORDS[view.step]}${skill ? `, ${skill}` : ''}`
      : 'No motion'])
    + `<span class="dev">${mode
      ? escapeHtml(`Strategy ${mode.replace('_', ' ')}`) : ''}`
    + `${deviceChip(view?.device)}${view?.latency_ms != null
      ? `<span>${fmt(view.latency_ms, 0, ' ms')}</span>` : ''}</span>`)
  setHtml(part(tile, 'track'), stepTrack(snapshot))
}

function renderDeck(snapshot: Snapshot): void {
  trays.update(snapshot)
  const stations = snapshot.stations.filter((s) => s.role !== 'operator')
  const first = (...roles: string[]) =>
    stations.find((s) => roles.includes(s.role))
  renderPick(snapshot, first(...PICK_ROLES))
  renderGripper(snapshot, first('gripper'))
  renderInspect(snapshot, first('inspect'))
  renderTrays(snapshot, stations.filter((s) => TRAY_ROLES.includes(s.role))
    .sort((a, b) => (TRAY_ORDER[a.role] ?? 1) - (TRAY_ORDER[b.role] ?? 1)))
  renderHome(snapshot, first('home'))
}

function renderEvents(snapshot: Snapshot): void {
  const events = snapshot.events
    .filter((e) => state.allEvents || !HIDDEN_EVENTS.includes(e.kind))
    .slice(-EVENTS_SHOWN).reverse()
  fieldHtml('events', events.map((e) => {
    const warn = e.kind === 'fallback' || e.kind === 'step_failed'
    const mark = e.kind === 'fallback' ? icon('i-swap')
      : e.kind === 'step_failed' ? icon('i-alert') : ''
    return `<li${warn ? ' class="warn"' : ''}><time>`
      + `${clock(toWall(e.time, snapshot, state.receivedMs))}</time>`
      + `${mark}<span class="text">${escapeHtml(e.text)}</span></li>`
  }).join(''))
}

// ---------------------------------------------------------------- all

/** The shell parts that also change with time alone: the link state,
 * stale data, the run bar. Called every second and on every snapshot. */
export function renderShell(now = Date.now()): void {
  const snapshot = state.snapshot
  renderStatus(snapshot, now)
  renderRunBar(snapshot, now)
  setClass($('.main'), 'stale', snapshot != null && isStale(now))
}

export function renderSnapshot(): void {
  const snapshot = state.snapshot
  renderShell()
  renderBanner(snapshot)
  if (!snapshot) return
  renderQuestion(snapshot)
  renderDeck(snapshot)
  renderEvents(snapshot)
  renderTruth(snapshot)
}
