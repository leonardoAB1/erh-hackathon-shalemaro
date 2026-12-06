// The operator HMI: a static page (index.html) kept current from the
// server's snapshots. No framework: one render pass per animation frame
// writes only what changed. Layout is CSS only; nothing runs on resize.
import './hmi.css'
import { renderAlarms } from './alarms'
import { buildCameras, renderCameras, tickCameras } from './cameras'
import {
  bindArgs, closeDialogs, openBigCamera, openStation, renderStation,
  setupDialogs, strategyArgs,
} from './dialogs'
import { $, $$, setAttr } from './dom'
import { renderModels } from './models'
import { recordMetrics, renderPerformance } from './perf'
import { bannerAlarm, renderShell, renderSnapshot } from './render'
import { state, type View } from './state'
import { renderTests, setupTests, testAct } from './tests'
import { renderWeekend, weekendView } from './weekend'
import type { Command } from './types'
import { Link } from './ws'

const THEME_KEY = 'shalemaro-hmi-theme'
const CLOCK_MS = 1000

let frame = 0
let dirty = { snapshot: false, metrics: false }

/** Renders the latest state once in the next frame, however many
 * messages arrived since the last one. */
function schedule(part: keyof typeof dirty): void {
  dirty[part] = true
  if (frame) return
  frame = requestAnimationFrame(() => {
    frame = 0
    const todo = dirty
    dirty = { snapshot: false, metrics: false }
    if (todo.snapshot) {
      renderSnapshot()
      renderCameras()
      renderStation()
      if (state.view === 'alarms') renderAlarms()
      if (state.view === 'tests') renderTests()
      // The Models card is on the Process and the Performance views.
      renderModels()
    }
    if (state.view === 'performance' && (todo.metrics || todo.snapshot)) {
      renderPerformance()
    }
  })
}

const link = new Link({
  snapshot: (snapshot) => {
    state.snapshot = snapshot
    state.receivedMs = Date.now()
    schedule('snapshot')
  },
  metrics: (metrics) => {
    if (metrics === state.metrics) return
    state.metrics = metrics
    recordMetrics(metrics)
    schedule('metrics')
  },
  result: (result) => {
    state.lastResult = result
    schedule('snapshot')
  },
  link: (live) => {
    state.live = live
    schedule('snapshot')
  },
})

function send(name: Command, args: Record<string, unknown> = {}): void {
  void link.send(name, args)
}

function setView(view: View): void {
  state.view = view
  setAttr($('.main'), 'data-view', view)
  for (const b of $$('.rail [data-view]')) {
    setAttr(b, 'aria-current', b.dataset.view === view ? 'page' : null)
  }
  schedule('snapshot')
  schedule('metrics')
  weekendView(view === 'weekend')
  if (view === 'weekend') requestAnimationFrame(renderWeekend)
}

function updateThemeLabel(): void {
  const dark = document.documentElement.dataset.theme === 'dark'
  const label = dark ? 'Light theme' : 'Dark theme'
  const button = $('[data-act="theme"]')
  setAttr(button, 'aria-label', label)
  setAttr(button, 'title', label)
}

function toggleTheme(): void {
  const root = document.documentElement
  const theme = root.dataset.theme === 'dark' ? 'light' : 'dark'
  root.dataset.theme = theme
  localStorage.setItem(THEME_KEY, theme)
  updateThemeLabel()
}

function act(el: HTMLElement): void {
  const data = el.dataset
  switch (data.act) {
    case 'theme':
      return toggleTheme()
    case 'view':
      return setView(data.view as View)
    case 'ack-banner': {
      const alarm = bannerAlarm(state.snapshot)
      if (alarm) send('ack', { alarm_id: alarm.id })
      return
    }
    case 'ack':
      return send('ack', { alarm_id: data.alarm })
    case 'answer':
      return send('answer', { answer: data.answer })
    case 'truth':
      return send('set_truth', { truth: data.truth })
    case 'device':
      return send('set_device', { model: data.model, device: data.device })
    case 'model':
      return send('swap_model', { task: data.task, model: data.model })
    case 'use-best':
      return send('use_best', { task: data.task })
    case 'reset-scores':
      return send('reset_scores', {})
    case 'market':
      return send('set_market', { on: !(state.snapshot?.market ?? false) })
    case 'events-all':
      state.allEvents = !state.allEvents
      el.textContent = state.allEvents ? 'Fewer' : 'All'
      setAttr(el, 'aria-pressed', String(state.allEvents))
      return schedule('snapshot')
    case 'focus': {
      const cam = data.cam ?? null
      state.focus = state.focus === cam ? null : cam
      return schedule('snapshot')
    }
    case 'focus-tab':
      state.focus = data.cam ?? null
      return schedule('snapshot')
    case 'enlarge':
      return openBigCamera(data.cam ?? 'overhead')
    case 'close':
      return closeDialogs()
    case 'bind': {
      const args = bindArgs()
      if (args) send('bind_tag', args)
      return
    }
    case 'test':
    case 'recalibrate':
    case 'install':
    case 'save-pose':
      return testAct(el, send)
    case 'show-camera': {
      const cam = state.snapshot?.stations
        .find((s) => s.id === state.openStation)?.camera
      if (cam) state.focus = cam
      closeDialogs()
      return schedule('snapshot')
    }
  }
}

document.addEventListener('click', (event) => {
  const target = event.target as HTMLElement
  const el = target.closest<HTMLElement>(
    '[data-cmd], [data-act], [data-mode], [data-station]')
  if (!el || (el as HTMLButtonElement).disabled) return
  if (el.dataset.cmd) return send(el.dataset.cmd as Command)
  if (el.dataset.act) return act(el)
  if (el.dataset.mode) {
    const args = strategyArgs(el.dataset.mode)
    if (args) send('set_strategy', args)
    return
  }
  if (el.dataset.station) {
    openStation(el.dataset.station)
    schedule('snapshot')
  }
})

// Escape stops the arm, like the STOP button. While a dialog or the
// Details popover is open, Escape only closes it.
document.addEventListener('keydown', (event) => {
  if (event.key !== 'Escape') return
  if (document.querySelector('dialog[open], :popover-open')) return
  send('estop')
})

buildCameras()
setupDialogs(() => schedule('snapshot'))
setupTests(send)
updateThemeLabel()
renderShell()
setInterval(() => {
  const now = Date.now()
  renderShell(now)
  tickCameras(now)
}, CLOCK_MS)
