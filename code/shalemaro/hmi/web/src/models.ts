// The Models card of the Performance view: per task the candidate models
// (one is active), the device the active one runs on, and whether it is
// loaded. Swaps and device changes go to the server between cycles.
import { fieldHtml } from './dom'
import { allowed, WHY_NOT } from './fsm'
import { escapeHtml } from './model'
import { state } from './state'
import type { ModelCandidate, ModelView } from './types'

const DEVICES = ['CPU', 'GPU', 'NPU'] as const

const TASK_WORDS: Record<string, string> = {
  pick: 'Pick',
  place_good: 'Place good',
  place_bad: 'Place bad',
  anomaly: 'Anomaly',
  pick_fallback: 'Pick takeover',
  place_fallback: 'Place takeover',
}

// No model to load or offload: CPU only.
const CLASSICAL_KINDS = ['ik', 'classical']

function status(view: ModelView): string {
  if (view.error) return `Fault: ${view.error}`
  if (CLASSICAL_KINDS.includes(view.kind)) return 'Classical, no model'
  return view.loaded ? 'Loaded' : 'Loads when needed'
}

// "3/5" after a tried model's name: wins of finished attempts.
function score(c: ModelCandidate): string {
  if (!c.tries) return ''
  return ` <span class="mute small">${c.wins ?? 0}/${c.tries}</span>`
}

function scoreTitle(c: ModelCandidate): string {
  if (!c.tries) return 'Not tried yet'
  const mean = c.mean_s != null ? `, mean ${c.mean_s.toFixed(1)} s` : ''
  return `${c.wins ?? 0} of ${c.tries} succeeded${mean}`
}

function row(view: ModelView, canSwap: boolean, canMove: boolean): string {
  const task = escapeHtml(view.task)
  const word = escapeHtml(TASK_WORDS[view.task] ?? view.task)
  const models = view.candidates.map((c) => `<button type="button"`
    + ` role="radio" aria-checked="${c.name === view.active}"`
    + ` data-act="model" data-task="${task}"`
    + ` data-model="${escapeHtml(c.name)}" title="${scoreTitle(c)}"`
    + `${canSwap ? '' : ' disabled'}>`
    + `${escapeHtml(c.name)}${score(c)}</button>`).join('')
  const tried = view.candidates.some((c) => (c.tries ?? 0) > 0)
  const best = `<button type="button" class="link-btn" data-act="use-best"`
    + ` data-task="${task}"${canSwap && tried ? '' : ' disabled'}`
    + ` title="Make the model with the best record active">Use best</button>`
  const ik = CLASSICAL_KINDS.includes(view.kind)
  const devices = DEVICES.map((d) => `<button type="button" role="radio"`
    + ` aria-checked="${view.device === d}" data-act="device"`
    + ` data-model="${task}" data-device="${d}"`
    + `${canMove && !(ik && d !== 'CPU') ? '' : ' disabled'}>${d}</button>`)
    .join('')
  return `<tr><td class="strong">${word}</td>`
    + `<td><span class="seg" role="radiogroup"`
    + ` aria-label="Model for ${word}">${models}</span> ${best}</td>`
    + `<td><span class="seg" role="radiogroup"`
    + ` aria-label="Device for ${word}">${devices}</span></td>`
    + `<td>${escapeHtml(status(view))}</td></tr>`
}

export function renderModels(): void {
  const snapshot = state.snapshot
  const views = snapshot?.models ?? []
  const canSwap = allowed('swap_model', snapshot?.run_state)
  const canMove = allowed('set_device', snapshot?.run_state)
  fieldHtml('models', views.map((v) => row(v, canSwap, canMove)).join(''))
  for (const el of document.querySelectorAll('[data-act="market"]')) {
    el.setAttribute('aria-pressed', String(snapshot?.market ?? false))
  }
  fieldHtml('models-why', views.length === 0 ? 'No model registry'
    : canSwap ? (canMove ? '' : WHY_NOT.set_device) : WHY_NOT.swap_model)
}
