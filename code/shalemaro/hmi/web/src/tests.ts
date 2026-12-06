// The Tests view: the calibration check, the recalibration from the
// newest recording and its Install, and tests that move the arm once.
// Every motion and the Install ask first in a confirm dialog; the server
// still checks each command against the run state.
import { $, field, fieldHtml, fieldText, setAttr, setClass, setText } from './dom'
import { allowed, WHY_NOT } from './fsm'
import { age, escapeHtml, fmt } from './model'
import { state } from './state'
import type { Command, TestResult } from './types'

const MS_PER_S = 1000

const TEST_WORDS: Record<string, string> = {
  calib_check: 'Calibration check',
  hover: 'Hover',
  pick: 'Pick once',
  place_good: 'Place in good tray',
  place_bad: 'Place in bad tray',
  home: 'Home',
}

const TARGET_WORDS: Record<string, string> = {
  pick_area: 'the pick area',
  good: 'the good tray',
  bad: 'the bad tray',
}

/** What the arm does in each motion test, for the confirm dialog. */
function motionText(test: string, target: string): string {
  switch (test) {
    case 'hover':
      return `The arm moves 4 cm above ${TARGET_WORDS[target] ?? target},`
        + ' holds for 3 s, then goes Home.'
    case 'pick':
      return 'The arm picks the first block it sees in the pick area and'
        + ' presents it at the inspect pose.'
    case 'place_good':
      return 'The arm drops what it holds in the good tray.'
    case 'place_bad':
      return 'The arm drops what it holds in the bad tray.'
    default:
      return 'The arm goes to the taught Home pose.'
  }
}

type Send = (name: Command, args?: Record<string, unknown>) => void

let pending: { name: Command, args: Record<string, unknown> } | null = null
const dialog = () => $('#confirm') as HTMLDialogElement
const part = (name: string) => $(`[data-c="${name}"]`, dialog())

function confirm(title: string, text: string, ok: string, name: Command,
  args: Record<string, unknown> = {}): void {
  pending = { name, args }
  setText(part('title'), title)
  setText(part('text'), text)
  setText(part('ok'), ok)
  dialog().returnValue = ''
  dialog().showModal()
}

export function setupTests(send: Send): void {
  dialog().addEventListener('close', () => {
    const chosen = pending
    pending = null
    if (dialog().returnValue === 'ok' && chosen) send(chosen.name, chosen.args)
  })
}

/** A click on a Tests control. */
export function testAct(el: HTMLElement, send: Send): void {
  const act = el.dataset.act
  if (act === 'recalibrate') return send('recalibrate')
  if (act === 'install') {
    const created = state.snapshot?.tests.calibration
    const since = created?.present
      ? `the one from ${new Date(created.created_unix * MS_PER_S)
        .toLocaleString()}`
      : 'no calibration'
    return confirm('Install the new calibration?',
      `It replaces ${since}. The old file is kept as a backup.`,
      'Install', 'install_calibration')
  }
  if (act === 'save-pose') {
    const select = field('pose-name')[0] as HTMLSelectElement | undefined
    const name = select?.value ?? 'neutral'
    return confirm(`Save the pose ${name}?`,
      'The arm\'s joints now become this pose. Home and the models that'
        + ' start from it use it from the next motion.',
      'Save', 'save_pose', { pose: name })
  }
  const test = el.dataset.test ?? ''
  if (test === 'calib_check') return send('run_test', { test })
  const select = field('hover-target')[0] as HTMLSelectElement | undefined
  const target = select?.value ?? 'pick_area'
  const args: Record<string, unknown> = { test }
  if (test === 'hover') args.target = target
  confirm(`${TEST_WORDS[test] ?? test}: the arm will move`,
    `${motionText(test, target)} Keep hands clear of the arm.`,
    'Move the arm', 'run_test', args)
}

function resultLine(result: TestResult | null): string {
  if (!result) return 'None yet'
  const parts = [`${TEST_WORDS[result.name] ?? result.name}:`,
    result.ok ? 'passed.' : 'failed.', result.message]
  if (result.reach_error_mm != null) {
    parts.push(`Reach error ${fmt(result.reach_error_mm, 1, ' mm')}.`)
  }
  if (result.tag_gap_mm != null) {
    parts.push(`Tag gap ${fmt(result.tag_gap_mm, 1, ' mm')}.`)
  }
  if (result.duration_s != null) parts.push(`${fmt(result.duration_s, 1)} s.`)
  return parts.join(' ')
}

export function renderTests(): void {
  const snapshot = state.snapshot
  const tests = snapshot?.tests
  const run = snapshot?.run_state
  const can = allowed('run_test', run)
  const available = Boolean(tests?.available)
  fieldText('tests-why', !available ? 'This station offers no tests'
    : tests?.running ? `Running: ${TEST_WORDS[tests.running]}`
      : can ? '' : WHY_NOT.run_test)

  const calib = tests?.calibration
  const now = Date.now() / MS_PER_S
  fieldText('calib-line', !calib?.present ? 'No hand-eye calibration yet'
    : `From ${calib.source || 'unknown'}, ${age(now - calib.created_unix)}`
      + ` old. Fit error ${fmt(calib.fit_median_px, 1, ' px')}`
      + (calib.rms_mm != null ? `, residual ${fmt(calib.rms_mm, 1, ' mm')}`
        : '') + '.')

  const recal = tests?.recal
  const busy = recal?.stage === 'running'
  let recalLine = ''
  if (recal?.stage === 'running') recalLine = `Working: ${recal.detail}`
  else if (recal?.stage === 'failed') recalLine = `Failed: ${recal.detail}`
  else if (recal?.stage === 'done' || recal?.median_px != null) {
    recalLine = `Candidate from ${recal.dataset}: ${recal.frames} frames,`
      + ` ${recal.detail}. Fit error ${fmt(recal.median_px, 1, ' px')}`
      + ` (p90 ${fmt(recal.p90_px, 1, ' px')}).`
    if (recal.base_shift_mm != null) {
      recalLine += ` Moves the base ${fmt(recal.base_shift_mm, 0, ' mm')}`
        + ` and ${fmt(recal.base_turn_deg, 1, ' deg')} against the one in`
        + ' use.'
    }
  }
  fieldText('recal-line', recalLine)
  fieldHtml('recal-episodes', (recal?.episodes ?? []).map((e) => `<tr>`
    + `<td>${e.episode}</td><td>${e.frames}</td>`
    + `<td>${escapeHtml(fmt(e.held_out_median_px, 1, ' px'))}</td>`
    + `<td>${escapeHtml(fmt(e.base_shift_mm, 1, ' mm'))}</td></tr>`).join(''))

  for (const el of document.querySelectorAll<HTMLButtonElement>(
    '.view-tests [data-act="test"]')) {
    el.disabled = !available || !can
  }
  const savePose = $('.view-tests [data-act="save-pose"]') as HTMLButtonElement
  savePose.disabled = !available || !allowed('save_pose', run)
  setAttr(savePose, 'title', allowed('save_pose', run) ? null
    : WHY_NOT.save_pose)
  const recalButton = $('.view-tests [data-act="recalibrate"]')
  ;(recalButton as HTMLButtonElement).disabled = !available || !can || busy
  const install = $('.view-tests [data-act="install"]') as HTMLButtonElement
  install.disabled = !available || !can || !recal?.installable
  setAttr(install, 'title', recal?.installable ? null
    : 'Recalibrate first')

  const last = tests?.last ?? null
  fieldText('test-last', resultLine(last))
  for (const el of field('test-last')) {
    setClass(el, 'ok', Boolean(last?.ok))
    setClass(el, 'bad', last != null && !last.ok)
  }
}
