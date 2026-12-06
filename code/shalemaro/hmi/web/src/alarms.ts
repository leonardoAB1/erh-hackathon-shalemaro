// The Alarms view: every alarm still in the list, most urgent first.
import { fieldHtml, fieldText } from './dom'
import { icon } from './drawings'
import { PRIORITY_WORDS, prioBadge } from './marks'
import { clock, escapeHtml, toWall } from './model'
import { openAlarms } from './render'
import { state } from './state'

export function renderAlarms(): void {
  const snapshot = state.snapshot
  if (!snapshot) return
  const alarms = openAlarms(snapshot)
  fieldText('alarms-title', alarms.length
    ? `${alarms.length} ${alarms.length === 1 ? 'thing needs'
      : 'things need'} attention`
    : 'Nothing needs attention')
  fieldHtml('alarm-rows', alarms.map((a) => {
    const since = clock(toWall(a.since, snapshot, state.receivedMs))
    const seen = a.acked
      ? `<span class="mute" role="img" aria-label="Seen">${icon('i-check')}`
        + '</span>'
      : `<button type="button" class="btn" data-act="ack"`
        + ` data-alarm="${escapeHtml(a.id)}">OK, seen</button>`
    return `<tr${a.active ? '' : ' class="solved"'}>`
      + `<td><span class="prio-cell">${prioBadge(a.priority)}`
      + `${PRIORITY_WORDS[a.priority]}</span></td>`
      + `<td class="mono small">${since}</td>`
      + `<td class="mute">${escapeHtml(a.id)}</td>`
      + `<td class="strong">${escapeHtml(a.text)}</td>`
      + `<td>${escapeHtml(a.action)}</td>`
      + `<td>${a.acked ? 'Seen' : 'New'}${a.active ? '' : ', solved'}</td>`
      + `<td>${seen}</td></tr>`
  }).join(''))
}
