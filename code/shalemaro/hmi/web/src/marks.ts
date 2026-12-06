// Small marks as HTML: run state, alarm priority, device health and the
// device chip. Always a shape or icon plus a word, never colour alone.
// ISA-101: a normal state is neutral ink; amber and red are kept for the
// abnormal ones, so they stand out.
import { icon } from './drawings'
import { SCREEN_WORDS } from './fsm'
import { escapeHtml } from './model'
import type { Health, Priority, RunState } from './types'

const STATE_LOOK: Record<RunState, { icon: string, tone: string }> = {
  idle: { icon: 'i-st-idle', tone: 'st-ink' },
  running: { icon: 'i-st-run', tone: 'st-ink' },
  holding: { icon: 'i-st-pause', tone: 'st-warn' },
  held: { icon: 'i-st-pause', tone: 'st-warn' },
  stopping: { icon: 'i-st-stop', tone: 'st-mute' },
  stopped: { icon: 'i-st-stop', tone: 'st-mute' },
  aborted: { icon: 'i-st-fault', tone: 'st-bad' },
  faulted: { icon: 'i-st-fault', tone: 'st-bad' },
}

export function stateLabel(state: RunState | null | undefined,
  reconnecting: boolean): string {
  if (reconnecting || !state) {
    return `<span class="state-label st-warn">${icon('i-wifi-off')}`
      + 'Reconnecting</span>'
  }
  const look = STATE_LOOK[state]
  return `<span class="state-label ${look.tone}">${icon(look.icon)}`
    + `${SCREEN_WORDS[state]}</span>`
}

export const PRIORITY_WORDS: Record<Priority, string> = {
  1: 'Act now',
  2: 'Soon',
  3: 'Later',
}

const PRIORITY_SHAPE: Record<Priority, string> = {
  1: '<polygon points="12,1 23,12 12,23 1,12" fill="var(--bad)"/>',
  2: '<polygon points="12,2 23,22 1,22" fill="var(--warn)"/>',
  3: '<rect x="2" y="2" width="20" height="20" rx="2" fill="var(--p3)"/>',
}
const PRIORITY_TEXT_Y: Record<Priority, number> = { 1: 16.5, 2: 19, 3: 16.5 }

/** ISA-18.2: 1 red diamond, 2 amber triangle, 3 yellow square, each
 * with its number. */
export function prioBadge(priority: Priority): string {
  const ink = priority === '3' ? '#1d1d22' : '#fff'
  return `<svg class="prio" viewBox="0 0 24 24" role="img"`
    + ` aria-label="Priority ${priority}, ${PRIORITY_WORDS[priority]}">`
    + `${PRIORITY_SHAPE[priority]}<text x="12" y="${PRIORITY_TEXT_Y[priority]}"`
    + ` fill="${ink}">${priority}</text></svg>`
}

const NE107: Record<Health, { glyph: string, word: string }> = {
  ok: { glyph: 'i-check', word: 'OK' },
  check: { glyph: 'i-ne-bang', word: 'Function check' },
  out_of_spec: { glyph: 'i-ne-query', word: 'Out of spec' },
  maintenance: { glyph: 'i-wrench', word: 'Maintenance' },
  failure: { glyph: 'i-x', word: 'Failure' },
}

/** NAMUR NE 107 status symbol: a pictogram on its color, so it reads
 * without knowing the letters. Its words are in the tooltip. */
export function ne107(health: Health, name: string, text: string): string {
  const look = NE107[health] ?? NE107.failure
  const tip = escapeHtml(`${name}: ${look.word}${text ? `, ${text}` : ''}`)
  return `<span class="ne107 ne-${health}" role="img" tabindex="0"`
    + ` aria-label="${tip}" title="${tip}">`
    + `${icon(look.glyph)}</span>`
}

export function deviceChip(device: string | null | undefined): string {
  return device ? `<span class="chip-dev">${escapeHtml(device)}</span>` : ''
}
