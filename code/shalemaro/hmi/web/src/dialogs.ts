// The station window and the enlarged camera, as native <dialog>s.
// Escape closes an open dialog instead of stopping the arm.
import { $, $$, setAttr, setHidden, setHtml, setText } from './dom'
import { attachStream, cameraTitle } from './cameras'
import { allowed, STEP_WORDS, WHY_NOT } from './fsm'
import {
  clock, escapeHtml, fmt, motionStepFor, stationSteps, toWall, TRAY_ROLES,
} from './model'
import { state } from './state'
import type { Station, StationRole } from './types'

const ATTEMPTS_SHOWN = 4
const RAD_TO_DEG = 180 / Math.PI
const ATTEMPT_KINDS = ['step_done', 'step_failed', 'fallback']

const win = () => $('#station') as HTMLDialogElement
const big = () => $('#big-cam') as HTMLDialogElement
const field = (name: string) => $(`[data-s="${name}"]`, win())

export function openStation(id: string): void {
  const station = state.snapshot?.stations.find((s) => s.id === id)
  if (!station) return
  state.openStation = id
  const role = field('role') as HTMLSelectElement
  role.value = TRAY_ROLES.includes(station.role) ? station.role : 'good_tray'
  renderStation()
  if (!win().open) win().showModal()
}

export function closeDialogs(): void {
  if (win().open) win().close()
  if (big().open) big().close()
}

export function openStationOf(): Station | undefined {
  return state.snapshot?.stations.find((s) => s.id === state.openStation)
}

/** The open station window, refreshed with each snapshot. */
export function renderStation(): void {
  const snapshot = state.snapshot
  const station = openStationOf()
  if (!snapshot || !station) return
  setText(field('title'), station.label)
  const pose = station.pose
  setText(field('pose'), pose
    ? `x ${fmt(pose.x, 3)} y ${fmt(pose.y, 3)} m, `
      + `yaw ${fmt(pose.yaw * RAD_TO_DEG, 0)}°`
    : 'Not located')
  setText(field('locator'), station.locator)

  setHidden(field('tag-box'), station.tag == null)
  setText(field('tag'), String(station.tag ?? '-'))
  const canBind = allowed('bind_tag', snapshot.run_state)
  const role = field('role') as HTMLSelectElement
  if (role.disabled === canBind) role.disabled = !canBind
  const bind = $('[data-act="bind"]', win()) as HTMLButtonElement
  if (bind.disabled === canBind) bind.disabled = !canBind
  setText(field('bind-why'), canBind ? '' : WHY_NOT.bind_tag)

  const motion = motionStepFor(station)
  setHidden(field('strategy-box'), motion == null)
  const canStrategy = allowed('set_strategy', snapshot.run_state)
  if (motion) {
    setText(field('strategy-label'), `${STEP_WORDS[motion]} strategy`)
    setAttr(field('modes'), 'aria-label', `${STEP_WORDS[motion]} strategy`)
    const mode = snapshot.strategy_modes[motion] ?? 'auto'
    for (const b of $$('[data-mode]', win()) as HTMLButtonElement[]) {
      setAttr(b, 'aria-checked', String(b.dataset.mode === mode))
      if (b.disabled === canStrategy) b.disabled = !canStrategy
    }
    setText(field('strategy-why'), canStrategy ? '' : WHY_NOT.set_strategy)
  }

  const steps = new Set(stationSteps(snapshot, station.id).map((v) => v.step))
  if (motion) steps.add(motion)
  const attempts = snapshot.events
    .filter((e) => e.step && steps.has(e.step)
      && ATTEMPT_KINDS.includes(e.kind))
    .slice(-ATTEMPTS_SHOWN).reverse()
  setHtml(field('attempts'), attempts.length
    ? attempts.map((e) => `<span${e.kind !== 'step_done'
      ? ' class="warn"' : ''}><time>`
      + `${clock(toWall(e.time, snapshot, state.receivedMs))}</time>`
      + `${escapeHtml(e.text)}</span>`).join('')
    : '<span class="mute">None yet</span>')
}

/** What the Bind button sends. */
export function bindArgs(): Record<string, unknown> | null {
  const station = openStationOf()
  if (!station || station.tag == null) return null
  const role = (field('role') as HTMLSelectElement).value as StationRole
  return {
    tag: station.tag,
    role,
    defect_type: role === 'defect_tray' ? station.defect_type : null,
  }
}

export function strategyArgs(mode: string): Record<string, unknown> | null {
  const station = openStationOf()
  const motion = station ? motionStepFor(station) : null
  return motion ? { step: motion, mode } : null
}

let stopBig: (() => void) | null = null

export function openBigCamera(cam: string): void {
  const dialog = big()
  setText($('#big-title'), cameraTitle(cam))
  stopBig?.()
  stopBig = attachStream($('img', dialog) as HTMLImageElement, dialog, cam)
  if (!dialog.open) dialog.showModal()
}

export function setupDialogs(onClose: () => void): void {
  win().addEventListener('close', () => {
    state.openStation = null
    onClose()
  })
  big().addEventListener('close', () => {
    stopBig?.()
    stopBig = null
  })
  // A click on the backdrop closes, like Escape.
  for (const dialog of [win(), big()]) {
    dialog.addEventListener('click', (event) => {
      if (event.target === dialog) {
        const r = dialog.getBoundingClientRect()
        const e = event as MouseEvent
        const inside = e.clientX >= r.left && e.clientX <= r.right
          && e.clientY >= r.top && e.clientY <= r.bottom
        if (!inside) dialog.close()
      }
    })
  }
}
