// The camera column: one MJPEG stream per camera from /stream/<cam>. A
// stream that fails shows No signal and retries every few seconds. The
// active camera is the one a question asks about, else the one in focus,
// else the camera of the running step's station.
import { $, $$, setAttr, setClass, setHidden, setText } from './dom'
import { icon } from './drawings'
import { clock, stationOf } from './model'
import { state } from './state'

export const CAMERAS: [string, string][] = [
  ['overhead', 'Overhead'],
  ['inspect', 'Inspect'],
  ['gripper', 'Gripper'],
]
const RETRY_MS = 4000
/** MJPEG rarely fires load; a try with no error this long counts as
 * live. */
const ASSUME_LIVE_MS = 1500

export function cameraTitle(cam: string): string {
  return CAMERAS.find(([c]) => c === cam)?.[1] ?? cam
}

/** Points an img at a stream and keeps it trying. Returns a stop. */
export function attachStream(img: HTMLImageElement, box: HTMLElement,
  cam: string): () => void {
  let attempt = 0
  let timer = 0
  let stopped = false
  const broken = (on: boolean) => {
    setClass(box, 'broken', on)
    const note = box.querySelector<HTMLElement>('.nosignal')
    if (note) setHidden(note, !on)
  }
  const load = () => {
    if (stopped) return
    img.src = `/stream/${cam}?a=${attempt}`
    clearTimeout(timer)
    timer = window.setTimeout(() => {
      if (!box.classList.contains('failed')) broken(false)
    }, ASSUME_LIVE_MS)
    box.classList.remove('failed')
  }
  img.onload = () => broken(false)
  img.onerror = () => {
    if (stopped) return
    box.classList.add('failed')
    broken(true)
    clearTimeout(timer)
    timer = window.setTimeout(() => {
      attempt += 1
      load()
    }, RETRY_MS)
  }
  load()
  return () => {
    stopped = true
    clearTimeout(timer)
    img.onerror = null
    img.onload = null
    img.removeAttribute('src')
  }
}

function streamBox(title: string): string {
  return `<div class="stream"><img alt="${title} camera">`
    + '<span class="cam-clock" data-c="clock"></span>'
    + `<div class="nosignal" role="status" hidden>${icon('i-video-off')}`
    + 'No signal</div></div>'
}

export function buildCameras(): void {
  for (const [cam, title] of CAMERAS) {
    const section = $(`.cam[data-cam="${cam}"]`)
    section.setAttribute('aria-label', `${title} camera`)
    section.innerHTML = '<header class="cam-head">'
      + `<b>${title}</b>`
      + `<span class="fps" data-c="fps" hidden>${icon('i-play')}`
      + '<span data-c="rate"></span></span>'
      + '<span class="look" data-c="look" hidden>Look here</span>'
      + '<span class="grow"></span>'
      + `<button type="button" class="icon-btn" data-act="focus"`
      + ` data-cam="${cam}" aria-pressed="false">${icon('i-crosshair')}`
      + '</button>'
      + `<button type="button" class="icon-btn" data-act="enlarge"`
      + ` data-cam="${cam}" aria-label="Enlarge ${title}"`
      + ` title="Enlarge ${title}">${icon('i-maximize')}</button>`
      + `</header>${streamBox(title)}`
    attachStream($('img', section) as HTMLImageElement, $('.stream', section),
      cam)
  }
}

function fps(cam: string): string | null {
  const device = state.snapshot?.devices.find((d) =>
    d.name.toLowerCase().includes(cam))
  const match = device?.text.match(/([\d.]+)\s*fps/i)
  return match ? `${match[1]} fps` : null
}

export function activeCamera(): string {
  const snapshot = state.snapshot
  const asked = snapshot?.question?.camera
  const auto = snapshot ? stationOf(snapshot, snapshot.step)?.camera
    ?? 'overhead' : 'overhead'
  return asked ?? state.focus ?? auto
}

export function renderCameras(): void {
  const active = activeCamera()
  const asked = state.snapshot?.question?.camera
  for (const [cam, title] of CAMERAS) {
    const section = $(`.cam[data-cam="${cam}"]`)
    setClass(section, 'active', cam === active)
    const rate = fps(cam)
    setHidden($('[data-c="fps"]', section), rate == null)
    setText($('[data-c="rate"]', section), rate ?? '')
    setHidden($('[data-c="look"]', section), cam !== asked)
    const focus = $('[data-act="focus"]', section)
    const kept = state.focus === cam
    const label = kept ? 'Follow the step' : `Keep ${title} in focus`
    setAttr(focus, 'aria-pressed', String(kept))
    setAttr(focus, 'aria-label', label)
    setAttr(focus, 'title', label)
  }
  for (const tab of $$('.cam-tabs [data-cam]')) {
    setAttr(tab, 'aria-selected', String(tab.dataset.cam === active))
  }
}

/** The clock on each stream, once a second. */
export function tickCameras(now: number): void {
  const time = clock(new Date(now))
  for (const el of $$('[data-c="clock"]')) setText(el, time)
}
