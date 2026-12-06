// Tiny DOM writers that only touch the page when a value changed, so a
// 10 Hz snapshot costs next to nothing when little moves.
const texts = new WeakMap<Element, string>()
const htmls = new WeakMap<Element, string>()

export function $(selector: string, root: ParentNode = document): HTMLElement {
  const el = root.querySelector<HTMLElement>(selector)
  if (!el) throw new Error(`Missing ${selector}`)
  return el
}

export function $$(selector: string, root: ParentNode = document):
  HTMLElement[] {
  return [...root.querySelectorAll<HTMLElement>(selector)]
}

export function setText(el: Element, value: string): void {
  if (texts.get(el) === value) return
  texts.set(el, value)
  el.textContent = value
}

export function setHtml(el: Element, value: string): void {
  if (htmls.get(el) === value) return
  htmls.set(el, value)
  el.innerHTML = value
}

export function setClass(el: Element, name: string, on: boolean): void {
  if (el.classList.contains(name) !== on) el.classList.toggle(name, on)
}

export function setAttr(el: Element, name: string,
  value: string | null): void {
  if (value == null) {
    if (el.hasAttribute(name)) el.removeAttribute(name)
  } else if (el.getAttribute(name) !== value) {
    el.setAttribute(name, value)
  }
}

export function setHidden(el: HTMLElement, hidden: boolean): void {
  if (el.hidden !== hidden) el.hidden = hidden
}

/** Every element with `data-f="<name>"`: the same value can show in the
 * status bar and in its Details popover. */
const fields = new Map<string, HTMLElement[]>()
export function field(name: string): HTMLElement[] {
  let els = fields.get(name)
  if (!els) {
    els = $$(`[data-f="${name}"]`)
    fields.set(name, els)
  }
  return els
}

export function fieldText(name: string, value: string): void {
  for (const el of field(name)) setText(el, value)
}

export function fieldHtml(name: string, value: string): void {
  for (const el of field(name)) setHtml(el, value)
}
