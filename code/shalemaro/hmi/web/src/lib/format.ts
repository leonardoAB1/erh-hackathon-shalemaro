import type { Snapshot } from '../types'

export function fmt(
  value: number | null | undefined, digits = 0, unit = '',
): string {
  if (value == null || Number.isNaN(value)) return '-'
  return `${value.toFixed(digits)}${unit}`
}

/** Server time to the browser's wall clock. The server clock may be
 * monotonic, so go through the snapshot's own time and its arrival. */
export function toWall(
  time: number, snapshot: Snapshot, receivedMs: number,
): Date {
  return new Date(receivedMs - (snapshot.time - time) * 1000)
}

export function clock(date: Date): string {
  return date.toLocaleTimeString([], { hour12: false })
}

export function duration(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds))
  const hh = String(Math.floor(s / 3600)).padStart(2, '0')
  const mm = String(Math.floor((s % 3600) / 60)).padStart(2, '0')
  const ss = String(s % 60).padStart(2, '0')
  return `${hh}:${mm}:${ss}`
}

export function age(seconds: number): string {
  if (seconds < 60) return `${Math.max(0, Math.floor(seconds))} s`
  if (seconds < 3600) return `${Math.floor(seconds / 60)} min`
  return `${Math.floor(seconds / 3600)} h`
}

const BRICK_COLOURS: Record<string, string> = {
  red: '#c8352b',
  blue: '#2f62c9',
  baby: '#7fb6e6',
  yellow: '#e2b714',
  green: '#2f8f46',
  orange: '#e06b1f',
  black: '#26262b',
  white: '#f2f2f2',
  pink: '#e07aa8',
  purple: '#7d4fb3',
  brown: '#7a4b2a',
  tan: '#d2b48c',
  lime: '#9ccc3c',
  dark: '#3a3a40',
  grey: '#8a8a94',
  gray: '#8a8a94',
}

/** A brick's colour from its type name, for example red_2x4. */
export function brickColour(brick: string | null | undefined): string {
  const first = (brick ?? '').toLowerCase().split(/[_\s-]/)[0] ?? ''
  return BRICK_COLOURS[first] ?? '#8a8a94'
}
