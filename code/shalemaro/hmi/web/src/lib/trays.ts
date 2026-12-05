import { useMemo, useRef } from 'react'
import type { Snapshot } from '../types'
import { TRAY_ROLES } from './cycle'

interface Memory {
  time: number
  counts: Record<string, number>
  bricks: Record<string, (string | null)[]>
  last: { tray: string, brick: string | null } | null
}

/** The brick of each placed block per tray, oldest first, as far as this
 * page has seen them. Blocks placed before the page opened are null. The
 * snapshot only carries counts, so the colours are remembered here. */
export function useTrayBricks(
  snapshot: Snapshot | null,
): Record<string, (string | null)[]> {
  const memory = useRef<Memory>({ time: -1, counts: {}, bricks: {},
    last: null })
  return useMemo(() => {
    const m = memory.current
    if (!snapshot || snapshot.time === m.time) return { ...m.bricks }
    m.time = snapshot.time
    const block = snapshot.block
    if (block?.target_station) {
      m.last = { tray: block.target_station, brick: block.brick }
    }
    for (const station of snapshot.stations) {
      if (!TRAY_ROLES.includes(station.role)) continue
      const known = m.bricks[station.id] ?? []
      const before = m.counts[station.id]
      if (before != null && station.count > before) {
        const brick = m.last?.tray === station.id ? m.last.brick : null
        for (let i = before; i < station.count; i++) known.push(brick)
      }
      m.bricks[station.id] = known.slice(
        Math.max(0, known.length - station.count))
      m.counts[station.id] = station.count
    }
    return { ...m.bricks }
  }, [snapshot])
}
