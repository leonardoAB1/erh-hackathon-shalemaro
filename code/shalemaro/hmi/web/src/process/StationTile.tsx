import * as Popover from '@radix-ui/react-popover'
import { AnimatePresence, motion } from 'framer-motion'
import { Check, Lock } from 'lucide-react'
import { Badge, DeviceChip } from '../components/ui'
import { cn } from '../lib/cn'
import { stationSteps } from '../lib/cycle'
import { brickColour, fmt } from '../lib/format'
import type { Snapshot, Station } from '../types'
import { StationDrawing } from './drawings'
import { deviation, skillWord, stateWord, tileValue } from './words'

const TOKEN_MOVE_S = 0.45

/** The block in the cell. One per page: framer-motion moves it from tile
 * to tile through its shared layoutId, with no line drawn. */
function Token({ brick }: { brick: string | null }) {
  return (
    <motion.span layoutId="block-token" aria-label="Block here"
      transition={{ type: 'tween', ease: 'easeInOut',
        duration: TOKEN_MOVE_S }}
      className="block h-3.5 w-5 rounded-sm border border-black/30"
      style={{ background: brickColour(brick) }} />
  )
}

/** One block of the station group. Tiles share their borders; the
 * progress shows in the tiles themselves. */
export function StationTile({ station, snapshot, selected, chosen,
  large }: {
  station: Station
  snapshot: Snapshot
  selected: boolean
  chosen: boolean
  /** A full-height tile: a larger drawing. */
  large: boolean
}) {
  const views = stationSteps(snapshot, station.id)
  const running = views.find((v) => v.status === 'active')
  const isRunning = Boolean(running) && snapshot.run_state === 'running'
  const shown = running ?? views.filter((v) => v.status === 'done').at(-1)
    ?? views.find((v) => v.skill)
  const { value, setpoint } = tileValue(station, snapshot)
  const word = stateWord(station, snapshot, running)
  const issue = deviation(station, snapshot, views)
  const live = snapshot.run_state !== 'idle'
  const active = live
    && (station.status === 'active' || station.status === 'held')
  const done = live && station.status === 'done'
  const lit = live && chosen && !active
  const holding = station.role === 'gripper' && word === 'Holding'
  const skill = skillWord(shown)
  const hasToken = active && snapshot.block != null

  return (
    <Popover.Trigger asChild>
      <button type="button"
        aria-label={`${station.label}: ${word}. Open its window`}
        className={cn(
          '@container relative flex size-full min-h-0 min-w-0',
          'cursor-pointer flex-col gap-1 bg-card px-4 py-3 text-left',
          'hover:bg-accent-tint/30 @max-[13rem]:px-3',
          active && 'bg-accent-tint/60 ring-2 ring-accent ring-inset',
          lit && 'bg-accent-tint/40 ring-1 ring-accent ring-inset',
          !active && issue?.tone === 'warn' && 'ring-2 ring-warn ring-inset',
          !active && issue?.tone === 'bad' && 'ring-2 ring-bad ring-inset',
          selected && !active && 'bg-accent-tint/30',
          station.status === 'skipped' && 'text-mute',
        )}>
        <span className="flex h-5 items-center gap-1.5">
          <span className="min-w-0 truncate text-sm font-bold">
            {station.label}
          </span>
          {station.tag != null && (
            <span className={cn('shrink-0 rounded border border-line-strong',
              'px-1 font-mono text-xs leading-4 whitespace-nowrap text-mute')}>
              <span className="@max-[13rem]:hidden">tag </span>
              <span className="hidden @max-[13rem]:inline">#</span>
              {station.tag}
            </span>
          )}
          {station.locator === 'shape' && (
            <Lock size={12} className="text-mute" aria-label="Fixed" />
          )}
          <span className="flex-1" />
          {/* The token's own slot, so it never covers a value. */}
          {hasToken && (
            <span className="flex h-3.5 w-5 shrink-0 items-center">
              <Token brick={snapshot.block?.brick ?? null} />
            </span>
          )}
          {done && (
            <Check size={16} strokeWidth={3} aria-label="Done"
              className="shrink-0 text-ok" />
          )}
        </span>
        <span className={cn('flex min-h-0 flex-1 items-center gap-3',
          '@max-[13rem]:flex-col @max-[13rem]:items-start',
          '@max-[13rem]:justify-center @max-[13rem]:gap-1')}>
          <span className="flex shrink-0 items-center">
            <StationDrawing role={station.role} running={isRunning}
              holding={holding}
              className={cn(large ? 'h-[calc(var(--draw-h)*1.3)]'
                : 'h-[var(--draw-h)]', 'w-auto',
              !large && '@max-[13rem]:h-8')} />
          </span>
          <span className="flex max-w-full min-w-0 flex-col">
            <span className="flex items-baseline gap-1 tabular-nums">
              <span className="truncate text-xl font-bold">{value}</span>
              {setpoint && (
                <span className="setpoint text-sm text-mute">
                  {setpoint}
                </span>
              )}
            </span>
            <AnimatePresence mode="wait" initial={false}>
              <motion.span key={word} initial={{ opacity: 0 }}
                animate={{ opacity: 1 }} exit={{ opacity: 0 }}
                transition={{ duration: 0.15 }}
                className="truncate text-sm">
                {word}
              </motion.span>
            </AnimatePresence>
          </span>
        </span>
        {issue && (
          <span className="flex h-5 items-center">
            <Badge tone={issue.tone}>{issue.text}</Badge>
          </span>
        )}
        <span className={cn('strategy flex h-4 items-center gap-1.5',
          'text-xs text-mute')}>
          {skill && <span className="truncate">{skill}</span>}
          <DeviceChip device={shown?.device} />
          {shown?.latency_ms != null && (
            <span className="tabular-nums">
              {fmt(shown.latency_ms, shown.latency_ms < 10 ? 1 : 0, ' ms')}
            </span>
          )}
        </span>
      </button>
    </Popover.Trigger>
  )
}
