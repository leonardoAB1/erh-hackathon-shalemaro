import * as Popover from '@radix-ui/react-popover'
import { AnimatePresence, motion } from 'framer-motion'
import { Check, Lock } from 'lucide-react'
import type { Ref } from 'react'
import { Badge, DeviceChip } from '../components/ui'
import { cn } from '../lib/cn'
import { stationSteps } from '../lib/cycle'
import { fmt } from '../lib/format'
import type { Snapshot, Station } from '../types'
import { StationDrawing } from './drawings'
import { deviation, skillWord, stateWord, tileValue } from './words'

export function StationTile({ station, snapshot, selected, tileRef,
  drawingRef }: {
  station: Station
  snapshot: Snapshot
  selected: boolean
  tileRef: Ref<HTMLButtonElement>
  drawingRef: Ref<HTMLDivElement>
}) {
  const views = stationSteps(snapshot, station.id)
  const running = views.find((v) => v.status === 'active')
  const isRunning = Boolean(running) && snapshot.run_state === 'running'
  const shown = running ?? views.filter((v) => v.status === 'done').at(-1)
    ?? views.find((v) => v.skill)
  const { value, setpoint } = tileValue(station, snapshot)
  const word = stateWord(station, snapshot, running)
  const issue = deviation(station, snapshot, views)
  const active = snapshot.run_state !== 'idle'
    && (station.status === 'active' || station.status === 'held')
  const holding = station.role === 'gripper' && word === 'Holding'
  const skill = skillWord(shown)

  return (
    <Popover.Trigger asChild>
      <button ref={tileRef} type="button"
        aria-label={`${station.label}: ${word}. Open its window`}
        className={cn(
          'relative flex h-full w-full cursor-pointer flex-col items-stretch',
          'justify-between gap-1 overflow-hidden',
          'rounded-md border bg-card px-3 py-2 text-left',
          'border-line hover:border-line-strong',
          active && 'border-accent bg-accent-tint/40 outline-2 outline-accent',
          selected && !active && 'border-line-strong',
          station.status === 'skipped' && 'opacity-60',
          issue?.tone === 'warn' && !active && 'border-warn',
        )}>
        <span className="flex items-center gap-1.5 pr-5">
          <span className="truncate text-sm font-bold">{station.label}</span>
          {station.tag != null && (
            <span className={cn('rounded border border-line-strong px-1',
              'font-mono text-xs leading-4 text-mute')}>
              tag {station.tag}
            </span>
          )}
          {station.locator === 'shape' && (
            <Lock size={12} className="text-mute" aria-label="Fixed" />
          )}
        </span>
        {station.status === 'done' && (
          <Check size={16} strokeWidth={3} aria-label="Done"
            className="absolute top-2 right-2 text-ok" />
        )}
        <span className="flex min-h-0 flex-1 items-center gap-3">
          <span ref={drawingRef} className="flex shrink-0 items-center">
            <StationDrawing role={station.role} running={isRunning}
              holding={holding}
              className="h-[var(--draw-h)] w-auto" />
          </span>
          <span className="flex min-w-0 flex-col">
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
          <span className="flex">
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
