import * as Tabs from '@radix-ui/react-tabs'
import { Bell, Gauge, Workflow, type LucideIcon } from 'lucide-react'
import { cn } from '../lib/cn'

export type View = 'process' | 'performance' | 'alarms'

const ITEMS: [View, string, LucideIcon][] = [
  ['process', 'Process', Workflow],
  ['performance', 'Performance', Gauge],
  ['alarms', 'Alarms', Bell],
]

export function Rail({ alarms }: { alarms: number }) {
  return (
    <Tabs.List aria-label="Views" className={cn(
      'flex w-[5.375rem] shrink-0 flex-col items-center gap-2 border-r',
      'border-line bg-card py-3',
    )}>
      {ITEMS.map(([view, label, Icon]) => (
        <Tabs.Trigger key={view} value={view} className={cn(
          'group relative flex w-[4.625rem] cursor-pointer flex-col',
          'items-center gap-1 rounded-md py-2 text-xs text-mute',
          'hover:text-ink data-[state=active]:bg-accent-tint',
          'data-[state=active]:font-semibold data-[state=active]:text-accent',
        )}>
          <span className={cn('absolute top-2 bottom-2 -left-1.5 w-1',
            'rounded-r group-data-[state=active]:bg-accent')} />
          <Icon size="1.25rem" aria-hidden />
          {label}
          {view === 'alarms' && alarms > 0 && (
            <span className={cn('absolute top-1 right-3 flex size-5',
              'items-center justify-center rounded-full bg-ink text-xs',
              'font-bold text-card')}>
              {alarms}
            </span>
          )}
        </Tabs.Trigger>
      ))}
    </Tabs.List>
  )
}
