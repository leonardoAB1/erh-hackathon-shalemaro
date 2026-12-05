import * as Popover from '@radix-ui/react-popover'
import { ChevronDown, Moon, Square, Sun } from 'lucide-react'
import type { ReactNode } from 'react'
import type { Hmi } from '../connection'
import { allowed, STEP_WORDS } from '../fsm'
import { cn } from '../lib/cn'
import { age } from '../lib/format'
import { Ne107, PriorityBadge, StateLabel, Tip } from './ui'

function Group({ label, value, sub, className }: {
  label: string
  value: ReactNode
  sub: ReactNode
  className?: string
}) {
  return (
    <div className={cn('flex min-w-0 flex-col justify-center border-l',
      'border-line px-4', className)}>
      <span className="text-xs text-mute">{label}</span>
      <span className="flex items-center gap-1.5 text-base font-bold">
        {value}
      </span>
      <span className="truncate text-xs text-mute">{sub}</span>
    </div>
  )
}

export function activeAlarms(hmi: Hmi) {
  return (hmi.snapshot?.alarms ?? []).filter((a) => a.active || !a.acked)
}

export function StatusBar({ hmi, theme, toggleTheme }: {
  hmi: Hmi
  theme: string
  toggleTheme: () => void
}) {
  const { snapshot, link, now, receivedMs } = hmi
  const reconnecting = link !== 'live'
  const alarms = activeAlarms(hmi)
  const top = alarms.reduce<'1' | '2' | '3' | null>((best, a) =>
    best == null || a.priority < best ? a.priority : best, null)
  const devices = snapshot?.devices ?? []
  const off = devices.filter((d) => d.health !== 'ok')
  const block = snapshot?.block
  const pick = snapshot?.stations.find((s) => s.role === 'pick_area')
  const step = snapshot?.step ? STEP_WORDS[snapshot.step] : null
  const machineSub = reconnecting
    ? receivedMs ? `Data ${age((now - receivedMs) / 1000)} old`
      : 'Waiting for the server'
    : snapshot?.cause
      || (step ? `${step}, block ${snapshot?.cycle_index}` : 'Waiting')

  const mode = <Group label="Mode" className="w-36"
    value={snapshot?.mode === 'step' ? 'One cycle' : 'Auto'}
    sub={snapshot?.mode === 'step' ? 'Then stop' : 'Until empty'} />
  const blockGroup = <Group label="Block" className="w-44"
    value={block ? `Block ${block.index}` : '-'}
    sub={`${block?.brick ?? 'No block'}${pick
      ? `, ${pick.count} left` : ''}`} />
  const deviceGroup = <Group label="Devices" className="min-w-36 flex-1"
    value={off.length ? `${off.length} to check` : 'All OK'}
    sub={
      <span className="flex items-center gap-1">
        {devices.map((d) => (
          <Ne107 key={d.name} health={d.health} name={d.name}
            text={d.text} />
        ))}
      </span>
    } />

  return (
    <header className={cn('@container flex h-[4.5rem] shrink-0 items-stretch',
      'border-b border-line bg-card pr-3')}>
      <div className="flex w-[5.375rem] shrink-0 items-center justify-center text-base font-extrabold tracking-tight">
        shalemaro
      </div>
      {/* Machine and Alarms always show; the others fold into Details
          when the bar is narrow. */}
      <Group label="Machine" className="w-[clamp(11rem,22cqw,16rem)]"
        value={<StateLabel state={snapshot?.run_state}
          reconnecting={reconnecting} />}
        sub={machineSub} />
      <div className="flex @max-[74rem]:hidden">{mode}{blockGroup}</div>
      <Group label="Alarms" className="w-[clamp(10rem,20cqw,14rem)]"
        value={alarms.length && top
          ? <><PriorityBadge priority={top} size={18} />
            {alarms.length} active</>
          : 'None'}
        sub={alarms[0]?.text ?? 'Nothing needs attention'} />
      <div className="flex min-w-0 flex-1 @max-[52rem]:hidden">
        {deviceGroup}
      </div>
      <div className="hidden flex-1 @max-[52rem]:block" />
      <div className="flex items-center gap-3 pl-3">
        <Popover.Root>
          <Popover.Trigger className={cn(
            'hidden h-8 cursor-pointer items-center gap-1 rounded border',
            'border-line px-2 text-sm text-mute hover:text-ink',
            '@max-[74rem]:inline-flex')}>
            Details <ChevronDown size="0.875rem" aria-hidden />
          </Popover.Trigger>
          <Popover.Portal>
            <Popover.Content align="end" sideOffset={6} className={cn(
              'z-50 flex flex-col gap-3 rounded-md border border-line-strong',
              'bg-card py-3 pr-4 shadow-sm *:border-l-0')}>
              {mode}
              {blockGroup}
              {deviceGroup}
            </Popover.Content>
          </Popover.Portal>
        </Popover.Root>
        <Tip text={theme === 'dark' ? 'Light theme' : 'Dark theme'}>
          <button type="button" onClick={toggleTheme}
            aria-label={theme === 'dark' ? 'Light theme' : 'Dark theme'}
            className="inline-flex size-8 cursor-pointer items-center justify-center rounded border border-line text-mute hover:text-ink">
            {theme === 'dark' ? <Sun size="1rem" aria-hidden />
              : <Moon size="1rem" aria-hidden />}
          </button>
        </Tip>
        <button type="button" onClick={() => hmi.send('estop')}
          disabled={snapshot != null && !allowed('estop', snapshot.run_state)}
          aria-label="Stop the arm (Escape)" aria-keyshortcuts="Escape"
          className={cn(
            'inline-flex h-14 w-[9.375rem] cursor-pointer items-center',
            'justify-center gap-2 rounded bg-bad text-xl font-extrabold',
            'tracking-wider text-white hover:brightness-110',
            'disabled:cursor-not-allowed disabled:opacity-50',
          )}>
          <Square size="1.25rem" fill="currentColor" aria-hidden /> STOP
        </button>
      </div>
    </header>
  )
}
