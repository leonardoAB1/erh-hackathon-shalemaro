import * as Tooltip from '@radix-ui/react-tooltip'
import {
  Check, Circle, OctagonX, Pause, Play, Square, TriangleAlert, WifiOff,
  type LucideIcon,
} from 'lucide-react'
import type { ButtonHTMLAttributes, ReactNode } from 'react'
import { SCREEN_WORDS } from '../fsm'
import { cn } from '../lib/cn'
import type { Health, Priority, RunState } from '../types'

export function Card({ title, action, className, children }: {
  title?: ReactNode
  action?: ReactNode
  className?: string
  children: ReactNode
}) {
  return (
    <section className={cn(
      'flex min-h-0 flex-col rounded-md border border-line bg-card p-4',
      className,
    )}>
      {(title || action) && (
        <header className="mb-3 flex items-center justify-between gap-3 short:mb-2">
          <h2 className="text-base font-bold">{title}</h2>
          {action}
        </header>
      )}
      {children}
    </section>
  )
}

type Variant = 'primary' | 'outline' | 'ghost'

export function Button({ variant = 'outline', className, ...rest }:
  ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant }) {
  return (
    <button type="button" className={cn(
      'inline-flex h-8 cursor-pointer items-center justify-center gap-1.5',
      'rounded border px-3 text-sm font-medium whitespace-nowrap',
      'disabled:cursor-not-allowed disabled:opacity-45',
      variant === 'primary'
        && 'border-accent bg-accent text-accent-ink hover:brightness-110',
      variant === 'outline'
        && 'border-line-strong bg-card text-ink hover:border-accent',
      variant === 'ghost' && 'border-transparent text-mute hover:text-ink',
      className,
    )} {...rest} />
  )
}

export function IconButton({ label, icon: Icon, active, ...rest }:
  ButtonHTMLAttributes<HTMLButtonElement> & {
    label: string
    icon: LucideIcon
    active?: boolean
  }) {
  return (
    <Tip text={label}>
      <button type="button" aria-label={label} aria-pressed={active}
        className={cn(
          'inline-flex size-8 cursor-pointer items-center justify-center',
          'rounded border border-line text-mute hover:text-ink',
          active && 'border-accent bg-accent-tint text-accent',
        )} {...rest}>
        <Icon size={16} aria-hidden />
      </button>
    </Tip>
  )
}

export function Tip({ text, children }: {
  text: ReactNode
  children: ReactNode
}) {
  return (
    <Tooltip.Root delayDuration={300}>
      <Tooltip.Trigger asChild>{children}</Tooltip.Trigger>
      <Tooltip.Portal>
        <Tooltip.Content sideOffset={6} className={cn(
          'z-50 rounded border border-line bg-card px-2 py-1 text-xs',
          'text-ink',
        )}>
          {text}
        </Tooltip.Content>
      </Tooltip.Portal>
    </Tooltip.Root>
  )
}

export function DeviceChip({ device }: { device?: string | null }) {
  if (!device) return null
  return (
    <span className={cn(
      'rounded border border-line-strong px-1 font-mono text-xs',
      'leading-4 font-semibold text-ink',
    )}>
      {device}
    </span>
  )
}

/** Amber or red only, for deviations. */
export function Badge({ tone, children }: {
  tone: 'warn' | 'bad'
  children: ReactNode
}) {
  return (
    <span className={cn(
      'inline-flex items-center gap-1 rounded px-1.5 text-xs font-semibold',
      'leading-5 whitespace-nowrap',
      tone === 'warn' ? 'bg-warn-tint text-warn' : 'bg-bad-tint text-bad',
    )}>
      <TriangleAlert size={12} aria-hidden />
      {children}
    </span>
  )
}

interface StateLook {
  icon: LucideIcon
  colour: string
  filled?: boolean
}

export const STATE_LOOK: Record<RunState, StateLook> = {
  idle: { icon: Circle, colour: 'text-ok', filled: true },
  running: { icon: Play, colour: 'text-ok', filled: true },
  holding: { icon: Pause, colour: 'text-warn', filled: true },
  held: { icon: Pause, colour: 'text-warn', filled: true },
  stopping: { icon: Square, colour: 'text-mute', filled: true },
  stopped: { icon: Square, colour: 'text-mute', filled: true },
  aborted: { icon: OctagonX, colour: 'text-bad' },
  faulted: { icon: TriangleAlert, colour: 'text-bad' },
}

/** Run state as icon + word + colour, never colour alone. */
export function StateLabel({ state, reconnecting, className }: {
  state?: RunState | null
  reconnecting?: boolean
  className?: string
}) {
  if (reconnecting || !state) {
    return (
      <span className={cn('inline-flex items-center gap-1.5 text-mute',
        className)}>
        <WifiOff size={16} aria-hidden /> Reconnecting
      </span>
    )
  }
  const look = STATE_LOOK[state]
  const Icon = look.icon
  return (
    <span className={cn('inline-flex items-center gap-1.5', look.colour,
      className)}>
      <Icon size={16} aria-hidden fill={look.filled ? 'currentColor'
        : 'none'} />
      {SCREEN_WORDS[state]}
    </span>
  )
}

export const PRIORITY_WORDS: Record<Priority, string> = {
  1: 'Act now',
  2: 'Soon',
  3: 'Later',
}

/** ISA-18.2: 1 red diamond, 2 amber triangle, 3 yellow square. */
export function PriorityBadge({ priority, size = 22 }: {
  priority: Priority
  size?: number
}) {
  const shape = {
    1: <polygon points="12,1 23,12 12,23 1,12" className="fill-bad" />,
    2: <polygon points="12,2 23,22 1,22" className="fill-warn" />,
    3: <rect x="2" y="2" width="20" height="20" rx="2"
      className="fill-p3" />,
  }[priority]
  return (
    <svg viewBox="0 0 24 24" width={size} height={size} role="img"
      aria-label={`Priority ${priority}, ${PRIORITY_WORDS[priority]}`}
      className="shrink-0">
      {shape}
      <text x="12" y={priority === '2' ? 19 : 16.5} textAnchor="middle"
        className={cn('text-[11px] font-bold',
          priority === '3' ? 'fill-ink' : 'fill-white')}
        style={{ fill: priority === '3' ? '#1d1d22' : '#fff' }}>
        {priority}
      </text>
    </svg>
  )
}

const NE107: Record<Health, { letter: string, word: string,
  colour: string }> = {
  ok: { letter: '', word: 'OK', colour: 'bg-ok' },
  check: { letter: 'C', word: 'Function check', colour: 'bg-warn' },
  out_of_spec: { letter: 'S', word: 'Out of spec', colour: 'bg-p3' },
  maintenance: { letter: 'M', word: 'Maintenance', colour: 'bg-accent' },
  failure: { letter: 'F', word: 'Failure', colour: 'bg-bad' },
}

/** NAMUR NE 107 status symbol. */
export function Ne107({ health, name, text }: {
  health: Health
  name: string
  text: string
}) {
  const symbol = NE107[health] ?? NE107.failure
  return (
    <Tip text={`${name}: ${symbol.word}${text ? `, ${text}` : ''}`}>
      <span role="img" aria-label={`${name}: ${symbol.word}`}
        tabIndex={0}
        className={cn(
          'inline-flex size-4 items-center justify-center rounded-sm',
          'text-[11px] font-extrabold text-white',
          symbol.colour,
        )}>
        {symbol.letter || <Check size={11} strokeWidth={3.5} aria-hidden />}
      </span>
    </Tip>
  )
}

export function Sparkline({ values, className }: {
  values?: number[]
  className?: string
}) {
  const width = 120
  const height = 28
  if (!values || values.length < 2) {
    return <svg width={width} height={height} className={className}
      aria-hidden />
  }
  const max = Math.max(...values)
  const min = Math.min(...values)
  const span = max - min || 1
  const d = values.map((v, i) => {
    const x = (i / (values.length - 1)) * width
    const y = height - 2 - ((v - min) / span) * (height - 4)
    return `${i ? 'L' : 'M'}${x.toFixed(1)} ${y.toFixed(1)}`
  }).join('')
  return (
    <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`}
      className={className} aria-hidden>
      <path d={d} fill="none" className="stroke-accent" strokeWidth={1.5} />
    </svg>
  )
}

export function ProgressBar({ value, className }: {
  value: number
  className?: string
}) {
  return (
    <div className={cn('h-1 overflow-hidden rounded bg-line', className)}
      role="progressbar" aria-valuemin={0} aria-valuemax={100}
      aria-valuenow={Math.round(value * 100)}>
      <div className="h-full bg-accent transition-[width] duration-300"
        style={{ width: `${Math.min(1, Math.max(0, value)) * 100}%` }} />
    </div>
  )
}
