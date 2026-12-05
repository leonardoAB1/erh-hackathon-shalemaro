import {
  Check, ChevronDown, Circle, CircleCheck, CircleHelp, CircleX, Play,
  Shuffle, TriangleAlert,
} from 'lucide-react'
import { useState } from 'react'
import { Button, Card, DeviceChip } from '../components/ui'
import type { Hmi } from '../connection'
import { allowed, STEP_WORDS } from '../fsm'
import { cn } from '../lib/cn'
import { cycleRows } from '../lib/cycle'
import { clock, fmt, toWall } from '../lib/format'
import type { Snapshot, Verdict } from '../types'

const VERDICTS: Record<Verdict, { icon: typeof CircleCheck, word: string,
  colour: string }> = {
  good: { icon: CircleCheck, word: 'Good', colour: 'text-ok' },
  bad: { icon: CircleX, word: 'Bad', colour: 'text-bad' },
  unsure: { icon: CircleHelp, word: 'Unsure', colour: 'text-warn' },
}
const EVENTS_SHOWN = 12
const HIDDEN_EVENTS = ['step_started']

export function QuestionCard({ snapshot, send }: {
  snapshot: Snapshot
  send: Hmi['send']
}) {
  const question = snapshot.question
  if (!question) return null
  const can = allowed('answer', snapshot.run_state)
  const answers = [...question.answers].sort((a) => (a === 'bad' ? -1 : 1))
  return (
    <section role="alert" className={cn(
      'flex items-center gap-4 rounded-md border border-accent',
      'bg-accent-tint px-4 py-3',
    )}>
      <CircleHelp size="1.75rem" className="shrink-0 text-accent" aria-hidden />
      <div className="min-w-0 flex-1">
        <p className="truncate text-base font-bold">{question.text}</p>
        <p className="text-sm text-mute">
          Look at the {question.camera} camera
        </p>
      </div>
      {answers.map((answer) => (
        <Button key={answer} disabled={!can}
          variant={answer === 'good' ? 'primary' : 'outline'}
          onClick={() => send('answer', { answer })}>
          {VERDICTS[answer as Verdict]?.word ?? answer}
        </Button>
      ))}
    </section>
  )
}

/** Short step names for a narrow track. Words are never cut: the track
 * moves to these, then drops the marks, then keeps only the running
 * step's name. */
const SHORT_WORDS: Record<string, string> = {
  check_grasp: 'Grasp',
  identify: 'ID',
}

/** The cycle's steps as one row, for the arm strip: a mark and name per
 * step, then its time once it ran. Every step's time, device and full name
 * are in its tooltip. */
export function StepTrack({ snapshot }: { snapshot: Snapshot }) {
  const rows = cycleRows(snapshot)
  return (
    <div className="@container/track min-w-0 flex-1 self-center">
      <ol aria-label="Cycle steps" className={cn(
        'grid grid-flow-col justify-between gap-x-3 auto-cols-auto',
        '@max-[30rem]/track:auto-cols-[minmax(0,1fr)]',
        '@max-[30rem]/track:gap-x-1')}>
        {rows.map(({ step, status, view }) => {
          const active = status === 'active' || status === 'held'
          const time = view?.latency_ms != null
            ? fmt(view.latency_ms, view.latency_ms < 10 ? 1 : 0, ' ms') : ''
          const tip = [STEP_WORDS[step], time, view?.device]
            .filter(Boolean).join(', ')
          return (
            <li key={step} title={tip} className={cn(
              'flex min-w-0 flex-col gap-1 border-t-2 pt-2 text-base',
              'whitespace-nowrap',
              active && '@max-[30rem]/track:col-span-3',
              active ? 'border-accent' : status === 'done' ? 'border-draw'
                : 'border-line',
              status === 'upcoming' && 'text-mute',
            )}>
              <span className={cn('flex items-center gap-1',
                active && 'font-bold')}>
                <span className={cn('inline-flex shrink-0',
                  !active && '@max-[38rem]/track:hidden')}>
                  {status === 'done' && (
                    <Check size="1rem" className="text-ok"
                      aria-label="Done" />
                  )}
                  {active && (
                    <Play size="1rem" fill="currentColor"
                      className="text-accent" aria-label="Running" />
                  )}
                  {!active && status !== 'done' && (
                    <Circle size="1rem" aria-label="Next" />
                  )}
                </span>
                <span className={cn('leading-5 @max-[48rem]/track:hidden')}>
                  {STEP_WORDS[step]}
                </span>
                <span className={cn('hidden leading-5',
                  '@max-[48rem]/track:inline',
                  !active && '@max-[30rem]/track:hidden')}>
                  {SHORT_WORDS[step] ?? STEP_WORDS[step]}
                </span>
              </span>
              <span className={cn('flex h-5 items-center gap-1 text-sm',
                'text-mute tabular-nums compact:hidden',
                '@max-[30rem]/track:hidden')}>
                {time}
                <span className="@max-[60rem]/track:hidden">
                  <DeviceChip device={view?.device} />
                </span>
              </span>
              {view?.note && (
                <span className="truncate text-xs text-warn">{view.note}</span>
              )}
            </li>
          )
        })}
      </ol>
    </div>
  )
}

export function EventsCard({ snapshot, receivedMs }: {
  snapshot: Snapshot
  receivedMs: number
}) {
  const [all, setAll] = useState(false)
  const events = snapshot.events
    .filter((e) => all || !HIDDEN_EVENTS.includes(e.kind))
    .slice(-EVENTS_SHOWN).reverse()
  return (
    <Card title="Last events" className={cn('overflow-hidden rounded-[3px]',
      'border-line-strong px-3 pt-2 pb-3 [grid-area:events] mt-2 side:mt-0')} small action={
      <button type="button" onClick={() => setAll(!all)}
        aria-pressed={all}
        className="inline-flex cursor-pointer items-center gap-1 text-xs text-mute hover:text-ink">
        {all ? 'Fewer' : 'All'}
        <ChevronDown size="0.75rem" aria-hidden
          className={cn(all && 'rotate-180')} />
      </button>
    }>
      <ol className="events-list grid min-h-0 gap-x-6 overflow-hidden">
        {events.map((e, i) => {
          const warn = e.kind === 'fallback' || e.kind === 'step_failed'
          return (
            <li key={`${e.time}-${i}`} className={cn(
              'flex min-w-0 items-center gap-2 text-sm',
              'short:nth-[n+10]:hidden',
              warn && 'text-warn',
            )}>
              <span className="font-mono text-xs text-mute">
                {clock(toWall(e.time, snapshot, receivedMs))}
              </span>
              {e.kind === 'fallback' && <Shuffle size="0.875rem" aria-hidden />}
              {e.kind === 'step_failed'
                && <TriangleAlert size="0.875rem" aria-hidden />}
              <span className="truncate">{e.text}</span>
            </li>
          )
        })}
      </ol>
    </Card>
  )
}
