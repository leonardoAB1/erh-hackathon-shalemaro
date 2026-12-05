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
import { brickColour, clock, fmt, toWall } from '../lib/format'
import type { Command, Snapshot, Verdict } from '../types'

const VERDICTS: Record<Verdict, { icon: typeof CircleCheck, word: string,
  colour: string }> = {
  good: { icon: CircleCheck, word: 'Good', colour: 'text-ok' },
  bad: { icon: CircleX, word: 'Bad', colour: 'text-bad' },
  unsure: { icon: CircleHelp, word: 'Unsure', colour: 'text-warn' },
}
const SCORE_SCALE = 1
const EVENTS_SHOWN = 6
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
      <CircleHelp size={28} className="shrink-0 text-accent" aria-hidden />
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

export function BlockCard({ snapshot }: { snapshot: Snapshot }) {
  const block = snapshot.block
  const score = block?.score
  const threshold = block?.threshold
  const scale = Math.max(SCORE_SCALE, score ?? 0, threshold ?? 0)
  const verdict = block?.verdict ? VERDICTS[block.verdict] : null
  const Icon = verdict?.icon
  return (
    <Card title={block ? `Block ${block.index}` : 'Block'}
      className="short:p-3">
      <div className="flex items-center gap-2">
        <span className="h-3.5 w-5 rounded-sm border border-black/20"
          style={{ background: brickColour(block?.brick) }} aria-hidden />
        <span className="truncate font-mono text-base font-semibold">
          {block?.brick ?? '-'}
        </span>
      </div>
      <div className="mt-3 flex items-center gap-2 text-sm short:mt-2">
        <span className="text-mute">Score</span>
        <div className="relative h-2 flex-1 rounded bg-line" role="meter"
          aria-label={`Score ${fmt(score, 2)} of limit ${fmt(threshold, 2)}`}
          aria-valuemin={0} aria-valuemax={scale}
          aria-valuenow={score ?? undefined}>
          {score != null && (
            <div className="h-full rounded bg-draw-fill transition-[width]"
              style={{ width: `${(score / scale) * 100}%` }} />
          )}
          {threshold != null && (
            <div className="absolute -top-1 -bottom-1 w-0.5 bg-accent"
              style={{ left: `${(threshold / scale) * 100}%` }} />
          )}
        </div>
        <span className="font-mono tabular-nums">
          {fmt(score, 2)} / {fmt(threshold, 2)}
        </span>
      </div>
      <div className={cn('mt-3 flex items-center gap-2 text-xl font-bold',
        verdict?.colour ?? 'text-mute')}>
        {Icon && <Icon size={22} aria-hidden />}
        {verdict?.word ?? 'No verdict yet'}
        {block?.defect_type && (
          <span className="font-mono text-sm font-normal text-ink">
            {block.defect_type}
          </span>
        )}
      </div>
    </Card>
  )
}

export function CycleSteps({ snapshot }: { snapshot: Snapshot }) {
  const rows = cycleRows(snapshot)
  return (
    <Card title="Cycle steps" className="overflow-hidden short:p-3">
      <ol className="steps-list -mx-2 grid min-h-0 grid-flow-col">
        {rows.map(({ step, status, view }) => {
          const active = status === 'active' || status === 'held'
          return (
            <li key={step} className={cn(
              'flex shrink-0 items-center gap-2 rounded px-2 text-sm',
              active && 'bg-accent-tint font-bold',
              status === 'upcoming' && 'text-mute',
            )}>
              {status === 'done' && (
                <Check size={14} className="text-ok" aria-label="Done" />
              )}
              {active && (
                <Play size={14} fill="currentColor" className="text-accent"
                  aria-label="Running" />
              )}
              {!active && status !== 'done' && (
                <Circle size={14} aria-label="Next" />
              )}
              <span className="flex-1 truncate">{STEP_WORDS[step]}</span>
              {view?.note && (
                <span className="truncate text-xs text-warn">
                  {view.note}
                </span>
              )}
              {view?.latency_ms != null && (
                <span className="text-xs text-mute tabular-nums">
                  {fmt(view.latency_ms, view.latency_ms < 10 ? 1 : 0, ' ms')}
                </span>
              )}
              <DeviceChip device={view?.device} />
            </li>
          )
        })}
      </ol>
    </Card>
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
    <Card title="Last events" className="overflow-hidden short:p-3" action={
      <button type="button" onClick={() => setAll(!all)}
        aria-pressed={all}
        className="inline-flex cursor-pointer items-center gap-1 text-xs text-mute hover:text-ink">
        {all ? 'Fewer' : 'All'}
        <ChevronDown size={12} aria-hidden
          className={cn(all && 'rotate-180')} />
      </button>
    }>
      <ol className="flex min-h-0 flex-col gap-1 overflow-hidden">
        {events.map((e, i) => {
          const warn = e.kind === 'fallback' || e.kind === 'step_failed'
          return (
            <li key={`${e.time}-${i}`} className={cn(
              'flex items-center gap-2 text-sm short:nth-[n+5]:hidden',
              warn && 'text-warn',
            )}>
              <span className="font-mono text-xs text-mute">
                {clock(toWall(e.time, snapshot, receivedMs))}
              </span>
              {e.kind === 'fallback' && <Shuffle size={14} aria-hidden />}
              {e.kind === 'step_failed'
                && <TriangleAlert size={14} aria-hidden />}
              <span className="truncate">{e.text}</span>
            </li>
          )
        })}
      </ol>
    </Card>
  )
}

const RIGHT: [Command, string][] = [
  ['resume', 'Resume'],
  ['start', 'Start auto'],
  ['step', 'One cycle'],
  ['stop', 'Stop cycle'],
  ['reset', 'Reset'],
]

/** Only the controls that apply now. */
export function RunButtons({ snapshot, hmi }: {
  snapshot: Snapshot
  hmi: Hmi
}) {
  const state = snapshot.run_state
  const result = hmi.lastResult
  return (
    <div className="flex h-8 shrink-0 items-center gap-2">
      {allowed('pause', state) && (
        <Button onClick={() => hmi.send('pause')}>Pause</Button>
      )}
      <span className="flex-1 truncate text-xs text-mute">
        {result && !result.ok ? `${result.name}: ${result.why}` : ''}
      </span>
      {RIGHT.filter(([c]) => allowed(c, state)).map(([command, word]) => (
        <Button key={command}
          variant={command === 'start' || command === 'resume'
            ? 'primary' : 'outline'}
          onClick={() => hmi.send(command)}>
          {word}
        </Button>
      ))}
    </div>
  )
}
