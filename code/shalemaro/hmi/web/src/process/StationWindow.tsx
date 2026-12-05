import * as Popover from '@radix-ui/react-popover'
import { Video, X } from 'lucide-react'
import { useState } from 'react'
import { Button } from '../components/ui'
import type { Hmi } from '../connection'
import { allowed, STEP_WORDS, WHY_NOT } from '../fsm'
import { cn } from '../lib/cn'
import { motionStepFor, stationSteps } from '../lib/cycle'
import { clock, fmt, toWall } from '../lib/format'
import type { Snapshot, Station, StationRole, StrategyMode } from '../types'

const ATTEMPTS_SHOWN = 4
const RAD_TO_DEG = 180 / Math.PI
const MODES: [StrategyMode, string][] = [
  ['auto', 'Auto'],
  ['learned_only', 'Learned'],
  ['classical_only', 'Classical'],
]
const BIND_ROLES: [StationRole, string][] = [
  ['good_tray', 'Good tray'],
  ['bad_tray', 'Bad tray'],
  ['defect_tray', 'Defect tray'],
]
const ATTEMPT_KINDS = ['step_done', 'step_failed', 'fallback']

function Row({ label, children }: {
  label: string
  children: React.ReactNode
}) {
  return (
    <div className="flex items-start justify-between gap-3 text-sm">
      <span className="text-mute">{label}</span>
      <span className="text-right">{children}</span>
    </div>
  )
}

function Segmented<T extends string>({ value, options, disabled,
  onChange, label }: {
  value: T
  options: [T, string][]
  disabled?: boolean
  onChange: (value: T) => void
  label: string
}) {
  return (
    <div role="radiogroup" aria-label={label} className="inline-flex">
      {options.map(([option, word], i) => (
        <button key={option} type="button" role="radio"
          aria-checked={value === option} disabled={disabled}
          onClick={() => onChange(option)}
          className={cn(
            'h-8 border border-line-strong px-2.5 text-sm font-medium',
            '-ml-px cursor-pointer disabled:cursor-not-allowed',
            'disabled:opacity-45',
            i === 0 && 'ml-0 rounded-l',
            i === options.length - 1 && 'rounded-r',
            value === option
              && 'relative border-accent bg-accent text-accent-ink',
          )}>
          {word}
        </button>
      ))}
    </div>
  )
}

export { Segmented }

export function StationWindow({ station, snapshot, hmi, onShowCamera,
  boundary }: {
  station: Station
  snapshot: Snapshot
  hmi: Hmi
  onShowCamera: (camera: string) => void
  boundary: HTMLElement | null
}) {
  const { send, receivedMs } = hmi
  const motion = motionStepFor(station)
  const [role, setRole] = useState<StationRole>(
    BIND_ROLES.some(([r]) => r === station.role) ? station.role
      : 'good_tray',
  )
  const steps = new Set(stationSteps(snapshot, station.id)
    .map((v) => v.step))
  if (motion) steps.add(motion)
  const attempts = snapshot.events
    .filter((e) => e.step && steps.has(e.step)
      && ATTEMPT_KINDS.includes(e.kind))
    .slice(-ATTEMPTS_SHOWN).reverse()
  const canBind = allowed('bind_tag', snapshot.run_state)
  const canStrategy = allowed('set_strategy', snapshot.run_state)
  const pose = station.pose

  return (
    <Popover.Portal>
      <Popover.Content side="right" align="start" sideOffset={8}
        collisionBoundary={boundary} collisionPadding={8}
        className={cn(
          'z-40 flex w-72 flex-col gap-3 rounded-md border border-line',
          'bg-card p-4 text-ink shadow-none',
        )}>
        <header className="flex items-center justify-between">
          <h3 className="text-base font-bold">{station.label}</h3>
          <Popover.Close aria-label="Close"
            className="cursor-pointer rounded p-1 text-mute hover:text-ink">
            <X size="1rem" aria-hidden />
          </Popover.Close>
        </header>

        <Row label="Pose">
          {pose
            ? `x ${fmt(pose.x, 3)} y ${fmt(pose.y, 3)} m, `
              + `yaw ${fmt(pose.yaw * RAD_TO_DEG, 0)}°`
            : 'Not located'}
        </Row>
        <Row label="Found by">{station.locator}</Row>

        {station.tag != null && (
          <div className="flex flex-col gap-1.5">
            <Row label="Tag">{station.tag}</Row>
            <div className="flex items-center gap-2">
              <select value={role} disabled={!canBind}
                aria-label={`Role for tag ${station.tag}`}
                onChange={(e) => setRole(e.target.value as StationRole)}
                className={cn('h-8 flex-1 rounded border border-line-strong',
                  'bg-card px-2 text-sm disabled:opacity-45')}>
                {BIND_ROLES.map(([r, word]) => (
                  <option key={r} value={r}>{word}</option>
                ))}
              </select>
              <Button disabled={!canBind}
                onClick={() => send('bind_tag', {
                  tag: station.tag, role,
                  defect_type: role === 'defect_tray'
                    ? station.defect_type : null,
                })}>
                Bind
              </Button>
            </div>
            {!canBind && (
              <span className="text-xs text-mute">{WHY_NOT.bind_tag}</span>
            )}
          </div>
        )}

        {motion && (
          <div className="flex flex-col gap-1.5">
            <span className="text-sm text-mute">
              {STEP_WORDS[motion]} strategy
            </span>
            <Segmented label={`${STEP_WORDS[motion]} strategy`}
              value={snapshot.strategy_modes[motion] ?? 'auto'}
              options={MODES} disabled={!canStrategy}
              onChange={(mode) => send('set_strategy',
                { step: motion, mode })} />
            {!canStrategy && (
              <span className="text-xs text-mute">
                {WHY_NOT.set_strategy}
              </span>
            )}
          </div>
        )}

        <div className="flex flex-col gap-1">
          <span className="text-sm text-mute">Last attempts</span>
          {attempts.length === 0 && (
            <span className="text-sm text-mute">None yet</span>
          )}
          {attempts.map((e, i) => (
            <span key={`${e.time}-${i}`} className={cn(
              'flex gap-2 text-xs',
              e.kind !== 'step_done' && 'text-warn',
            )}>
              <span className="font-mono text-mute">
                {clock(toWall(e.time, snapshot, receivedMs))}
              </span>
              <span className="truncate">{e.text}</span>
            </span>
          ))}
        </div>

        <Button onClick={() => onShowCamera(station.camera)}>
          <Video size="1rem" aria-hidden /> Show camera
        </Button>
      </Popover.Content>
    </Popover.Portal>
  )
}
