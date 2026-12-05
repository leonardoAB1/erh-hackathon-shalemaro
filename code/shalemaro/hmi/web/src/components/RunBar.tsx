import type { Hmi } from '../connection'
import { allowed } from '../fsm'
import { progress } from '../lib/cycle'
import { fmt } from '../lib/format'
import type { Command } from '../types'
import { detectModel } from '../views/PerformanceView'
import { cn } from '../lib/cn'
import { Button, DeviceChip, ProgressBar, StateLabel } from './ui'

const RIGHT: [Command, string][] = [
  ['resume', 'Resume'],
  ['start', 'Start auto'],
  ['step', 'One cycle'],
  ['stop', 'Stop cycle'],
  ['reset', 'Reset'],
]

/** The one place for run controls, under the main area on every view.
 * Only the controls that apply now are shown. */
export function RunBar({ hmi, showProcess, onProcess }: {
  hmi: Hmi
  showProcess: () => void
  onProcess: boolean
}) {
  const { snapshot, metrics, lastResult } = hmi
  if (!snapshot) return null
  const state = snapshot.run_state
  const { index, total } = progress(snapshot)
  const detect = detectModel(metrics)
  return (
    <footer className={cn('@container flex h-12 min-w-0 items-center gap-3',
      'border-t border-line bg-card px-4 text-sm [grid-area:run]')}>
      {allowed('pause', state) && (
        <Button onClick={() => hmi.send('pause')}>Pause</Button>
      )}
      <StateLabel state={state} className="font-bold"
        reconnecting={hmi.link !== 'live'} />
      <span className="whitespace-nowrap">Block {snapshot.cycle_index}</span>
      <ProgressBar value={index / total}
        className="w-32 shrink-0 @max-[36rem]:hidden" />
      <span className="whitespace-nowrap text-mute @max-[30rem]:hidden">
        Step {index} of {total}
      </span>
      <span className="min-w-0 flex-1 truncate text-xs text-mute">
        {lastResult && !lastResult.ok
          ? `${lastResult.name}: ${lastResult.why}` : ''}
      </span>
      {detect && (
        <span className="inline-flex items-center gap-1 text-xs whitespace-nowrap text-mute @max-[60rem]:hidden">
          Detect {fmt(detect.last_ms, 0, ' ms')}
          <DeviceChip device={detect.device} />
          · {fmt(metrics?.power_w, 1, ' W')}
          · {fmt(metrics?.energy_per_block_j, 0, ' J/block')}
        </span>
      )}
      {!onProcess && (
        <Button variant="ghost" onClick={showProcess}>Show process</Button>
      )}
      {RIGHT.filter(([c]) => allowed(c, state)).map(([command, word]) => (
        <Button key={command}
          variant={command === 'start' || command === 'resume'
            ? 'primary' : 'outline'}
          onClick={() => hmi.send(command)}>
          {word}
        </Button>
      ))}
    </footer>
  )
}
