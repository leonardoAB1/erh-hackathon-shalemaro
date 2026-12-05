import type { Hmi } from '../connection'
import { allowed } from '../fsm'
import { progress } from '../lib/cycle'
import { fmt } from '../lib/format'
import { detectModel } from '../views/PerformanceView'
import { Button, DeviceChip, ProgressBar, StateLabel } from './ui'

/** A thin bar under the main area while a run exists. */
export function RunBar({ hmi, showProcess }: {
  hmi: Hmi
  showProcess: () => void
}) {
  const { snapshot, metrics } = hmi
  if (!snapshot || snapshot.run_state === 'idle') return null
  const { index, total } = progress(snapshot)
  const detect = detectModel(metrics)
  return (
    <footer className="flex h-11 shrink-0 short:hidden items-center gap-4 border-t border-line bg-card px-4 text-sm">
      <StateLabel state={snapshot.run_state} className="font-bold"
        reconnecting={hmi.link !== 'live'} />
      <span>Block {snapshot.cycle_index}</span>
      <ProgressBar value={index / total} className="w-40" />
      <span className="text-mute">Step {index} of {total}</span>
      <span className="flex flex-1 items-center justify-end gap-3 text-xs text-mute max-[1600px]:invisible">
        {detect && (
          <span className="inline-flex items-center gap-1">
            Detect {fmt(detect.last_ms, 0, ' ms')}
            <DeviceChip device={detect.device} />
          </span>
        )}
        <span>{fmt(metrics?.power_w, 1, ' W')}</span>
        <span>{fmt(metrics?.energy_per_block_j, 0, ' J/block')}</span>
      </span>
      <Button onClick={showProcess}>Show process</Button>
      {allowed('stop', snapshot.run_state) && (
        <Button onClick={() => hmi.send('stop')}>Stop cycle</Button>
      )}
    </footer>
  )
}
