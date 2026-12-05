import { Card, ProgressBar, StateLabel } from '../components/ui'
import type { Hmi } from '../connection'
import { elapsed, progress } from '../lib/cycle'
import { duration } from '../lib/format'
import {
  BlockCard, CycleSteps, EventsCard, QuestionCard, RunButtons,
} from '../process/cards'
import { StationMap } from '../process/StationMap'

export function ProcessView({ hmi, openId, setOpenId, onShowCamera }: {
  hmi: Hmi
  openId: string | null
  setOpenId: (id: string | null) => void
  onShowCamera: (camera: string) => void
}) {
  const snapshot = hmi.snapshot
  if (!snapshot) {
    return <p className="p-4 text-sm text-mute">Waiting for the server</p>
  }
  const { index, total } = progress(snapshot)
  const time = elapsed(snapshot)
  return (
    <div className="flex h-full flex-col gap-4">
      <QuestionCard snapshot={snapshot} send={hmi.send} />
      <Card className="min-h-[26rem] flex-1 pb-4 short:py-3">
        <header className="flex items-start justify-between gap-4">
          <div>
            <h2 className="text-base font-bold">Sorting</h2>
            <p className="text-sm text-mute">
              Elapsed {time == null || snapshot.run_state === 'idle' ? '-'
                : duration(time)}. Step {index} of
              {' '}{total}.
            </p>
          </div>
          <StateLabel state={snapshot.run_state} className="font-bold"
            reconnecting={hmi.link !== 'live'} />
        </header>
        <ProgressBar value={index / total}
          className="mt-2 mb-3 short:mt-1 short:mb-2" />
        <div className="min-h-0 flex-1">
          <StationMap snapshot={snapshot} hmi={hmi} openId={openId}
            setOpenId={setOpenId} onShowCamera={onShowCamera} />
        </div>
      </Card>
      <div className="grid h-[17rem] shrink-0 grid-cols-3 gap-4 short:h-[10rem]">
        <BlockCard snapshot={snapshot} />
        <CycleSteps snapshot={snapshot} />
        <EventsCard snapshot={snapshot} receivedMs={hmi.receivedMs} />
      </div>
      <div className="sticky bottom-0 z-20 -mx-4 -mb-4 bg-page px-4 py-2">
        <RunButtons snapshot={snapshot} hmi={hmi} />
      </div>
    </div>
  )
}
