import type { Hmi } from '../connection'
import { useTrayBricks } from '../lib/trays'
import { EventsCard, QuestionCard } from '../process/cards'
import { DeckMap } from '../process/DeckMap'

export function ProcessView({ hmi, openId, setOpenId, onShowCamera }: {
  hmi: Hmi
  openId: string | null
  setOpenId: (id: string | null) => void
  onShowCamera: (camera: string) => void
}) {
  const snapshot = hmi.snapshot
  const trayBricks = useTrayBricks(snapshot)
  if (!snapshot) {
    return <p className="p-4 text-sm text-mute">Waiting for the server</p>
  }
  return (
    <div className="flex h-full flex-col gap-2">
      <QuestionCard snapshot={snapshot} send={hmi.send} />
      <div className="min-h-0 flex-1">
        <DeckMap snapshot={snapshot} hmi={hmi} openId={openId}
          setOpenId={setOpenId} onShowCamera={onShowCamera}
          trayBricks={trayBricks} />
      </div>
      <EventsCard snapshot={snapshot} receivedMs={hmi.receivedMs} />
    </div>
  )
}
