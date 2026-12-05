import type { Hmi } from '../connection'
import { cn } from '../lib/cn'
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
    <div className="process h-full">
      {/* The events go under the deck, or beside it in a wide panel. */}
      <div className={cn('grid h-full gap-x-2',
        'grid-cols-[minmax(0,1fr)] grid-rows-[auto_minmax(0,1fr)_auto]',
        "[grid-template-areas:'question''deck''events']",
        'side:grid-cols-[minmax(0,1fr)_clamp(16rem,24cqw,24rem)]',
        'side:grid-rows-[auto_minmax(0,1fr)]',
        "side:[grid-template-areas:'question_question''deck_events']")}>
        <div className="[grid-area:question] empty:hidden *:mb-2">
          <QuestionCard snapshot={snapshot} send={hmi.send} />
        </div>
        <DeckMap snapshot={snapshot} hmi={hmi} openId={openId}
          setOpenId={setOpenId} onShowCamera={onShowCamera}
          trayBricks={trayBricks} />
        <EventsCard snapshot={snapshot} receivedMs={hmi.receivedMs} />
      </div>
    </div>
  )
}
