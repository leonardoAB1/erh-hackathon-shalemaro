import { AnimatePresence, motion } from 'framer-motion'
import type { Hmi } from '../connection'
import { cn } from '../lib/cn'
import type { Priority } from '../types'
import { Button, PriorityBadge } from './ui'

const TONE: Record<Priority, string> = {
  1: 'border-bad bg-bad-tint',
  2: 'border-warn bg-warn-tint',
  3: 'border-p3 bg-p3-tint',
}

/** The most urgent alarm nobody has seen yet. */
export function AlarmBanner({ hmi, showAlarms }: {
  hmi: Hmi
  showAlarms: () => void
}) {
  const alarm = (hmi.snapshot?.alarms ?? [])
    .filter((a) => !a.acked)
    .sort((a, b) => Number(a.priority) - Number(b.priority)
      || b.since - a.since)[0]
  return (
    <AnimatePresence initial={false}>
      {alarm && (
        <motion.div key={alarm.id} role="alert"
          initial={{ height: 0, opacity: 0 }}
          animate={{ height: 'auto', opacity: 1 }}
          exit={{ height: 0, opacity: 0 }}
          transition={{ duration: 0.2 }}
          className="shrink-0 overflow-hidden">
          <div className={cn('flex items-center gap-3 border-b border-l-8',
            'border-b-line px-4 py-2', TONE[alarm.priority])}>
            <PriorityBadge priority={alarm.priority} />
            <div className="min-w-0 flex-1">
              <p className="truncate text-sm font-bold">{alarm.text}</p>
              <p className="truncate text-sm text-mute">{alarm.action}</p>
            </div>
            <Button onClick={() => hmi.send('ack',
              { alarm_id: alarm.id })}>
              OK, seen
            </Button>
            <Button variant="ghost" onClick={showAlarms}>All alarms</Button>
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  )
}
