import { Check } from 'lucide-react'
import { activeAlarms } from '../components/StatusBar'
import { Button, Card, PRIORITY_WORDS, PriorityBadge } from '../components/ui'
import type { Hmi } from '../connection'
import { cn } from '../lib/cn'
import { clock, toWall } from '../lib/format'

export function AlarmsView({ hmi }: { hmi: Hmi }) {
  const { snapshot, receivedMs, send } = hmi
  if (!snapshot) return null
  const alarms = [...activeAlarms(hmi)].sort((a, b) =>
    Number(a.priority) - Number(b.priority) || b.since - a.since)
  const title = alarms.length
    ? `${alarms.length} ${alarms.length === 1 ? 'thing needs'
      : 'things need'} attention`
    : 'Nothing needs attention'
  return (
    <Card title={title}>
      <div className="min-w-0 overflow-x-auto">
      <table className="w-full min-w-[36rem] text-left text-sm">
        <thead className="text-xs text-mute">
          <tr className="border-b border-line">
            {['Priority', 'Since', 'Source', 'Alarm', 'What to do', 'State',
              ''].map((h) => (
              <th key={h} className="py-2 pr-3 font-medium">{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {alarms.map((a) => (
            <tr key={a.id} className={cn('border-b border-line',
              !a.active && 'text-mute')}>
              <td className="py-2 pr-3">
                <span className="inline-flex items-center gap-2">
                  <PriorityBadge priority={a.priority} />
                  {PRIORITY_WORDS[a.priority]}
                </span>
              </td>
              <td className="py-2 pr-3 font-mono text-xs">
                {clock(toWall(a.since, snapshot, receivedMs))}
              </td>
              <td className="py-2 pr-3 text-mute">{a.id}</td>
              <td className="py-2 pr-3 font-semibold">{a.text}</td>
              <td className="py-2 pr-3">{a.action}</td>
              <td className="py-2 pr-3">
                {a.acked ? 'Seen' : 'New'}{a.active ? '' : ', solved'}
              </td>
              <td className="py-2 text-right">
                {a.acked ? <Check size="1rem" className="inline text-mute"
                  aria-label="Seen" /> : (
                  <Button onClick={() => send('ack', { alarm_id: a.id })}>
                    OK, seen
                  </Button>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      </div>
      <p className="mt-3 text-xs text-mute">
        An alarm stays in this list until it is solved and somebody has
        seen it.
      </p>
    </Card>
  )
}
