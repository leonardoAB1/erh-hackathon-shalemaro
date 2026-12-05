import { activeAlarms, age, PriorityShape } from './common.jsx'
import { Icon } from './icons.jsx'

export function AlarmsTab({ hmi }) {
  const { snapshot, send } = hmi
  const alarms = [...activeAlarms(snapshot)].sort(
    (a, b) => Number(a.priority) - Number(b.priority) || b.since - a.since,
  )
  if (!alarms.length) {
    return (
      <p className="empty"><Icon name="check" /> No alarms</p>
    )
  }
  return (
    <ul className="alarm-list" aria-label="Alarms">
      {alarms.map((alarm) => (
        <li key={alarm.id} className={`alarm prio-row-${alarm.priority}${
          alarm.acked ? ' acked' : ''}${alarm.active ? '' : ' cleared'}`}>
          <PriorityShape priority={alarm.priority} size="2.2rem" />
          <div className="alarm-body">
            <strong>{alarm.text}</strong>
            <span>{alarm.action}</span>
          </div>
          <span className="alarm-state">
            {alarm.active ? 'Active' : 'Cleared'}
            <small>{age(snapshot.time - alarm.since)} ago</small>
          </span>
          {alarm.acked ? (
            <span className="seen"><Icon name="check" /> Seen</span>
          ) : (
            <button type="button" className="button"
              onClick={() => send('ack', { alarm_id: alarm.id })}
              aria-label={`Mark seen: ${alarm.text}`}>
              <Icon name="check" /> OK, seen
            </button>
          )}
        </li>
      ))}
    </ul>
  )
}
