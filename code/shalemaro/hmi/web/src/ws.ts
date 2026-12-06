// The link to the HMI server: one WebSocket at /ws, reconnecting with
// backoff. Only the latest snapshot is kept. Messages (server.py):
//   in:  {type: "snapshot", data} ~10 Hz, {type: "metrics", data} 1 Hz,
//        {type: "ack", id, ok, why} once per command
//   out: {type: "command", id, name, args}
import type {
  Ack, Command, CommandMessage, Metrics, ServerMessage, Snapshot,
} from './types'

const BACKOFF_START_MS = 500
const BACKOFF_MAX_MS = 8000
const ACK_TIMEOUT_MS = 3000

export interface CommandResult extends Ack {
  name: Command
}

export interface LinkHandlers {
  snapshot: (snapshot: Snapshot) => void
  metrics: (metrics: Metrics) => void
  result: (result: CommandResult) => void
  link: (live: boolean) => void
}

export class Link {
  private socket: WebSocket | null = null
  private backoff = BACKOFF_START_MS
  private pending = new Map<string, (ack: Ack) => void>()
  private counter = 0

  constructor(private readonly on: LinkHandlers) {
    this.connect()
  }

  private connect(): void {
    const scheme = location.protocol === 'https:' ? 'wss' : 'ws'
    const ws = new WebSocket(`${scheme}://${location.host}/ws`)
    this.socket = ws
    ws.onopen = () => {
      this.backoff = BACKOFF_START_MS
      this.on.link(true)
    }
    ws.onmessage = (event) => {
      let message: ServerMessage
      try {
        message = JSON.parse(String(event.data)) as ServerMessage
      } catch {
        return // dropped; the next snapshot replaces it
      }
      if (message.type === 'snapshot') {
        this.on.snapshot(message.data)
        if (message.data.metrics) this.on.metrics(message.data.metrics)
      } else if (message.type === 'metrics') {
        this.on.metrics(message.data)
      } else {
        const ack = 'data' in message ? message.data : message
        this.pending.get(ack.id)?.(ack)
      }
    }
    ws.onclose = () => {
      this.socket = null
      this.on.link(false)
      setTimeout(() => this.connect(), this.backoff)
      this.backoff = Math.min(this.backoff * 2, BACKOFF_MAX_MS)
    }
  }

  send(name: Command, args: Record<string, unknown> = {}):
    Promise<CommandResult> {
    this.counter += 1
    const id = `c${Date.now().toString(36)}${this.counter}`
    const message: CommandMessage = { type: 'command', id, name, args }
    return new Promise((resolve) => {
      const finish = (ack: Ack) => {
        this.pending.delete(id)
        const result = { ...ack, name }
        this.on.result(result)
        resolve(result)
      }
      this.pending.set(id, finish)
      setTimeout(() => {
        if (this.pending.has(id)) {
          finish({ id, ok: false, why: 'No answer from the server' })
        }
      }, ACK_TIMEOUT_MS)
      if (this.socket?.readyState === WebSocket.OPEN) {
        this.socket.send(JSON.stringify(message))
      } else {
        finish({ id, ok: false, why: 'Not connected' })
      }
    })
  }
}
