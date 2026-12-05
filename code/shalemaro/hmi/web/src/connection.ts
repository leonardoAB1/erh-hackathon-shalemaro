// The link to the HMI server: one WebSocket at /ws, reconnecting with
// backoff, or the client-side mock with ?mock=1. Messages (server.py):
//   in:  {type: "snapshot", data} ~10 Hz, {type: "metrics", data} 1 Hz,
//        {type: "ack", id, ok, why} once per command
//   out: {type: "command", id, name, args}
import { useCallback, useEffect, useRef, useState } from 'react'
import { mockServer } from './mock'
import type {
  Ack, Command, CommandMessage, Metrics, ServerMessage, Snapshot,
} from './types'

const BACKOFF_START_MS = 500
const BACKOFF_MAX_MS = 8000
const ACK_TIMEOUT_MS = 3000
const STALE_MS = 2000
const CLOCK_MS = 500

export type LinkState = 'connecting' | 'live' | 'reconnecting'

export interface CommandResult extends Ack {
  name: Command
}

export interface Hmi {
  snapshot: Snapshot | null
  metrics: Metrics | null
  /** Browser time (ms) when the snapshot arrived. */
  receivedMs: number
  now: number
  link: LinkState
  stale: boolean
  mock: boolean
  lastResult: CommandResult | null
  send: (name: Command, args?: Record<string, unknown>) =>
    Promise<CommandResult>
}

export const isMock = (): boolean =>
  new URLSearchParams(window.location.search).get('mock') === '1'

let counter = 0
const newId = (): string => `c${Date.now().toString(36)}${(counter += 1)}`

export function useHmi(): Hmi {
  const mock = isMock()
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null)
  const [metrics, setMetrics] = useState<Metrics | null>(null)
  const [receivedMs, setReceivedMs] = useState(0)
  const [now, setNow] = useState(Date.now())
  const [link, setLink] = useState<LinkState>('connecting')
  const [lastResult, setLastResult] = useState<CommandResult | null>(null)
  const socket = useRef<WebSocket | null>(null)
  const pending = useRef(new Map<string, (ack: Ack) => void>())

  const onMessage = useCallback((message: ServerMessage) => {
    if (message.type === 'snapshot') {
      setSnapshot(message.data)
      setReceivedMs(Date.now())
      setLink('live')
      if (message.data.metrics) setMetrics(message.data.metrics)
    } else if (message.type === 'metrics') {
      setMetrics(message.data)
    } else {
      const ack = 'data' in message ? message.data : message
      pending.current.get(ack.id)?.(ack)
    }
  }, [])

  useEffect(() => {
    if (mock) return mockServer().subscribe(onMessage)
    let closed = false
    let retry: ReturnType<typeof setTimeout> | undefined
    let backoff = BACKOFF_START_MS
    const connect = () => {
      const scheme = window.location.protocol === 'https:' ? 'wss' : 'ws'
      const ws = new WebSocket(`${scheme}://${window.location.host}/ws`)
      socket.current = ws
      ws.onopen = () => {
        backoff = BACKOFF_START_MS
      }
      ws.onmessage = (event) => {
        try {
          onMessage(JSON.parse(String(event.data)) as ServerMessage)
        } catch {
          // A malformed message is dropped; the next snapshot replaces it.
        }
      }
      ws.onclose = () => {
        socket.current = null
        if (closed) return
        setLink('reconnecting')
        retry = setTimeout(connect, backoff)
        backoff = Math.min(backoff * 2, BACKOFF_MAX_MS)
      }
    }
    connect()
    return () => {
      closed = true
      clearTimeout(retry)
      socket.current?.close()
    }
  }, [mock, onMessage])

  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), CLOCK_MS)
    return () => clearInterval(timer)
  }, [])

  const send = useCallback(
    (name: Command, args: Record<string, unknown> = {}) => {
      const id = newId()
      const message: CommandMessage = { type: 'command', id, name, args }
      return new Promise<CommandResult>((resolve) => {
        const finish = (ack: Ack) => {
          pending.current.delete(id)
          const result = { ...ack, name }
          setLastResult(result)
          resolve(result)
        }
        pending.current.set(id, finish)
        setTimeout(() => {
          if (pending.current.has(id)) {
            finish({ id, ok: false, why: 'No answer from the server' })
          }
        }, ACK_TIMEOUT_MS)
        if (mock) {
          mockServer().command(message)
        } else if (socket.current?.readyState === WebSocket.OPEN) {
          socket.current.send(JSON.stringify(message))
        } else {
          finish({ id, ok: false, why: 'Not connected' })
        }
      })
    },
    [mock],
  )

  const stale = receivedMs === 0 || now - receivedMs > STALE_MS
  return {
    snapshot, metrics, receivedMs, now, mock, lastResult, send,
    link: link === 'live' && stale ? 'reconnecting' : link,
    stale,
  }
}
