// The link to the HMI server: one WebSocket at /ws, or the client-side mock
// with ?mock=1. Messages (see the server, PR #66):
//   in:  {type: "snapshot", data} at 10 Hz, {type: "metrics", data} at 1 Hz,
//        {type: "ack", id, ok, why} for each command
//   out: {type: "command", id, name, args}
import { useCallback, useEffect, useRef, useState } from 'react'
import { mockServer } from './mock.js'

const RECONNECT_MS = 2000
const ACK_TIMEOUT_MS = 3000
const STALE_MS = 2000

export const isMock = () =>
  new URLSearchParams(window.location.search).get('mock') === '1'

let nextId = 0
const newId = () => `c${Date.now().toString(36)}${(nextId += 1)}`

export function useHmi() {
  const [snapshot, setSnapshot] = useState(null)
  const [metrics, setMetrics] = useState(null)
  const [lastSeen, setLastSeen] = useState(0)
  const [clock, setClock] = useState(Date.now())
  const [lastAck, setLastAck] = useState(null)
  const socket = useRef(null)
  const pending = useRef(new Map())
  const mock = isMock()

  const onMessage = useCallback((message) => {
    if (message.type === 'snapshot') {
      setSnapshot(message.data)
      setLastSeen(Date.now())
      if (message.data?.metrics) setMetrics(message.data.metrics)
    } else if (message.type === 'metrics') {
      setMetrics(message.data)
    } else if (message.type === 'ack') {
      const ack = message.data ?? message
      const done = pending.current.get(ack.id)
      if (done) done(ack)
    }
  }, [])

  useEffect(() => {
    if (mock) return mockServer().subscribe(onMessage)
    let closed = false
    let retry = null
    const connect = () => {
      const scheme = window.location.protocol === 'https:' ? 'wss' : 'ws'
      const ws = new WebSocket(`${scheme}://${window.location.host}/ws`)
      socket.current = ws
      ws.onmessage = (e) => {
        try {
          onMessage(JSON.parse(e.data))
        } catch {
          // A malformed message is dropped; the next snapshot replaces it.
        }
      }
      ws.onclose = () => {
        socket.current = null
        if (!closed) retry = setTimeout(connect, RECONNECT_MS)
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
    const timer = setInterval(() => setClock(Date.now()), STALE_MS / 4)
    return () => clearInterval(timer)
  }, [])

  const send = useCallback((name, args = {}) => {
    const id = newId()
    const message = { type: 'command', id, name, args }
    return new Promise((resolve) => {
      const finish = (ack) => {
        pending.current.delete(id)
        const result = { ...ack, name }
        setLastAck(result)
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
        finish({ id, ok: false, why: 'Not connected to the server' })
      }
    })
  }, [mock])

  const connected = lastSeen > 0 && clock - lastSeen < STALE_MS
  return { snapshot, metrics, connected, send, lastAck, mock }
}
