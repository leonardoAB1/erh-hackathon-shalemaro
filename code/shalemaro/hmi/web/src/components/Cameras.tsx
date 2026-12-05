import * as Dialog from '@radix-ui/react-dialog'
import { Crosshair, Maximize2, Play, VideoOff, X } from 'lucide-react'
import { useEffect, useState } from 'react'
import type { Hmi } from '../connection'
import { cn } from '../lib/cn'
import { stationOf } from '../lib/cycle'
import { clock } from '../lib/format'
import { IconButton } from './ui'

export const CAMERAS: [string, string][] = [
  ['overhead', 'Overhead'],
  ['inspect', 'Inspect'],
  ['gripper', 'Gripper'],
]
const RETRY_MS = 4000
// MJPEG rarely fires "load"; a try with no error this long counts as live.
const ASSUME_LIVE_MS = 1500

function mockFrame(title: string): string {
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="640"
    height="480"><rect width="640" height="480" fill="#2b2b30"/>
    <rect x="250" y="180" width="80" height="50" fill="#c8352b" rx="4"/>
    <rect x="380" y="260" width="50" height="50" fill="#2f62c9" rx="4"/>
    <text x="24" y="460" fill="#aaa" font-family="sans-serif"
    font-size="22">Mock ${title}</text></svg>`
  return `data:image/svg+xml,${encodeURIComponent(svg)}`
}

type Status = 'connecting' | 'live' | 'error' | 'retry'

function Stream({ cam, title, mock, now, fit = 'cover' }: {
  /** Cover fills the card; contain shows the whole frame, when enlarged. */
  fit?: 'cover' | 'contain'
  cam: string
  title: string
  mock: boolean
  now: number
}) {
  const [status, setStatus] = useState<Status>('connecting')
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    if (status === 'error') {
      const t = setTimeout(() => {
        setAttempt((n) => n + 1)
        setStatus('retry')
      }, RETRY_MS)
      return () => clearTimeout(t)
    }
    if (status === 'retry' || status === 'connecting') {
      const t = setTimeout(() => setStatus((s) =>
        (s === 'error' ? s : 'live')), ASSUME_LIVE_MS)
      return () => clearTimeout(t)
    }
    return undefined
  }, [status])
  // The mock leaves the gripper without frames on purpose.
  const src = mock && cam !== 'gripper' ? mockFrame(title)
    : `/stream/${cam}?a=${attempt}`
  const broken = status === 'error' || status === 'retry'
  return (
    <div className="relative min-h-0 flex-1 bg-video">
      <img src={src} alt={`${title} camera`}
        onLoad={() => setStatus('live')}
        onError={() => setStatus('error')}
        className={cn('size-full',
          fit === 'cover' ? 'object-cover' : 'object-contain',
          broken && 'invisible')} />
      <span className="absolute top-1.5 left-2 font-mono text-xs text-white">
        {clock(new Date(now))}
      </span>
      {broken && (
        <div role="status" className="absolute inset-0 flex flex-col items-center justify-center gap-1 text-sm text-white/80">
          <VideoOff size={24} aria-hidden />
          No signal
        </div>
      )}
    </div>
  )
}

function fps(hmi: Hmi, cam: string): string | null {
  const device = hmi.snapshot?.devices.find((d) =>
    d.name.toLowerCase().includes(cam))
  const match = device?.text.match(/([\d.]+)\s*fps/i)
  return match ? `${match[1]} fps` : null
}

export function Cameras({ hmi, focus, setFocus }: {
  hmi: Hmi
  focus: string | null
  setFocus: (camera: string | null) => void
}) {
  const snapshot = hmi.snapshot
  const asked = snapshot?.question?.camera
  const auto = snapshot
    ? stationOf(snapshot, snapshot.step)?.camera ?? 'overhead' : null
  const active = asked ?? focus ?? auto
  const [big, setBig] = useState<string | null>(null)
  return (
    <aside aria-label="Cameras"
      className="flex w-[31%] max-w-[600px] min-w-0 shrink-0 flex-col gap-4 p-4 pl-0">
      {CAMERAS.map(([cam, title]) => {
        const rate = fps(hmi, cam)
        return (
          <section key={cam} className={cn(
            'flex min-h-0 flex-1 flex-col overflow-hidden rounded-md border',
            'border-line bg-card',
            cam === active && 'border-accent',
          )}>
            <header className={cn(
              'flex h-10 shrink-0 items-center gap-2 border-b border-line',
              'px-3',
              cam === active && 'border-b-2 border-b-accent bg-accent-tint',
            )}>
              <span className="text-sm font-bold">{title}</span>
              {rate && (
                <span className="inline-flex items-center gap-1 text-xs text-ok">
                  <Play size={10} fill="currentColor" aria-hidden /> {rate}
                </span>
              )}
              {cam === asked && (
                <span className="text-xs font-semibold text-accent">
                  Look here
                </span>
              )}
              <span className="flex-1" />
              <IconButton label={focus === cam ? 'Follow the step'
                : `Keep ${title} in focus`} icon={Crosshair}
                active={focus === cam}
                onClick={() => setFocus(focus === cam ? null : cam)} />
              <IconButton label={`Enlarge ${title}`} icon={Maximize2}
                onClick={() => setBig(cam)} />
            </header>
            <Stream cam={cam} title={title} mock={hmi.mock} now={hmi.now} />
          </section>
        )
      })}
      <Dialog.Root open={big != null}
        onOpenChange={(open) => !open && setBig(null)}>
        <Dialog.Portal>
          <Dialog.Overlay className="fixed inset-0 z-40 bg-black/60" />
          <Dialog.Content className="fixed inset-8 z-50 flex flex-col overflow-hidden rounded-md border border-line bg-card">
            <header className="flex h-10 items-center justify-between border-b border-line px-3">
              <Dialog.Title className="text-sm font-bold">
                {CAMERAS.find(([c]) => c === big)?.[1]}
              </Dialog.Title>
              <Dialog.Close aria-label="Close" className="cursor-pointer text-mute hover:text-ink">
                <X size={16} aria-hidden />
              </Dialog.Close>
            </header>
            {big && (
              <Stream cam={big} title={big} mock={hmi.mock} now={hmi.now}
                fit="contain" />
            )}
          </Dialog.Content>
        </Dialog.Portal>
      </Dialog.Root>
    </aside>
  )
}
