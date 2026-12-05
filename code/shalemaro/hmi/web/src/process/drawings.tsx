// Grey line drawings of the stations, 72x56. ISA-101 style, like a motor
// symbol: filled dark grey while the station's step runs, hollow when
// idle. No colour here; deviations show as badges on the tile.
import { cn } from '../lib/cn'
import type { StationRole } from '../types'

const W = 72
const H = 56

interface DrawProps {
  running: boolean
  holding?: boolean
}

const solid = (running: boolean) =>
  running ? 'fill-draw-fill' : 'fill-none'

function PickArea({ running }: DrawProps) {
  return (
    <>
      <rect x="10" y="4" width="52" height="48" rx="1"
        className="fill-none" strokeDasharray="5 3" />
      <rect x="18" y="14" width="14" height="9" rx="1"
        className={solid(running)} />
      <rect x="38" y="24" width="14" height="9" rx="1"
        className={solid(running)} />
      <rect x="22" y="36" width="9" height="9" rx="1"
        className={solid(running)} />
    </>
  )
}

function Tray({ running }: DrawProps) {
  return (
    <>
      <ellipse cx="36" cy="32" rx="30" ry="18" className={solid(running)}
        fillOpacity={running ? 0.35 : 0} />
      <ellipse cx="36" cy="32" rx="22" ry="12" className="fill-none" />
      <rect x="30" y="4" width="12" height="12" rx="1"
        className="fill-none" />
      <rect x="33" y="7" width="3" height="3" className="fill-draw" />
      <rect x="37" y="10" width="2" height="3" className="fill-draw" />
    </>
  )
}

function Gripper({ running, holding }: DrawProps) {
  return (
    <>
      <rect x="22" y="2" width="28" height="12" rx="2"
        className={solid(running)} />
      <path d="M26 14v10l-6 8v18M46 14v10l6 8v18"
        className="fill-none" strokeWidth={3} />
      {holding && (
        <rect x="27" y="34" width="18" height="12" rx="1"
          className="fill-draw-fill" />
      )}
    </>
  )
}

function Inspect({ running }: DrawProps) {
  return (
    <>
      <rect x="4" y="8" width="26" height="18" rx="2"
        className={solid(running)} />
      <path d="M30 13l8-4v16l-8-4z" className="fill-none" />
      <path d="M38 17l18 18M38 17l8 24" className="fill-none"
        strokeDasharray="3 3" />
      <rect x="44" y="38" width="22" height="12" rx="1"
        className="fill-none" />
      <path d="M48 38v-3h4v3M58 38v-3h4v3" className="fill-none" />
    </>
  )
}

function Home({ running }: DrawProps) {
  return (
    <>
      <path d="M14 50h44" className="fill-none" strokeWidth={2} />
      <rect x="18" y="40" width="20" height="10" rx="1"
        className={solid(running)} />
      <path d="M28 40V22l22-8 6 14" className="fill-none"
        strokeWidth={3} strokeLinejoin="round" />
      <circle cx="28" cy="22" r="3" className="fill-card" />
      <circle cx="50" cy="14" r="3" className="fill-card" />
      <path d="M53 32l3-4 3 4" className="fill-none" />
    </>
  )
}

export function StationDrawing({ role, running, holding, className }: {
  role: StationRole
  running: boolean
  holding?: boolean
  className?: string
}) {
  const props = { running, holding }
  const body = {
    pick_area: <PickArea {...props} />,
    input_tray: <Tray {...props} />,
    good_tray: <Tray {...props} />,
    bad_tray: <Tray {...props} />,
    defect_tray: <Tray {...props} />,
    gripper: <Gripper {...props} />,
    inspect: <Inspect {...props} />,
    home: <Home {...props} />,
    operator: null,
  }[role]
  return (
    <svg viewBox={`0 0 ${W} ${H}`} aria-hidden
      className={cn('stroke-draw', className)} strokeWidth={1.75}
      strokeLinecap="round">
      {body}
    </svg>
  )
}
