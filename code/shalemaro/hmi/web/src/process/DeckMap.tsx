// The cell as one deck: a single grid of flat tiles in process order.
// Wide: pick area, gripper, inspect, then the trays stacked in one column
// on the right (good, bad, defect), and Home under all of them as a full
// width strip, the base the arm leaves from to reach any station. Narrow:
// pick area, gripper and inspect, then the trays in a row, then Home.
// Tiles move to their new place when the arrangement changes. Each tile
// draws its station from above; the active tile is framed, a tile with an
// alert turns amber. No lines, no moving token.
import * as Popover from '@radix-ui/react-popover'
import { motion } from 'framer-motion'
import { type ReactNode, useEffect, useRef, useState } from 'react'
import { DeviceChip } from '../components/ui'
import type { Hmi } from '../connection'
import { STEP_WORDS } from '../fsm'
import { cn } from '../lib/cn'
import { activeView, stationSteps, TRAY_ROLES } from '../lib/cycle'
import { fmt } from '../lib/format'
import type { Snapshot, Station } from '../types'
import {
  armStation, CameraSchematic, GripperSchematic, PickSchematic, ScoreBar,
  TravelBox, TraySchematic,
} from './schematics'
import { StepTrack } from './cards'
import { StationWindow } from './StationWindow'
import { deviation, skillWord, stateWord } from './words'

const GRASP_TRIES = 3
/** Steps in which the inspect camera has the brick in view. */
const SEEN = ['identify', 'inspect', 'decide', 'ask']
/** Steps in which the chosen tray says it is next or being placed. */
const SORTING = ['decide', 'ask', 'place']
const TRAY_ORDER: Record<string, number> = {
  good_tray: 0,
  bad_tray: 1,
  defect_tray: 2,
}
/** A deck at least this much wider than high puts the trays in a column
 * on the right of the process row. */
const WIDE_ASPECT = 1.45
/** Wide columns, in shares: pick area, gripper, inspect, trays. */
const WIDE_SHARES = [3, 2, 2, 2]
/** The wide Home strip, as a share of one tray row per tray. */
const WIDE_ARM_PER_TRAY = 0.32
const TILE_MOVE_S = 0.35
/** Middle row widths, in shares: the pick area is the widest station. */
const PICK_SHARE = 2
const GRIPPER_SHARE = 1
const INSPECT_SHARE = 1
/** Row heights, in shares: the stations, the trays, the Home strip. */
const ARM_ROW = 0.65
const MIDDLE_ROW = 1.25
const TRAY_ROW = 1

type Tone = 'active' | 'alert' | 'plain'

function gcd(a: number, b: number): number {
  return b ? gcd(b, a % b) : a
}

/** grid-template-areas for a wide deck: the process row with the trays
 * stacked on the right, Home under all of them. */
function wideLayout(middle: Station[], trays: Station[], arm?: Station) {
  const shares = middle.map((s) => (
    s.role === 'gripper' ? WIDE_SHARES[1] ?? 1
      : s.role === 'inspect' ? WIDE_SHARES[2] ?? 1 : WIDE_SHARES[0] ?? 1))
  const trayShare = trays.length ? WIDE_SHARES[3] ?? 1 : 0
  const cols = shares.reduce((a, b) => a + b, 0) + trayShare
  const cells = (name: string, n: number) => Array<string>(n).fill(name)
  const top = middle.flatMap((_, i) => cells(`m${i}`, shares[i] ?? 1))
  const rows = Math.max(1, trays.length)
  const areas = Array.from({ length: rows }, (_, r) =>
    [...top, ...cells(`t${r}`, trayShare)].join(' '))
  if (arm) areas.push(cells('arm', cols).join(' '))
  const heights = [`repeat(${rows}, minmax(0, 1fr))`,
    arm ? `minmax(0, ${rows * WIDE_ARM_PER_TRAY}fr)` : null]
  return { areas: areas.map((r) => `"${r}"`).join(' '), cols,
    rows: heights.filter(Boolean).join(' ') }
}

/** grid-template-areas for a narrow deck: every row spans the same
 * columns. */
function layout(middle: Station[], trays: Station[], arm?: Station) {
  const shares = middle.map((s) => (
    s.role === 'gripper' ? GRIPPER_SHARE
      : s.role === 'inspect' ? INSPECT_SHARE : PICK_SHARE))
  const width = shares.reduce((a, b) => a + b, 0)
  const per = trays.length || 1
  const cols = (width * per) / gcd(width, per)
  const row = (cells: [string, number][]) => cells
    .flatMap(([name, n]) => Array<string>(n).fill(name)).join(' ')
  const areas = [
    row(middle.map((_, i) => [`m${i}`, (shares[i] ?? 1) * (cols / width)])),
    trays.length ? row(trays.map((_, i) => [`t${i}`, cols / per])) : null,
    arm ? row([['arm', cols]]) : null,
  ].filter(Boolean).map((r) => `"${r}"`).join(' ')
  const rows = [MIDDLE_ROW, trays.length ? TRAY_ROW : null,
    arm ? ARM_ROW : null]
    .filter((r) => r != null).map((r) => `minmax(0, ${r}fr)`).join(' ')
  return { areas, cols, rows }
}

function Chip({ value, caption }: { value: ReactNode, caption: string }) {
  return (
    <span className={cn(
      'flex min-w-16 shrink-0 flex-col items-center justify-center',
      'rounded-[3px] border-[3px] border-accent px-2 py-1 compact:min-w-12',
    )}>
      <span className="text-big font-bold tabular-nums compact:text-xl">
        {value}
      </span>
      <span className="text-xs text-mute">{caption}</span>
    </span>
  )
}

function DeckTile({ station, title, tone, area, picture, lines, chip,
  selected, wide, extra }: {
  station: Station
  title: string
  tone: Tone
  area: string
  picture: ReactNode
  lines: ReactNode[]
  chip?: ReactNode
  selected: boolean
  /** Picture and state side by side, for the Home strip. */
  wide?: boolean
  /** More content after the state lines, in a wide tile. */
  extra?: ReactNode
}) {
  return (
    <Popover.Trigger asChild>
      <motion.button type="button" style={{ gridArea: area }}
        layout layoutId={`tile-${station.id}`}
        transition={{ layout: { duration: TILE_MOVE_S, ease: 'easeInOut' } }}
        aria-label={`${station.label}. Open its window`}
        className={cn(
          '@container relative min-h-0 min-w-0 cursor-pointer rounded-[3px]',
          'border',
          'border-line-strong bg-card text-left',
          tone === 'active' && 'bg-accent-tint ring-2 ring-accent ring-inset',
          tone === 'alert' && 'bg-warn-tint ring-2 ring-warn ring-inset',
          selected && tone === 'plain' && 'border-ink',
        )}>
        <span className="absolute top-2 left-3 text-xs font-semibold text-mute">
          {title}
        </span>
        <span className={cn('flex size-full min-h-0 items-center gap-4',
          'px-4 pt-7 pb-3 compact:gap-3 compact:px-3 compact:pt-6',
          'compact:pb-2')}>
          <span className={cn('flex size-full min-h-0 min-w-0',
            wide ? 'items-center gap-6' : 'flex-col items-center gap-1')}>
            <span className={cn('flex min-h-0 items-center justify-center',
              wide ? 'h-full' : 'w-full flex-1')}>
              {picture}
            </span>
            <span className={cn('flex min-w-0 flex-col text-sm text-mute',
              wide ? 'w-44 shrink-0 @max-[68rem]:w-auto'
                : 'items-center text-center compact:hidden')}>
              {lines.map((line, i) => (
                <span key={i} className={cn('max-w-full truncate',
                  wide && i > 0 && 'compact:hidden @max-[68rem]:hidden')}>
                  {line}
                </span>
              ))}
            </span>
            {extra}
          </span>
          {chip}
        </span>
      </motion.button>
    </Popover.Trigger>
  )
}

export function DeckMap({ snapshot, hmi, openId, setOpenId, onShowCamera,
  trayBricks }: {
  snapshot: Snapshot
  hmi: Hmi
  openId: string | null
  setOpenId: (id: string | null) => void
  onShowCamera: (camera: string) => void
  trayBricks: Record<string, (string | null)[]>
}) {
  const container = useRef<HTMLDivElement>(null)
  const [wide, setWide] = useState(true)
  useEffect(() => {
    const el = container.current
    if (!el) return undefined
    const observer = new ResizeObserver(([entry]) => {
      if (!entry) return
      const { width, height } = entry.contentRect
      setWide(height > 0 && width / height >= WIDE_ASPECT)
    })
    observer.observe(el)
    return () => observer.disconnect()
  }, [])
  const armAt = useRef<string | null>('home')
  armAt.current = armStation(snapshot) ?? armAt.current

  const stations = snapshot.stations.filter((s) => s.role !== 'operator')
  const of = (...roles: string[]) =>
    stations.filter((s) => roles.includes(s.role))
  const arm = of('home')[0]
  const middle = of('pick_area', 'input_tray', 'gripper', 'inspect')
  const trays = of(...TRAY_ROLES).sort((a, b) =>
    (TRAY_ORDER[a.role] ?? 1) - (TRAY_ORDER[b.role] ?? 1))
  const grid = wide ? wideLayout(middle, trays, arm)
    : layout(middle, trays, arm)
  const block = snapshot.block
  const live = snapshot.run_state !== 'idle'
  const step = snapshot.step

  const tone = (station: Station): Tone => {
    if (deviation(station, snapshot, stationSteps(snapshot, station.id))) {
      return 'alert'
    }
    const active = station.status === 'active' || station.status === 'held'
    return live && active ? 'active' : 'plain'
  }

  const tile = (station: Station, area: string): ReactNode => {
    const views = stationSteps(snapshot, station.id)
    const running = views.find((v) => v.status === 'active')
    const word = stateWord(station, snapshot, running)
    const issue = deviation(station, snapshot, views)
    const alert = issue ? <span className="text-warn">{issue.text}</span>
      : null
    const common = { station, area, tone: tone(station),
      selected: openId === station.id, title: station.label }
    switch (station.role) {
      case 'pick_area':
      case 'input_tray':
        return <DeckTile {...common}
          picture={<span className="aspect-square h-full max-w-full">
            <PickSchematic count={station.count}
              picking={step === 'pick'} brick={block?.brick} />
          </span>}
          lines={[alert ?? word]}
          chip={<Chip value={station.count} caption="left" />} />
      case 'gripper': {
        const holding = word === 'Holding' || word === 'Checking'
        const tries = block?.grasp_attempts ?? 0
        return <DeckTile {...common}
          picture={<span className="aspect-square h-full max-w-full">
            <GripperSchematic holding={holding}
              brick={block?.brick ?? null}
              active={common.tone === 'active'} />
          </span>}
          lines={[alert ?? (tries && word !== 'Empty'
            ? `Try ${tries} of ${GRASP_TRIES}, ${word.toLowerCase()}`
            : word)]}
          chip={live && block ? <Chip value={block.index}
            caption="block" /> : undefined} />
      }
      case 'inspect':
        return <DeckTile {...common}
          picture={<span className={cn('flex size-full min-h-0 max-w-72',
            'flex-col items-center justify-center gap-2')}>
            <span className="flex min-h-0 w-full flex-1 justify-center">
              <CameraSchematic looking={running != null}
                brick={SEEN.includes(step ?? '') ? block?.brick ?? null
                  : null} />
            </span>
            <ScoreBar block={block} />
          </span>}
          lines={[alert ?? word, block?.defect_type ?? '']} />
      default:
        return <DeckTile {...common}
          picture={<span className="aspect-square h-full max-w-full">
            <TraySchematic count={station.count} tag={station.tag}
              bricks={trayBricks[station.id] ?? []} />
          </span>}
          lines={[alert ?? (block?.target_station === station.id && live
            && SORTING.includes(step ?? '') ? word : 'Waiting')]}
          chip={<Chip value={station.count} caption="placed" />} />
    }
  }

  const armTile = (station: Station): ReactNode => {
    const view = activeView(snapshot)
    const away = snapshot.step != null
      && !['home', 'log'].includes(snapshot.step)
    const mode = snapshot.strategy_modes[view?.step ?? 'pick']
    return <DeckTile station={station} area="arm" title="Home and arm" wide
      tone={tone(station)} selected={openId === station.id}
      picture={<TravelBox snapshot={snapshot} last={armAt.current} />}
      extra={<StepTrack snapshot={snapshot} />}
      lines={[
        <span key="at" className="text-base font-semibold text-ink">
          {away ? 'Away' : 'Home'}
        </span>,
        view ? `${STEP_WORDS[view.step]}${skillWord(view)
          ? `, ${skillWord(view)}` : ''}` : 'No motion',
        <span key="dev" className="inline-flex items-center gap-1.5">
          {mode ? `Strategy ${mode.replace('_', ' ')}` : ''}
          <DeviceChip device={view?.device} />
          {view?.latency_ms != null && (
            <span className="tabular-nums">
              {fmt(view.latency_ms, 0, ' ms')}
            </span>
          )}
        </span>,
      ]} />
  }

  const placed: [Station, ReactNode][] = [
    ...(arm ? [[arm, armTile(arm)] as [Station, ReactNode]] : []),
    ...middle.map((s, i) => [s, tile(s, `m${i}`)] as [Station, ReactNode]),
    ...trays.map((s, i) => [s, tile(s, `t${i}`)] as [Station, ReactNode]),
  ]

  return (
    <div ref={container} className="deck min-h-0 min-w-0 [grid-area:deck]">
      <div className="grid size-full gap-2" style={{
      gridTemplateAreas: grid.areas,
      gridTemplateColumns: `repeat(${grid.cols}, minmax(0, 1fr))`,
      gridTemplateRows: grid.rows,
    }}>
      {placed.map(([station, node]) => (
        <Popover.Root key={station.id} open={openId === station.id}
          onOpenChange={(open) => setOpenId(open ? station.id : null)}>
          {node}
          <StationWindow station={station} snapshot={snapshot} hmi={hmi}
            boundary={container.current} onShowCamera={onShowCamera} />
        </Popover.Root>
      ))}
      </div>
    </div>
  )
}
