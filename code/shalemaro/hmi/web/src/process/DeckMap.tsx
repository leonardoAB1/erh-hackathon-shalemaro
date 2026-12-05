// The cell as one deck: a single grid of flat tiles in process order.
// Wide: pick area, gripper, inspect, then the trays stacked in one column
// on the right (good, bad, defect), and Home under all of them as a full
// width strip, the base the arm leaves from to reach any station. Narrow:
// pick area, gripper and inspect, then the trays in a row, then Home.
// Tiles move to their new place when the arrangement changes. Each tile
// is a title, its station drawn from above filling the middle, and the
// state under it; the Home strip is as high as its content. The active
// tile is framed, a tile with an alert turns amber.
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
import { deviation, isHolding, skillWord, stateWord } from './words'

const GRASP_TRIES = 3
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
/** A short glide, no bounce, when the arrangement changes. */
const TILE_MOVE_S = 0.22
/** Middle row widths, in shares: the pick area is the widest station. */
const PICK_SHARE = 2
const GRIPPER_SHARE = 1
const INSPECT_SHARE = 1
/** Row heights, in shares: the stations and the trays. The Home strip
 * is as high as its content. */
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
    arm ? 'auto' : null]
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
  const rows = [MIDDLE_ROW, trays.length ? TRAY_ROW : null]
    .filter((r) => r != null).map((r) => `minmax(0, ${r}fr)`)
    .concat(arm ? ['auto'] : []).join(' ')
  return { areas, cols, rows }
}

function Chip({ value, caption }: { value: ReactNode, caption: string }) {
  return (
    <span className={cn(
      'flex min-w-16 shrink-0 flex-col items-center justify-center bg-card',
      'rounded-[3px] border-[3px] border-accent px-2 py-1 compact:min-w-12',
    )}>
      <span className="text-big font-bold tabular-nums compact:text-xl">
        {value}
      </span>
      <span className="text-xs text-mute">{caption}</span>
    </span>
  )
}

function TileFrame({ station, tone, area, selected, className, children }: {
  station: Station
  tone: Tone
  area: string
  selected: boolean
  className?: string
  children: ReactNode
}) {
  return (
    <Popover.Trigger asChild>
      <motion.button type="button" style={{ gridArea: area }}
        layout layoutId={`tile-${station.id}`}
        transition={{ layout: { duration: TILE_MOVE_S, ease: 'easeInOut' } }}
        aria-label={`${station.label}. Open its window`}
        className={cn(
          'relative min-h-0 min-w-0 cursor-pointer rounded-[3px] border',
          'border-line-strong bg-card px-3 pt-2 pb-2.5 text-left',
          tone === 'active' && 'bg-accent-tint ring-2 ring-accent ring-inset',
          tone === 'alert' && 'bg-warn-tint ring-2 ring-warn ring-inset',
          selected && tone === 'plain' && 'border-ink',
          className,
        )}>
        {children}
      </motion.button>
    </Popover.Trigger>
  )
}

function Title({ children }: { children: ReactNode }) {
  return (
    <span className="truncate text-xs font-semibold text-mute">
      {children}
    </span>
  )
}

/** A station tile: title, the drawing filling the middle, the state
 * under it. The chip sits in the drawing's top right corner, beside the
 * drawing when the tile is broad, or above it when the tile is
 * portrait. */
function DeckTile({ station, title, tone, area, picture, lines, chip,
  selected }: {
  station: Station
  title: string
  tone: Tone
  area: string
  picture: ReactNode
  lines: ReactNode[]
  chip?: ReactNode
  selected: boolean
}) {
  return (
    <TileFrame station={station} tone={tone} area={area} selected={selected}
      className="tile grid grid-rows-[auto_minmax(0,1fr)_auto] gap-1">
      <Title>{title}</Title>
      <span className={cn('relative flex min-h-0 min-w-0 gap-3',
        'portrait:flex-col-reverse')}>
        <span data-drawing-area
          className={cn('draw flex min-h-0 min-w-0 flex-1 items-center',
            'justify-center overflow-hidden')}>
          {picture}
        </span>
        {chip && (
          <span className={cn('absolute top-0 right-0',
            'broad:static broad:self-center',
            'portrait:static portrait:self-end')}>
            {chip}
          </span>
        )}
      </span>
      <span className={cn('flex min-w-0 flex-col items-center text-center',
        'text-sm text-mute compact:hidden')}>
        {lines.map((line, i) => (
          <span key={i} className={cn('max-w-full truncate empty:hidden',
            i === 0 && tone === 'active' && 'font-semibold text-ink')}>
            {line}
          </span>
        ))}
      </span>
    </TileFrame>
  )
}

/** The Home strip: as high as its content. The travel box, where the arm
 * is now, then the motion state and the step track. */
function ArmTile({ station, tone, selected, picture, lines, track }: {
  station: Station
  tone: Tone
  selected: boolean
  picture: ReactNode
  lines: ReactNode[]
  track: ReactNode
}) {
  return (
    <TileFrame station={station} tone={tone} area="arm" selected={selected}
      className="@container flex flex-col gap-1">
      <Title>Home and arm</Title>
      <span className="flex min-w-0 items-center gap-6 compact:gap-4">
        {picture}
        <span className={cn('flex w-52 min-w-0 shrink-0 flex-col text-sm',
          'text-mute @max-[68rem]:w-auto')}>
          {lines.map((line, i) => (
            <span key={i} className={cn('max-w-full truncate',
              i > 0 && 'compact:hidden @max-[68rem]:hidden')}>
              {line}
            </span>
          ))}
        </span>
        {track}
      </span>
    </TileFrame>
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
  const held = isHolding(snapshot)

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
          picture={<PickSchematic count={station.count}
            picking={step === 'pick'} brick={block?.brick} />}
          lines={[alert ?? word]}
          chip={<Chip value={station.count} caption="left" />} />
      case 'gripper': {
        const tries = block?.grasp_attempts ?? 0
        return <DeckTile {...common}
          picture={<GripperSchematic holding={held}
            brick={block?.brick ?? null}
            active={common.tone === 'active'} />}
          lines={[alert ?? (tries && word !== 'Empty'
            ? `Try ${tries} of ${GRASP_TRIES}, ${word.toLowerCase()}`
            : word)]}
          chip={live && block ? <Chip value={block.index}
            caption="block" /> : undefined} />
      }
      case 'inspect':
        // Camera and score as one group, as wide as the tile allows.
        return <DeckTile {...common}
          picture={<span className="inspect-group flex flex-col gap-2">
            <CameraSchematic looking={running != null} className="cam-wide"
              brick={held ? block?.brick ?? null : null} />
            <CameraSchematic looking={running != null} className="cam-tall"
              tall brick={held ? block?.brick ?? null : null} />
            <ScoreBar block={block} />
          </span>}
          lines={[alert ?? word, block?.defect_type ?? '']} />
      default:
        return <DeckTile {...common}
          picture={<TraySchematic count={station.count} tag={station.tag}
            bricks={trayBricks[station.id] ?? []} />}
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
    return <ArmTile station={station} tone={tone(station)}
      selected={openId === station.id}
      picture={<TravelBox snapshot={snapshot} last={armAt.current} />}
      track={<StepTrack snapshot={snapshot} />}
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
