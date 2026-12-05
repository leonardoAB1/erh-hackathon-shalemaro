// The stations as one joined block group, in process order: pick area,
// gripper, inspect, the trays stacked as one column, home. Tiles share
// 1 px borders; progress shows in the tiles, with no connector lines.
import * as Popover from '@radix-ui/react-popover'
import { LayoutGroup } from 'framer-motion'
import { useMemo, useRef } from 'react'
import type { Hmi } from '../connection'
import { cn } from '../lib/cn'
import { TRAY_ROLES } from '../lib/cycle'
import type { Snapshot, Station } from '../types'
import { StationTile } from './StationTile'
import { StationWindow } from './StationWindow'

const TRAY_ORDER: Record<string, number> = {
  good_tray: 0,
  bad_tray: 1,
  defect_tray: 2,
}

function columns(stations: Station[]): Station[][] {
  const of = (...roles: string[]) =>
    stations.filter((s) => roles.includes(s.role))
  const trays = of(...TRAY_ROLES).sort((a, b) =>
    (TRAY_ORDER[a.role] ?? 2) - (TRAY_ORDER[b.role] ?? 2))
  return [of('pick_area', 'input_tray'), of('gripper'), of('inspect'),
    trays, of('home')].filter((col) => col.length)
}

export function StationMap({ snapshot, hmi, openId, setOpenId,
  onShowCamera }: {
  snapshot: Snapshot
  hmi: Hmi
  openId: string | null
  setOpenId: (id: string | null) => void
  onShowCamera: (camera: string) => void
}) {
  const container = useRef<HTMLDivElement>(null)
  const cols = useMemo(() => columns(snapshot.stations
    .filter((s) => s.role !== 'operator')), [snapshot.stations])
  const chosen = snapshot.block?.target_station

  return (
    <LayoutGroup>
      <div ref={container} className={cn(
        'grid h-full min-h-0 gap-px overflow-hidden rounded-md border',
        'border-line bg-line',
      )} style={{
        gridTemplateColumns: `repeat(${cols.length}, minmax(0, 1fr))`,
      }}>
        {cols.map((col, i) => (
          <div key={i} className="grid min-h-0 min-w-0 gap-px"
            style={{ gridTemplateRows: `repeat(${col.length},`
              + ' minmax(0, 1fr))' }}>
            {col.map((station) => (
              <Popover.Root key={station.id}
                open={openId === station.id}
                onOpenChange={(open) => setOpenId(open ? station.id : null)}>
                <StationTile station={station} snapshot={snapshot}
                  selected={openId === station.id}
                  chosen={station.id === chosen}
                  large={col.length === 1} />
                <StationWindow station={station} snapshot={snapshot}
                  hmi={hmi} boundary={container.current}
                  onShowCamera={onShowCamera} />
              </Popover.Root>
            ))}
          </div>
        ))}
      </div>
    </LayoutGroup>
  )
}
