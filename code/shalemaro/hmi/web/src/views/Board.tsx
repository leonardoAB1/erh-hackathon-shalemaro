// Every station drawing in every state on one page, light and dark, so
// the drawings can be judged on their own. Open with ?board=1.
import type { ReactNode } from 'react'
import { cn } from '../lib/cn'
import type { BlockView, Verdict } from '../types'
import {
  ArmView, BrickIcon, CameraSchematic, GripperSchematic, PickSchematic,
  ScoreBar, type Spot, TraySchematic, VerdictMark,
} from '../process/schematics'

const SPOTS: Spot[] = [
  { id: 'pick_area', label: 'Pick area', role: 'pick_area', x: 0, y: 0 },
  { id: 'inspect', label: 'Inspect', role: 'inspect', x: -0.06, y: 0.24 },
  { id: 'good', label: 'Good tray', role: 'good_tray', x: 0.25, y: -0.15 },
  { id: 'bad', label: 'Bad tray', role: 'bad_tray', x: 0.25, y: 0.15 },
  { id: 'home', label: 'Home', role: 'home', x: -0.12, y: 0.14 },
]

function block(verdict: Verdict | null, score: number | null): BlockView {
  return { index: 7, brick: 'red_long', score, threshold: 0.5, verdict,
    defect_type: null, target_station: null, grasp_attempts: 1 }
}

function Cell({ label, children, wide }: {
  label: string
  children: ReactNode
  wide?: boolean
}) {
  return (
    <figure className={cn('flex flex-col gap-1 rounded-[3px] border',
      'border-line-strong bg-card p-2', wide ? 'w-72' : 'w-36')}>
      <div className={cn('flex items-center justify-center',
        wide ? 'h-36' : 'h-28')}>{children}</div>
      <figcaption className="text-xs text-mute">{label}</figcaption>
    </figure>
  )
}

function Row({ title, children }: { title: string, children: ReactNode }) {
  return (
    <section className="flex flex-col gap-2">
      <h2 className="text-sm font-semibold">{title}</h2>
      <div className="flex flex-wrap gap-2">{children}</div>
    </section>
  )
}

function Sheet() {
  return (
    <div className="flex flex-col gap-4 bg-page p-4 text-ink">
      <Row title="Brick (2x4 long, 2x2 short, grey until identified)">
        {['red_long', 'green_short', 'baby_blue_long', 'yellow_short',
          'pink_long', null].map((b) => (
          <Cell key={String(b)} label={b ?? 'unknown'}>
            <BrickIcon brick={b} className="h-12 w-auto" />
          </Cell>
        ))}
      </Row>
      <Row title="Pick area">
        <Cell label="empty"><PickSchematic count={0} picking={false} />
        </Cell>
        <Cell label="3 left"><PickSchematic count={3} picking={false} />
        </Cell>
        <Cell label="8 left, picking red_long">
          <PickSchematic count={8} picking brick="red_long" />
        </Cell>
        <Cell label="12 left"><PickSchematic count={12} picking={false} />
        </Cell>
      </Row>
      <Row title="Gripper (fixed finger, jaw on a pivot)">
        <Cell label="open"><GripperSchematic holding={false} brick={null} />
        </Cell>
        <Cell label="holding green_short">
          <GripperSchematic holding brick="green_short" />
        </Cell>
        <Cell label="holding red_long">
          <GripperSchematic holding brick="red_long" />
        </Cell>
        <Cell label="holding, active">
          <GripperSchematic holding brick="yellow_long" active />
        </Cell>
      </Row>
      <Row title="Inspect (RealSense, then the score)">
        <Cell label="idle"><CameraSchematic brick={null} looking={false} />
        </Cell>
        <Cell label="looking at red_long">
          <CameraSchematic brick="red_long" looking />
        </Cell>
        {([null, 'good', 'bad', 'unsure'] as (Verdict | null)[]).map((v) => (
          <Cell key={String(v)} wide label={`score, ${v ?? 'no verdict'}`}>
            <ScoreBar block={v ? block(v, v === 'good' ? 0.21
              : v === 'bad' ? 0.82 : 0.52) : block(null, null)} />
          </Cell>
        ))}
      </Row>
      <Row title="Trays (round plate, AprilTag on the rim)">
        <Cell label="tag 1, empty">
          <TraySchematic count={0} bricks={[]} tag={1} />
        </Cell>
        <Cell label="tag 2, 4 placed">
          <TraySchematic count={4} tag={2}
            bricks={['red_long', 'green_short', 'pink_long', 'yellow_short']} />
        </Cell>
        <Cell label="tag 1, 14 placed, 3 seen">
          <TraySchematic count={14} tag={1}
            bricks={['baby_blue_long', 'green_short', 'red_short']} />
        </Cell>
        <Cell label="tag 9, 30 placed">
          <TraySchematic count={30} tag={9} bricks={[]} />
        </Cell>
      </Row>
      <Row title="Home and arm (SO-101 from above)">
        {[['home', 'at Home'], ['pick_area', 'at the pick area'],
          ['inspect', 'at inspect'], ['good', 'at the good tray']]
          .map(([at, label]) => (
            <Cell key={at} wide label={label ?? ''}>
              <ArmView all={SPOTS} at={at ?? null} />
            </Cell>
          ))}
      </Row>
      <Row title="Verdict marks">
        {(['good', 'bad', 'unsure', null] as (Verdict | null)[]).map((v) => (
          <Cell key={String(v)} label={v ?? 'none'}>
            <VerdictMark verdict={v} />
          </Cell>
        ))}
      </Row>
    </div>
  )
}

export function Board() {
  document.documentElement.dataset.theme = 'light'
  document.body.style.overflow = 'auto'
  return (
    <div>
      <div className="grid grid-cols-1 2xl:grid-cols-2">
        <div data-theme="light"><Sheet /></div>
        <div data-theme="dark"><Sheet /></div>
      </div>
    </div>
  )
}
