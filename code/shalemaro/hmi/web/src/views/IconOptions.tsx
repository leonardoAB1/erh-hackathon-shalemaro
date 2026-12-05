// Design options for every station drawing, side by side in their key
// states, light and dark, to choose from. A dev page: open with
// ?options=1. The picks are wired into the deck (schematics.tsx): brick
// B, pick area A with C's crosshair, gripper B, inspect C, tray A, arm C,
// verdict A. Option A elsewhere draws with the deck's current glyphs.
import { CircleCheck, CircleHelp, CircleX } from 'lucide-react'
import type { ReactNode } from 'react'
import { cn } from '../lib/cn'
import { brickColour } from '../lib/format'
import {
  ArmView, BrickGlyph, brickKind, CameraSchematic, GripperSchematic,
  PickSchematic, type Spot, TraySchematic, VerdictMark,
} from '../process/schematics'
import type { Verdict } from '../types'

const P = 8 // stud pitch

// ----------------------------------------------------------------- bricks

type BrickStyle = 'A' | 'B' | 'C' | 'D'

/** A brick in one of the option styles, centred on (x, y). */
function Brick({ style, x, y, brick, scale = 1, turn = 0, accent }: {
  style: BrickStyle
  x: number
  y: number
  brick: string | null
  scale?: number
  turn?: number
  accent?: boolean
}) {
  if (style === 'A') {
    return <BrickGlyph x={x} y={y} brick={brick} scale={scale} turn={turn}
      accent={accent} known={brick != null}
      kind={brick ? undefined : 'short'} />
  }
  const studs = brickKind(brick) === 'long' ? 4 : 2
  const w = studs * P
  const h = 2 * P
  const fill = brick ? brickColour(brick) : 'var(--brick-unknown)'
  const centres = Array.from({ length: studs * 2 }, (_, i) => ({
    cx: -w / 2 + P / 2 + (i % studs) * P,
    cy: -h / 2 + P / 2 + Math.floor(i / studs) * P,
  }))
  const ring = accent ? 'sx-accent' : undefined
  if (style === 'B') {
    // Flat, no outline; studs lit from the top left.
    return (
      <g transform={`translate(${x} ${y}) rotate(${turn}) scale(${scale})`}>
        <rect x={-w / 2} y={-h / 2} width={w} height={h} rx={1.2}
          fill={fill} className={ring} />
        {centres.map((c, i) => (
          <g key={i}>
            <circle cx={c.cx + 0.5} cy={c.cy + 0.6} r={2.6}
              fill="rgb(0 0 0 / 0.22)" />
            <circle cx={c.cx} cy={c.cy} r={2.6} fill={fill} />
            <circle cx={c.cx - 0.8} cy={c.cy - 0.8} r={1}
              fill="rgb(255 255 255 / 0.45)" />
          </g>
        ))}
      </g>
    )
  }
  if (style === 'C') {
    // Slightly tilted: top face, a darker front face, studs as cylinders.
    const face = 4
    const top = h * 0.75
    return (
      <g transform={`translate(${x} ${y}) rotate(${turn}) scale(${scale})`}>
        <rect x={-w / 2} y={-top / 2 + face / 2} width={w} height={top + face}
          rx={1} fill={fill} className={ring} />
        <rect x={-w / 2} y={top / 2 + face / 2 - face} width={w}
          height={face} fill="rgb(0 0 0 / 0.28)" />
        {centres.map((c, i) => {
          const cy = -top / 2 + face / 2 + (P * 0.75) / 2
            + Math.floor(i / studs) * P * 0.75
          return (
            <g key={i}>
              <rect x={c.cx - 2.6} y={cy - 1.6} width={5.2} height={1.6}
                fill="rgb(0 0 0 / 0.25)" />
              <ellipse cx={c.cx} cy={cy - 1.6} rx={2.6} ry={1.5} fill={fill}
                stroke="rgb(0 0 0 / 0.25)" strokeWidth={0.6} />
            </g>
          )
        })}
      </g>
    )
  }
  // D: outline in the brick colour over a soft body, studs as dots.
  return (
    <g transform={`translate(${x} ${y}) rotate(${turn}) scale(${scale})`}>
      <rect x={-w / 2} y={-h / 2} width={w} height={h} rx={2}
        fill="var(--soft)" stroke={fill} strokeWidth={2.5}
        className={ring} />
      {centres.map((c, i) => (
        <circle key={i} cx={c.cx} cy={c.cy} r={1.6} fill={fill} />
      ))}
    </g>
  )
}

function BrickCell({ style, brick }: { style: BrickStyle, brick: string | null }) {
  const long = brickKind(brick) === 'long'
  return (
    <svg viewBox={long ? '0 0 40 24' : '0 0 24 24'} className="schematic h-12">
      <Brick style={style} x={long ? 20 : 12} y={12} brick={brick} />
    </svg>
  )
}

// ------------------------------------------------------------- pick area

const SPOTS = [[30, 28, 8], [66, 34, -12], [44, 58, 6], [72, 70, 20],
  [28, 76, -6], [54, 82, 12]]

function PickB({ count, picking, brick }: {
  count: number
  picking: boolean
  brick: string | null
}) {
  // Four strips of tape, laid like the real cell, bricks drawn in outline.
  const shown = SPOTS.slice(0, count)
  return (
    <svg viewBox="0 0 100 100" className="schematic size-full">
      {[[4, 4, 92, 8], [4, 88, 92, 8], [4, 4, 8, 92], [88, 4, 8, 92]].map(
        ([x, y, w, h], i) => (
          <rect key={i} x={x} y={y} width={w} height={h} className="sx-tape"
            transform={`rotate(${i % 2 ? 0.8 : -0.6} 50 50)`} />
        ))}
      {shown.map(([x, y, t], i) => (
        <Brick key={i} style="D" x={x ?? 0} y={y ?? 0} turn={t}
          brick={picking && i === shown.length - 1 ? brick : null}
          accent={picking && i === shown.length - 1} scale={0.9} />
      ))}
    </svg>
  )
}

function PickC({ count, picking, brick }: {
  count: number
  picking: boolean
  brick: string | null
}) {
  // Thin tape, flat bricks, a crosshair on the one being picked.
  const shown = SPOTS.slice(0, count)
  const last = shown[shown.length - 1]
  return (
    <svg viewBox="0 0 100 100" className="schematic size-full">
      <path fillRule="evenodd" className="sx-tape"
        d="M6 6H94V94H6Z M11 11V89H89V11Z" />
      {shown.map(([x, y, t], i) => (
        <Brick key={i} style="B" x={x ?? 0} y={y ?? 0} turn={t}
          brick={picking && i === shown.length - 1 ? brick : null}
          scale={0.9} />
      ))}
      {picking && last && (
        <g className="sx-line sx-accent">
          <circle cx={last[0]} cy={last[1]} r={14} fill="none" />
          <path d={`M${(last[0] ?? 0) - 19} ${last[1]}h8 M${(last[0] ?? 0) + 11} `
            + `${last[1]}h8 M${last[0]} ${(last[1] ?? 0) - 19}v8 M${last[0]} `
            + `${(last[1] ?? 0) + 11}v8`} />
        </g>
      )}
    </svg>
  )
}

// --------------------------------------------------------------- gripper

function GripperB({ holding, brick }: {
  holding: boolean
  brick: string | null
}) {
  // Side view of the SO-101 gripper, as the inspect camera sees it: the
  // servo housing, a fixed finger hooking in at the tip and a curved jaw
  // swinging on its pivot.
  const angle = holding ? 0 : 26
  const fill = brick ? brickColour(brick) : 'var(--brick-unknown)'
  return (
    <svg viewBox="0 0 100 100" className="schematic size-full">
      <rect x={26} y={6} width={48} height={26} rx={4} className="sx-soft" />
      <circle cx={64} cy={19} r={6} className="sx-line" />
      <circle cx={64} cy={19} r={1.8} className="sx-full" />
      <path d="M30 32 L30 84 Q30 90 36 90 L42 90 L42 84 L38 84 L38 32 Z"
        className="sx-full" />
      {holding && (
        <g>
          <rect x={41} y={58} width={18} height={20} rx={1.5} fill={fill}
            className="brick" />
          <rect x={43} y={55} width={5} height={3} fill={fill}
            className="brick" />
          <rect x={52} y={55} width={5} height={3} fill={fill}
            className="brick" />
        </g>
      )}
      <g transform={`rotate(${angle} 64 30)`}>
        <path d="M60 30 Q70 40 66 62 Q62 84 56 90 L50 90 Q58 74 58 60 Q58 44 54 32 Z"
          className="sx-full" />
      </g>
      <circle cx={64} cy={30} r={3} className="sx-soft" />
    </svg>
  )
}

function GripperC({ holding, brick }: {
  holding: boolean
  brick: string | null
}) {
  // A pincer pictogram from above: round wrist, a straight fixed finger
  // and a curved jaw, drawn as thick rounded strokes.
  const angle = holding ? 0 : 22
  return (
    <svg viewBox="0 0 100 100" className="schematic size-full">
      <circle cx={50} cy={76} r={16} className="sx-soft" />
      <path d="M41 64 L41 18" className="claw" />
      {holding && <Brick style="B" x={50} y={36} turn={90} brick={brick}
        scale={0.7} />}
      <g transform={`rotate(${angle} 58 64)`}>
        <path d="M59 64 Q61 40 58 18" className="claw" />
      </g>
      <circle cx={58} cy={64} r={3.5} className="sx-full" />
    </svg>
  )
}

// ---------------------------------------------------------------- camera

function CameraB({ brick, looking }: { brick: string | null, looking: boolean }) {
  // The RealSense from the front: a long rounded bar, two lens rings, the
  // IR projector between them, a status light, on its clip.
  return (
    <svg viewBox="0 0 100 64" className="schematic size-full">
      <rect x={8} y={8} width={84} height={22} rx={11} className="sx-soft" />
      {[24, 76].map((cx) => (
        <g key={cx}>
          <circle cx={cx} cy={19} r={7} className="sx-line" />
          <circle cx={cx} cy={19} r={4} className="sx-full" />
        </g>
      ))}
      <rect x={43} y={15} width={14} height={8} rx={2} className="sx-full" />
      <circle cx={86} cy={13} r={1.6}
        fill={looking ? 'var(--accent)' : 'var(--draw)'} />
      <path d="M44 30 L44 36 L56 36 L56 30" className="sx-line" />
      {brick && <Brick style="B" x={50} y={52} brick={brick} scale={0.75} />}
    </svg>
  )
}

function CameraC({ brick, looking }: { brick: string | null, looking: boolean }) {
  // The camera bar from above with a soft view cone onto the brick.
  return (
    <svg viewBox="0 0 100 64" className="schematic size-full">
      <path d="M30 16 L14 58 L86 58 L70 16 Z"
        fill={looking ? 'var(--accent-tint)' : 'var(--soft)'}
        stroke={looking ? 'var(--accent)' : 'none'} strokeWidth={1} />
      <rect x={18} y={4} width={64} height={14} rx={7} className="sx-full" />
      {[34, 66].map((cx) => (
        <circle key={cx} cx={cx} cy={11} r={3.5} fill="var(--card)" />
      ))}
      {brick && <Brick style="B" x={50} y={44} brick={brick} scale={0.85} />}
    </svg>
  )
}

// ----------------------------------------------------------------- trays

const PLATE_BRICKS = ['red_long', 'green_short', 'pink_long', 'yellow_short',
  null, 'baby_blue_long', null, 'green_long', null]

function Tag({ x, y, id, size = 12 }: {
  x: number
  y: number
  id: number
  size?: number
}) {
  return (
    <g transform={`translate(${x} ${y})`}>
      <rect x={-size / 2} y={-size / 2} width={size} height={size}
        className="tag-outer" />
      <rect x={-size / 4} y={-size / 4} width={size / 2} height={size / 2}
        className="tag-inner" />
      <rect x={-size / 4} y={-size / 4} width={size / 4} height={size / 4}
        className="tag-outer" />
      <text x={size / 2 + 2} y={-size / 2 + 2} className="tag-label">{id}</text>
    </g>
  )
}

function PlateB({ count }: { count: number }) {
  // The plate in slight perspective, bricks lying on it, the tag on the
  // front rim.
  const n = Math.min(count, PLATE_BRICKS.length)
  return (
    <svg viewBox="0 0 100 80" className="schematic size-full">
      <ellipse cx={50} cy={44} rx={46} ry={28} className="sx-soft" />
      <ellipse cx={50} cy={42} rx={38} ry={21} className="sx-line" />
      {PLATE_BRICKS.slice(0, n).map((b, i) => (
        <Brick key={i} style="C" brick={b} scale={0.55}
          x={28 + (i % 3) * 22} y={32 + Math.floor(i / 3) * 10}
          turn={(i * 37) % 30 - 15} />
      ))}
      <Tag x={50} y={70} id={1} size={10} />
    </svg>
  )
}

function PlateC({ count }: { count: number }) {
  // Flat plate, bricks spiralling out from the centre like a heap, the
  // tag in a notch at the top of the rim.
  const n = Math.min(count, 24)
  const golden = Math.PI * (3 - Math.sqrt(5))
  return (
    <svg viewBox="0 0 100 100" className="schematic size-full">
      <circle cx={50} cy={50} r={46} className="sx-soft" />
      <circle cx={50} cy={50} r={38} className="sx-line" />
      {Array.from({ length: n }, (_, i) => {
        const r = 4.8 * Math.sqrt(i + 0.5)
        const a = i * golden
        return (
          <Brick key={i} style="B" scale={0.42}
            brick={PLATE_BRICKS[i % PLATE_BRICKS.length] ?? null}
            x={50 + r * Math.cos(a)} y={52 + r * Math.sin(a)}
            turn={(a * 180) / Math.PI} />
        )
      })}
      <Tag x={50} y={9} id={2} />
    </svg>
  )
}

// ------------------------------------------------------------------- arm

const ARM_SPOTS: Spot[] = [
  { id: 'pick_area', label: 'Pick area', role: 'pick_area', x: 0, y: 0 },
  { id: 'inspect', label: 'Inspect', role: 'inspect', x: -0.06, y: 0.24 },
  { id: 'good', label: 'Good tray', role: 'good_tray', x: 0.25, y: -0.15 },
  { id: 'bad', label: 'Bad tray', role: 'bad_tray', x: 0.25, y: 0.15 },
  { id: 'home', label: 'Home', role: 'home', x: -0.12, y: 0.14 },
]

function ArmB({ reach }: { reach: 'home' | 'low' | 'far' }) {
  // The SO-101 from the side: base, shoulder, upper arm, forearm, wrist
  // and gripper, folded at Home and stretched out to work.
  const poses = {
    home: [[30, 80], [30, 58], [52, 40], [46, 62], [46, 72]],
    low: [[30, 80], [30, 58], [56, 34], [80, 58], [80, 72]],
    far: [[30, 80], [30, 58], [62, 44], [92, 56], [92, 70]],
  }[reach]
  const d = poses.map(([x, y], i) => `${i ? 'L' : 'M'}${x} ${y}`).join(' ')
  return (
    <svg viewBox="0 0 110 90" className="schematic size-full">
      <line x1={4} y1={86} x2={106} y2={86} className="sx-line" />
      <rect x={18} y={74} width={24} height={12} rx={2} className="sx-soft" />
      <path d={d} className="arm-links-thick" />
      {poses.slice(1, 4).map(([x, y], i) => (
        <circle key={i} cx={x} cy={y} r={4} className="sx-soft" />
      ))}
      <path d={`M${(poses[4]?.[0] ?? 0) - 4} ${poses[4]?.[1]} v6 M${
        (poses[4]?.[0] ?? 0) + 4} ${poses[4]?.[1]} v6`} className="claw-thin" />
    </svg>
  )
}

function ArmC({ at }: { at: 'home' | 'pick' | 'good' }) {
  // From above, as white links: two capsules with round joints and the
  // gripper fork at the tip.
  const tip = { home: [64, 30], pick: [118, 40], good: [150, 82] }[at]
  const base = [44, 30]
  const elbow = [(base[0]! + tip[0]!) / 2 - (tip[1]! - base[1]!) * 0.3,
    (base[1]! + tip[1]!) / 2 + (tip[0]! - base[0]!) * 0.3 - 10]
  return (
    <svg viewBox="0 0 200 100" className="schematic size-full">
      <rect x={0.5} y={0.5} width={199} height={99} className="sx-line" />
      <rect x={96} y={24} width={36} height={36} className="sx-tape" />
      <circle cx={46} cy={88} r={9} className="sx-line" />
      <circle cx={150} cy={88} r={9} className="sx-line" />
      <circle cx={base[0]} cy={base[1]} r={11} className="sx-soft" />
      <path d={`M${base[0]} ${base[1]} L${elbow[0]} ${elbow[1]}`}
        className="capsule" />
      <path d={`M${elbow[0]} ${elbow[1]} L${tip[0]} ${tip[1]}`}
        className="capsule" />
      <circle cx={elbow[0]} cy={elbow[1]} r={4} className="sx-full" />
      <circle cx={tip[0]} cy={tip[1]} r={5} className="arm-dot" />
    </svg>
  )
}

// --------------------------------------------------------------- verdicts

function VerdictB({ verdict }: { verdict: Verdict }) {
  // Filled shapes, ISA-101 style: a filled circle, a red octagon, an
  // outlined triangle; the word beside.
  const word = { good: 'Good', bad: 'Bad', unsure: 'Unsure' }[verdict]
  return (
    <span className={cn('inline-flex items-center gap-1.5 font-semibold',
      verdict === 'bad' ? 'text-bad' : 'text-ink')}>
      <svg viewBox="0 0 20 20" className="size-5" aria-hidden>
        {verdict === 'good' && <>
          <circle cx={10} cy={10} r={9} fill="currentColor" />
          <path d="M5.5 10.5l3 3 6-7" stroke="var(--card)" strokeWidth={2.2}
            fill="none" strokeLinecap="round" strokeLinejoin="round" />
        </>}
        {verdict === 'bad' && <>
          <path d="M6.3 1h7.4L19 6.3v7.4L13.7 19H6.3L1 13.7V6.3Z"
            fill="currentColor" />
          <path d="M6.5 6.5l7 7M13.5 6.5l-7 7" stroke="#fff" strokeWidth={2.2}
            strokeLinecap="round" />
        </>}
        {verdict === 'unsure' && <>
          <path d="M10 1.5L19 18H1Z" fill="none" stroke="currentColor"
            strokeWidth={2} strokeLinejoin="round" />
          <text x={10} y={15.5} textAnchor="middle" fontSize={10}
            fontWeight={700} fill="currentColor">?</text>
        </>}
      </svg>
      {word}
    </span>
  )
}

function VerdictC({ verdict }: { verdict: Verdict }) {
  // A stamp: the word in a bordered box with its symbol.
  const { icon: Icon, word } = {
    good: { icon: CircleCheck, word: 'GOOD' },
    bad: { icon: CircleX, word: 'BAD' },
    unsure: { icon: CircleHelp, word: 'UNSURE' },
  }[verdict]
  return (
    <span className={cn('inline-flex items-center gap-1 rounded-[3px]',
      'border-2 px-2 py-0.5 text-sm font-bold tracking-wider',
      verdict === 'bad' ? 'border-bad text-bad' : 'border-ink text-ink')}>
      <Icon size={16} strokeWidth={2.5} aria-hidden />{word}
    </span>
  )
}

// ----------------------------------------------------------------- layout

function Option({ letter, note, children }: {
  letter: string
  note: string
  children: ReactNode
}) {
  return (
    <div className="flex flex-col gap-1.5 rounded-[3px] border border-line-strong bg-card p-2">
      <p className="text-sm"><b className="mr-1.5">{letter}</b>
        <span className="text-mute">{note}</span></p>
      <div className="flex flex-wrap gap-2">{children}</div>
    </div>
  )
}

function State({ label, children, w = 'w-28', h = 'h-24' }: {
  label: string
  children: ReactNode
  w?: string
  h?: string
}) {
  return (
    <figure className="flex flex-col items-center gap-1">
      <div className={cn('flex items-center justify-center', w, h)}>
        {children}
      </div>
      <figcaption className="text-xs text-mute">{label}</figcaption>
    </figure>
  )
}

function Section({ title, children }: { title: string, children: ReactNode }) {
  return (
    <section className="flex flex-col gap-2">
      <h2 className="text-base font-bold">{title}</h2>
      <div className="grid grid-cols-2 gap-2">{children}</div>
    </section>
  )
}

const BRICKS = ['red_long', 'green_short', 'baby_blue_long', 'yellow_short',
  null]

function Sheet() {
  return (
    <div className="flex flex-col gap-5 bg-page p-4 text-ink">
      <Section title="1. Brick">
        {([
          ['A', 'today: outline, studs as rings'],
          ['B', 'flat, studs lit from the top left'],
          ['C', 'tilted: top face, front face, studs as cylinders'],
          ['D', 'outline in the brick colour, studs as dots'],
        ] as [BrickStyle, string][]).map(([s, note]) => (
          <Option key={s} letter={s} note={note}>
            {BRICKS.map((b) => (
              <State key={String(b)} label={b ?? 'unknown'} w="w-16" h="h-14">
                <BrickCell style={s} brick={b} />
              </State>
            ))}
          </Option>
        ))}
      </Section>
      <Section title="2. Pick area">
        <Option letter="A" note="today: thick tape square">
          <State label="6 left"><PickSchematic count={6} picking={false} />
          </State>
          <State label="picking"><PickSchematic count={6} picking
            brick="red_long" /></State>
        </Option>
        <Option letter="B" note="four tape strips, bricks in outline">
          <State label="6 left"><PickB count={6} picking={false} brick={null} />
          </State>
          <State label="picking"><PickB count={6} picking brick="red_long" />
          </State>
        </Option>
        <Option letter="C" note="thin tape, flat bricks, crosshair on target">
          <State label="6 left"><PickC count={6} picking={false} brick={null} />
          </State>
          <State label="picking"><PickC count={6} picking brick="red_long" />
          </State>
        </Option>
      </Section>
      <Section title="3. Gripper">
        <Option letter="A" note="today: from above, finger and pivot jaw">
          <State label="open"><GripperSchematic holding={false} brick={null} />
          </State>
          <State label="holding"><GripperSchematic holding brick="red_long" />
          </State>
        </Option>
        <Option letter="B" note="side view of the SO-101, curved jaw">
          <State label="open"><GripperB holding={false} brick={null} /></State>
          <State label="holding"><GripperB holding brick="red_long" /></State>
        </Option>
        <Option letter="C" note="pincer pictogram, round wrist">
          <State label="open"><GripperC holding={false} brick={null} /></State>
          <State label="holding"><GripperC holding brick="green_short" />
          </State>
        </Option>
      </Section>
      <Section title="4. Inspect camera">
        <Option letter="A" note="today: bar from above, dashed view lines">
          <State label="idle"><CameraSchematic brick={null} looking={false} />
          </State>
          <State label="looking"><CameraSchematic brick="red_long" looking />
          </State>
        </Option>
        <Option letter="B" note="RealSense from the front, on its clip">
          <State label="idle"><CameraB brick={null} looking={false} /></State>
          <State label="looking"><CameraB brick="red_long" looking /></State>
        </Option>
        <Option letter="C" note="bar from above with a soft view cone">
          <State label="idle"><CameraC brick={null} looking={false} /></State>
          <State label="looking"><CameraC brick="red_long" looking /></State>
        </Option>
      </Section>
      <Section title="5. Tray plate">
        <Option letter="A" note="today: plate from above, tag on the rim, grid">
          <State label="4 placed"><TraySchematic count={4} tag={1}
            bricks={['red_long', 'green_short', 'pink_long', 'yellow_short']} />
          </State>
          <State label="14 placed"><TraySchematic count={14} tag={1}
            bricks={['baby_blue_long', 'green_short']} /></State>
        </Option>
        <Option letter="B" note="plate in perspective, tag on the front rim">
          <State label="4 placed"><PlateB count={4} /></State>
          <State label="9 placed"><PlateB count={9} /></State>
        </Option>
        <Option letter="C" note="flat plate, bricks heaped from the centre">
          <State label="4 placed"><PlateC count={4} /></State>
          <State label="14 placed"><PlateC count={14} /></State>
        </Option>
      </Section>
      <Section title="6. Arm at Home">
        <Option letter="A" note="today: from above, line links, dot">
          <State label="home" w="w-44"><ArmView all={ARM_SPOTS} at="home" />
          </State>
          <State label="at good tray" w="w-44">
            <ArmView all={ARM_SPOTS} at="good" /></State>
        </Option>
        <Option letter="B" note="SO-101 from the side, folded or reaching">
          <State label="home"><ArmB reach="home" /></State>
          <State label="picking"><ArmB reach="low" /></State>
          <State label="placing"><ArmB reach="far" /></State>
        </Option>
        <Option letter="C" note="from above, white capsule links">
          <State label="home" w="w-44"><ArmC at="home" /></State>
          <State label="at good tray" w="w-44"><ArmC at="good" /></State>
        </Option>
      </Section>
      <Section title="7. Verdict">
        <Option letter="A" note="today: outlined circle symbols">
          {(['good', 'bad', 'unsure'] as Verdict[]).map((v) => (
            <State key={v} label={v} h="h-10"><VerdictMark verdict={v} /></State>
          ))}
        </Option>
        <Option letter="B" note="filled shapes: circle, octagon, triangle">
          {(['good', 'bad', 'unsure'] as Verdict[]).map((v) => (
            <State key={v} label={v} h="h-10"><VerdictB verdict={v} /></State>
          ))}
        </Option>
        <Option letter="C" note="stamp: boxed word with its symbol">
          {(['good', 'bad', 'unsure'] as Verdict[]).map((v) => (
            <State key={v} label={v} h="h-10"><VerdictC verdict={v} /></State>
          ))}
        </Option>
      </Section>
    </div>
  )
}

export function IconOptions() {
  const dark = new URLSearchParams(location.search).get('theme') === 'dark'
  document.documentElement.dataset.theme = dark ? 'dark' : 'light'
  document.body.style.overflow = 'auto'
  return <div className="mx-auto max-w-[1400px]"><Sheet /></div>
}
