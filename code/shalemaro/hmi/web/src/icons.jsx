// One meaning-to-icon map for the whole HMI. Lucide names match
// code/shalemaro/contracts.py (ROLE_ICONS, STRATEGY_ICONS, VERDICT_ICONS)
// and fsm.py (STATE_ICONS). The server sends a station's icon; strategy and
// verdict icons are mirrored here.
import {
  Axis3d, BrainCircuit, Check, Circle, CircleCheck, CircleHelp, CircleX,
  Eye, Grab, House, Inbox, Lock, MapPin, Moon, OctagonX, Pause, Play,
  ScanSearch, Shuffle, Square, SquareDashed, Sun, Tag, TriangleAlert,
  UserRound, VideoOff, WifiOff, Wrench,
} from 'lucide-react'

const ICONS = {
  'axis-3d': Axis3d,
  'brain-circuit': BrainCircuit,
  check: Check,
  circle: Circle,
  'circle-check': CircleCheck,
  'circle-help': CircleHelp,
  'circle-x': CircleX,
  eye: Eye,
  grab: Grab,
  house: House,
  inbox: Inbox,
  lock: Lock,
  'map-pin': MapPin,
  moon: Moon,
  'octagon-x': OctagonX,
  pause: Pause,
  play: Play,
  'scan-search': ScanSearch,
  shuffle: Shuffle,
  square: Square,
  'square-dashed': SquareDashed,
  sun: Sun,
  tag: Tag,
  'triangle-alert': TriangleAlert,
  'user-round': UserRound,
  'video-off': VideoOff,
  'wifi-off': WifiOff,
  wrench: Wrench,
}

export const STRATEGY_ICONS = {
  learned: 'brain-circuit',
  ik: 'axis-3d',
  taught: 'map-pin',
  vision: 'eye',
  operator: 'user-round',
}

export const STRATEGY_WORDS = {
  learned: 'Learned',
  ik: 'Pose + IK',
  taught: 'Taught pose',
  vision: 'Vision',
  operator: 'Operator',
}

export const VERDICT_ICONS = {
  good: 'circle-check',
  bad: 'circle-x',
  unsure: 'circle-help',
}

export const VERDICT_WORDS = { good: 'Good', bad: 'Bad', unsure: 'Unsure' }

export function Icon({ name, size = '1.25em', ...rest }) {
  const Component = ICONS[name] ?? CircleHelp
  return (
    <Component
      size={size}
      aria-hidden="true"
      focusable="false"
      {...rest}
    />
  )
}
