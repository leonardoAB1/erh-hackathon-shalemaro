import type { Snapshot, Station, StepView } from '../types'

const NEAR_LIMIT = 0.05
const HOLDING: string[] = ['check_grasp', 'identify', 'inspect', 'decide',
  'ask', 'place']

const SKILL_WORDS: Record<string, string> = {
  act_pick: 'ACT',
  act_place: 'ACT',
  act_sort: 'ACT',
  act_home: 'ACT',
  ik_pick: 'IK',
  ik_place: 'IK',
  ik_home: 'IK',
  taught_home: 'Taught',
  patchcore: 'PatchCore',
}

export function skillWord(view?: StepView): string {
  if (!view?.skill) {
    return view?.strategy === 'vision' ? 'Vision' : ''
  }
  return SKILL_WORDS[view.skill] ?? view.skill.replace(/_/g, ' ')
}

/** True while the gripper holds a brick: from the grasp check to the
 * place. */
export function isHolding(snapshot: Snapshot): boolean {
  return snapshot.step != null && HOLDING.includes(snapshot.step)
}

export function stateWord(station: Station, snapshot: Snapshot,
  running?: StepView): string {
  if (!station.seen) return 'Not seen'
  const step = running?.step
  switch (station.role) {
    case 'pick_area':
    case 'input_tray':
      if (step === 'survey') return 'Surveying'
      if (step === 'pick') return 'Picking'
      return station.count ? 'Waiting' : 'Empty'
    case 'gripper':
      if (step === 'check_grasp') return 'Checking'
      return isHolding(snapshot) ? 'Holding' : 'Empty'
    case 'inspect':
      return {
        identify: 'Identifying',
        inspect: 'Inspecting',
        decide: 'Deciding',
        ask: 'Asking',
      }[step as string] ?? 'Waiting'
    case 'home':
      if (step === 'home') return 'Homing'
      if (step === 'log') return 'Logging'
      return 'Waiting'
    default:
      if (step === 'place') return 'Placing'
      if (snapshot.block?.target_station === station.id) return 'Next'
      return 'Waiting'
  }
}

export interface Deviation {
  tone: 'warn' | 'bad'
  text: string
}

export function deviation(station: Station, snapshot: Snapshot,
  views: StepView[]): Deviation | null {
  if (!station.seen || station.status === 'missing') {
    return { tone: 'warn', text: 'Not seen' }
  }
  const mine = views.some((v) => v.status === 'active')
  if (mine && snapshot.run_state === 'faulted') {
    return { tone: 'bad', text: 'Fault' }
  }
  const noted = [...views].reverse().find((v) => v.note
    && v.status !== 'upcoming')
  if (noted) return { tone: 'warn', text: `Fallback: ${noted.note}` }
  if (station.status === 'held') return { tone: 'warn', text: 'Held' }
  const block = snapshot.block
  if (station.role === 'inspect' && block?.score != null
    && block.threshold != null
    && Math.abs(block.score - block.threshold) < NEAR_LIMIT) {
    return { tone: 'warn', text: 'Score near limit' }
  }
  return null
}
