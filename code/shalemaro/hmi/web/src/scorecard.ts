// The judging scorecard on the Performance view, as a compact strip: a
// small ring per criterion (score out of 25) and the total out of 100,
// with each KPI against its target behind a details toggle. The server
// scores (bench/scorecard.py); this only draws.
import { fieldHtml } from './dom'
import { escapeHtml, fmt } from './model'
import type { CriterionScore, KpiScore, Scorecard } from './types'

const CRITERION_POINTS = 25
const TOTAL_POINTS = 100
const RING_SIZE = 64
const RING_STROKE = 6
const RING_R = (RING_SIZE - RING_STROKE) / 2
const RING_LENGTH = 2 * Math.PI * RING_R
/** Below this share of full marks a KPI is shown as off target. */
const LOW_POINTS = 0.5
const DIGITS: Record<string, number> = {
  s: 1, W: 1, '/min': 1,
}

function ring(score: number | null): string {
  const c = RING_SIZE / 2
  const track = `<circle class="ring-track" cx="${c}" cy="${c}"`
    + ` r="${RING_R}"/>`
  const share = score == null ? 0
    : Math.min(1, Math.max(0, score / CRITERION_POINTS))
  const arc = score == null ? '' : `<circle class="ring-value" cx="${c}"`
    + ` cy="${c}" r="${RING_R}" stroke-dasharray="`
    + `${(share * RING_LENGTH).toFixed(1)} ${RING_LENGTH.toFixed(1)}"`
    + ` transform="rotate(-90 ${c} ${c})"/>`
  const label = score == null
    ? `<text x="${c}" y="${c}" class="ring-none">-</text>`
    : `<text x="${c}" y="${c}" class="ring-num">${fmt(score, 0)}</text>`
  return `<svg class="ring${score == null ? ' none' : ''}"`
    + ` viewBox="0 0 ${RING_SIZE} ${RING_SIZE}" aria-hidden="true">`
    + `${track}${arc}${label}</svg>`
}

function kpiValue(kpi: KpiScore): string {
  const digits = DIGITS[kpi.unit] ?? 0
  const unit = kpi.unit ? ` ${kpi.unit}` : ''
  return `${fmt(kpi.value, digits)}${kpi.value == null ? '' : unit}`
}

function kpiRow(kpi: KpiScore): string {
  const digits = DIGITS[kpi.unit] ?? 0
  const unit = kpi.unit ? ` ${kpi.unit}` : ''
  const off = kpi.points != null && kpi.points < LOW_POINTS
  const cls = kpi.points == null ? ' class="none"' : off ? ' class="off"' : ''
  return `<li${cls}><span class="k">${escapeHtml(kpi.title)}</span>`
    + `<span class="v mono">${escapeHtml(kpiValue(kpi))}</span>`
    + `<span class="g mono">${escapeHtml(
      `${fmt(kpi.target, digits)}${unit}`)}</span></li>`
}

function label(c: CriterionScore): string {
  return c.score == null ? 'Not measured'
    : `${fmt(c.score, 1)} / ${CRITERION_POINTS}`
}

/** The compact strip: a small ring and the score per criterion. */
function criterion(c: CriterionScore): string {
  const measured = c.kpis.filter((k) => k.points != null).length
  return `<div class="criterion" role="group"`
    + ` aria-label="${escapeHtml(c.title)}: ${label(c)}">`
    + `${ring(c.score)}<span><b>${escapeHtml(c.title)}</b>`
    + `<span class="mute small">${label(c)} · ${measured} of `
    + `${c.kpis.length} KPIs</span></span></div>`
}

/** The KPIs of one criterion against their targets, behind the strip's
 * details toggle. */
function kpiList(c: CriterionScore): string {
  return `<div class="kpi-group"><b class="small">${escapeHtml(c.title)}`
    + '</b><ul class="kpis"><li class="kpi-head"><span>KPI</span>'
    + '<span>Now</span><span>Target</span></li>'
    + `${c.kpis.map(kpiRow).join('')}</ul></div>`
}

export function renderScorecard(card: Scorecard | null): void {
  fieldHtml('score-total', card?.total == null
    ? '<span class="mute">Not measured yet</span>'
    : `<b>${fmt(card.total, 0)}</b><span class="mute"> / ${TOTAL_POINTS}`
      + ` · ${card.measured} of ${card.of} KPIs measured</span>`)
  fieldHtml('scorecard', card ? card.criteria.map(criterion).join('') : '')
  fieldHtml('score-kpis', card ? card.criteria.map(kpiList).join('') : '')
}
