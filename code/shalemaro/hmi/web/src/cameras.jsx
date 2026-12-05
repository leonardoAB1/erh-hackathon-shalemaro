import { useEffect, useState } from 'react'
import { Icon } from './icons.jsx'

const CAMERAS = [
  ['overhead', 'Overhead'],
  ['inspect', 'Inspect'],
  ['gripper', 'Gripper'],
]
const NARROW_PX = 1600
const RETRY_MS = 4000
// MJPEG rarely fires "load"; a retry with no error this long counts as live.
const ASSUME_LIVE_MS = 1500

// Mock frames for ?mock=1. The gripper has none on purpose, so the
// "No signal" state shows too.
function mockFrame(title) {
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="640"
    height="360"><defs><pattern id="g" width="40" height="40"
    patternUnits="userSpaceOnUse"><path d="M40 0H0V40" fill="none"
    stroke="#555" stroke-width="1"/></pattern></defs>
    <rect width="640" height="360" fill="#3a3a3a"/>
    <rect width="640" height="360" fill="url(#g)"/>
    <rect x="250" y="130" width="70" height="44" fill="#b33" rx="4"/>
    <rect x="360" y="190" width="44" height="44" fill="#36a" rx="4"/>
    <text x="20" y="40" fill="#ddd" font-family="sans-serif"
    font-size="24">Mock ${title} camera</text></svg>`
  return `data:image/svg+xml,${encodeURIComponent(svg)}`
}
const MOCK_FRAMES = {
  overhead: mockFrame('overhead'),
  inspect: mockFrame('inspect'),
}

function useNarrow() {
  const query = `(max-width: ${NARROW_PX - 1}px)`
  const [narrow, setNarrow] = useState(
    () => window.matchMedia(query).matches,
  )
  useEffect(() => {
    const list = window.matchMedia(query)
    const onChange = () => setNarrow(list.matches)
    list.addEventListener('change', onChange)
    return () => list.removeEventListener('change', onChange)
  }, [query])
  return narrow
}

function Stream({ cam, title, mock }) {
  const [status, setStatus] = useState('connecting')
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    if (status === 'error') {
      const timer = setTimeout(() => {
        setAttempt((n) => n + 1)
        setStatus('retry')
      }, RETRY_MS)
      return () => clearTimeout(timer)
    }
    if (status === 'retry' || status === 'connecting') {
      const timer = setTimeout(
        () => setStatus((s) => (s === 'error' ? s : 'live')),
        ASSUME_LIVE_MS,
      )
      return () => clearTimeout(timer)
    }
    return undefined
  }, [status])

  const src = mock && MOCK_FRAMES[cam]
    ? MOCK_FRAMES[cam] : `/stream/${cam}?a=${attempt}`
  const broken = status === 'error' || status === 'retry'
  return (
    <div className="stream">
      <img src={src} alt={`${title} camera`}
        onLoad={() => setStatus('live')}
        onError={() => setStatus('error')}
        style={{ visibility: broken ? 'hidden' : 'visible' }} />
      {broken && (
        <div className="no-signal" role="status">
          <Icon name="video-off" size="2rem" />
          <strong>No signal</strong>
          <small>Retrying every {RETRY_MS / 1000} s</small>
        </div>
      )}
    </div>
  )
}

function autoCamera(snapshot) {
  if (!snapshot) return 'overhead'
  if (snapshot.question?.camera) return snapshot.question.camera
  const view = snapshot.steps?.find((s) => s.step === snapshot.step)
  const station = snapshot.stations?.find((s) => s.id === view?.station_id)
  return station?.camera ?? 'overhead'
}

export function CameraColumn({ hmi, focus, setFocus }) {
  const narrow = useNarrow()
  const { snapshot, mock } = hmi
  const auto = autoCamera(snapshot)
  const asked = snapshot?.question?.camera
  const active = asked ?? focus ?? auto
  const shown = narrow ? CAMERAS.filter(([cam]) => cam === active) : CAMERAS

  return (
    <aside className={`cameras${narrow ? ' narrow' : ''}`}
      aria-label="Cameras">
      <div className="camera-bar">
        {narrow ? (
          <div className="tabs" role="tablist" aria-label="Camera">
            {CAMERAS.map(([cam, title]) => (
              <button key={cam} type="button" role="tab"
                aria-selected={cam === active}
                className={cam === active ? 'tab selected' : 'tab'}
                onClick={() => setFocus(cam)}>
                {title}
              </button>
            ))}
          </div>
        ) : <span className="camera-bar-title">Cameras</span>}
        <button type="button"
          className={`button small${focus ? '' : ' selected'}`}
          aria-pressed={!focus} onClick={() => setFocus(null)}
          title="Follow the station of the current step">
          Follow step
        </button>
      </div>
      {shown.map(([cam, title]) => (
        <figure key={cam}
          className={`camera${cam === active ? ' active' : ''}${
            cam === asked ? ' asked' : ''}`}>
          <figcaption>
            <span>{title}</span>
            {cam === asked && <span className="chip">Look here</span>}
            {cam === active && !asked && (
              <span className="chip">{focus ? 'Focused' : 'Active step'}</span>
            )}
          </figcaption>
          <Stream cam={cam} title={title} mock={mock} />
        </figure>
      ))}
    </aside>
  )
}
