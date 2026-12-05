import * as Tabs from '@radix-ui/react-tabs'
import * as Tooltip from '@radix-ui/react-tooltip'
import { MotionConfig } from 'framer-motion'
import { useEffect, useRef, useState } from 'react'
import { AlarmBanner } from './components/AlarmBanner'
import { Cameras } from './components/Cameras'
import { Rail, type View } from './components/Rail'
import { RunBar } from './components/RunBar'
import { activeAlarms, StatusBar } from './components/StatusBar'
import { useHmi } from './connection'
import { cn } from './lib/cn'
import { AlarmsView } from './views/AlarmsView'
import { PerformanceView } from './views/PerformanceView'
import { ProcessView } from './views/ProcessView'

const THEME_KEY = 'shalemaro-hmi-theme'

function useTheme(): [string, () => void] {
  const [theme, setTheme] = useState(
    () => localStorage.getItem(THEME_KEY) ?? 'light',
  )
  useEffect(() => {
    document.documentElement.dataset.theme = theme
    localStorage.setItem(THEME_KEY, theme)
  }, [theme])
  return [theme, () => setTheme(theme === 'dark' ? 'light' : 'dark')]
}

export default function App() {
  const hmi = useHmi()
  const [theme, toggleTheme] = useTheme()
  const [view, setView] = useState<View>('process')
  const [focus, setFocus] = useState<string | null>(null)
  const [openId, setOpenId] = useState<string | null>(null)
  const windowOpen = useRef(false)
  windowOpen.current = openId != null
  const { send } = hmi

  // Escape stops the arm, like the STOP button. While a station window is
  // open, Escape only closes that window.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !windowOpen.current) void send('estop')
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [send])

  const showCamera = (camera: string) => {
    setFocus(camera)
    setOpenId(null)
  }

  return (
    <MotionConfig reducedMotion="user">
    <Tooltip.Provider>
      <div className="flex h-full flex-col">
        <StatusBar hmi={hmi} theme={theme} toggleTheme={toggleTheme} />
        <AlarmBanner hmi={hmi} showAlarms={() => setView('alarms')} />
        <Tabs.Root value={view} onValueChange={(v) => setView(v as View)}
          orientation="vertical" className="flex min-h-0 flex-1">
          <Rail alarms={activeAlarms(hmi).length} />
          <div className="work min-w-0 flex-1">
            <div className="work-grid">
              <main className={cn('min-h-0 overflow-auto [grid-area:main]',
                'p-[clamp(0.5rem,0.4rem+0.4vw,1rem)]',
                hmi.stale && hmi.snapshot && 'opacity-60 grayscale')}>
                <Tabs.Content value="process" className="h-full">
                  <ProcessView hmi={hmi} openId={openId}
                    setOpenId={setOpenId} onShowCamera={showCamera} />
                </Tabs.Content>
                <Tabs.Content value="performance">
                  <PerformanceView hmi={hmi} />
                </Tabs.Content>
                <Tabs.Content value="alarms">
                  <AlarmsView hmi={hmi} />
                </Tabs.Content>
              </main>
              <RunBar hmi={hmi} showProcess={() => setView('process')}
                onProcess={view === 'process'} />
              <Cameras hmi={hmi} focus={focus} setFocus={setFocus} />
            </div>
          </div>
        </Tabs.Root>
      </div>
    </Tooltip.Provider>
    </MotionConfig>
  )
}
