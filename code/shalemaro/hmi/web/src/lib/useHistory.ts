import { useEffect, useRef, useState } from 'react'

/** Keeps the last `size` values per key, appended whenever `tick` changes.
 * Used for sparklines from the 1 Hz metrics. */
export function useHistory(
  values: Record<string, number | null | undefined>,
  tick: unknown,
  size = 60,
): Record<string, number[]> {
  const store = useRef<Record<string, number[]>>({})
  const [, bump] = useState(0)
  useEffect(() => {
    for (const [key, value] of Object.entries(values)) {
      if (value == null) continue
      store.current[key] = [...(store.current[key] ?? []), value]
        .slice(-size)
    }
    bump((n) => n + 1)
    // Only a new metrics message adds a point.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tick])
  return store.current
}
