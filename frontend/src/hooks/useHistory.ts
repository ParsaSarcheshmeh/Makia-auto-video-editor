import { useCallback, useRef, useState } from 'react'

export interface HistoryControls<T> {
  set: (next: T | ((prev: T) => T), opts?: { coalesce?: boolean }) => void
  /** Replace the value AND wipe history (used when loading a new clip/transcript). */
  reset: (next: T | ((prev: T) => T)) => void
  undo: () => void
  redo: () => void
  canUndo: boolean
  canRedo: boolean
}

const MAX_DEPTH = 100
const COALESCE_MS = 600

/**
 * Undoable state. `set` pushes the previous value onto the undo stack; rapid
 * consecutive edits with `coalesce: true` (e.g. typing in a text field) replace
 * the top entry instead of flooding the stack. `reset` clears history entirely.
 *
 * All history bookkeeping happens outside of React's state updater so it stays
 * correct under StrictMode's double-invocation in development.
 */
export function useHistory<T>(initial: T): [T, HistoryControls<T>] {
  const [state, setState] = useState<T>(initial)
  const stateRef = useRef<T>(initial)
  const past = useRef<T[]>([])
  const future = useRef<T[]>([])
  const lastPushAt = useRef<number>(0)
  const lastCoalesced = useRef<boolean>(false)
  const [, force] = useState(0)
  const rerender = useCallback(() => force((n) => n + 1), [])

  const commit = useCallback(
    (value: T) => {
      stateRef.current = value
      setState(value)
      rerender()
    },
    [rerender],
  )

  const set = useCallback(
    (next: T | ((prev: T) => T), opts?: { coalesce?: boolean }) => {
      const prev = stateRef.current
      const resolved = typeof next === 'function' ? (next as (p: T) => T)(prev) : next
      if (Object.is(resolved, prev)) return
      const now = Date.now()
      const coalesce =
        !!opts?.coalesce && lastCoalesced.current && now - lastPushAt.current < COALESCE_MS
      if (!coalesce) {
        past.current = [...past.current, prev].slice(-MAX_DEPTH)
      }
      future.current = []
      lastPushAt.current = now
      lastCoalesced.current = !!opts?.coalesce
      commit(resolved)
    },
    [commit],
  )

  const reset = useCallback(
    (next: T | ((prev: T) => T)) => {
      past.current = []
      future.current = []
      lastCoalesced.current = false
      commit(typeof next === 'function' ? (next as (p: T) => T)(stateRef.current) : next)
    },
    [commit],
  )

  const undo = useCallback(() => {
    if (past.current.length === 0) return
    const previous = past.current[past.current.length - 1]
    past.current = past.current.slice(0, -1)
    future.current = [stateRef.current, ...future.current].slice(0, MAX_DEPTH)
    lastCoalesced.current = false
    commit(previous)
  }, [commit])

  const redo = useCallback(() => {
    if (future.current.length === 0) return
    const next = future.current[0]
    future.current = future.current.slice(1)
    past.current = [...past.current, stateRef.current].slice(-MAX_DEPTH)
    lastCoalesced.current = false
    commit(next)
  }, [commit])

  return [
    state,
    { set, reset, undo, redo, canUndo: past.current.length > 0, canRedo: future.current.length > 0 },
  ]
}
