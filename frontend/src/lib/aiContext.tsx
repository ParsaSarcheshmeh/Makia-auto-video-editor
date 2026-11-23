import React, { createContext, useContext } from 'react'
import { useAiOverview } from './ai'
import type { AiOverview } from './ai'

interface AiContextValue {
  data: AiOverview | null
  error: string
  refresh: () => Promise<void>
}

const AiContext = createContext<AiContextValue>({ data: null, error: '', refresh: async () => undefined })

/** One shared copy of the AI hub state (and its polling) for every panel. */
export const AiProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const value = useAiOverview()
  return <AiContext.Provider value={value}>{children}</AiContext.Provider>
}

export const useAi = () => useContext(AiContext)

/** What currently answers a task, e.g. "Whisper large-v3-turbo", or null when nothing is set up. */
export function useTaskLabel(task: string): { label: string | null; local: boolean; warning: string; message: string } {
  const { data } = useAi()
  const t = data?.tasks.find((x) => x.id === task)
  return {
    label: t?.current.ok ? t.current.label || null : null,
    local: t?.current.kind === 'local',
    warning: t?.current.warning || '',
    message: t?.current.message || '',
  }
}
