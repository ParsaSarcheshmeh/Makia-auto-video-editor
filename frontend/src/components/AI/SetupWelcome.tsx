import React, { useCallback, useEffect, useState } from 'react'
import { X } from 'lucide-react'
import type { SetupPlan } from '../../lib/ai'
import { useAi } from '../../lib/aiContext'
import { getJSON } from '../../lib/api'
import { SetupCard } from './SetupCard'

const LATER_KEY = 'vse:setup-later'

interface Props {
  language: string
  onOpenModels: () => void
}

/**
 * The first thing a new user sees: a window that offers to fetch what this computer still needs (SetupCard, compact).
 *
 * It opens only on the computer that runs the studio (another device cannot install anything), only while something
 * essential is missing, and not again in the same browser session after "Later". It closes by itself once everything
 * needed is there.
 */
export const SetupWelcome: React.FC<Props> = ({ language, onOpenModels }) => {
  const { data } = useAi()
  const owner = !!data?.is_owner
  const [open, setOpen] = useState(false)

  useEffect(() => {
    if (!owner) return
    let later = false
    try {
      later = sessionStorage.getItem(LATER_KEY) === '1'
    } catch {
      later = false
    }
    if (later) return
    getJSON<SetupPlan>(`/api/setup/plan?language=${encodeURIComponent(language)}`)
      .then((plan) => setOpen(!plan.ready))
      .catch(() => setOpen(false))
    // Only once per load: a later language change must not reopen the window.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [owner])

  const close = useCallback(() => {
    setOpen(false)
    try {
      sessionStorage.setItem(LATER_KEY, '1')
    } catch {
      /* non-fatal */
    }
  }, [])

  if (!open) return null
  return (
    <div className="fixed inset-0 z-[80] flex items-center justify-center modal-backdrop bg-ink-950/75 backdrop-blur-md p-3" role="dialog" aria-modal="true" aria-label="Set up the studio">
      <div className="w-full max-w-xl max-h-[90vh] overflow-y-auto glass modal-pop rounded-2xl">
        <div className="flex items-start gap-3 p-4 border-b border-ink-700">
          <div className="flex-1 min-w-0">
            <h2 className="text-base font-extrabold text-white">Welcome to Makia-auto-video-editor</h2>
            <p className="text-[12px] text-ink-400 leading-relaxed mt-0.5">
              Everything runs on this computer. Before the AI features work, a few engines and models have to be downloaded once.
              They were picked for this computer; press the button and keep using the studio meanwhile.
            </p>
          </div>
          <button onClick={close} className="p-1.5 rounded-lg text-ink-400 hover:text-white hover:bg-ink-800" aria-label="Close"><X className="w-4 h-4" /></button>
        </div>
        <div className="p-4 space-y-3">
          <SetupCard language={language} owner={owner} compact onReady={() => setOpen(false)} />
          <div className="flex items-center gap-3 text-[11px]">
            <button onClick={() => { close(); onOpenModels() }} className="text-signal-300 hover:text-white">See every option (pictures, music, BG Replace…)</button>
            <button onClick={close} className="ml-auto px-3 py-1.5 rounded-lg bg-ink-800 hover:bg-ink-700 text-ink-200">Later</button>
          </div>
        </div>
      </div>
    </div>
  )
}
