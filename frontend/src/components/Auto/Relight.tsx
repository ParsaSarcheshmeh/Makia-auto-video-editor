import React, { useState } from 'react'
import { Lightbulb } from 'lucide-react'
import type { AutoOptions, Light } from '../../lib/auto'
import { RelightModal } from './RelightModal'

interface Props {
  mode: AutoOptions['relight']
  light: Partial<Light>
  onChange: (mode: AutoOptions['relight'], light?: Light) => void
  video: string | null
  backdrop: string
  blur: number
  busy: boolean
}

/**
 * The Relight row of Auto Edit: off, automatic, or the user's own light.
 *
 * "Automatic" lets the job measure the video and choose (and, with BG Replace on, light the presenter to match the new
 * room). "My own" uses the settings made in the window; choosing it without any opens the window. "Adjust" opens the window
 * from either: from Automatic it starts on what the AI would pick, and "Use this light" then keeps that as the user's own.
 */
export const Relight: React.FC<Props> = ({ mode, light, onChange, video, backdrop, blur, busy }) => {
  const [open, setOpen] = useState(false)
  const has = Object.keys(light || {}).length > 0
  const chip = (id: AutoOptions['relight'], label: string, hint: string) => (
    <button key={id} type="button" role="radio" aria-checked={mode === id} title={hint}
      onClick={() => { if (id === 'custom' && !has) { if (video) setOpen(true) } else onChange(id) }}
      className={`px-2.5 py-1 rounded-md text-[11px] font-medium border transition ${mode === id ? 'bg-signal-500/20 border-signal-400 text-white' : 'border-ink-700 text-ink-400 hover:text-white hover:border-ink-500'}`}>{label}</button>
  )
  return (
    <div className="px-2 space-y-1.5">
      <div className="flex flex-wrap items-center gap-1.5">
        <div className="text-xs text-ink-100 font-medium flex-1 min-w-[70px]">Relight</div>
        <div className="flex gap-1" role="radiogroup" aria-label="Relight">
          {chip('off', 'Off', 'Leave the light as it was filmed')}
          {chip('auto', 'Automatic', 'The video is measured and the light chosen: face brightness, harsh shadows, colour cast, a soft key and edge light')}
          {chip('custom', 'My own', 'Use the light you set in the Relight window')}
        </div>
        <button type="button" onClick={() => setOpen(true)} disabled={!video || busy} title={video ? 'Move the light, change its colour, soften shadows, on a frame of the open video' : 'Open a video first'}
          className="inline-flex items-center gap-1 px-2 py-1 rounded-md text-[10px] border border-ink-700 text-ink-300 hover:text-white hover:border-ink-500 disabled:opacity-40">
          <Lightbulb className="w-3 h-3" /> Adjust
        </button>
      </div>
      <div className="text-[10px] text-ink-500 leading-snug">
        A key light from any side in any colour, an edge light from behind, softer shadows, brightness and warmth, on you only. With a new background the automatic light follows that room. Done in the same pass as BG Replace.
      </div>
      {open && video && (
        <RelightModal video={video} backdrop={backdrop} blur={blur} initial={mode === 'custom' ? light : {}} startAuto={mode !== 'custom'}
          onSave={(l) => onChange('custom', l)} onClose={() => setOpen(false)} />
      )}
    </div>
  )
}
