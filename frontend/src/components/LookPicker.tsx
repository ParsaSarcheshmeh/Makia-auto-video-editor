import React, { useEffect, useRef, useState } from 'react'
import { Check, Palette } from 'lucide-react'
import { LOOKS, applyLook, currentLook } from '../lib/theme'
import type { Look } from '../lib/theme'

/**
 * Chooses the studio's colour look. `icon` is the small header button with a list under it; `row` is the same choice
 * as a line of swatches, for the phone menu.
 */
export const LookPicker: React.FC<{ variant?: 'icon' | 'row' }> = ({ variant = 'icon' }) => {
  const [look, setLook] = useState<Look>(currentLook)
  const [open, setOpen] = useState(false)
  const box = useRef<HTMLDivElement>(null)

  const choose = (id: Look) => {
    setLook(id)
    applyLook(id)
    setOpen(false)
  }

  useEffect(() => {
    if (!open) return
    const away = (e: PointerEvent) => {
      if (!box.current?.contains(e.target as Node)) setOpen(false)
    }
    const key = (e: KeyboardEvent) => e.key === 'Escape' && setOpen(false)
    document.addEventListener('pointerdown', away)
    document.addEventListener('keydown', key)
    return () => {
      document.removeEventListener('pointerdown', away)
      document.removeEventListener('keydown', key)
    }
  }, [open])

  if (variant === 'row') {
    return (
      <div className="flex items-center gap-2 px-2.5 py-2">
        <Palette className="w-4 h-4 text-signal-400 shrink-0" />
        <span className="text-xs text-ink-200 flex-1">Look</span>
        <div className="flex gap-1.5" role="radiogroup" aria-label="Colour look">
          {LOOKS.map((l) => (
            <button
              key={l.id}
              role="radio"
              aria-checked={look === l.id}
              aria-label={l.name}
              title={l.name}
              onClick={() => choose(l.id)}
              className={`w-5 h-5 rounded-md ring-2 ring-offset-2 ring-offset-ink-850 ${look === l.id ? 'ring-ink-100' : 'ring-transparent'}`}
              style={{ background: `linear-gradient(135deg, ${l.swatch[0]}, ${l.swatch[2]})` }}
            />
          ))}
        </div>
      </div>
    )
  }

  return (
    <div ref={box} className="relative">
      <button
        onClick={() => setOpen((v) => !v)}
        aria-haspopup="menu"
        aria-expanded={open}
        title="Colour look"
        className="h-8 w-8 grid place-items-center rounded-md bg-ink-800 hover:bg-ink-750 text-ink-300"
      >
        <Palette className="w-3.5 h-3.5 text-signal-300" />
      </button>
      {open && (
        <div role="menu" className="glass modal-pop absolute right-0 top-full mt-2 w-60 rounded-xl p-1.5 z-50">
          <div className="eyebrow px-2 pt-1 pb-1.5">Colour look</div>
          {LOOKS.map((l) => (
            <button
              key={l.id}
              role="menuitemradio"
              aria-checked={look === l.id}
              onClick={() => choose(l.id)}
              className={`w-full flex items-center gap-2.5 rounded-md px-2 py-1.5 text-left ${look === l.id ? 'bg-signal-950 text-signal-100' : 'hover:bg-ink-800'}`}
            >
              <span className="w-6 h-6 rounded-md shrink-0 ring-1 ring-white/10" style={{ background: `linear-gradient(135deg, ${l.swatch[0]}, ${l.swatch[1]} 55%, ${l.swatch[2]})` }} />
              <span className="min-w-0 flex-1">
                <span className="block text-xs font-medium text-ink-50">{l.name}</span>
                <span className="block text-[10px] text-ink-500">{l.hint}</span>
              </span>
              {look === l.id && <Check className="w-3.5 h-3.5 text-signal-300 shrink-0" />}
            </button>
          ))}
        </div>
      )}
    </div>
  )
}
