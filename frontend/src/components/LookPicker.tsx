import React, { useEffect, useId, useRef, useState } from 'react'
import { Check, Monitor, Moon, Palette, Sun } from 'lucide-react'
import { LOOKS, applyAppearance, applyLook, currentAppearance, currentLook } from '../lib/theme'
import type { Appearance, Look } from '../lib/theme'

/**
 * Chooses the studio's colour look. `icon` is the small header button with a list under it; `row` is the same choice
 * as a line of swatches, for the phone menu.
 */
export const LookPicker: React.FC<{ variant?: 'icon' | 'row' }> = ({ variant = 'icon' }) => {
  const [look, setLook] = useState<Look>(currentLook)
  const [open, setOpen] = useState(false)
  const [appearance, setAppearance] = useState<Appearance>(currentAppearance)
  const trigger = useRef<HTMLButtonElement>(null)
  const popoverId = useId()
  const box = useRef<HTMLDivElement>(null)

  const choose = (id: Look) => {
    setLook(id)
    applyLook(id)
    setOpen(false)
    trigger.current?.focus()
  }

  useEffect(() => {
    if (!open) return
    const away = (e: PointerEvent) => {
      if (!box.current?.contains(e.target as Node)) setOpen(false)
    }
    const key = (e: KeyboardEvent) => {
      if (e.key !== 'Escape' || !box.current?.contains(document.activeElement)) return
      e.stopPropagation()
      setOpen(false)
      trigger.current?.focus()
    }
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
    <div ref={box} className="relative" onBlur={(e) => {
      if (e.relatedTarget && !e.currentTarget.contains(e.relatedTarget)) setOpen(false)
    }}>
      <button
        onClick={() => setOpen((v) => !v)}
        ref={trigger}
        aria-controls={open ? popoverId : undefined}
        aria-expanded={open}
        title="Appearance and colour look"
        aria-label="Appearance and colour look"
        className="h-8 w-8 grid place-items-center rounded-md bg-ink-800 hover:bg-ink-750 text-ink-300"
      >
        <Palette className="w-3.5 h-3.5 text-signal-300" />
      </button>
      {open && (
        <div id={popoverId} role="group" aria-label="Appearance and colour look" className="desktop-look-popover glass modal-pop absolute right-0 top-full mt-2 w-64 rounded-xl p-2 z-50">
          <fieldset className="desktop-appearance-options">
            <legend className="eyebrow px-2 pt-1 pb-1.5">Appearance</legend>
            <div className="desktop-appearance-segments">
              {([{ id: 'system', label: 'System', Icon: Monitor }, { id: 'light', label: 'Light', Icon: Sun }, { id: 'dark', label: 'Dark', Icon: Moon }] as const).map(({ id, label, Icon }) => (
                <label key={id}>
                  <input className="sr-only" type="radio" name={popoverId} value={id} checked={appearance === id}
                    onChange={() => { setAppearance(id); applyAppearance(id) }} />
                  <span><Icon size={14} aria-hidden="true" />{label}</span>
                </label>
              ))}
            </div>
          </fieldset>
          <div className="eyebrow px-2 pt-1 pb-1.5">Colour look</div>
          {LOOKS.map((l) => (
            <button
              key={l.id}
              aria-pressed={look === l.id}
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
