import { useEffect, useState } from 'react'
import type { EffectsCatalog, EditState } from '../types'

let cached: EffectsCatalog | null = null
let pending: Promise<EffectsCatalog> | null = null

/** The looks / effects / audio-preset catalog served by backend/effects.py. */
export function useEffectsCatalog(): EffectsCatalog | null {
  const [data, setData] = useState<EffectsCatalog | null>(cached)
  useEffect(() => {
    if (cached) return
    pending ??= fetch('/api/effects/catalog').then((r) => r.json())
    let live = true
    pending
      .then((d) => {
        cached = d
        if (live) setData(d)
      })
      .catch(() => {
        pending = null
      })
    return () => {
      live = false
    }
  }, [])
  return data
}

/**
 * CSS approximation of the export's colour pipeline for the live preview.
 * It will not match ffmpeg pixel for pixel, but it moves the same way:
 * basic sliders → look (blended by strength) → fine adjustments → effects.
 */
export function previewFilter(edit: EditState, catalog: EffectsCatalog | null): string {
  const parts: string[] = []
  const f = edit.filters
  if (Math.abs(f.brightness) > 0.001) parts.push(`brightness(${(1 + f.brightness).toFixed(3)})`)
  if (Math.abs(f.contrast - 1) > 0.001) parts.push(`contrast(${f.contrast.toFixed(3)})`)
  const sat = f.saturation * (1 - f.grayscale)
  if (Math.abs(sat - 1) > 0.001) parts.push(`saturate(${sat.toFixed(3)})`)
  if (f.blur > 0.01) parts.push(`blur(${f.blur}px)`)

  const look = catalog?.looks.find((l) => l.id === edit.look)
  if (look?.css) parts.push(scaleCss(look.css, edit.lookStrength ?? 1))

  const a = edit.adjust
  if (a) {
    if (a.temperature > 0.01) parts.push(`sepia(${(a.temperature * 0.35).toFixed(3)})`)
    if (a.temperature < -0.01) parts.push(`hue-rotate(${(a.temperature * -15).toFixed(1)}deg)`)
    if (Math.abs(a.hue) > 0.5) parts.push(`hue-rotate(${a.hue.toFixed(1)}deg)`)
    if (Math.abs(a.vibrance) > 0.01) parts.push(`saturate(${(1 + a.vibrance * 0.5).toFixed(3)})`)
    if (Math.abs(a.gamma - 1) > 0.01) parts.push(`brightness(${(0.8 + a.gamma * 0.2).toFixed(3)})`)
    if (a.fade > 0.01) parts.push(`contrast(${(1 - a.fade * 0.25).toFixed(3)})`)
    if (Math.abs(a.shadows) > 0.01 || Math.abs(a.highlights) > 0.01)
      parts.push(`brightness(${(1 + (a.shadows + a.highlights) * 0.08).toFixed(3)})`)
    if (a.sharpen > 0.01) parts.push(`contrast(${(1 + a.sharpen * 0.08).toFixed(3)})`)
  }
  for (const [id, amount] of Object.entries(edit.effects || {})) {
    if (amount <= 0.01) continue
    const fx = catalog?.video_effects.find((e) => e.id === id)
    if (fx?.css) parts.push(scaleCss(fx.css, amount))
  }
  return parts.join(' ')
}

/** Move every CSS filter function's argument toward its neutral value. */
function scaleCss(css: string, strength: number): string {
  const k = Math.max(0, Math.min(1, strength))
  return css.replace(/([a-z-]+)\(([-\d.]+)(deg|px)?\)/g, (_m, fn: string, raw: string, unit = '') => {
    const v = parseFloat(raw)
    const neutral = ['brightness', 'contrast', 'saturate'].includes(fn) ? 1 : 0
    return `${fn}(${(neutral + (v - neutral) * k).toFixed(3)}${unit})`
  })
}
