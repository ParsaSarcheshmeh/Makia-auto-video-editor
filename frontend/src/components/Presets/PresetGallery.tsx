import React, { useState } from 'react'
import {
  Sparkles,
  Sliders,
  Save,
  Search,
  Check,
  Trash2
} from 'lucide-react'
import type { SubtitlePreset } from '../../types'
import { Select } from '../Select'

interface PresetGalleryProps {
  presets: SubtitlePreset[]
  selectedPreset: SubtitlePreset
  onSelectPreset: (preset: SubtitlePreset) => void
  onSaveCustomPreset: (preset: SubtitlePreset) => void
  onDeleteCustomPreset: (id: string) => void
  onUpdatePresetField: (field: keyof SubtitlePreset, val: any) => void
}

const CATEGORIES = [
  { id: 'all', label: 'All' },
  { id: 'lalezar', label: 'لـ Lalezar' },
  { id: 'viral', label: '🔥 Viral Shorts' },
  { id: 'clean', label: '💼 Clean' },
  { id: 'neon', label: '🌈 Neon' },
  { id: 'gaming', label: '🎮 Gaming' },
  { id: 'cinematic', label: '🎬 Cinematic' },
  { id: 'minimal', label: '⚡ Minimal' },
  { id: 'colorful', label: '🎨 Colorful' },
  { id: 'custom', label: '⭐ My Presets' },
]

type SettingRow = {
  field: string
  label: string
  kind: 'num' | 'color' | 'bool' | 'enum'
  min?: number
  max?: number
  step?: number
  unit?: string
  fallback?: number
  fallbackColor?: string
  fallbackOption?: string
  options?: string[] | 'fonts'
  /** Only shown while this other setting is switched on. */
  when?: string
}
const num = (field: string, label: string, min: number, max: number, step: number, unit = '', fallback?: number, when?: string): SettingRow => ({ field, label, kind: 'num', min, max, step, unit, fallback, when })
const color = (field: string, label: string, fallbackColor = '#ffffff', when?: string): SettingRow => ({ field, label, kind: 'color', fallbackColor, when })
const WEIGHTS = ['Regular', 'Bold', 'Black']
const ANIMATIONS = ['shifting_box', 'bouncy_pop', 'karaoke_fill', 'hormozi_flash', 'mrbeast', 'ali_abdaal', 'neon_glow', 'underline', 'typewriter', 'tilt_3d', 'cinematic', 'pastel', 'comic', 'glow_wave', 'single_word']

/** Every setting a subtitle style has, with the limits the renderer accepts. */
const SETTING_GROUPS: { title: string; rows: SettingRow[] }[] = [
  { title: 'Text', rows: [
    { field: 'font_family', label: 'Font', kind: 'enum', options: 'fonts' },
    { field: 'font_weight', label: 'Weight', kind: 'enum', options: WEIGHTS },
    num('font_size', 'Size', 30, 130, 1, 'px'),
    { field: 'text_transform', label: 'Letters', kind: 'enum', options: ['none', 'uppercase', 'capitalize'] },
    color('primary_color', 'Text colour'),
    color('active_color', 'Word being spoken', '#ffe600'),
  ] },
  { title: 'Highlighted word', rows: [
    num('important_font_size', 'Size', 30, 170, 1, 'px', 62),
    { field: 'important_font_family', label: 'Font', kind: 'enum', options: 'fonts', fallbackOption: 'Lalezar' },
    { field: 'important_font_weight', label: 'Weight', kind: 'enum', options: WEIGHTS, fallbackOption: 'Black' },
    color('important_color', 'Colour', '#ffc107'),
  ] },
  { title: 'Outline, shadow and glow', rows: [
    num('outline_width', 'Outline width', 0, 10, 0.5, 'px'),
    color('outline_color', 'Outline colour', '#000000'),
    num('shadow_size', 'Shadow size', 0, 10, 0.5, 'px'),
    color('shadow_color', 'Shadow colour', '#000000'),
    num('glow_strength', 'Glow strength', 0, 16, 1, '', 0),
    color('glow_color', 'Glow colour', '#ffffff'),
  ] },
  { title: 'Animation', rows: [
    { field: 'animation_type', label: 'Style', kind: 'enum', options: ANIMATIONS },
    num('pop_scale', 'Pop size', 1, 1.5, 0.02, 'x'),
    num('pop_duration', 'Pop time', 0.05, 0.6, 0.01, 's', 0.13),
  ] },
  { title: 'Place and lines', rows: [
    num('position_from_bottom_pct', 'From the bottom', 5, 85, 1, '%'),
    { field: 'horizontal_align', label: 'Side', kind: 'enum', options: ['left', 'center', 'right'] },
    num('max_words_per_line', 'Words per line', 1, 6, 1),
    num('line_spacing', 'Line spacing', 0.8, 2, 0.05, 'x'),
    num('word_spacing', 'Word spacing', 0, 60, 1, 'px'),
  ] },
  { title: 'Box behind the spoken word', rows: [
    { field: 'box_enabled', label: 'Show the box', kind: 'bool' },
    color('box_color', 'Box colour', '#ffe600', 'box_enabled'),
    color('box_active_text_color', 'Text inside the box', '#000000', 'box_enabled'),
    color('box_important_color', 'Box on a highlighted word', '#ffc107', 'box_enabled'),
    num('box_opacity', 'Opacity', 0, 1, 0.05, '', 1, 'box_enabled'),
    num('box_corner_radius', 'Corner radius', 0, 60, 1, 'px', 8, 'box_enabled'),
    num('box_padding_x', 'Padding sideways', 0, 60, 1, 'px', 10, 'box_enabled'),
    num('box_padding_y', 'Padding up and down', 0, 40, 1, 'px', 6, 'box_enabled'),
  ] },
  { title: 'Plate behind the whole line', rows: [
    { field: 'plate_enabled', label: 'Show the plate', kind: 'bool' },
    color('plate_color', 'Plate colour', '#000000', 'plate_enabled'),
    num('plate_opacity', 'Opacity', 0, 1, 0.05, '', 0.6, 'plate_enabled'),
    num('plate_radius', 'Corner radius', 0, 80, 1, 'px', 12, 'plate_enabled'),
    num('plate_padding_x', 'Padding sideways', 0, 120, 1, 'px', 24, 'plate_enabled'),
    num('plate_padding_y', 'Padding up and down', 0, 80, 1, 'px', 12, 'plate_enabled'),
    num('plate_border_width', 'Border width', 0, 12, 1, 'px', 0, 'plate_enabled'),
    color('plate_border_color', 'Border colour', '#ffffff', 'plate_enabled'),
  ] },
  { title: 'Bar under the line', rows: [
    { field: 'accent_enabled', label: 'Show the bar', kind: 'bool' },
    color('accent_color', 'Bar colour', '#ffe600', 'accent_enabled'),
    num('accent_height', 'Bar height', 2, 24, 1, 'px', 6, 'accent_enabled'),
  ] },
  { title: 'Emoji', rows: [
    { field: 'emoji_enabled', label: 'Show emoji', kind: 'bool' },
    { field: 'emoji_position', label: 'Where', kind: 'enum', options: ['above', 'inline', 'badge'], when: 'emoji_enabled' },
    { field: 'emoji_animation', label: 'Movement', kind: 'enum', options: ['pop', 'wiggle', 'float', 'static'], when: 'emoji_enabled' },
  ] },
]

export const PresetGallery: React.FC<PresetGalleryProps> = ({
  presets,
  selectedPreset,
  onSelectPreset,
  onSaveCustomPreset,
  onDeleteCustomPreset,
  onUpdatePresetField,
}) => {
  const [activeCategory, setActiveCategory] = useState<string>('all')
  const [searchQuery, setSearchQuery] = useState<string>('')
  const [activeTab, setActiveTab] = useState<'presets' | 'customize'>('presets')
  const [customName, setCustomName] = useState<string>('My Custom Style')
  const [visibleCount, setVisibleCount] = useState<number>(36)

  const filteredPresets = presets.filter((p) => {
    const matchesCategory =
      activeCategory === 'all'
        ? true
        : activeCategory === 'custom'
        ? p.is_custom
        : activeCategory === 'lalezar'
        ? p.font_family === 'Lalezar' || p.important_font_family === 'Lalezar'
        : p.category === activeCategory

    const matchesSearch = searchQuery
      ? p.name.toLowerCase().includes(searchQuery.toLowerCase()) ||
        (p.description || '').toLowerCase().includes(searchQuery.toLowerCase())
      : true

    return matchesCategory && matchesSearch
  })
  const shownPresets = filteredPresets.slice(0, visibleCount)

  const handleSave = () => {
    const newPreset: SubtitlePreset = {
      ...selectedPreset,
      id: `custom_${Date.now()}`,
      name: customName || 'My Custom Style',
      is_custom: true,
    }
    onSaveCustomPreset(newPreset)
    setActiveTab('presets')
    setActiveCategory('custom')
  }

  const FONTS = ['Vazirmatn', 'Lalezar', 'Anton', 'Bebas Neue', 'Montserrat', 'Inter', 'Poppins']

  return (
    <div className="w-full md:w-80 panel-in surface md:border-r flex flex-col h-full select-none shrink-0 z-10">
      {/* Top Header & Tab Switcher */}
      <div className="p-3 chrome-bar border-b flex flex-col gap-2">
        <div className="flex items-center justify-between">
          <span className="h-title flex items-center gap-2">
            <Sparkles className="w-3.5 h-3.5 text-signal-400" />
            Preset Library
          </span>

          <div className="flex items-center bg-ink-850 p-0.5 rounded-lg border border-ink-800 text-[11px]">
            <button
              onClick={() => setActiveTab('presets')}
              className={`px-2 py-0.5 rounded font-medium transition ${
                activeTab === 'presets' ? 'bg-signal-600 text-white' : 'text-ink-400 hover:text-white'
              }`}
            >
              Presets
            </button>
            <button
              onClick={() => setActiveTab('customize')}
              className={`px-2 py-0.5 rounded font-medium transition flex items-center gap-1 ${
                activeTab === 'customize' ? 'bg-signal-600 text-white' : 'text-ink-400 hover:text-white'
              }`}
            >
              <Sliders className="w-3 h-3" />
              Tune
            </button>
          </div>
        </div>

        {activeTab === 'presets' && (
          <>
            {/* Search */}
            <div className="relative">
              <Search className="w-3.5 h-3.5 absolute left-2.5 top-1/2 -translate-y-1/2 text-ink-500" />
              <input
                type="text"
                placeholder="Search 180+ styles..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                className="w-full bg-ink-850 text-xs text-ink-200 pl-8 pr-3 py-1.5 rounded-lg border border-ink-800 focus:outline-none focus:border-signal-500"
              />
            </div>

            {/* Category Pills */}
            <div className="flex items-center gap-1 overflow-x-auto py-1 scrollbar-none">
              {CATEGORIES.map((cat) => (
                <button
                  key={cat.id}
                  onClick={() => {
                    setActiveCategory(cat.id)
                    setVisibleCount(36)
                  }}
                  className={`px-2 py-0.5 rounded-full text-[10px] font-medium whitespace-nowrap transition ${
                    activeCategory === cat.id
                      ? 'bg-signal-600 text-white'
                      : 'bg-ink-800/80 text-ink-400 hover:bg-ink-700'
                  }`}
                >
                  {cat.label}
                </button>
              ))}
            </div>
          </>
        )}
      </div>

      {/* Content Body */}
      {activeTab === 'presets' ? (
        /* Presets Grid */
        <div className="flex-1 overflow-y-auto p-3 space-y-2.5">
          {shownPresets.map((p) => {
            const isSelected = p.id === selectedPreset.id
            return (
              <div
                key={p.id}
                onClick={() => onSelectPreset(p)}
                className={`p-3 rounded-xl border transition-all cursor-pointer relative overflow-hidden group ${
                  isSelected
                    ? 'bg-ink-850 border-amber-400/90 shadow-md shadow-amber-500/10'
                    : 'bg-ink-850 border-ink-800/80 hover:border-ink-700'
                }`}
              >
                <div className="flex items-center justify-between mb-2">
                  <span className="text-xs font-semibold text-ink-200 truncate max-w-[190px]">
                    {p.name}
                  </span>
                  {isSelected && (
                    <span className="w-4 h-4 rounded-full bg-amber-400 text-black flex items-center justify-center shrink-0">
                      <Check className="w-2.5 h-2.5 stroke-[3]" />
                    </span>
                  )}
                  {p.is_custom && (
                    <button
                      onClick={(e) => {
                        e.stopPropagation()
                        onDeleteCustomPreset(p.id)
                      }}
                      className="text-ink-500 hover:text-rose-400 transition"
                      title="Delete preset"
                    >
                      <Trash2 className="w-3 h-3" />
                    </button>
                  )}
                </div>

                {/* Visual Preview Box */}
                <div className="bg-ink-950 border border-ink-900 rounded-lg p-3 flex items-center justify-center">
                  <div
                    dir="rtl"
                    className="flex items-center gap-1.5 text-center"
                    style={{
                      direction: 'rtl',
                      fontFamily: p.font_family,
                      fontWeight: p.font_weight,
                      fontSize: '15px',
                    }}
                  >
                    <span
                      style={{
                        color: p.important_color || p.primary_color,
                        fontFamily: p.important_font_family || 'Lalezar',
                        fontSize: '17px',
                        WebkitTextStroke: p.outline_width > 0 ? `1px ${p.outline_color}` : 'none',
                      }}
                    >
                      راز
                    </span>
                    <span
                      className="relative px-2 py-0.5 rounded shadow"
                      style={{
                        color: p.box_enabled ? p.box_active_text_color : p.active_color,
                        backgroundColor: p.box_enabled ? p.box_color : 'transparent',
                        borderRadius: `${p.box_corner_radius * 0.5}px`,
                      }}
                    >
                      موفقیت
                    </span>
                    <span
                      style={{
                        color: p.primary_color,
                        WebkitTextStroke: p.outline_width > 0 ? `1px ${p.outline_color}` : 'none',
                      }}
                    >
                      اینه
                    </span>
                  </div>
                </div>

                <div className="text-[10px] text-ink-500 mt-1.5 flex items-center justify-between font-mono">
                  <span>{p.font_family}</span>
                  <span className="uppercase text-[9px] px-1.5 py-0.2 bg-ink-800 rounded">
                    {p.animation_type}
                  </span>
                </div>
              </div>
            )
          })}
          {visibleCount < filteredPresets.length && (
            <button
              type="button"
              onClick={() => setVisibleCount((count) => count + 36)}
              className="w-full py-2 rounded-lg bg-ink-800 text-[11px] text-ink-300 hover:bg-ink-700"
            >
              Show more ({filteredPresets.length - visibleCount} left)
            </button>
          )}
        </div>
      ) : (
        /* Fine-Tuning & Customizer Panel */
        <div className="flex-1 overflow-y-auto p-4 space-y-4 text-xs">
          {/* Every setting of a style, in groups. The limits are the ones the renderer accepts (backend/manual/looks.py FIELDS). */}
          {SETTING_GROUPS.map((group) => (
            <div key={group.title} className="space-y-2 pt-2 first:pt-0 border-t first:border-t-0 border-ink-800/80">
              <label className="text-ink-400 font-semibold uppercase text-[10px] block">{group.title}</label>
              {group.rows.filter((row) => !row.when || Boolean((selectedPreset as unknown as Record<string, unknown>)[row.when])).map((row) => {
                const value = (selectedPreset as unknown as Record<string, unknown>)[row.field]
                if (row.kind === 'num') {
                  const n: number = typeof value === "number" ? value : row.fallback ?? row.min ?? 0
                  return (
                    <div key={row.field}>
                      <div className="flex justify-between text-ink-400 mb-1">
                        <span>{row.label}</span>
                        <span className="font-mono text-ink-300">{Number.isInteger(row.step) ? Math.round(n) : n.toFixed(2)}{row.unit ?? ''}</span>
                      </div>
                      <input type="range" min={row.min} max={row.max} step={row.step} value={n}
                        onChange={(e) => onUpdatePresetField(row.field as keyof SubtitlePreset, parseFloat(e.target.value))}
                        className="w-full h-1 bg-ink-800 rounded appearance-none cursor-pointer accent-signal-500" />
                    </div>
                  )
                }
                if (row.kind === 'color') {
                  return (
                    <div key={row.field} className="flex items-center justify-between">
                      <span className="text-ink-400">{row.label}</span>
                      <input type="color" value={typeof value === 'string' && /^#[0-9a-f]{6}$/i.test(value) ? value : row.fallbackColor ?? '#ffffff'}
                        onChange={(e) => onUpdatePresetField(row.field as keyof SubtitlePreset, e.target.value)}
                        className="w-8 h-6 bg-transparent border-none cursor-pointer" />
                    </div>
                  )
                }
                if (row.kind === 'bool') {
                  return (
                    <div key={row.field} className="flex items-center justify-between">
                      <span className="text-ink-400">{row.label}</span>
                      <input type="checkbox" checked={Boolean(value)} onChange={(e) => onUpdatePresetField(row.field as keyof SubtitlePreset, e.target.checked)}
                        className="rounded accent-signal-500 w-4 h-4 cursor-pointer" />
                    </div>
                  )
                }
                const options = row.options === 'fonts' ? FONTS : row.options ?? []
                return (
                  <div key={row.field} className="flex items-center justify-between gap-2">
                    <span className="text-ink-400 shrink-0">{row.label}</span>
                    <Select value={typeof value === 'string' && value ? value : row.fallbackOption ?? options[0]}
                      onChange={(v) => onUpdatePresetField(row.field as keyof SubtitlePreset, v)}
                      ariaLabel={row.label}
                      options={options.map((o) => ({ value: o, label: o.replace(/_/g, ' '), style: row.options === 'fonts' ? { fontFamily: o } : undefined }))}
                      className="min-w-0 flex-1 max-w-[60%] bg-ink-850 text-xs text-white p-1.5 rounded-lg border border-ink-800 focus:outline-none focus:border-signal-500" />
                  </div>
                )
              })}
            </div>
          ))}

          {/* Save As Custom */}
          <div className="pt-4 border-t border-ink-800 space-y-2">
            <input
              type="text"
              placeholder="Preset Name"
              value={customName}
              onChange={(e) => setCustomName(e.target.value)}
              className="w-full bg-ink-850 text-xs text-white p-2 rounded-lg border border-ink-800 focus:outline-none focus:border-signal-500"
            />
            <button
              onClick={handleSave}
              className="w-full py-2 bg-signal-600 hover:bg-signal-500 text-white rounded-lg font-semibold flex items-center justify-center gap-1.5 transition shadow"
            >
              <Save className="w-3.5 h-3.5" />
              Save As Custom Preset
            </button>
          </div>
        </div>
      )}
    </div>
  )
}
