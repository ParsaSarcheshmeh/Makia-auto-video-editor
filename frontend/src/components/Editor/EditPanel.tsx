import React from 'react'
import {
  Scissors,
  Volume2,
  Crop,
  RotateCw,
  FlipHorizontal2,
  FlipVertical2,
  Download,
  Camera,
  Frame,
} from 'lucide-react'
import type { AudioTrack, EditCanvas, EditOutput, EditState, PictureOverlay, TextOverlay } from '../../types'
import { computeTiming, fmtTime as fmt } from '../../lib/timing'
import { Chip, PanelShell, Section, Slider, Toggle } from '../ui'
import { Select } from '../Select'

interface EditPanelProps {
  duration: number
  currentTime: number
  getSourceSize: () => { w: number; h: number }
  edit: EditState
  overlays: PictureOverlay[]
  texts: TextOverlay[]
  tracks: AudioTrack[]
  onEditPatch: (patch: Partial<EditState>) => void
  onExport: () => void
  onSnapshot: () => void
  isProcessing: boolean
}

const RATIOS: { id: EditCanvas['ratio']; label: string }[] = [
  { id: 'original', label: 'Original' },
  { id: '9:16', label: '9:16 Reels' },
  { id: '1:1', label: '1:1' },
  { id: '4:5', label: '4:5 Post' },
  { id: '16:9', label: '16:9 YouTube' },
  { id: '4:3', label: '4:3' },
  { id: '3:4', label: '3:4' },
  { id: '21:9', label: '21:9 Cinema' },
]

const FORMATS: { id: EditOutput['format']; label: string; hint: string }[] = [
  { id: 'mp4', label: 'MP4', hint: 'Plays everywhere (Telegram, Instagram, WhatsApp)' },
  { id: 'webm', label: 'WebM', hint: 'Small web video' },
  { id: 'gif', label: 'GIF', hint: 'Silent looping animation (max 720p, 24 fps)' },
  { id: 'mp3', label: 'MP3', hint: 'Only the sound, with all audio edits' },
  { id: 'wav', label: 'WAV', hint: 'Lossless sound only' },
]

export const EditPanel: React.FC<EditPanelProps> = ({
  duration,
  currentTime,
  getSourceSize,
  edit,
  overlays,
  texts,
  tracks,
  onEditPatch,
  onExport,
  onSnapshot,
  isProcessing,
}) => {
  const end = edit.trimEnd > edit.trimStart ? edit.trimEnd : duration
  // Upper bound for time fields: the duration when known, unbounded while the
  // metadata is still probing (duration === 0).
  const timeMax = duration > 0 ? duration : Number.POSITIVE_INFINITY
  const timing = computeTiming(edit, duration || 1)
  const outLen = timing.final

  const setCropPreset = (ratio: number | null) => {
    if (!ratio) {
      onEditPatch({ crop: { x: 0, y: 0, w: 100, h: 100 } })
      return
    }
    const { w: sourceW, h: sourceH } = getSourceSize()
    // Dims are not known yet (metadata still probing) — leave the crop alone
    // instead of silently resetting it.
    if (!sourceW || !sourceH) return
    const srcRatio = sourceW / sourceH
    let w = 100
    let h = 100
    if (srcRatio > ratio) w = (ratio / srcRatio) * 100
    else h = (srcRatio / ratio) * 100
    onEditPatch({ crop: { x: (100 - w) / 2, y: (100 - h) / 2, w, h } })
  }

  const pct = (v: number) => `${Math.round(v * 100)}%`
  const pctBand = (a: number, b: number) => {
    const span = Math.max(0.001, duration)
    return {
      left: `${(Math.max(0, a) / span) * 100}%`,
      width: `${((Math.min(duration, b) - Math.max(0, a)) / span) * 100}%`,
    }
  }
  const canvas = edit.canvas
  const output = edit.output
  const patchCanvas = (p: Partial<EditCanvas>) => onEditPatch({ canvas: { ...canvas, ...p } })
  const patchOutput = (p: Partial<EditOutput>) => onEditPatch({ output: { ...output, ...p } })

  return (
    <PanelShell>
      {/* Timeline strip */}
      <div className="rounded-xl border border-ink-800 bg-ink-925 p-2 space-y-1.5">
        <div className="relative h-11 rounded-md bg-ink-900 overflow-hidden">
          <div className="absolute inset-0 bg-ink-800/60" />
          <div className="absolute inset-y-0 left-0 bg-black/60" style={{ width: `${(edit.trimStart / Math.max(0.001, duration)) * 100}%` }} />
          <div className="absolute inset-y-0 right-0 bg-black/60" style={{ width: `${((duration - end) / Math.max(0.001, duration)) * 100}%` }} />
          {edit.cuts.map((c, i) => (
            <div
              key={i}
              className="absolute inset-y-0 bg-rose-500/45 border-x border-rose-400/70"
              style={pctBand(c[0], c[1])}
              title={`Cut ${fmt(c[0])} → ${fmt(c[1])}`}
            />
          ))}
          {overlays.map((o) => (
            <div key={o.id} className="absolute top-0 h-1/3 bg-amber-400/70" style={pctBand(o.start, o.end)} />
          ))}
          {texts.map((t) => (
            <div key={t.id} className="absolute top-1/3 h-1/3 bg-fuchsia-400/70" style={pctBand(t.start, t.end)} />
          ))}
          {tracks.map((t) => (
            <div
              key={t.id}
              className="absolute bottom-0 h-1/3 bg-emerald-400/70"
              style={pctBand(t.start, t.start + (t.duration || Math.max(0, t.mediaDuration - t.trimIn)))}
            />
          ))}
          {edit.freezes.map((f, i) => (
            <div key={i} className="absolute inset-y-0 w-0.5 bg-cyan-300" style={{ left: `${(f.at / Math.max(0.001, duration)) * 100}%` }} />
          ))}
          <div
            className="absolute inset-y-0 w-px bg-white shadow"
            style={{ left: `${duration > 0 ? (currentTime / duration) * 100 : 0}%` }}
          />
        </div>
        <p className="text-[10px] text-ink-500 flex justify-between font-mono">
          <span className="text-rose-400">cut</span>
          <span className="text-amber-400">layer</span>
          <span className="text-fuchsia-400">title</span>
          <span className="text-emerald-400">audio</span>
          <span className="text-cyan-300">freeze</span>
        </p>
      </div>

      {/* Trim */}
      <div>
        <h2 className="h-title flex items-center gap-2">
          <Scissors className="w-4 h-4 text-signal-400" /> Export range (In / Out)
        </h2>
        <label className="mt-3 block text-[11px] text-ink-400">
          <span className="flex justify-between">
            <span>In {fmt(edit.trimStart)}</span>
            <button
              className="text-signal-400 hover:text-signal-300"
              onClick={() => onEditPatch({ trimStart: Math.max(0, Math.min(currentTime, end - 0.1)) })}
            >
              ⤫ set to playhead
            </button>
          </span>
          <input
            type="range"
            min={0}
            max={duration || 1}
            step={0.05}
            value={edit.trimStart}
            onChange={(e) => onEditPatch({ trimStart: Math.max(0, Math.min(parseFloat(e.target.value), end - 0.1)) })}
            className="w-full accent-signal-500"
          />
        </label>
        <label className="mt-2 block text-[11px] text-ink-400">
          <span className="flex justify-between">
            <span>Out {fmt(end)}</span>
            <button
              className="text-signal-400 hover:text-signal-300"
              onClick={() => onEditPatch({ trimEnd: Math.min(timeMax, Math.max(0, Math.max(currentTime, edit.trimStart + 0.1))) })}
            >
              ⤫ set to playhead
            </button>
          </span>
          <input
            type="range"
            min={0}
            max={duration || 1}
            step={0.05}
            value={end}
            onChange={(e) =>
              onEditPatch({ trimEnd: Math.min(timeMax, Math.max(0, Math.max(parseFloat(e.target.value), edit.trimStart + 0.1))) })
            }
            className="w-full accent-signal-500"
          />
        </label>
        <p className="text-[11px] text-ink-500 mt-1">
          Keeps {(end - edit.trimStart).toFixed(2)}s → exports{' '}
          <span className="text-signal-300 font-mono">{outLen.toFixed(2)}s</span>
        </p>
      </div>

      <div className="rounded-xl border border-signal-500/30 bg-signal-500/5 p-3 text-[11px] text-ink-300 leading-relaxed">
        <div className="font-bold text-white mb-1 flex items-center gap-1.5"><Scissors className="w-3.5 h-3.5 text-signal-400" /> Cutting, speed and freeze frames moved to the timeline</div>
        Split the picked clip with <b>S</b>, remove a stretch with <b>Cut out</b>, change a clip's speed or play it backwards in its own options, and hold a frame with <b>Add → Freeze frame</b>.
        Every clip has its own speed, sound, position and filters.
      </div>

      <Section icon={<Volume2 className="w-4 h-4" />} title="Original sound" accent="text-emerald-400">
        <div className="mt-2 flex justify-between items-center text-[11px]">
          <span className="text-ink-400">Volume</span>
          <span className="font-mono text-emerald-300 text-sm font-bold">{pct(edit.volume)}</span>
        </div>
        <input
          type="range"
          min={0}
          max={4}
          step={0.05}
          value={edit.volume}
          onChange={(e) => onEditPatch({ volume: parseFloat(e.target.value) })}
          className="w-full accent-emerald-500"
        />
        <div className="flex gap-1 mt-1">
          {[0, 1, 1.5, 2, 3, 4].map((g) => (
            <button
              key={g}
              onClick={() => onEditPatch({ volume: g })}
              className={`flex-1 py-1 rounded text-[10px] font-mono font-semibold transition ${
                Math.abs(edit.volume - g) < 0.01 ? 'bg-emerald-500 text-white' : 'bg-ink-800 text-ink-400 hover:text-white'
              }`}
            >
              {g === 0 ? 'Mute' : pct(g)}
            </button>
          ))}
        </div>
        <div className="grid grid-cols-2 gap-2">
          <Slider label="Fade in" value={`${edit.fadeIn.toFixed(1)}s`} min={0} max={5} step={0.1} v={edit.fadeIn} onChange={(v) => onEditPatch({ fadeIn: v })} accent="emerald" />
          <Slider label="Fade out" value={`${edit.fadeOut.toFixed(1)}s`} min={0} max={5} step={0.1} v={edit.fadeOut} onChange={(v) => onEditPatch({ fadeOut: v })} accent="emerald" />
        </div>
        <p className="text-[10px] text-ink-500 mt-1">Voice changer, EQ, music and sound effects live in the Audio tab.</p>
      </Section>

      {/* Framing */}
      <Section icon={<Frame className="w-4 h-4" />} title="Framing & canvas" accent="text-violet-400">
        <div className="flex items-center gap-1.5 mt-2">
          <Crop className="w-3.5 h-3.5 text-ink-500" />
          {[
            { label: 'Full', ratio: null },
            { label: '16:9', ratio: 16 / 9 },
            { label: '9:16', ratio: 9 / 16 },
            { label: '1:1', ratio: 1 },
            { label: '4:5', ratio: 4 / 5 },
          ].map((p) => (
            <button
              key={p.label}
              onClick={() => setCropPreset(p.ratio)}
              className="flex-1 py-1 rounded bg-ink-800 text-[10px] text-ink-300 hover:bg-signal-600 hover:text-white transition"
              title="Crop the picture itself"
            >
              {p.label}
            </button>
          ))}
        </div>
        <Slider
          label="Crop width"
          value={`${edit.crop.w.toFixed(0)}%`}
          min={10}
          max={100}
          step={1}
          v={edit.crop.w}
          onChange={(v) => onEditPatch({ crop: { ...edit.crop, w: v, x: Math.min(edit.crop.x, 100 - v) } })}
          accent="violet"
        />
        <Slider
          label="Crop height"
          value={`${edit.crop.h.toFixed(0)}%`}
          min={10}
          max={100}
          step={1}
          v={edit.crop.h}
          onChange={(v) => onEditPatch({ crop: { ...edit.crop, h: v, y: Math.min(edit.crop.y, 100 - v) } })}
          accent="violet"
        />
        <div className="grid grid-cols-2 gap-2">
          <Slider
            label="Crop left"
            value={`${edit.crop.x.toFixed(0)}%`}
            min={0}
            max={100 - edit.crop.w}
            step={1}
            v={edit.crop.x}
            onChange={(v) => onEditPatch({ crop: { ...edit.crop, x: v } })}
            accent="violet"
          />
          <Slider
            label="Crop top"
            value={`${edit.crop.y.toFixed(0)}%`}
            min={0}
            max={100 - edit.crop.h}
            step={1}
            v={edit.crop.y}
            onChange={(v) => onEditPatch({ crop: { ...edit.crop, y: v } })}
            accent="violet"
          />
        </div>

        <div className="flex items-center gap-1.5 mt-3">
          <button
            onClick={() => onEditPatch({ rotate: (edit.rotate + 90) % 360 })}
            className="flex items-center gap-1 px-2 py-1 rounded bg-ink-800 text-[10px] text-ink-300 hover:bg-signal-600 hover:text-white transition"
            title="Rotate 90°"
          >
            <RotateCw className="w-3.5 h-3.5" /> {edit.rotate}°
          </button>
          <button
            onClick={() => onEditPatch({ hflip: !edit.hflip })}
            className={`flex items-center gap-1 px-2 py-1 rounded text-[10px] transition ${
              edit.hflip ? 'bg-signal-600 text-white' : 'bg-ink-800 text-ink-300 hover:bg-signal-600'
            }`}
            title="Mirror"
          >
            <FlipHorizontal2 className="w-3.5 h-3.5" /> Mirror
          </button>
          <button
            onClick={() => onEditPatch({ vflip: !edit.vflip })}
            className={`flex items-center gap-1 px-2 py-1 rounded text-[10px] transition ${
              edit.vflip ? 'bg-signal-600 text-white' : 'bg-ink-800 text-ink-300 hover:bg-signal-600'
            }`}
            title="Flip upside down"
          >
            <FlipVertical2 className="w-3.5 h-3.5" /> Flip
          </button>
        </div>
        <Toggle
          checked={edit.stabilize}
          onChange={(v) => onEditPatch({ stabilize: v })}
          label="Stabilize shaky footage"
          hint="Smooths hand-held wobble in the export (slower render)."
        />

        <p className="text-[11px] text-ink-400 mt-3 mb-1">Canvas (aspect ratio of the export)</p>
        <div className="flex flex-wrap gap-1">
          {RATIOS.map((r) => (
            <Chip key={r.id} active={canvas.ratio === r.id} onClick={() => patchCanvas({ ratio: r.id })}>
              {r.label}
            </Chip>
          ))}
        </div>
        {canvas.ratio !== 'original' && (
          <div className="mt-2 space-y-1.5">
            <div className="flex gap-1">
              <Chip active={canvas.fit === 'fit'} onClick={() => patchCanvas({ fit: 'fit' })} className="flex-1">
                Fit whole picture
              </Chip>
              <Chip active={canvas.fit === 'fill'} onClick={() => patchCanvas({ fit: 'fill' })} className="flex-1">
                Fill (crop)
              </Chip>
            </div>
            {canvas.fit === 'fit' && (
              <>
                <div className="flex gap-1 items-center">
                  <span className="text-[10px] text-ink-500 w-16">Background</span>
                  {(['blur', 'color', 'black'] as const).map((b) => (
                    <Chip key={b} active={canvas.bg === b} onClick={() => patchCanvas({ bg: b })} className="capitalize">
                      {b}
                    </Chip>
                  ))}
                  {canvas.bg === 'color' && (
                    <input
                      type="color"
                      value={canvas.color}
                      onChange={(e) => patchCanvas({ color: e.target.value })}
                      className="w-7 h-6 rounded bg-transparent border border-ink-700 cursor-pointer"
                    />
                  )}
                </div>
                {canvas.bg === 'blur' && (
                  <Slider label="Background blur" value={pct(canvas.blur)} min={0} max={1} step={0.05} v={canvas.blur} onChange={(v) => patchCanvas({ blur: v })} accent="violet" />
                )}
              </>
            )}
          </div>
        )}
      </Section>

      {/* Export */}
      <Section icon={<Download className="w-4 h-4" />} title="Export settings" accent="text-amber-400">
        <div className="mt-2 flex flex-wrap gap-1">
          {FORMATS.map((f) => (
            <Chip key={f.id} active={output.format === f.id} onClick={() => patchOutput({ format: f.id })} title={f.hint}>
              {f.label}
            </Chip>
          ))}
        </div>
        <p className="text-[10px] text-ink-500 mt-1">{FORMATS.find((f) => f.id === output.format)?.hint}</p>
        {output.format !== 'mp3' && output.format !== 'wav' && (
          <div className="grid grid-cols-3 gap-1.5 mt-2 text-[10px] text-ink-400">
            <label>
              Size
              <Select
                value={output.resolution}
                onChange={(v) => patchOutput({ resolution: v })}
                ariaLabel="Size"
                options={[
                  { value: 'source', label: 'Original' }, { value: '480', label: '480p' }, { value: '720', label: '720p' },
                  { value: '1080', label: '1080p' }, { value: '1440', label: '1440p' }, { value: '2160', label: '4K' },
                ]}
                className="mt-0.5 w-full bg-ink-850 border border-ink-700 rounded px-1 py-1 text-[11px] text-ink-200"
              />
            </label>
            <label>
              Frame rate
              <Select
                value={output.fps}
                onChange={(v) => patchOutput({ fps: v })}
                ariaLabel="Frame rate"
                options={[{ value: 0, label: 'Original' }, { value: 24, label: '24 fps' }, { value: 30, label: '30 fps' }, { value: 60, label: '60 fps' }]}
                className="mt-0.5 w-full bg-ink-850 border border-ink-700 rounded px-1 py-1 text-[11px] text-ink-200"
              />
            </label>
            <label>
              Quality
              <Select<EditOutput['quality']>
                value={output.quality}
                onChange={(v) => patchOutput({ quality: v })}
                ariaLabel="Quality"
                options={[{ value: 'high', label: 'High' }, { value: 'medium', label: 'Medium' }, { value: 'small', label: 'Small file' }]}
                className="mt-0.5 w-full bg-ink-850 border border-ink-700 rounded px-1 py-1 text-[11px] text-ink-200"
              />
            </label>
          </div>
        )}
        <button
          onClick={onSnapshot}
          className="mt-2 w-full py-1.5 rounded-lg bg-ink-800 hover:bg-ink-700 text-[11px] text-ink-200 flex items-center justify-center gap-1.5 transition"
        >
          <Camera className="w-3.5 h-3.5 text-amber-400" /> Save this frame as PNG
        </button>
      </Section>

      <button
        onClick={onExport}
        disabled={isProcessing}
        className="mt-auto py-2.5 rounded-xl cta text-xs font-bold text-white disabled:opacity-50 disabled:shadow-none transition"
      >
        {isProcessing ? 'Exporting edit…' : `Export ${output.format.toUpperCase()} · ${outLen.toFixed(1)}s`}
      </button>
    </PanelShell>
  )
}
