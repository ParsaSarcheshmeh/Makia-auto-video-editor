import React, { useRef } from 'react'
import { Film, Image as ImageIcon, Music, Plus, Trash2, Upload } from 'lucide-react'
import { assetDrag } from '../../lib/assets'
import { thumbUrl } from '../../lib/media'
import type { MediaItem } from '../../lib/media'
import { btn } from '../ui'
import type { StudioCtx } from './types'
import { Block } from './ui'

const fmt = (s: number) => (s > 0 ? `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, '0')}` : 'picture')

/** The project's files. Drag one onto the timeline, or use the buttons; add more with Import or by dropping files here. */
export const MediaBin: React.FC<{ ctx: StudioCtx }> = ({ ctx }) => {
  const input = useRef<HTMLInputElement>(null)
  return (
    <Block icon={<Film className="w-4 h-4" />} title="Media" hint={`${ctx.media.length} file${ctx.media.length === 1 ? '' : 's'} · drag onto the timeline`}>
      <div
        onDragOver={(e) => e.dataTransfer.types.includes('Files') && e.preventDefault()}
        onDrop={(e) => {
          if (e.dataTransfer.files.length) {
            e.preventDefault()
            ctx.importMedia(e.dataTransfer.files)
          }
        }}
        className="space-y-1.5"
      >
        <input ref={input} type="file" multiple accept="video/*,image/*,audio/*" className="hidden" onChange={(e) => { if (e.target.files?.length) ctx.importMedia(e.target.files); e.target.value = '' }} />
        <button onClick={() => input.current?.click()} className={`${btn.soft} w-full py-2 text-[11px] flex items-center justify-center gap-1.5`}>
          <Upload className="w-3.5 h-3.5 text-signal-400" /> Import videos, pictures or sounds
        </button>
        {ctx.media.map((m: MediaItem) => (
          <div key={m.id} {...assetDrag({ type: 'media', item: m })} className="flex items-center gap-2 rounded-lg border border-ink-800 bg-ink-925 p-1.5 cursor-grab" title="Drag onto the timeline">
            {m.kind === 'audio' ? (
              <div className="w-10 h-10 rounded bg-emerald-600/20 flex items-center justify-center text-emerald-300 shrink-0"><Music className="w-4 h-4" /></div>
            ) : (
              <img src={thumbUrl(m)} alt="" draggable={false} className="w-10 h-10 rounded object-cover bg-black shrink-0" loading="lazy" />
            )}
            <div className="flex-1 min-w-0">
              <div className="text-[11px] text-ink-200 truncate" dir="auto">{m.name}</div>
              <div className="text-[10px] text-ink-500 flex items-center gap-1">{m.kind === 'image' ? <ImageIcon className="w-3 h-3" /> : m.kind === 'audio' ? <Music className="w-3 h-3" /> : <Film className="w-3 h-3" />}{fmt(m.duration)}{m.width ? ` · ${m.width}×${m.height}` : ''}</div>
            </div>
            <button onClick={() => ctx.addMedia(m, m.kind === 'audio' ? 'audio' : 'video')} className="p-1.5 rounded bg-signal-600 hover:bg-signal-500 text-white" title={m.kind === 'audio' ? 'Add as a sound at the playhead' : 'Add to the main track at the playhead'}><Plus className="w-3.5 h-3.5" /></button>
            {m.kind !== 'audio' && <button onClick={() => ctx.addMedia(m, 'layer')} className="px-1.5 py-1 rounded bg-ink-800 hover:bg-ink-700 text-[10px] text-ink-200" title="Put it on a video track above the main one (picture in picture, blending, masks, keyframes)">Track</button>}
            {m.kind !== 'audio' && <button onClick={() => ctx.addMedia(m, 'overlay')} className="px-1.5 py-1 rounded bg-ink-800 hover:bg-ink-700 text-[10px] text-ink-200" title="Put it on top of the video as a simple picture layer">Over</button>}
            <button onClick={() => ctx.removeMedia(m.id)} className="p-1 text-ink-500 hover:text-rose-400" aria-label={`Remove ${m.name} from the list`}><Trash2 className="w-3 h-3" /></button>
          </div>
        ))}
        {ctx.media.length === 0 && <p className="text-[10px] text-ink-500">Open a video, or import files. Dropping files from your computer here also works.</p>}
      </div>
    </Block>
  )
}
