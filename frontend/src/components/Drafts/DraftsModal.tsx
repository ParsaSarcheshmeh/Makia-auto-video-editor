import React, { useEffect, useState } from 'react'
import { FilePlus2, FolderOpen, Loader2, Pencil, Save, Trash2, X } from 'lucide-react'
import { deleteDraft, listDrafts, updateDraft } from '../../lib/drafts'
import type { DraftMeta } from '../../lib/drafts'
import { toast } from '../../lib/toast'
import { inputCls } from '../AI/aiUi'
import { btn } from '../ui'

const ago = (t: number) => {
  const s = Math.max(0, Date.now() / 1000 - t)
  if (s < 60) return 'just now'
  if (s < 3600) return `${Math.floor(s / 60)} min ago`
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`
  return new Date(t * 1000).toLocaleDateString()
}

interface Props {
  open: boolean
  onClose: () => void
  /** The draft the project is linked to, if any: saving updates it. */
  current: { id: string; name: string } | null
  canSave: boolean
  onSaveNew: (name: string) => Promise<void>
  onSaveCurrent: () => Promise<void>
  onOpen: (id: string) => Promise<void>
  onUnlink: (id: string) => void
}

/** The saved drafts: save the project under a name, update the open draft, open another, rename or delete. */
export const DraftsModal: React.FC<Props> = ({ open, onClose, current, canSave, onSaveNew, onSaveCurrent, onOpen, onUnlink }) => {
  const [drafts, setDrafts] = useState<DraftMeta[] | null>(null)
  const [name, setName] = useState('')
  const [busy, setBusy] = useState<string | null>(null)
  const [renaming, setRenaming] = useState<{ id: string; name: string } | null>(null)

  const refresh = () => listDrafts().then(setDrafts).catch((e) => toast.error(e instanceof Error ? e.message : 'Could not list the drafts'))
  useEffect(() => {
    if (open) {
      setDrafts(null)
      void refresh()
    }
  }, [open])
  useEffect(() => {
    if (!open) return
    const key = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  }, [open, onClose])
  if (!open) return null

  const run = async (id: string, job: () => Promise<void>) => {
    setBusy(id)
    try {
      await job()
      await refresh()
    } catch (e) {
      toast.error(e instanceof Error ? e.message : 'That did not work')
    } finally {
      setBusy(null)
    }
  }

  return (
    <div className="fixed inset-0 z-[70] flex items-center justify-center modal-backdrop bg-ink-950/75 backdrop-blur-md p-3" onClick={onClose} role="dialog" aria-modal="true" aria-label="Drafts">
      <div className="w-full max-w-xl max-h-[85vh] flex flex-col glass modal-pop rounded-2xl" onClick={(e) => e.stopPropagation()}>
        <div className="flex items-center gap-2 px-4 py-3 border-b border-ink-800">
          <Save className="w-4 h-4 text-signal-400" />
          <h2 className="flex-1 h-title">Drafts</h2>
          <button onClick={onClose} className="p-1 text-ink-400 hover:text-white" aria-label="Close"><X className="w-4 h-4" /></button>
        </div>

        <div className="p-4 space-y-2 border-b border-ink-800">
          {current && (
            <div className="flex items-center gap-2 text-[11px] text-ink-300">
              <span className="w-2 h-2 rounded-full bg-emerald-500" />
              <span className="flex-1 truncate" dir="auto">Working in “{current.name}”. It is updated by itself a few seconds after every change.</span>
              <button onClick={() => void run('current', onSaveCurrent)} disabled={!canSave || busy !== null} className={`${btn.soft} px-2.5 py-1 text-[11px]`}>Save now</button>
            </div>
          )}
          <div className="flex gap-2">
            <input value={name} onChange={(e) => setName(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && canSave && name.trim() && void run('new', async () => { await onSaveNew(name.trim()); setName('') })} placeholder={current ? 'Save a copy under a new name' : 'Name this draft'} className={inputCls} dir="auto" maxLength={80} aria-label="Draft name" />
            <button onClick={() => void run('new', async () => { await onSaveNew(name.trim()); setName('') })} disabled={!canSave || busy !== null} className={`${btn.primary} px-3 text-xs flex items-center gap-1.5 whitespace-nowrap`}>
              {busy === 'new' ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <FilePlus2 className="w-3.5 h-3.5" />} {current ? 'Save copy' : 'Save draft'}
            </button>
          </div>
          {!canSave && <p className="text-[11px] text-ink-500">Open a video first; a draft saves the video together with everything you did to it.</p>}
        </div>

        <div className="flex-1 overflow-y-auto p-3 space-y-2">
          {drafts === null && <div className="flex justify-center py-8 text-ink-500"><Loader2 className="w-5 h-5 animate-spin" /></div>}
          {drafts?.length === 0 && <p className="text-center text-xs text-ink-500 py-8">No drafts yet. Save one and it will wait here, even after you close the browser.</p>}
          {drafts?.map((d) => (
            <div key={d.id} className={`flex items-center gap-3 rounded-xl border p-2 ${current?.id === d.id ? 'border-signal-500/60 bg-signal-500/5' : 'border-ink-800 bg-ink-925'}`}>
              <img src={`/api/media/thumb?path=${encodeURIComponent(d.video_path)}&t=1&height=72`} alt="" className="w-12 h-16 rounded object-cover bg-black shrink-0" onError={(e) => ((e.target as HTMLImageElement).style.visibility = 'hidden')} />
              <div className="flex-1 min-w-0">
                {renaming?.id === d.id ? (
                  <input
                    autoFocus
                    value={renaming.name}
                    onChange={(e) => setRenaming({ id: d.id, name: e.target.value })}
                    onBlur={() => setRenaming(null)}
                    onKeyDown={(e) => {
                      if (e.key === 'Escape') setRenaming(null)
                      if (e.key === 'Enter' && renaming.name.trim()) void run(d.id, async () => { await updateDraft(d.id, { name: renaming.name.trim() }); setRenaming(null) })
                    }}
                    className={inputCls}
                    dir="auto"
                    aria-label="New name"
                  />
                ) : (
                  <div className="text-[13px] font-semibold text-white truncate" dir="auto">{d.name}</div>
                )}
                <div className="text-[10px] text-ink-500 truncate">
                  {ago(d.updated)} · {d.summary.clips} clip{d.summary.clips === 1 ? '' : 's'} · {d.summary.subtitles} subtitles · {d.summary.pictures + d.summary.titles} pictures and titles · {d.summary.sounds} sounds
                </div>
                <div className="text-[10px] text-ink-600 truncate" title={d.video_path}>{d.video_path.split('/').pop()}</div>
              </div>
              <button onClick={() => void run(d.id, async () => { await onOpen(d.id); onClose() })} disabled={busy !== null} className={`${btn.soft} p-2`} title="Open this draft" aria-label={`Open ${d.name}`}>
                {busy === d.id ? <Loader2 className="w-4 h-4 animate-spin" /> : <FolderOpen className="w-4 h-4 text-signal-400" />}
              </button>
              <button onClick={() => setRenaming({ id: d.id, name: d.name })} className="p-2 text-ink-500 hover:text-white" title="Rename" aria-label={`Rename ${d.name}`}><Pencil className="w-3.5 h-3.5" /></button>
              <button
                onClick={() => {
                  if (!window.confirm(`Delete the draft “${d.name}”? The video file is not touched.`)) return
                  void run(d.id, async () => {
                    await deleteDraft(d.id)
                    onUnlink(d.id)
                  })
                }}
                className="p-2 text-ink-500 hover:text-rose-400"
                title="Delete this draft"
                aria-label={`Delete ${d.name}`}
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
