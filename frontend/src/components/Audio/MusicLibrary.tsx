import React, { useEffect, useRef, useState } from 'react'
import { X, Search, Play, Pause, Plus, Loader2, Music, Zap, FolderOpen, ExternalLink, AlertTriangle, Sparkles } from 'lucide-react'
import type { MusicResult } from '../../types'
import { getJSON, postJSON } from '../../lib/api'
import { toast } from '../../lib/toast'
import { Chip } from '../ui'
import { Select } from '../Select'

export interface LibraryPick {
  path: string
  url: string
  name: string
  duration: number
  kind: 'music' | 'sfx' | 'audio'
  credit?: string
}

interface MusicLibraryProps {
  isOpen: boolean
  initialTab: 'music' | 'sfx' | 'mine' | 'ai'
  /** The AI music generator, shown as the library's fourth tab. */
  aiTab?: React.ReactNode
  onClose: () => void
  onPick: (pick: LibraryPick) => void
}

interface Mood {
  id: string
  label: string
}

interface LocalAudio {
  path: string
  name: string
  url: string
  size_bytes: number
}

const fmtDur = (s: number) => (s > 0 ? `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, '0')}` : '–')

/**
 * Free music and sound-effects browser. Searches Openverse (Jamendo,
 * Freesound, Wikimedia) and ccMixter through the backend, previews a track by
 * downloading it once into the studio (the same file is then used for the
 * export), and hands the chosen file to the Audio tab with its credit line.
 */
export const MusicLibrary: React.FC<MusicLibraryProps> = ({ isOpen, initialTab, aiTab, onClose, onPick }) => {
  const [tab, setTab] = useState<'music' | 'sfx' | 'mine' | 'ai'>(initialTab)
  const [moods, setMoods] = useState<{ moods: Mood[]; sfx: Mood[] }>({ moods: [], sfx: [] })
  const [mood, setMood] = useState<string>('happy')
  const [query, setQuery] = useState('')
  const [usage, setUsage] = useState<'personal' | 'any'>('personal')
  const [results, setResults] = useState<MusicResult[]>([])
  const [errors, setErrors] = useState<string[]>([])
  const [page, setPage] = useState(1)
  const [loading, setLoading] = useState(false)
  const [local, setLocal] = useState<LocalAudio[]>([])
  const [playing, setPlaying] = useState<string | null>(null)
  const [fetching, setFetching] = useState<string | null>(null)
  const audio = useRef<HTMLAudioElement | null>(null)
  const fetched = useRef<Map<string, { path: string; url: string; duration: number }>>(new Map())

  useEffect(() => {
    if (isOpen) setTab(initialTab)
  }, [isOpen, initialTab])

  useEffect(() => {
    getJSON('/api/music/catalog')
      .then((d) => setMoods({ moods: d.moods, sfx: d.sfx }))
      .catch(() => undefined)
  }, [])

  const search = async (opts: { q?: string; mood?: string; page?: number } = {}) => {
    if (tab === 'mine' || tab === 'ai') return
    setLoading(true)
    setErrors([])
    const p = opts.page ?? 1
    try {
      const params = new URLSearchParams({
        q: opts.q ?? query,
        mood: opts.mood ?? mood,
        kind: tab,
        page: String(p),
        usage,
      })
      const data = await getJSON<{ results: MusicResult[]; errors: string[] }>(`/api/music/search?${params}`)
      setResults((prev) => (p > 1 ? [...prev, ...data.results] : data.results))
      setErrors(data.errors || [])
      setPage(p)
    } catch (err) {
      setErrors([String(err instanceof Error ? err.message : err)])
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    if (!isOpen) return
    if (tab === 'ai') return
    if (tab === 'mine') {
      getJSON<LocalAudio[]>('/api/library/audio').then(setLocal).catch(() => setLocal([]))
      return
    }
    const first = tab === 'sfx' ? moods.sfx[0]?.id || 'whoosh' : 'happy'
    setMood(first)
    setQuery('')
    search({ q: '', mood: first })
    // Re-search when the tab / licence mode changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isOpen, tab, usage, moods.sfx.length])

  useEffect(() => {
    if (!isOpen) {
      audio.current?.pause()
      setPlaying(null)
    }
  }, [isOpen])

  const ensureLocal = async (r: MusicResult) => {
    const hit = fetched.current.get(r.id)
    if (hit) return hit
    setFetching(r.id)
    try {
      const data = await postJSON<{ path: string; url: string; duration: number }>('/api/music/fetch', { url: r.url, title: r.title })
      fetched.current.set(r.id, data)
      return data
    } finally {
      setFetching(null)
    }
  }

  const togglePreview = async (id: string, getUrl: () => Promise<string>) => {
    if (playing === id) {
      audio.current?.pause()
      setPlaying(null)
      return
    }
    try {
      const url = await getUrl()
      if (!audio.current) audio.current = new Audio()
      audio.current.src = url
      audio.current.onended = () => setPlaying(null)
      await audio.current.play()
      setPlaying(id)
    } catch (err) {
      toast.error(`Preview failed: ${err instanceof Error ? err.message : err}`)
    }
  }

  const add = async (r: MusicResult) => {
    try {
      const file = await ensureLocal(r)
      onPick({
        path: file.path,
        url: file.url,
        name: `${r.title} — ${r.creator}`,
        duration: file.duration || r.duration,
        kind: tab === 'sfx' ? 'sfx' : 'music',
        credit: r.needs_credit ? r.attribution : undefined,
      })
      toast.success(`Added “${r.title}”`)
    } catch (err) {
      toast.error(`Could not add: ${err instanceof Error ? err.message : err}`)
    }
  }

  if (!isOpen) return null
  const chips = tab === 'sfx' ? moods.sfx : moods.moods

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center modal-backdrop bg-ink-950/75 backdrop-blur-md p-2 md:p-4" onClick={onClose}>
      <div
        className="glass modal-pop rounded-2xl w-full max-w-2xl h-[88vh] flex flex-col overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="p-3 border-b border-ink-700 flex items-center gap-2 bg-ink-900">
          <div className="w-8 h-8 rounded-lg bg-emerald-500/20 text-emerald-400 flex items-center justify-center">
            <Music className="w-4 h-4" />
          </div>
          <div className="flex-1 min-w-0">
            <h3 className="h-title">Free music & sound effects</h3>
            <p className="text-[11px] text-ink-400 truncate">Creative Commons tracks from Jamendo, Freesound, Wikimedia and ccMixter</p>
          </div>
          <button onClick={onClose} className="p-1.5 rounded-lg hover:bg-ink-800 text-ink-400 hover:text-white" aria-label="Close">
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-3 space-y-2 border-b border-ink-700">
          <div className="flex gap-1">
            <Chip active={tab === 'music'} onClick={() => setTab('music')} className="flex items-center gap-1">
              <Music className="w-3 h-3" /> Music
            </Chip>
            <Chip active={tab === 'sfx'} onClick={() => setTab('sfx')} className="flex items-center gap-1">
              <Zap className="w-3 h-3" /> Sound effects
            </Chip>
            <Chip active={tab === 'mine'} onClick={() => setTab('mine')} className="flex items-center gap-1">
              <FolderOpen className="w-3 h-3" /> On this computer
            </Chip>
            <Chip active={tab === 'ai'} onClick={() => setTab('ai')} className="flex items-center gap-1">
              <Sparkles className="w-3 h-3" /> Make with AI
            </Chip>
            {tab !== 'mine' && tab !== 'ai' && (
              <Select<'personal' | 'any'>
                value={usage}
                onChange={setUsage}
                className="ml-auto bg-ink-850 border border-ink-700 rounded px-1.5 py-0.5 text-[10px] text-ink-300"
                title="Which licences to include"
                ariaLabel="Which licences to include"
                options={[{ value: 'personal', label: 'Family / personal use' }, { value: 'any', label: 'Any use (commercial OK)' }]}
              />
            )}
          </div>
          {tab !== 'mine' && tab !== 'ai' && (
            <>
              <form
                className="flex gap-1.5"
                onSubmit={(e) => {
                  e.preventDefault()
                  search({ q: query })
                }}
              >
                <div className="flex-1 flex items-center gap-1.5 bg-ink-950 border border-ink-700 rounded-lg px-2">
                  <Search className="w-3.5 h-3.5 text-ink-500" />
                  <input
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                    placeholder={tab === 'sfx' ? 'Search sounds: door, car, rain…' : 'Search music: guitar, epic, piano…'}
                    className="flex-1 bg-transparent py-1.5 text-xs outline-none"
                  />
                </div>
                <button className="px-3 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-xs font-semibold text-white">Search</button>
              </form>
              <div className="flex flex-wrap gap-1 max-h-16 overflow-y-auto">
                {chips.map((m) => (
                  <Chip
                    key={m.id}
                    active={!query && mood === m.id}
                    onClick={() => {
                      setMood(m.id)
                      setQuery('')
                      search({ q: '', mood: m.id })
                    }}
                  >
                    {m.label}
                  </Chip>
                ))}
              </div>
            </>
          )}
        </div>

        <div className="flex-1 overflow-y-auto p-2 space-y-1">
          {tab === 'ai' && <div className="p-1">{aiTab}</div>}
          {tab !== 'ai' && errors.length > 0 && (
            <div className="p-2 rounded-lg bg-amber-500/10 border border-amber-500/30 text-[11px] text-amber-200 flex gap-2">
              <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
              <span>Some sources did not answer: {errors.join(' · ')}</span>
            </div>
          )}
          {tab === 'ai' ? null : tab === 'mine'
            ? local.map((f) => (
                <div key={f.path} className="flex items-center gap-2 p-2 rounded-lg hover:bg-white/5">
                  <button
                    onClick={() => togglePreview(f.path, async () => f.url)}
                    className="w-8 h-8 rounded-full bg-ink-800 flex items-center justify-center text-emerald-300 shrink-0"
                  >
                    {playing === f.path ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5 ml-0.5" />}
                  </button>
                  <div className="flex-1 min-w-0 text-xs text-ink-200 truncate">{f.name}</div>
                  <span className="text-[10px] text-ink-500 font-mono">{(f.size_bytes / 1048576).toFixed(1)} MB</span>
                  <button
                    onClick={async () => {
                      const info = await postJSON<{ duration: number }>('/api/media/info', { path: f.path }).catch(() => ({ duration: 0 }))
                      onPick({ path: f.path, url: f.url, name: f.name, duration: info.duration, kind: 'audio' })
                      toast.success('Added to the audio tracks')
                    }}
                    className="px-2.5 py-1 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-[11px] font-semibold text-white flex items-center gap-1"
                  >
                    <Plus className="w-3 h-3" /> Add
                  </button>
                </div>
              ))
            : results.map((r) => (
                <div key={r.id} className="flex items-center gap-2 p-2 rounded-lg hover:bg-white/5">
                  <button
                    onClick={() => togglePreview(r.id, async () => (await ensureLocal(r)).url)}
                    disabled={fetching !== null && fetching !== r.id}
                    className="w-8 h-8 rounded-full bg-ink-800 flex items-center justify-center text-emerald-300 shrink-0 disabled:opacity-40"
                    aria-label="Preview"
                  >
                    {fetching === r.id ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    ) : playing === r.id ? (
                      <Pause className="w-3.5 h-3.5" />
                    ) : (
                      <Play className="w-3.5 h-3.5 ml-0.5" />
                    )}
                  </button>
                  <div className="flex-1 min-w-0">
                    <div className="text-xs text-ink-100 truncate" dir="auto">
                      {r.title}
                    </div>
                    <div className="text-[10px] text-ink-500 truncate">
                      {r.creator} · {r.source}
                      {r.genres.length > 0 && ` · ${r.genres.join(', ')}`}
                    </div>
                  </div>
                  <span
                    className={`text-[9px] px-1.5 py-0.5 rounded font-mono ${
                      r.commercial_ok ? 'bg-emerald-500/15 text-emerald-300' : 'bg-sky-500/15 text-sky-300'
                    }`}
                    title={r.commercial_ok ? 'Free for any use' : 'Free for non-commercial (family/personal) use'}
                  >
                    {r.license_label}
                  </span>
                  <span className="text-[10px] text-ink-400 font-mono w-9 text-right">{fmtDur(r.duration)}</span>
                  {r.page_url && (
                    <a href={r.page_url} target="_blank" rel="noreferrer noopener" className="text-ink-500 hover:text-white" title="Open the original page">
                      <ExternalLink className="w-3.5 h-3.5" />
                    </a>
                  )}
                  <button
                    onClick={() => add(r)}
                    disabled={fetching !== null}
                    className="px-2.5 py-1 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-[11px] font-semibold text-white flex items-center gap-1 disabled:opacity-50"
                  >
                    <Plus className="w-3 h-3" /> Add
                  </button>
                </div>
              ))}
          {loading && (
            <div className="py-6 flex justify-center text-ink-400">
              <Loader2 className="w-5 h-5 animate-spin" />
            </div>
          )}
          {!loading && tab !== 'mine' && results.length > 0 && (
            <button onClick={() => search({ page: page + 1 })} className="w-full py-2 text-[11px] text-ink-400 hover:text-white">
              Load more
            </button>
          )}
          {!loading && tab !== 'mine' && results.length === 0 && errors.length === 0 && (
            <p className="text-center text-xs text-ink-500 py-8">No results — try another word.</p>
          )}
          {tab === 'mine' && local.length === 0 && (
            <p className="text-center text-xs text-ink-500 py-8">Audio you upload, record or download appears here.</p>
          )}
        </div>
        <div className="px-3 py-2 border-t border-ink-700 text-[10px] text-ink-500">
          Tracks marked CC BY need a credit line — the Audio tab collects them so you can paste them in your post.
        </div>
      </div>
    </div>
  )
}
