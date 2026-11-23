import React, { useState } from 'react'
import { X, FolderOpen, Film, ArrowRight } from 'lucide-react'

interface OpenLocalModalProps {
  isOpen: boolean
  onClose: () => void
  onLoadPath: (path: string) => void
}

// The paths opened here before, newest first, kept in this browser only.
const RECENT_KEY = 'vse:recent-paths'
const RECENT_MAX = 6

function loadRecent(): string[] {
  try {
    const list = JSON.parse(localStorage.getItem(RECENT_KEY) || '[]')
    return Array.isArray(list) ? list.filter((p): p is string => typeof p === 'string').slice(0, RECENT_MAX) : []
  } catch {
    return []
  }
}

function rememberRecent(path: string): void {
  try {
    localStorage.setItem(RECENT_KEY, JSON.stringify([path, ...loadRecent().filter((p) => p !== path)].slice(0, RECENT_MAX)))
  } catch {
    /* non-fatal: the list is only a convenience */
  }
}

export const OpenLocalModal: React.FC<OpenLocalModalProps> = ({
  isOpen,
  onClose,
  onLoadPath,
}) => {
  const recent = isOpen ? loadRecent() : []
  const [filePath, setFilePath] = useState<string>(() => loadRecent()[0] || '')

  if (!isOpen) return null

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault()
    if (filePath.trim()) {
      rememberRecent(filePath.trim())
      onLoadPath(filePath.trim())
      onClose()
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center modal-backdrop bg-ink-950/75 backdrop-blur-md p-4 select-none">
      <div className="glass modal-pop rounded-2xl w-full max-w-lg overflow-hidden">
        <div className="p-4 border-b border-ink-700 flex items-center justify-between bg-ink-925">
          <div className="flex items-center gap-2">
            <FolderOpen className="w-4 h-4 text-signal-400" />
            <h3 className="h-title">Open Video from System Path</h3>
          </div>
          <button
            onClick={onClose}
            className="p-1 rounded-lg hover:bg-ink-800 text-ink-400 hover:text-white transition"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="p-5 space-y-4">
          <div className="space-y-1.5">
            <label className="text-xs text-ink-400 font-medium">Absolute Video Path</label>
            <input
              type="text"
              value={filePath}
              onChange={(e) => setFilePath(e.target.value)}
              placeholder="/home/you/Videos/my_video.mp4"
              className="w-full bg-ink-925 text-xs text-white p-2.5 rounded-xl border border-ink-800 focus:outline-none focus:border-signal-500 font-mono"
            />
          </div>

          {recent.length > 0 && <div className="space-y-1.5">
            <span className="text-[11px] text-ink-500 font-semibold uppercase">Recent Files</span>
            <div className="space-y-1">
              {recent.map((p, idx) => (
                <button
                  key={idx}
                  type="button"
                  onClick={() => setFilePath(p)}
                  className="w-full text-left p-2 rounded-lg bg-ink-900/60 hover:bg-ink-800 border border-ink-800/80 text-[11px] font-mono text-ink-300 truncate flex items-center gap-2 transition"
                >
                  <Film className="w-3.5 h-3.5 text-ink-500 shrink-0" />
                  <span className="truncate">{p}</span>
                </button>
              ))}
            </div>
          </div>}

          <div className="pt-2 flex justify-end gap-2">
            <button
              type="button"
              onClick={onClose}
              className="px-4 py-2 rounded-xl text-xs font-semibold text-ink-400 hover:bg-ink-800 transition"
            >
              Cancel
            </button>
            <button
              type="submit"
              className="px-5 py-2 rounded-xl bg-signal-600 hover:bg-signal-500 text-white text-xs font-bold transition flex items-center gap-1.5 shadow-lg shadow-signal-600/30"
            >
              Load Video
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </form>
      </div>
    </div>
  )
}
