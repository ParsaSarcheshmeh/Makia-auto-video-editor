import React, { useState } from 'react'
import {
  X,
  Download,
  Film,
  FileText,
  CheckCircle2,
  Loader2,
  Sparkles,
  AlertTriangle
} from 'lucide-react'
import type { ProgressState } from '../types'

interface ExportModalProps {
  isOpen: boolean
  onClose: () => void
  onStartRender: (mode: 'hardsub' | 'softsub' | 'srt' | 'ass') => void
  progress: ProgressState | null
}

export const ExportModal: React.FC<ExportModalProps> = ({
  isOpen,
  onClose,
  onStartRender,
  progress,
}) => {
  const [selectedMode, setSelectedMode] = useState<'hardsub' | 'softsub' | 'srt' | 'ass'>('hardsub')

  if (!isOpen) return null

  const isRendering = Boolean(progress && !progress.done && !progress.error)
  const isFinished = Boolean(progress && progress.done && !progress.error)

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center modal-backdrop bg-ink-950/75 backdrop-blur-md p-4">
      <div className="glass modal-pop rounded-2xl w-full max-w-lg overflow-hidden select-none">
        {/* Header */}
        <div className="p-4 border-b border-ink-700 flex items-center justify-between bg-ink-900">
          <div className="flex items-center gap-2">
            <div className="w-8 h-8 rounded-lg bg-amber-500/20 text-amber-400 flex items-center justify-center">
              <Download className="w-4 h-4" />
            </div>
            <div>
              <h3 className="h-title">Export Video & Subtitles</h3>
              <p className="text-[11px] text-ink-400">Uses the graphics card when it can, the processor otherwise</p>
            </div>
          </div>

          <button
            onClick={onClose}
            disabled={isRendering}
            className="p-1.5 rounded-lg hover:bg-ink-800 text-ink-400 hover:text-white transition disabled:opacity-40"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Modal Body */}
        <div className="p-5 space-y-4">
          {progress?.error && (
            <div className="p-3 bg-rose-500/15 border border-rose-500/40 rounded-xl text-xs text-rose-300 flex items-start gap-2">
              <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
              <span className="leading-relaxed">Export failed: {progress.error}</span>
            </div>
          )}

          {!isRendering && !isFinished ? (
            <>
              {/* Option Cards */}
              <div className="space-y-2.5">
                <div
                  onClick={() => setSelectedMode('hardsub')}
                  className={`p-3.5 rounded-xl border cursor-pointer transition flex items-start gap-3 ${
                    selectedMode === 'hardsub'
                      ? 'bg-signal-600/15 border-signal-500 shadow-sm'
                      : 'bg-ink-900/60 border-ink-800 hover:border-ink-700'
                  }`}
                >
                  <Film className="w-5 h-5 text-amber-400 mt-0.5" />
                  <div>
                    <div className="text-xs font-bold text-white flex items-center gap-1.5">
                      Burn Subtitles into MP4 (Hardsub)
                      <span className="text-[9px] bg-amber-500/20 text-amber-300 px-1.5 py-0.2 rounded font-mono">
                        H.264
                      </span>
                    </div>
                    <div className="text-[11px] text-ink-400 mt-0.5 leading-relaxed">
                      Burns animated shifting boxes, popups, and emojis directly into the video pixels.
                    </div>
                  </div>
                </div>

                <div
                  onClick={() => setSelectedMode('srt')}
                  className={`p-3.5 rounded-xl border cursor-pointer transition flex items-start gap-3 ${
                    selectedMode === 'srt'
                      ? 'bg-signal-600/15 border-signal-500 shadow-sm'
                      : 'bg-ink-900/60 border-ink-800 hover:border-ink-700'
                  }`}
                >
                  <FileText className="w-5 h-5 text-emerald-400 mt-0.5" />
                  <div>
                    <div className="text-xs font-bold text-white">Download Standard Subtitles (.SRT)</div>
                    <div className="text-[11px] text-ink-400 mt-0.5">
                      Universal caption file for YouTube, Premiere Pro, or DaVinci Resolve.
                    </div>
                  </div>
                </div>

                <div
                  onClick={() => setSelectedMode('ass')}
                  className={`p-3.5 rounded-xl border cursor-pointer transition flex items-start gap-3 ${
                    selectedMode === 'ass'
                      ? 'bg-signal-600/15 border-signal-500 shadow-sm'
                      : 'bg-ink-900/60 border-ink-800 hover:border-ink-700'
                  }`}
                >
                  <Sparkles className="w-5 h-5 text-signal-400 mt-0.5" />
                  <div>
                    <div className="text-xs font-bold text-white">Download Animated Subtitles (.ASS)</div>
                    <div className="text-[11px] text-ink-400 mt-0.5">
                      Complete Advanced Substation Alpha script with vector drawings and tags.
                    </div>
                  </div>
                </div>
              </div>

              {/* Start Render Button */}
              <button
                onClick={() => onStartRender(selectedMode)}
                className="w-full py-3 cta font-extrabold text-xs rounded-xl transition flex items-center justify-center gap-2"
              >
                <Download className="w-4 h-4" />
                Start Export
              </button>
            </>
          ) : isRendering ? (
            /* Active Progress View */
            <div className="py-6 flex flex-col items-center justify-center text-center space-y-4">
              <Loader2 className="w-8 h-8 text-amber-400 animate-spin" />
              <div>
                <div className="text-sm font-bold text-white capitalize">{progress?.stage}...</div>
                <div className="text-xs text-ink-400 font-mono mt-1">
                  Speed: {progress?.speed || '1.0x'} • {progress?.fps || 0} fps
                </div>
              </div>

              {/* Progress Bar */}
              <div className="w-full bg-ink-800 h-2 rounded-full overflow-hidden border border-ink-700">
                <div
                  style={{ width: `${progress?.percent || 0}%` }}
                  className="bg-gradient-to-r from-signal-500 to-signal-300 h-full transition-all duration-150"
                />
              </div>
              <div className="text-xs font-mono font-bold text-amber-400">{(progress?.percent || 0).toFixed(1)}%</div>
            </div>
          ) : (
            /* Finished View */
            <div className="py-6 flex flex-col items-center justify-center text-center space-y-4">
              <div className="w-12 h-12 rounded-full bg-emerald-500/20 text-emerald-400 flex items-center justify-center">
                <CheckCircle2 className="w-6 h-6" />
              </div>
              <div>
                <h4 className="text-sm font-bold text-white">Export Successfully Completed!</h4>
                <p className="text-xs text-ink-400 font-mono mt-1">
                  {progress?.output_name || 'output.mp4'} • {((progress?.size_bytes || 0) / (1024 * 1024)).toFixed(1)} MB
                </p>
              </div>

              {progress?.output_name && (
                <a
                  href={`/api/output/${progress.output_name}?v=${progress.size_bytes ?? 0}`}
                  download={progress.output_name}
                  className="px-6 py-2.5 bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-bold rounded-xl shadow-lg shadow-emerald-600/30 transition flex items-center gap-2"
                >
                  <Download className="w-4 h-4" />
                  Download File
                </a>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
