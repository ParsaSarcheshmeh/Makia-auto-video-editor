import React, { useEffect, useRef } from 'react'
import {
  Sparkles,
  Upload,
  FolderOpen,
  Mic,
  SlidersHorizontal,
  Download,
  Film,
  Undo2,
  Redo2,
  Layers,
  Music,
  Wand2,
  ScanSearch,
  Share2,
  Lightbulb,
  Brain,
  ClipboardCheck,
  Clapperboard,
  Zap,
  Save,
  MessageSquareText,
} from 'lucide-react'
import type { StudioTab, VideoMetadata } from '../types'
import { BrandMark, Wordmark } from './Brand'
import { LookPicker } from './LookPicker'

export const STUDIO_TABS: { id: StudioTab; label: string; Icon: typeof Sparkles }[] = [
  { id: 'auto', label: 'Auto Edit', Icon: Zap },
  { id: 'agent', label: 'Assistant', Icon: MessageSquareText },
  { id: 'review', label: 'Review', Icon: ClipboardCheck },
  { id: 'studio', label: 'Studio', Icon: Clapperboard },
  { id: 'editor', label: 'Subtitles', Icon: Sparkles },
  { id: 'edit', label: 'Edit', Icon: Film },
  { id: 'layers', label: 'Layers', Icon: Layers },
  { id: 'audio', label: 'Audio', Icon: Music },
  { id: 'effects', label: 'Effects', Icon: Wand2 },
  { id: 'analyze', label: 'Analyze', Icon: ScanSearch },
  { id: 'enhance', label: 'Quality', Icon: SlidersHorizontal },
  { id: 'create', label: 'Create', Icon: Lightbulb },
  { id: 'models', label: 'AI Models', Icon: Brain },
  { id: 'share', label: 'Share', Icon: Share2 },
]

interface HeaderProps {
  currentVideo: string | null
  metadata: VideoMetadata | null
  onUploadClick: () => void
  onOpenLocalClick: () => void
  onTranscribeClick: () => void
  onExportClick: () => void
  activeTab: StudioTab
  setActiveTab: (tab: StudioTab) => void
  isTranscribing: boolean
  onUndo: () => void
  onRedo: () => void
  canUndo: boolean
  canRedo: boolean
  onDraftsClick: () => void
  /** The draft the project is saved to, and whether it is up to date. */
  draft: { name: string; state: 'saved' | 'saving' | 'unsaved' | 'error' } | null
}

export const Header: React.FC<HeaderProps> = ({
  currentVideo,
  metadata,
  onUploadClick,
  onOpenLocalClick,
  onTranscribeClick,
  onExportClick,
  activeTab,
  setActiveTab,
  isTranscribing,
  onUndo,
  onRedo,
  canUndo,
  canRedo,
  onDraftsClick,
  draft,
}) => {
  // The strip of sections scrolls on a narrow window: when the chosen one changes (a click, a link, a finished job) it is brought
  // into view. Only on a change, so scrolling the strip by hand to look at the others is not undone by the next re-render.
  const strip = useRef<HTMLElement>(null)
  useEffect(() => {
    strip.current?.querySelector('[aria-current="page"]')?.scrollIntoView({ block: 'nearest', inline: 'nearest' })
  }, [activeTab])

  return (
    <header className="h-14 border-b chrome-bar px-4 flex items-center justify-between select-none z-30 shrink-0">
      {/* Brand & Project Info */}
      <div className="flex items-center gap-3 shrink-0">
        <div className="flex items-center gap-2.5 shrink-0">
          <BrandMark size={30} className="shrink-0 drop-shadow-[0_4px_12px_rgba(0,0,0,0.55)]" />
          <Wordmark className="hidden xl:inline-flex" />
        </div>

        <div className="h-5 w-px bg-ink-700/70 mx-0.5 shrink-0" />

        {currentVideo ? (
          <div className="flex items-center gap-2 text-xs bg-ink-950/60 px-2.5 py-1 rounded-lg border border-ink-750/80 text-ink-300 min-w-0 shadow-[inset_0_1px_2px_rgba(0,0,0,0.5)]">
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 pulse-dot shrink-0" />
            <span className="font-mono text-[11px] truncate max-w-[96px] xl:max-w-[140px]" title={currentVideo}>
              {currentVideo.split('/').pop()}
            </span>
            {metadata && (
              <span className="text-ink-500 font-mono text-[10px] hidden 2xl:inline whitespace-nowrap">
                {metadata.width}×{metadata.height} · {metadata.duration.toFixed(1)}s
              </span>
            )}
          </div>
        ) : (
          <span className="eyebrow whitespace-nowrap hidden sm:inline">No video loaded</span>
        )}
      </div>

      {/* Center Navigation / Tabs */}
      <nav ref={strip} className="flex items-center gap-0.5 bg-ink-950/70 p-1 rounded-xl border border-ink-750/80 shadow-[inset_0_1px_3px_rgba(0,0,0,0.6)] overflow-x-auto scrollbar-none max-w-[52vw] min-w-0 shrink mx-2" aria-label="Studio sections">
        {STUDIO_TABS.map(({ id, label, Icon }) => (
          <button
            key={id}
            onClick={() => setActiveTab(id)}
            title={label}
            aria-label={label}
            aria-current={activeTab === id ? 'page' : undefined}
            className={`relative px-2.5 py-1.5 text-xs font-medium rounded-lg flex items-center gap-1.5 shrink-0 ${
              activeTab === id ? 'tab-on' : 'text-ink-400 hover:text-ink-100 hover:bg-white/5'
            }`}
          >
            <Icon className="w-3.5 h-3.5" />
            <span className="hidden 2xl:inline">{label}</span>
            {activeTab === id && <span className="2xl:hidden">{label}</span>}
          </button>
        ))}
      </nav>

      {/* Actions */}
      <div className="flex items-center gap-2 shrink-0">
        <div className="flex items-center gap-0.5 mr-1">
          <button
            onClick={onUndo}
            disabled={!canUndo}
            className={`p-1.5 rounded-lg border transition ${
              canUndo
                ? 'border-ink-700 bg-ink-800/80 hover:bg-ink-700 text-ink-200'
                : 'border-ink-800 text-ink-600 cursor-not-allowed'
            }`}
            title="Undo (Ctrl+Z)"
          >
            <Undo2 className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={onRedo}
            disabled={!canRedo}
            className={`p-1.5 rounded-lg border transition ${
              canRedo
                ? 'border-ink-700 bg-ink-800/80 hover:bg-ink-700 text-ink-200'
                : 'border-ink-800 text-ink-600 cursor-not-allowed'
            }`}
            title="Redo (Ctrl+Shift+Z)"
          >
            <Redo2 className="w-3.5 h-3.5" />
          </button>
        </div>

        <LookPicker />

        <button
          onClick={onDraftsClick}
          className="px-2.5 py-1.5 rounded-lg border border-ink-700 bg-ink-800/80 hover:bg-ink-700 text-ink-200 text-xs font-medium flex items-center gap-1.5 transition"
          title="Drafts: save your progress under a name and carry on later (Ctrl+S)"
        >
          <Save className="w-3.5 h-3.5 text-signal-400" />
          <span className="hidden xl:inline max-w-[110px] truncate" dir="auto">{draft ? draft.name : 'Drafts'}</span>
          {draft && <span className={`w-1.5 h-1.5 rounded-full ${draft.state === 'saved' ? 'bg-emerald-400' : draft.state === 'error' ? 'bg-rose-400' : 'bg-amber-400 animate-pulse'}`} title={draft.state === 'saved' ? 'Saved' : draft.state === 'error' ? 'Could not save' : 'Saving…'} />}
        </button>

        <button
          onClick={onOpenLocalClick}
          className="px-2.5 py-1.5 rounded-lg border border-ink-700 bg-ink-800/80 hover:bg-ink-700 text-ink-200 text-xs font-medium flex items-center gap-1.5 transition"
          title="Open video from file path"
        >
          <FolderOpen className="w-3.5 h-3.5 text-signal-400" />
          <span className="hidden 2xl:inline">Open Path</span>
        </button>

        <button
          onClick={onUploadClick}
          className="px-2.5 py-1.5 rounded-lg border border-ink-700 bg-ink-800/80 hover:bg-ink-700 text-ink-200 text-xs font-medium flex items-center gap-1.5 transition"
          title="Upload from computer"
        >
          <Upload className="w-3.5 h-3.5 text-signal-400" />
          <span className="hidden 2xl:inline">Upload</span>
        </button>

        <button
          onClick={onTranscribeClick}
          disabled={!currentVideo || isTranscribing}
          className={`px-3 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-1.5 transition ${
            !currentVideo || isTranscribing
              ? 'bg-ink-800 text-ink-500 cursor-not-allowed border border-ink-800'
              : 'bg-emerald-600 hover:bg-emerald-500 text-white shadow-md shadow-emerald-600/20'
          }`}
        >
          <Mic className={`w-3.5 h-3.5 ${isTranscribing ? 'animate-spin' : ''}`} />
          <span className="whitespace-nowrap">{isTranscribing ? 'Transcribing…' : 'Transcribe'}</span>
        </button>

        <button
          onClick={onExportClick}
          disabled={!currentVideo}
          className={`px-3.5 py-1.5 rounded-lg text-xs font-bold flex items-center gap-1.5 transition ${
            !currentVideo
              ? 'bg-ink-800 text-ink-600 cursor-not-allowed'
              : 'cta'
          }`}
        >
          <Download className="w-3.5 h-3.5" />
          <span className="whitespace-nowrap">Export Video</span>
        </button>
      </div>
    </header>
  )
}
