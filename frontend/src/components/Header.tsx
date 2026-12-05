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
  Smartphone,
  Lightbulb,
  Brain,
  ClipboardCheck,
  Clapperboard,
  Zap,
  Save,
  MessageSquareText,
} from 'lucide-react'
import type { StudioTab, VideoMetadata } from '../types'
import { DesktopBrandMark, Wordmark } from './Brand'
import { LookPicker } from './LookPicker'
import { UpdateCheck } from './UpdateCheck'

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
  /** Opens the Share tab on the pairing code: one QR, one scan, and a phone is in the studio. */
  onPairPhone: () => void
  /** The draft the project is saved to, and whether it is up to date. */
  draft: { name: string; state: 'saved' | 'saving' | 'unsaved' | 'error' } | null
}

// The header's quiet buttons: a flat raised surface, no border, the same fill the site uses for a secondary action.
const QUIET = 'h-8 px-2.5 rounded-md bg-ink-800 hover:bg-ink-750 text-ink-200 text-xs font-medium flex items-center gap-1.5'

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
  onPairPhone,
  draft,
}) => {
  // The strip of sections scrolls on a narrow window: when the chosen one changes (a click, a link, a finished job) it is brought
  // into view. Only on a change, so scrolling the strip by hand to look at the others is not undone by the next re-render.
  const strip = useRef<HTMLElement>(null)
  useEffect(() => {
    strip.current?.querySelector('[aria-current="page"]')?.scrollIntoView({ block: 'nearest', inline: 'nearest' })
  }, [activeTab])

  return (
    <header className="h-16 border-b chrome-bar px-4 flex items-center justify-between select-none z-30 shrink-0 gap-3">
      {/* Brand & Project Info */}
      <div className="flex items-center gap-3 shrink-0">
        <div className="flex items-center gap-2.5 shrink-0">
          <DesktopBrandMark size={28} className="shrink-0" />
          <Wordmark className="hidden xl:inline-flex" />
        </div>

        <div className="h-6 w-px bg-ink-700 mx-0.5 shrink-0" />

        {currentVideo ? (
          <div className="flex items-center gap-2 text-xs bg-ink-900 px-2.5 h-8 rounded-md border border-ink-750 text-ink-300 min-w-0">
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
      <nav ref={strip} className="flex items-center gap-1 overflow-x-auto scrollbar-none max-w-[54vw] min-w-0 shrink mx-1" aria-label="Studio sections">
        {STUDIO_TABS.map(({ id, label, Icon }) => (
          <button
            key={id}
            onClick={() => setActiveTab(id)}
            title={label}
            aria-label={label}
            aria-current={activeTab === id ? 'page' : undefined}
            className={`relative h-8 px-2.5 text-xs font-medium rounded-md flex items-center gap-1.5 shrink-0 ${
              activeTab === id ? 'tab-on' : 'text-ink-300 hover:text-ink-50 hover:bg-ink-800'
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
        <div className="flex items-center gap-1 mr-0.5">
          <button
            onClick={onUndo}
            disabled={!canUndo}
            className={`h-8 w-8 grid place-items-center rounded-md ${
              canUndo ? 'bg-ink-800 hover:bg-ink-750 text-ink-300' : 'text-ink-600 cursor-not-allowed'
            }`}
            title="Undo (Ctrl+Z)"
          >
            <Undo2 className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={onRedo}
            disabled={!canRedo}
            className={`h-8 w-8 grid place-items-center rounded-md ${
              canRedo ? 'bg-ink-800 hover:bg-ink-750 text-ink-300' : 'text-ink-600 cursor-not-allowed'
            }`}
            title="Redo (Ctrl+Shift+Z)"
          >
            <Redo2 className="w-3.5 h-3.5" />
          </button>
        </div>

        <LookPicker />
        <UpdateCheck />

        <button onClick={onPairPhone} className={QUIET} title="Pair with phone — show a QR code the phone's camera can scan">
          <Smartphone className="w-3.5 h-3.5 text-signal-300" />
          <span className="hidden 2xl:inline">Phone</span>
        </button>

        <button onClick={onDraftsClick} className={QUIET} title="Drafts: save your progress under a name and carry on later (Ctrl+S)">
          <Save className="w-3.5 h-3.5 text-ink-300" />
          <span className="hidden xl:inline max-w-[110px] truncate" dir="auto">{draft ? draft.name : 'Drafts'}</span>
          {draft && <span className={`w-1.5 h-1.5 rounded-full ${draft.state === 'saved' ? 'bg-emerald-400' : draft.state === 'error' ? 'bg-rose-400' : 'bg-amber-400 animate-pulse'}`} title={draft.state === 'saved' ? 'Saved' : draft.state === 'error' ? 'Could not save' : 'Saving…'} />}
        </button>

        <button onClick={onOpenLocalClick} className={QUIET} title="Open video from file path">
          <FolderOpen className="w-3.5 h-3.5 text-ink-300" />
          <span className="hidden 2xl:inline">Open Path</span>
        </button>

        <button onClick={onUploadClick} className={QUIET} title="Upload from computer">
          <Upload className="w-3.5 h-3.5 text-ink-300" />
          <span className="hidden 2xl:inline">Upload</span>
        </button>

        <button
          onClick={onTranscribeClick}
          disabled={!currentVideo || isTranscribing}
          className={`h-8 px-3 rounded-md text-xs font-medium flex items-center gap-1.5 ${
            !currentVideo || isTranscribing
              ? 'bg-ink-800 text-ink-500 cursor-not-allowed'
              : 'bg-ink-800 hover:bg-ink-750 text-ink-100'
          }`}
        >
          <Mic className={`w-3.5 h-3.5 ${isTranscribing ? 'animate-spin text-emerald-300' : 'text-emerald-300'}`} />
          <span className="whitespace-nowrap">{isTranscribing ? 'Transcribing…' : 'Transcribe'}</span>
        </button>

        <button
          onClick={onExportClick}
          disabled={!currentVideo}
          className={`h-8 px-3.5 rounded-md text-xs font-semibold flex items-center gap-1.5 ${
            !currentVideo ? 'bg-ink-800 text-ink-500 cursor-not-allowed' : 'cta'
          }`}
        >
          <Download className="w-3.5 h-3.5" />
          <span className="whitespace-nowrap">Export Video</span>
        </button>
      </div>
    </header>
  )
}
