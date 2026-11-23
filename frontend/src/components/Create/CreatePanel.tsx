import React from 'react'
import { Image as ImageIcon, Lightbulb, Music } from 'lucide-react'
import type { Analysis } from '../../types'
import type { AiBrief } from '../../lib/ai'
import { IdeasPanel } from '../AI/IdeasPanel'
import { ImagePanel } from '../AI/ImagePanel'
import { MusicGenerator } from '../AI/MusicGenerator'
import type { LibraryPick } from '../Audio/MusicLibrary'
import { PanelShell } from '../ui'

export type CreateSection = 'ideas' | 'music' | 'images'

interface Props {
  section: CreateSection
  onSection: (s: CreateSection) => void
  videoSeconds: number
  analysis: Analysis | null
  brief: AiBrief | null
  transcript: string
  musicStyle?: string
  imagePrefill: { prompt: string; nonce: number } | null
  onAddTrack: (pick: LibraryPick) => void
  onUseImage: (img: { path: string; name: string; width: number; height: number }, mode: 'layer' | 'cover') => void
  onMakeMusic: (styleId: string) => void
  onMakeImage: (prompt: string) => void
  onApplyLook: (lookId: string) => void
  onAddTitle: (text: string) => void
  onOpenModels: () => void
  onOpenLibrary: () => void
}

const TABS: { id: CreateSection; label: string; Icon: typeof Music }[] = [
  { id: 'ideas', label: 'Ideas', Icon: Lightbulb },
  { id: 'music', label: 'Music', Icon: Music },
  { id: 'images', label: 'Images', Icon: ImageIcon },
]

/** Make things with AI: video ideas and posting text, background music, pictures. */
export const CreatePanel: React.FC<Props> = (p) => (
  <PanelShell wide>
    <div className="flex gap-1 rounded-xl bg-ink-900/60 p-1" role="tablist">
      {TABS.map(({ id, label, Icon }) => (
        <button key={id} role="tab" aria-selected={p.section === id} onClick={() => p.onSection(id)} className={`flex-1 flex items-center justify-center gap-1.5 py-1.5 rounded-lg text-[11px] font-semibold transition ${p.section === id ? 'bg-signal-600 text-white shadow' : 'text-ink-400 hover:text-white'}`}>
          <Icon className="w-3.5 h-3.5" /> {label}
        </button>
      ))}
    </div>
    {p.section === 'ideas' && (
      <IdeasPanel brief={p.brief} transcript={p.transcript} onMakeMusic={p.onMakeMusic} onApplyLook={p.onApplyLook} onAddTitle={p.onAddTitle} onMakeImage={p.onMakeImage} onOpenModels={p.onOpenModels} />
    )}
    {p.section === 'music' && (
      <MusicGenerator videoSeconds={p.videoSeconds} analysis={p.analysis} brief={p.brief} transcript={p.transcript} onAddTrack={p.onAddTrack} onOpenModels={p.onOpenModels} onOpenLibrary={p.onOpenLibrary} presetStyle={p.musicStyle} />
    )}
    {p.section === 'images' && <ImagePanel prefill={p.imagePrefill} onUseImage={p.onUseImage} onOpenModels={p.onOpenModels} />}
  </PanelShell>
)
