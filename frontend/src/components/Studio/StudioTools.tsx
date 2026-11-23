import React from 'react'
import { Download, ExternalLink, Film, ImagePlus, Loader2, Music, Plus, Rocket, Type, ZoomIn } from 'lucide-react'
import { btn } from '../ui'
import { CleanupPanel, DraftBar } from './CleanupPanel'
import { MemoryPanel, NotebookPanel, TidyPanel } from './LearnTidyPanels'
import { SpeakersPanel } from './SpeakersPanel'
import { MediaBin } from './MediaBin'
import { PictureMaker } from './PictureMaker'
import { SubtitleMaker } from './SubtitleMaker'
import { VoiceMaker } from './VoiceMaker'
import type { StudioCtx } from './types'
import { Block } from './ui'

/** The left side of the Studio: things to make and add, from subtitles to the finished render. */
export const StudioTools: React.FC<{ ctx: StudioCtx }> = ({ ctx }) => (
  <div className="w-full md:w-[22rem] panel-in surface md:border-r flex flex-col h-full shrink-0 overflow-y-auto p-3 gap-3 pb-6">
    <DraftBar ctx={ctx} />
    <MediaBin ctx={ctx} />
    <SubtitleMaker ctx={ctx} />
    <MemoryPanel ctx={ctx} />
    <NotebookPanel ctx={ctx} />
    <TidyPanel ctx={ctx} />
    <SpeakersPanel ctx={ctx} />
    <PictureMaker ctx={ctx} />
    <VoiceMaker ctx={ctx} />
    <CleanupPanel ctx={ctx} />

    <Block icon={<Plus className="w-4 h-4" />} title="Add more" hint="Everything lands at the playhead">
      <div className="grid grid-cols-2 gap-1.5">
        <button onClick={() => ctx.select({ kind: 'text', id: ctx.addText() })} className={`${btn.soft} py-2 text-[11px] flex items-center justify-center gap-1.5`}>
          <Type className="w-3.5 h-3.5 text-fuchsia-400" /> Title
        </button>
        <button onClick={ctx.addImagesFromFiles} className={`${btn.soft} py-2 text-[11px] flex items-center justify-center gap-1.5`}>
          <ImagePlus className="w-3.5 h-3.5 text-amber-400" /> My own picture
        </button>
        <button onClick={ctx.addZoomHere} className={`${btn.soft} py-2 text-[11px] flex items-center justify-center gap-1.5`} title="A slow zoom in for two seconds">
          <ZoomIn className="w-3.5 h-3.5 text-sky-400" /> Zoom in here
        </button>
        <button onClick={ctx.openMusic} className={`${btn.soft} py-2 text-[11px] flex items-center justify-center gap-1.5`}>
          <Music className="w-3.5 h-3.5 text-emerald-400" /> Music & sounds
        </button>
      </div>
      <p className="text-[10px] text-ink-500 leading-snug">Sound clean-up, cuts, speed, colour and more are in the other tabs; the Studio keeps what you do here.</p>
    </Block>

    <Block icon={<Rocket className="w-4 h-4" />} title="Finish" hint="Pictures, music, zooms and subtitles are drawn in one pass">
      <button onClick={ctx.render} disabled={ctx.rendering || !ctx.videoPath} className={`${btn.primary} w-full py-2.5 text-xs flex items-center justify-center gap-1.5`}>
        {ctx.rendering ? <Loader2 className="w-4 h-4 animate-spin" /> : <Film className="w-4 h-4" />}
        {ctx.rendering ? `Rendering… ${Math.round(ctx.progress?.percent ?? 0)}%` : 'Render the video'}
      </button>
      {ctx.finalVideo && (
        <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/5 p-2 space-y-1.5">
          <video key={ctx.finalVideo.url} src={ctx.finalVideo.url} controls className="w-full rounded max-h-64 bg-black" />
          <div className="flex gap-1.5">
            <a href={ctx.finalVideo.url} download={ctx.finalVideo.name} className={`${btn.soft} flex-1 py-1.5 text-[11px] flex items-center justify-center gap-1`}><Download className="w-3.5 h-3.5" /> Download</a>
            <a href={ctx.finalVideo.url} target="_blank" rel="noreferrer" className={`${btn.soft} px-2.5 py-1.5 text-[11px] flex items-center`} aria-label="Open in a new tab"><ExternalLink className="w-3.5 h-3.5" /></a>
          </div>
        </div>
      )}
    </Block>
  </div>
)
