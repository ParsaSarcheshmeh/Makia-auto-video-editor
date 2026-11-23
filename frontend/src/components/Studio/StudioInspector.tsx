import React, { useState } from 'react'
import { CaptionInspector } from './CaptionInspector'
import { ClipInspector, MarkerInspector, TransitionInspector } from './ClipInspector'
import { FxInspector, TrackInspector, VideoInspector, ZoomInspector } from './ClipInspectors'
import { PictureInspector } from './PictureInspector'
import { TitleInspector } from './TitleInspector'
import type { StudioCtx } from './types'
import { Block } from './ui'

const SHORTCUTS: [string, string][] = [
  ['Space', 'Play / pause'], ['J  K  L', 'Back, stop, forward (press again to go faster)'], ['← →', 'One frame back / forward (Shift: five)'], ['↑ ↓', 'Previous / next cut'], ['Home End', 'Start / end'],
  ['S  Ctrl+B', 'Split the picked clip at the playhead (nothing picked: the clips under it)'], ['C', 'Blade tool: click a clip to cut it'], ['V  Y  N  U', 'Select, slip, rolling edit, slide tool'],
  ['Delete', 'Delete the picked item (the gap closes with the magnet)'], ['Shift+Delete', 'Delete and close the gap'], ['Ctrl+D', 'Duplicate'], ['Ctrl+C  X  V', 'Copy, cut, paste at the playhead'],
  ['I  O', 'Mark the start / end of a stretch'], ['Q  W', 'Trim the start / end of the clip to the playhead'], ['X', 'Pick the clip under the playhead'], ['M', 'Add a marker'],
  ['Alt+← →', 'Nudge the picked item one frame (Shift: five)'], ['+  -  \\', 'Zoom the timeline, fit it'], ['[  ]', 'Previous / next subtitle'], ['Ctrl+J', 'Join the subtitle with the next one'],
  ['Enter', 'Type in the subtitle text'], ['Esc', 'Pick nothing'], ['Ctrl+Z', 'Undo (everything)'],
]

/** The right side of the Studio: edits whatever is picked (a subtitle, a picture, a title). */
export const StudioInspector: React.FC<{ ctx: StudioCtx }> = ({ ctx }) => {
  const [keys, setKeys] = useState(false)
  const sel = ctx.selection
  let body: React.ReactNode = null
  if (sel?.kind === 'overlay') {
    const o = ctx.overlays.find((x) => x.id === sel.id)
    if (o) body = <PictureInspector key={o.id} ctx={ctx} o={o} />
  } else if (sel?.kind === 'text') {
    const t = ctx.texts.find((x) => x.id === sel.id)
    if (t) body = <TitleInspector key={t.id} ctx={ctx} t={t} />
  } else if (sel?.kind === 'track') {
    const t = ctx.tracks.find((x) => x.id === sel.id)
    if (t) body = <TrackInspector key={t.id} ctx={ctx} t={t} />
  } else if (sel?.kind === 'fx') {
    const r = ctx.edit.fxRanges.find((x) => x.id === sel.id)
    if (r) body = <FxInspector key={r.id} ctx={ctx} r={r} />
  } else if (sel?.kind === 'zoom') {
    body = <ZoomInspector key={`z${sel.id}`} ctx={ctx} index={Number(sel.id)} />
  } else if (sel?.kind === 'clip') {
    const c = ctx.edit.clips.find((x) => x.id === sel.id)
    if (c) body = <ClipInspector key={c.id} ctx={ctx} c={c} />
  } else if (sel?.kind === 'transition') {
    const c = ctx.edit.clips.find((x) => x.id === sel.id)
    if (c) body = <TransitionInspector key={c.id} ctx={ctx} c={c} />
  } else if (sel?.kind === 'marker') {
    const m = ctx.edit.markers.find((x) => x.id === sel.id)
    if (m) body = <MarkerInspector key={m.id} ctx={ctx} m={m} />
  } else if (sel?.kind === 'video') {
    body = <VideoInspector ctx={ctx} />
  }
  if (!body) {
    const capId = ctx.pinned && sel?.kind === 'caption' ? sel.id : ctx.activeCaptionId
    const cap = ctx.captions.find((c) => c.id === capId) ?? ctx.captions[0] ?? null
    if (cap) body = <CaptionInspector ctx={ctx} cap={cap} />
  }
  return (
    <div className="w-full md:w-80 panel-in surface md:border-l flex flex-col h-full shrink-0 overflow-y-auto p-3 gap-3 pb-6">
      {body ?? (
        <Block title="Start here" hint="Nothing to edit yet">
          <ol className="text-[12px] text-ink-300 space-y-2 list-decimal list-inside leading-snug">
            <li>{ctx.videoPath ? 'Make the subtitles on the left. Accurate mode lists the words it is unsure about.' : 'Open a video with the folder or upload button at the top.'}</li>
            <li>Click a subtitle (on the video or the timeline) to fix its words, timing and look.</li>
            <li>Describe a picture on the left; add the ones you like at the playhead.</li>
            <li>Render the video when it looks right.</li>
          </ol>
        </Block>
      )}
      <Block title="Shortcuts" open={keys} onToggle={() => setKeys((v) => !v)}>
        <dl className="text-[11px] space-y-1">
          {SHORTCUTS.map(([k, v]) => (
            <div key={k} className="flex gap-2">
              <dt className="font-mono text-signal-300 w-14 shrink-0">{k}</dt>
              <dd className="text-ink-400">{v}</dd>
            </div>
          ))}
        </dl>
      </Block>
    </div>
  )
}
