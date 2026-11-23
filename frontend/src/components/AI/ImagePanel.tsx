import React, { useEffect, useState } from 'react'
import { Download, ExternalLink, Image as ImageIcon, Layers, Maximize, Wand2 } from 'lucide-react'
import { assetDrag, downloadFile, fileNameFor } from '../../lib/assets'
import { mediaUrl, useAiJob } from '../../lib/ai'
import { useTaskLabel } from '../../lib/aiContext'
import { Badge, Field, JobStatus, inputCls } from './aiUi'

interface GeneratedImage {
  path: string
  name: string
  width: number
  height: number
  prompt: string
  seed: number
  model: string
}

interface Props {
  prefill?: { prompt: string; nonce: number } | null
  onUseImage: (img: GeneratedImage, mode: 'layer' | 'cover') => void
  onOpenModels: () => void
}

const ASPECTS = [
  { id: 'portrait', label: '9:16 vertical' }, { id: 'landscape', label: '16:9 wide' }, { id: 'square', label: '1:1 square' },
  { id: 'tall', label: '3:4' }, { id: 'photo', label: '4:3' },
]
const QUALITY = [
  { id: 'draft', label: 'Draft · fast' }, { id: 'standard', label: 'Standard' }, { id: 'high', label: 'High · slow' },
]

/** Draw pictures with a local or hosted image model, then drop them on the video. */
export const ImagePanel: React.FC<Props> = ({ prefill, onUseImage, onOpenModels }) => {
  const engine = useTaskLabel('image')
  const [prompt, setPrompt] = useState('')
  const [aspect, setAspect] = useState('portrait')
  const [quality, setQuality] = useState('standard')
  const [improve, setImprove] = useState(true)
  const [images, setImages] = useState<GeneratedImage[]>([])
  const job = useAiJob<GeneratedImage>()

  useEffect(() => {
    if (prefill?.prompt) setPrompt(prefill.prompt)
  }, [prefill])

  const make = async () => {
    const res = await job.run('/api/ai/image/generate', { prompt, aspect, quality, improve_prompt: improve, language: 'en' })
    if (res) setImages((list) => [res, ...list])
  }

  return (
    <div className="space-y-3">
      {!engine.label && (
        <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 p-2.5 text-[11px] text-amber-200">
          No image model is set up. <button className="underline font-semibold" onClick={onOpenModels}>Open AI Models</button> and download Z-Image Turbo (fastest) or Qwen-Image 2.1, or add a Stable Diffusion server.
        </div>
      )}
      <Field label="What should the picture show?">
        <textarea className={`${inputCls} h-20`} value={prompt} onChange={(e) => setPrompt(e.target.value)} placeholder="a cup of saffron tea on a wooden table, warm morning light" maxLength={800} dir="auto" />
      </Field>
      <label className="flex items-start gap-2 text-[11px] text-ink-300 cursor-pointer">
        <input type="checkbox" className="mt-0.5 accent-signal-500" checked={improve} onChange={(e) => setImprove(e.target.checked)} />
        <span>Let AI write a detailed prompt from my words<span className="block text-[10px] text-ink-500">Works in any language; image models understand English best.</span></span>
      </label>
      <div>
        <div className="text-[11px] text-ink-400 mb-1.5">Shape</div>
        <div className="flex flex-wrap gap-1.5">{ASPECTS.map((a) => <button key={a.id} onClick={() => setAspect(a.id)} className={`px-2 py-1 rounded-md text-[10px] font-semibold ${aspect === a.id ? 'bg-signal-600 text-white' : 'bg-ink-800 text-ink-300 hover:bg-ink-700'}`}>{a.label}</button>)}</div>
      </div>
      <div>
        <div className="text-[11px] text-ink-400 mb-1.5">Detail</div>
        <div className="flex flex-wrap gap-1.5">{QUALITY.map((a) => <button key={a.id} onClick={() => setQuality(a.id)} className={`px-2 py-1 rounded-md text-[10px] font-semibold ${quality === a.id ? 'bg-signal-600 text-white' : 'bg-ink-800 text-ink-300 hover:bg-ink-700'}`}>{a.label}</button>)}</div>
      </div>
      <button onClick={() => void make()} disabled={!prompt.trim() || job.running || !engine.label} className="w-full py-2 rounded-lg cta text-xs font-bold flex items-center justify-center gap-1.5 disabled:opacity-50">
        <Wand2 className="w-4 h-4" /> <span className="whitespace-nowrap">Draw it</span>{engine.label ? <span className="font-normal opacity-80 min-w-0 truncate">· {engine.label}</span> : null}
      </button>
      <p className="text-[10px] text-ink-500 leading-snug">The first picture also loads the model, which takes a while. Smaller sizes are much faster.</p>
      <JobStatus job={job} onDismiss={job.clearError} />
      {images.map((img) => (
        <figure key={img.path} className="rounded-xl border border-ink-800 bg-ink-950 p-2">
          <img src={mediaUrl(img.path)} alt={img.prompt} className="w-full rounded-lg max-h-72 object-contain bg-black/40 cursor-grab" title="Drag onto the timeline" {...assetDrag({ type: 'image', path: img.path, url: mediaUrl(img.path), name: img.prompt.slice(0, 40) || img.name, width: img.width, height: img.height, prompt: img.prompt })} />
          <figcaption className="text-[10px] text-ink-500 mt-1.5 flex flex-wrap gap-1 items-center"><Badge tone="ink">{img.width}×{img.height}</Badge><Badge tone="ink">{img.model}</Badge></figcaption>
          <p className="text-[10px] text-ink-500 mt-1 line-clamp-2" title={img.prompt}>{img.prompt}</p>
          <p className="text-[10px] text-ink-600 mt-1">Drag the picture onto the timeline to place it exactly.</p>
          <div className="flex gap-1.5 mt-2">
            <button onClick={() => onUseImage(img, 'layer')} className="flex-1 flex items-center justify-center gap-1 py-1.5 rounded-lg bg-signal-600 hover:bg-signal-500 text-white text-[11px] font-semibold"><Layers className="w-3.5 h-3.5" /> As a layer</button>
            <button onClick={() => onUseImage(img, 'cover')} className="flex-1 flex items-center justify-center gap-1 py-1.5 rounded-lg bg-ink-800 hover:bg-ink-700 text-ink-100 text-[11px]"><Maximize className="w-3.5 h-3.5" /> Cover the screen</button>
            <button onClick={() => downloadFile(mediaUrl(img.path), fileNameFor(img.prompt.slice(0, 40), img.path))} className="px-2 flex items-center rounded-lg bg-ink-800 hover:bg-ink-700 text-ink-200" aria-label="Download the picture" title="Download"><Download className="w-3.5 h-3.5" /></button>
            <a href={mediaUrl(img.path)} target="_blank" rel="noreferrer" className="px-2 flex items-center rounded-lg bg-ink-800 hover:bg-ink-700 text-ink-200" aria-label="Open full size"><ExternalLink className="w-3.5 h-3.5" /></a>
          </div>
        </figure>
      ))}
      {images.length === 0 && !job.running && <p className="flex items-center gap-1 text-[10px] text-ink-600"><ImageIcon className="w-3 h-3" /> Pictures you draw appear here.</p>}
    </div>
  )
}
