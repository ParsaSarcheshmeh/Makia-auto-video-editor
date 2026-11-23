import React, { useState } from 'react'
import {
  Sparkles,
  CheckCircle2,
  Cpu,
  SplitSquareVertical,
  AudioLines,
  Volume2
} from 'lucide-react'
import type { QualityReport } from '../../types'
import { toast } from '../../lib/toast'
import { Select } from '../Select'

interface QualityPanelProps {
  report: QualityReport | null
  videoPath: string | null
  onRunEnhance: (config: any) => void
  onRunCompress: (config: any) => void
  onGeneratePreview: (config: any) => Promise<string | null>
  onAudioPreview: (config: any) => Promise<string | null>
  isProcessing: boolean
}

export const QualityPanel: React.FC<QualityPanelProps> = ({
  report,
  onRunEnhance,
  onRunCompress,
  onGeneratePreview,
  onAudioPreview,
  isProcessing,
}) => {
  const [activeTab, setActiveTab] = useState<'audit' | 'enhance' | 'compress'>('audit')
  const [abPreviewUrl, setAbPreviewUrl] = useState<string | null>(null)
  const [isPreviewLoading, setIsPreviewLoading] = useState<boolean>(false)
  const [audioPreviewUrl, setAudioPreviewUrl] = useState<string | null>(null)
  const [isAudioPreviewLoading, setIsAudioPreviewLoading] = useState<boolean>(false)
  const [aiAvailable, setAiAvailable] = useState<boolean>(true)

  // Enhancement settings
  const [casStrength, setCasStrength] = useState<number>(0.42)
  const [enableDenoise, setEnableDenoise] = useState<boolean>(true)
  const [enableUpscale, setEnableUpscale] = useState<boolean>(false)
  const [enableAudioMaster, setEnableAudioMaster] = useState<boolean>(true)
  const [enableAudioDenoise, setEnableAudioDenoise] = useState<boolean>(true)
  const [denoiseEngine, setDenoiseEngine] = useState<'ai' | 'classic'>('ai')
  const [denoiseStrength, setDenoiseStrength] = useState<number>(0.75)
  const [presenceDb, setPresenceDb] = useState<number>(2.0)
  const [contrastBoost, setContrastBoost] = useState<number>(1.06)
  const [saturationBoost, setSaturationBoost] = useState<number>(1.08)

  React.useEffect(() => {
    const suggested = report?.suggested_enhancements?.audio
    if (!suggested) return
    setEnableAudioDenoise(Boolean(suggested.denoise))
    setDenoiseEngine(suggested.denoise_engine === 'classic' ? 'classic' : 'ai')
    if (typeof suggested.denoise_strength === 'number') setDenoiseStrength(suggested.denoise_strength)
    if (typeof suggested.presence_db === 'number') setPresenceDb(suggested.presence_db)
    if (typeof suggested.ai_available === 'boolean') setAiAvailable(suggested.ai_available)
  }, [report])

  React.useEffect(() => {
    fetch('/api/audio/capabilities')
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (data && typeof data.ai_denoise === 'boolean') setAiAvailable(data.ai_denoise)
      })
      .catch(() => setAiAvailable(false))
  }, [])

  // Compression settings
  const [compMode, setCompMode] = useState<'smart_cq' | 'target_size'>('smart_cq')
  const [compCodec, setCompCodec] = useState<string>('h264')
  // Which encoder each codec family really uses here: the graphics card's when it works, the processor's otherwise.
  const [encoders, setEncoders] = useState<{ gpu: string | null; families: Record<string, { encoder: string; hardware: boolean; fallback: boolean }> } | null>(null)
  React.useEffect(() => {
    fetch('/api/system/encoders')
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => { if (data?.families) setEncoders(data) })
      .catch(() => setEncoders(null))
  }, [])
  // The second line under each codec in the menu: which encoder it uses here (empty until the server answers).
  const encoderNote = (family: string) => {
    const f = encoders?.families[family]
    if (!f) return undefined
    if (f.fallback) return `Not available here, saves as H.264 (${f.encoder})`
    return f.hardware ? 'Encoded on the graphics card' : 'Encoded on the processor'
  }
  const [compCq, setCompCq] = useState<number>(21)
  const [targetMb, setTargetMb] = useState<number>(24.0)
  // Raw text while the field is being typed into, so the caret never snaps and
  // targetMb itself can never become NaN (which would serialize as null and
  // make the backend reject the request).
  const [targetMbDraft, setTargetMbDraft] = useState<string | null>(null)

  const parsedTargetMb = targetMbDraft !== null ? parseFloat(targetMbDraft) : targetMb
  const isTargetMbValid = Number.isFinite(parsedTargetMb) && parsedTargetMb > 0

  const applyTargetMb = (v: number) => {
    setTargetMb(v)
    setTargetMbDraft(null)
  }

  const buildConfig = () => {
    const portrait = report?.metadata.is_portrait
    const targetW = portrait ? 1080 : 1920
    const targetH = portrait ? 1920 : 1080
    return {
      sharpen: { enabled: casStrength > 0, type: 'cas', strength: casStrength },
      denoise: { enabled: enableDenoise, temporal: 0.08, spatial: 2.0 },
      upscale: { enabled: enableUpscale, target_width: targetW, target_height: targetH, filter: 'lanczos', dither: 'error_diffusion' },
      color_grade: { enabled: true, contrast: contrastBoost, saturation: saturationBoost, deband: true },
      audio: {
        enabled: enableAudioMaster,
        denoise: enableAudioDenoise,
        denoise_engine: denoiseEngine,
        denoise_strength: denoiseStrength,
        declick: enableAudioDenoise,
        declip: report?.audio.loudness_status === 'clipping',
        highpass_hz: 80,
        presence_db: presenceDb,
        dialogue_enhance: enableAudioDenoise ? 1.1 : 0,
        compressor: true,
        loudnorm: true,
        target_lufs: -14.0,
      },
    }
  }

  const handlePreview = async () => {
    setIsPreviewLoading(true)
    const url = await onGeneratePreview(buildConfig())
    setAbPreviewUrl(url)
    setIsPreviewLoading(false)
  }

  const handleAudioPreview = async () => {
    setIsAudioPreviewLoading(true)
    const url = await onAudioPreview(buildConfig())
    setAudioPreviewUrl(url)
    setIsAudioPreviewLoading(false)
  }

  const handleApplyEnhancement = () => {
    onRunEnhance(buildConfig())
  }

  const handleApplyCompression = () => {
    if (compMode === 'target_size' && (!Number.isFinite(targetMb) || targetMb <= 0)) {
      toast.error('Please enter a valid target size in MB (greater than 0).')
      return
    }
    const cfg = {
      mode: compMode,
      codec: compCodec,
      cq: compCq,
      target_mb: targetMb,
      preset: 'p6',
      audio_bitrate_kbps: 160,
    }
    onRunCompress(cfg)
  }

  return (
    <div className="panel-in flex-1 flex flex-col bg-transparent p-4 md:p-6 overflow-y-auto max-w-5xl mx-auto w-full select-none">
      {/* Top Header & Navigation */}
      <div className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between border-b border-ink-750 pb-4 mb-6">
        <div className="min-w-0">
          <h2 className="h-display !text-[26px] flex items-center gap-2.5">
            <Sparkles className="w-5 h-5 text-signal-400 shrink-0" />
            Video Intelligence & Enhancement Studio
          </h2>
          <p className="text-xs text-ink-400 mt-0.5">
            Automated quality diagnostics, enhancement filters and smart compression (on the graphics card when there is one).
          </p>
        </div>

        <div className="flex items-center bg-ink-950/70 p-1 rounded-xl border border-ink-750 text-xs shadow-inner w-full md:w-auto md:shrink-0 overflow-x-auto">
          <button
            onClick={() => setActiveTab('audit')}
            className={`flex-1 md:flex-none whitespace-nowrap px-3 py-1.5 rounded-lg font-semibold transition ${
              activeTab === 'audit' ? 'seg-active text-white' : 'text-ink-400 hover:text-white hover:bg-white/5'
            }`}
          >
            Quality Audit
          </button>
          <button
            onClick={() => setActiveTab('enhance')}
            className={`flex-1 md:flex-none whitespace-nowrap px-3 py-1.5 rounded-lg font-semibold transition ${
              activeTab === 'enhance' ? 'seg-active text-white' : 'text-ink-400 hover:text-white hover:bg-white/5'
            }`}
          >
            Enhancement Filters
          </button>
          <button
            onClick={() => setActiveTab('compress')}
            className={`flex-1 md:flex-none whitespace-nowrap px-3 py-1.5 rounded-lg font-semibold transition ${
              activeTab === 'compress' ? 'seg-active text-white' : 'text-ink-400 hover:text-white hover:bg-white/5'
            }`}
          >
            Smart Compression
          </button>
        </div>
      </div>

      {report ? (
        activeTab === 'audit' ? (
          /* TAB 1: Quality Audit */
          <div className="space-y-6">
            {/* Score & Key Metrics Banner */}
            <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
              {/* Overall Score */}
              <div className="tile p-5 rounded-2xl flex flex-col items-center justify-center text-center">
                <div className="eyebrow mb-2">
                  Quality Score
                </div>
                <div className="text-4xl font-black bg-gradient-to-tr from-emerald-400 to-amber-300 bg-clip-text text-transparent">
                  {report.overall_quality_score}/100
                </div>
                <span className="text-[11px] text-emerald-400 mt-1 font-medium">
                  {report.overall_quality_score >= 80
                    ? 'Excellent Master'
                    : report.overall_quality_score >= 60
                    ? 'Good (Can Improve)'
                    : 'Requires Enhancement'}
                </span>
              </div>

              {/* Resolution & Codec */}
              <div className="tile p-4 rounded-2xl flex flex-col justify-between">
                <div className="eyebrow">Resolution & Format</div>
                <div>
                  <div className="text-lg font-bold text-white font-mono">
                    {report.metadata.width}×{report.metadata.height}
                  </div>
                  <div className="text-xs text-ink-400 font-mono mt-0.5">
                    {report.metadata.aspect_ratio} ({report.metadata.is_portrait ? 'Portrait 9:16' : 'Landscape 16:9'}) • {report.metadata.fps} fps
                  </div>
                </div>
                <div className="text-[11px] text-signal-400 font-mono">
                  Codec: {report.metadata.vcodec.toUpperCase()} • {report.metadata.bitrate_kbps} kbps
                </div>
              </div>

              {/* Visual Health */}
              <div className="tile p-4 rounded-2xl flex flex-col justify-between">
                <div className="eyebrow">Visual Health</div>
                <div className="space-y-1.5">
                  <div className="flex justify-between text-xs">
                    <span className="text-ink-400">Sharpness</span>
                    <span className="text-white font-mono">{report.visual.sharpness_score}/100</span>
                  </div>
                  <div className="flex justify-between text-xs">
                    <span className="text-ink-400">Noise Level</span>
                    <span className="text-white font-mono">{report.visual.noise_score}/100</span>
                  </div>
                  <div className="flex justify-between text-xs">
                    <span className="text-ink-400">Contrast</span>
                    <span className="text-white font-mono">{report.visual.contrast_score}/100</span>
                  </div>
                </div>
                <div className="text-[11px] text-amber-400">
                  Exposure: {report.visual.exposure_status}
                </div>
              </div>

              {/* Audio Health */}
              <div className="tile p-4 rounded-2xl flex flex-col justify-between">
                <div className="eyebrow">Audio Mastering</div>
                <div className="space-y-1">
                  <div className="text-base font-bold text-white font-mono">
                    {report.audio.integrated_loudness_lufs} LUFS
                  </div>
                  <div className="text-xs text-ink-400 font-mono">
                    Noise {report.audio.noise_score ?? 0}/100 • Floor {report.audio.noise_floor_db ?? '—'} dB
                  </div>
                </div>
                <div className="text-[11px] text-emerald-400">
                  Peak {report.audio.true_peak_dbfs} dBFS • {report.audio.loudness_status}
                </div>
              </div>
            </div>

            {/* Recommendations List */}
            <div className="tile p-5 rounded-2xl">
              <h3 className="h-title mb-3 flex items-center gap-2">
                <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                Detected Opportunities & Action Plan
              </h3>
              <div className="space-y-2">
                {report.recommendations.map((rec, idx) => (
                  <div
                    key={idx}
                    className="p-3 bg-ink-900/80 rounded-xl border border-ink-800 text-xs text-ink-200 flex items-start gap-2.5"
                  >
                    <span className="w-5 h-5 rounded-full bg-signal-500/20 text-signal-400 flex items-center justify-center shrink-0 text-[10px] font-bold mt-0.5">
                      {idx + 1}
                    </span>
                    <span className="leading-relaxed">{rec}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        ) : activeTab === 'enhance' ? (
          /* TAB 2: Enhancement Filters */
          <div className="space-y-6">
            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
              {/* Controls */}
              <div className="tile p-5 rounded-2xl space-y-4">
                <h3 className="h-title mb-3">Adaptive Filter Settings</h3>

                {/* CAS Sharpening */}
                <div className="space-y-1.5">
                  <div className="flex justify-between text-xs">
                    <span className="text-ink-300 font-medium">AMD Contrast Adaptive Sharpening (CAS)</span>
                    <span className="font-mono text-amber-400">{casStrength.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.0}
                    max={0.8}
                    step={0.02}
                    value={casStrength}
                    onChange={(e) => setCasStrength(parseFloat(e.target.value))}
                    className="w-full h-1.5 bg-ink-800 rounded appearance-none cursor-pointer accent-signal-500"
                  />
                  <p className="text-[10px] text-ink-500">Restores crisp edges without ringing artifacts.</p>
                </div>

                {/* Denoise */}
                <div className="flex items-center justify-between pt-3 border-t border-ink-800/80">
                  <div>
                    <div className="text-xs text-ink-300 font-medium">Dual Temporal / Spatial Denoiser</div>
                    <div className="text-[10px] text-ink-500">Cleans sensor grain & high-frequency noise.</div>
                  </div>
                  <input
                    type="checkbox"
                    checked={enableDenoise}
                    onChange={(e) => setEnableDenoise(e.target.checked)}
                    className="w-4 h-4 rounded accent-signal-500 cursor-pointer"
                  />
                </div>

                {/* Upscale */}
                <div className="flex items-center justify-between pt-3 border-t border-ink-800/80">
                  <div>
                    <div className="text-xs text-ink-300 font-medium">Lanczos 1080p Upscale with Dither</div>
                    <div className="text-[10px] text-ink-500">Rescales 720p footage to 1080p high fidelity.</div>
                  </div>
                  <input
                    type="checkbox"
                    checked={enableUpscale}
                    onChange={(e) => setEnableUpscale(e.target.checked)}
                    className="w-4 h-4 rounded accent-signal-500 cursor-pointer"
                  />
                </div>

                {/* Color Grade */}
                <div className="pt-3 border-t border-ink-800/80 space-y-2">
                  <div className="text-xs text-ink-300 font-medium">Color Tone & Contrast Boost</div>
                  <div className="grid grid-cols-2 gap-3">
                    <div>
                      <span className="text-[11px] text-ink-400">Contrast: {contrastBoost}x</span>
                      <input
                        type="range"
                        min={1.0}
                        max={1.15}
                        step={0.01}
                        value={contrastBoost}
                        onChange={(e) => setContrastBoost(parseFloat(e.target.value))}
                        className="w-full h-1 bg-ink-800 rounded appearance-none cursor-pointer accent-signal-500"
                      />
                    </div>
                    <div>
                      <span className="text-[11px] text-ink-400">Vibrance: {saturationBoost}x</span>
                      <input
                        type="range"
                        min={1.0}
                        max={1.2}
                        step={0.01}
                        value={saturationBoost}
                        onChange={(e) => setSaturationBoost(parseFloat(e.target.value))}
                        className="w-full h-1 bg-ink-800 rounded appearance-none cursor-pointer accent-signal-500"
                      />
                    </div>
                  </div>
                </div>

                {/* Audio restoration */}
                <div className="pt-3 border-t border-ink-800/80 space-y-3">
                  <div className="flex items-center justify-between">
                    <div>
                      <div className="text-xs text-ink-300 font-medium flex items-center gap-1.5">
                        <AudioLines className="w-3.5 h-3.5 text-emerald-400" />
                        Audio Restoration
                      </div>
                      <div className="text-[10px] text-ink-500">
                        {aiAvailable ? 'RNNoise speech model is available.' : 'FFT denoiser only. RNNoise model missing.'}
                      </div>
                    </div>
                    <input
                      type="checkbox"
                      checked={enableAudioMaster}
                      onChange={(e) => setEnableAudioMaster(e.target.checked)}
                      className="w-4 h-4 rounded accent-signal-500 cursor-pointer"
                    />
                  </div>

                  {enableAudioMaster && (
                    <div className="space-y-2.5 pl-1">
                      <div className="flex items-center justify-between">
                        <span className="text-[11px] text-ink-300">Remove noise</span>
                        <input
                          type="checkbox"
                          checked={enableAudioDenoise}
                          onChange={(e) => setEnableAudioDenoise(e.target.checked)}
                          className="w-3.5 h-3.5 rounded accent-emerald-500 cursor-pointer"
                        />
                      </div>
                      <div className="grid grid-cols-2 gap-2">
                        <button
                          type="button"
                          disabled={!aiAvailable}
                          onClick={() => setDenoiseEngine('ai')}
                          className={`px-2 py-1.5 rounded-lg text-[11px] font-semibold border ${
                            denoiseEngine === 'ai'
                              ? 'bg-emerald-600/20 border-emerald-500 text-emerald-300'
                              : 'bg-ink-900 border-ink-800 text-ink-400'
                          } disabled:opacity-40`}
                        >
                          AI RNNoise
                        </button>
                        <button
                          type="button"
                          onClick={() => setDenoiseEngine('classic')}
                          className={`px-2 py-1.5 rounded-lg text-[11px] font-semibold border ${
                            denoiseEngine === 'classic'
                              ? 'bg-emerald-600/20 border-emerald-500 text-emerald-300'
                              : 'bg-ink-900 border-ink-800 text-ink-400'
                          }`}
                        >
                          Classic FFT
                        </button>
                      </div>
                      <div>
                        <div className="flex justify-between text-[11px] text-ink-400">
                          <span>Strength</span>
                          <span className="font-mono text-emerald-400">{Math.round(denoiseStrength * 100)}%</span>
                        </div>
                        <input
                          type="range"
                          min={0.15}
                          max={1}
                          step={0.05}
                          value={denoiseStrength}
                          onChange={(e) => setDenoiseStrength(parseFloat(e.target.value))}
                          className="w-full h-1 bg-ink-800 rounded appearance-none cursor-pointer accent-emerald-500"
                        />
                      </div>
                      <div>
                        <div className="flex justify-between text-[11px] text-ink-400">
                          <span>Vocal presence</span>
                          <span className="font-mono">{presenceDb.toFixed(1)} dB</span>
                        </div>
                        <input
                          type="range"
                          min={0}
                          max={6}
                          step={0.5}
                          value={presenceDb}
                          onChange={(e) => setPresenceDb(parseFloat(e.target.value))}
                          className="w-full h-1 bg-ink-800 rounded appearance-none cursor-pointer accent-signal-500"
                        />
                      </div>
                    </div>
                  )}
                </div>

                {/* Actions */}
                <div className="pt-4 flex flex-col gap-2">
                  <div className="flex items-center gap-2">
                    <button
                      onClick={handlePreview}
                      disabled={isPreviewLoading}
                      className="flex-1 py-2 rounded-xl bg-ink-800 text-white text-xs font-semibold flex items-center justify-center gap-1.5 transition border border-ink-700"
                    >
                      <SplitSquareVertical className="w-4 h-4 text-signal-400" />
                      {isPreviewLoading ? 'Rendering...' : 'Picture A/B'}
                    </button>
                    <button
                      onClick={handleAudioPreview}
                      disabled={isAudioPreviewLoading || !enableAudioMaster}
                      className="flex-1 py-2 rounded-xl bg-ink-800 text-white text-xs font-semibold flex items-center justify-center gap-1.5 transition border border-ink-700 disabled:opacity-40"
                    >
                      <Volume2 className="w-4 h-4 text-emerald-400" />
                      {isAudioPreviewLoading ? 'Cleaning...' : 'Hear Restored'}
                    </button>
                  </div>
                  <button
                    onClick={handleApplyEnhancement}
                    disabled={isProcessing}
                    className="w-full py-2 rounded-xl cta text-xs font-bold flex items-center justify-center gap-1.5 transition disabled:opacity-50 disabled:shadow-none"
                  >
                    <Sparkles className="w-4 h-4" />
                    Apply Picture + Audio
                  </button>
                </div>
              </div>

              {/* Live Preview Display */}
              <div className="tile p-4 rounded-2xl flex flex-col justify-center items-center gap-4">
                {audioPreviewUrl && (
                  <div className="w-full space-y-1.5">
                    <span className="text-xs font-semibold text-ink-300">Restored audio excerpt</span>
                    <audio src={audioPreviewUrl} controls className="w-full" />
                  </div>
                )}
                {abPreviewUrl ? (
                  <div className="w-full space-y-2">
                    <span className="text-xs font-semibold text-ink-300">
                      Side-by-Side Comparison (Left: Original | Right: Enhanced)
                    </span>
                    <img
                      src={abPreviewUrl}
                      alt="A/B Comparison"
                      className="w-full rounded-xl border border-ink-800 shadow-xl object-contain max-h-[440px]"
                    />
                  </div>
                ) : (
                  <div className="text-center p-8 text-ink-500 text-xs">
                    Click "A/B Split Preview" to render a real-time comparison frame.
                  </div>
                )}
              </div>
            </div>
          </div>
        ) : (
          /* TAB 3: Smart Compression */
          <div className="max-w-2xl mx-auto tile p-6 rounded-2xl space-y-5">
            <div>
              <h3 className="h-title mb-1">Smart Compression</h3>
              <p className="text-xs text-ink-400">
                Drastically shrink bloated phone camera bitrates with zero visible loss.
              </p>
            </div>

            {/* Mode Picker */}
            <div className="grid grid-cols-2 gap-3">
              <button
                onClick={() => setCompMode('smart_cq')}
                className={`p-3 rounded-xl border text-left transition ${
                  compMode === 'smart_cq'
                    ? 'bg-signal-600/20 border-signal-500 text-white'
                    : 'bg-ink-900/60 border-ink-800 text-ink-400 hover:bg-ink-800'
                }`}
              >
                <div className="text-xs font-bold">Smart Lossless (CQ)</div>
                <div className="text-[10px] text-ink-400 mt-1">Perceptually lossless, ~60% smaller file size.</div>
              </button>

              <button
                onClick={() => setCompMode('target_size')}
                className={`p-3 rounded-xl border text-left transition ${
                  compMode === 'target_size'
                    ? 'bg-signal-600/20 border-signal-500 text-white'
                    : 'bg-ink-900/60 border-ink-800 text-ink-400 hover:bg-ink-800'
                }`}
              >
                <div className="text-xs font-bold">Target File Size (MB)</div>
                <div className="text-[10px] text-ink-400 mt-1">Strict budget for Discord (25MB) or WhatsApp.</div>
              </button>
            </div>

            {/* Codec */}
            <div className="space-y-1.5">
              <label className="text-xs text-ink-400 font-medium">Codec</label>
              <Select
                value={compCodec}
                onChange={setCompCodec}
                ariaLabel="Codec"
                options={[
                  { value: 'h264', label: 'H.264 (plays everywhere — recommended)', hint: encoderNote('h264') },
                  { value: 'av1', label: 'AV1 (maximum compression)', hint: encoderNote('av1') },
                  { value: 'hevc', label: 'HEVC / H.265 (small, may not preview in the browser)', hint: encoderNote('hevc') },
                ]}
                className="w-full bg-ink-850 text-xs text-white p-2.5 rounded-xl border border-ink-800 focus:outline-none focus:border-signal-500"
              />
              {encoders && <p className="text-[10px] text-ink-500">{encoders.gpu ? `Graphics card: ${encoders.gpu}.` : 'No NVIDIA graphics card found: videos are encoded on the processor (slower, same quality).'}</p>}
            </div>

            {/* Mode Controls */}
            {compMode === 'smart_cq' ? (
              <div className="space-y-1.5">
                <div className="flex justify-between text-xs">
                  <span className="text-ink-400">Constant Quality (CQ)</span>
                  <span className="font-mono text-emerald-400">{compCq}</span>
                </div>
                <input
                  type="range"
                  min={16}
                  max={28}
                  step={1}
                  value={compCq}
                  onChange={(e) => setCompCq(parseInt(e.target.value))}
                  className="w-full h-1.5 bg-ink-800 rounded appearance-none cursor-pointer accent-emerald-500"
                />
                <div className="flex justify-between text-[10px] text-ink-500">
                  <span>CQ 16 (Pristine Master)</span>
                  <span>CQ 21 (Optimal)</span>
                  <span>CQ 28 (Small)</span>
                </div>
              </div>
            ) : (
              <div className="space-y-2">
                <label className="text-xs text-ink-400 font-medium">Target Size (MB)</label>
                <div className="flex items-center gap-2">
                  <input
                    type="number"
                    min={1}
                    max={10000}
                    step={0.5}
                    value={targetMbDraft !== null ? targetMbDraft : targetMb}
                    onChange={(e) => {
                      const raw = e.target.value
                      setTargetMbDraft(raw)
                      const val = parseFloat(raw)
                      if (Number.isFinite(val) && val > 0) {
                        setTargetMb(val)
                      }
                    }}
                    onBlur={() => setTargetMbDraft(null)}
                    className="w-28 bg-ink-850 text-xs text-white p-2.5 rounded-xl border border-ink-800 focus:outline-none focus:border-signal-500"
                  />
                  <button
                    onClick={() => applyTargetMb(24.0)}
                    className="px-3 py-2 bg-ink-800 hover:bg-ink-700 text-ink-200 text-xs rounded-lg transition"
                  >
                    Discord (&lt;25 MB)
                  </button>
                  <button
                    onClick={() => applyTargetMb(15.0)}
                    className="px-3 py-2 bg-ink-800 hover:bg-ink-700 text-ink-200 text-xs rounded-lg transition"
                  >
                    WhatsApp (&lt;16 MB)
                  </button>
                </div>
              </div>
            )}

            {/* Run Button */}
            <button
              onClick={handleApplyCompression}
              disabled={isProcessing || (compMode === 'target_size' && !isTargetMbValid)}
              className="w-full py-2.5 rounded-xl cta text-xs font-bold flex items-center justify-center gap-2 transition disabled:opacity-50"
            >
              <Cpu className="w-4 h-4" />
              Start Compression
            </button>
          </div>
        )
      ) : (
        <div className="text-center py-20 text-ink-500 text-xs">
          Open a video file to run quality diagnostics.
        </div>
      )}
    </div>
  )
}
