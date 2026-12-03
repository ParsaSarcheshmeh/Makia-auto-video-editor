import React, { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react'
import { AlertTriangle, Check, CornerDownLeft, Loader2, MessageSquareText, Send, Sparkles, Square, Trash2, Undo2, X } from 'lucide-react'
import { Badge, Card, inputCls } from '../AI/aiUi'
import { toast } from '../../lib/toast'
import { agentHealth, connectInkling, type AgentHealth, type AgentOp, type AgentTurn } from '../../lib/agent'
import { chatStore, projectPrint, type ChatLine } from '../../lib/agentChat'

/**
 * The chat that edits the video: type what you want, the agent calls the studio's own editing tools, and the panel
 * shows exactly what it changed.
 *
 * Nothing is applied behind your back. A turn carries the project it produced (`after`) and the studio's own verdict
 * on it (`verification`): the shape check and the diff of what really moved. "Apply" puts that project into the studio
 * as one undoable step. The conversation itself lives in `lib/agentChat` because a turn takes minutes and the panel is
 * unmounted every time another tab is opened.
 */

const PROGRESS: Record<string, string> = {
  starting_music: 'Starting the music engine…',
  music_planning: 'Planning the instrumental…',
  music_rendering: 'Generating the soundtrack…',
  'music_rendering again (a voice was heard)': 'Regenerating the soundtrack without vocals…',
  music_done: 'Soundtrack generated. Finishing the edit…',
  captions_extracting_audio: 'Preparing the audio for transcription…',
  captions_analyzing_waveform: 'Listening to the audio…',
  captions_transcribing: 'Transcribing the speech…',
  captions_segmenting: 'Writing the captions…',
  captions_done: 'Captions written. Finishing the edit…',
  preview_rendering: 'Rendering the preview…',
}

interface Props {
  /** The studio's project, in the shape the agent's tools read (video, captions, overlays, texts, tracks, edit, preset). */
  project: Record<string, unknown> | null
  duration: number
  videoPath: string | null
  /** Put the turn's project into the studio. The studio's own undo history keeps the way back. */
  onApply: (project: Record<string, unknown>) => void
  /** The studio's undo, so "Undo" next to an applied answer really takes it back. */
  onUndo: () => void
  onOpenModels: () => void
}

const OpRow: React.FC<{ op: AgentOp }> = ({ op }) => {
  const script = op.tool === 'run_code' && typeof op.arguments?.code === 'string' ? op.arguments.code : ''
  return (
    <li className="flex items-start gap-2 rounded-lg bg-ink-900/70 border border-ink-800 px-2 py-1.5">
      <Badge tone={op.ok ? 'emerald' : 'rose'}>{op.ok ? 'done' : 'refused'}</Badge>
      <span className="min-w-0 flex-1">
        <span className="block font-mono text-[10px] text-ink-500">{op.tool}</span>
        <span className={`block text-[11px] leading-snug break-words ${op.ok ? 'text-ink-200' : 'text-rose-200'}`}>
          {op.ok ? op.summary || 'changed' : op.error || 'refused'}
        </span>
        {script && (
          <details className="mt-1">
            <summary className="cursor-pointer text-[10px] text-ink-500 hover:text-ink-300">View the script</summary>
            <pre className="mt-1 max-h-48 overflow-auto rounded bg-ink-950/80 p-2 text-[10px] leading-snug text-ink-300 whitespace-pre-wrap break-words">{script}</pre>
          </details>
        )}
      </span>
    </li>
  )
}

/** The proof strip: what the diff found, and anything the editor would trip on. */
const Verdict: React.FC<{ turn: AgentTurn }> = ({ turn }) => {
  const { shape, diff } = turn.verification
  const troubles = shape.issues.filter((i) => i.level === 'error')
  return (
    <div className="mt-2 flex flex-wrap items-center gap-1.5" data-testid="agent-verdict">
      <Badge tone={diff.changed.length ? 'signal' : 'ink'}>
        {diff.changed.length} change{diff.changed.length === 1 ? '' : 's'} proven
      </Badge>
      {shape.ok ? <Badge tone="emerald">project checks out</Badge> : <Badge tone="amber">{troubles.length || shape.errors} problem{troubles.length === 1 ? '' : 's'}</Badge>}
      {diff.not_applied.length > 0 && <Badge tone="rose">{diff.not_applied.length} claimed, not found</Badge>}
      {diff.unexpected.length > 0 && <Badge tone="amber">{diff.unexpected.length} unasked change{diff.unexpected.length === 1 ? '' : 's'}</Badge>}
    </div>
  )
}

/** Do these two projects describe the same document? Cheap enough for a handful of turns, and exact. */

const Row: React.FC<{ line: ChatLine; print: string; applied: Record<string, string>; askedAbout: Record<string, string>; onApply: () => void; onDrop: () => void; onUndoApply: () => void }> = ({ line, print, applied, askedAbout, onApply, onDrop, onUndoApply }) => {
  const turn = line.turn
  // "In the project" means the project is exactly what that answer left behind: an undo anywhere in the studio takes
  // the mark away by itself, and the Undo button only ever appears while it is really this answer that is in there.
  const inProject = Boolean(turn) && applied[turn!.id] !== undefined && applied[turn!.id] === print
  // Compared with what the project was when the question was asked: the answer itself is expected to change it.
  const asked = turn ? askedAbout[turn.id] : undefined
  const stale = Boolean(turn) && !inProject && asked !== print
  return (
    <div className={line.role === 'user' ? 'flex justify-end' : ''}>
      <div className={`max-w-[92%] min-w-0 rounded-xl px-3 py-2 ${line.role === 'user' ? 'bg-signal-500/15 border border-signal-500/30' : 'bg-ink-900/60 border border-ink-800'}`}>
        <div className={`text-xs leading-relaxed whitespace-pre-wrap break-words ${line.failed ? 'text-rose-200' : 'text-ink-100'}`}>{line.text}</div>
        {turn && (
          <>
            {turn.ops.length > 0 && <ul className="mt-2 space-y-1">{turn.ops.map((op, i) => <OpRow key={i} op={op} />)}</ul>}
            <Verdict turn={turn} />
            <div className="mt-2 flex flex-wrap items-center gap-1.5">
              {inProject ? (
                <>
                  <Badge tone="emerald"><Check className="w-3 h-3 mr-0.5" /> Applied</Badge>
                  <button type="button" onClick={onUndoApply}
                    className="inline-flex items-center gap-1 rounded-md border border-ink-700 px-2 py-1 text-[11px] text-ink-300 hover:text-white hover:border-ink-500">
                    <Undo2 className="w-3 h-3" /> Undo
                  </button>
                </>
              ) : (
                <button type="button" onClick={onApply} disabled={turn.ops.every((o) => !o.ok)}
                  className="inline-flex items-center gap-1 rounded-md bg-signal-500/20 hover:bg-signal-500/30 px-2 py-1 text-[11px] font-semibold text-signal-200 disabled:opacity-40">
                  <CornerDownLeft className="w-3 h-3" /> {stale ? 'Apply anyway' : 'Apply'}
                </button>
              )}
              <button type="button" onClick={onDrop}
                className="inline-flex items-center gap-1 rounded-md border border-ink-700 px-2 py-1 text-[11px] text-ink-300 hover:text-white hover:border-ink-500">
                <Trash2 className="w-3 h-3" /> Throw away
              </button>
              <span className="ml-auto font-mono text-[10px] text-ink-500">{turn.model} · {turn.seconds.toFixed(1)} s</span>
            </div>
            {stale && (
              <div className="mt-1.5 flex items-start gap-1.5 text-[10px] text-amber-300">
                <AlertTriangle className="w-3 h-3 shrink-0 mt-0.5" />
                The project changed while this answer was being made, so applying it also undoes those changes.
              </div>
            )}
          </>
        )}
      </div>
    </div>
  )
}

export const AgentChat: React.FC<Props> = ({ project, duration, videoPath, onApply, onUndo, onOpenModels }) => {
  const state = useSyncExternalStore(chatStore.subscribe, chatStore.get, chatStore.get)
  // One print per project change instead of one per row per render: a long transcript is a lot of JSON otherwise.
  const print = useMemo(() => projectPrint(project), [project])
  const [pinning, setPinning] = useState<string | null>(null)
  const [text, setText] = useState(state.draft)
  const [withFrame, setWithFrame] = useState(false)
  const [connectingInkling, setConnectingInkling] = useState(false)
  const [health, setHealth] = useState<AgentHealth | null>(null)
  const endRef = useRef<HTMLDivElement | null>(null)
  const boxRef = useRef<HTMLTextAreaElement | null>(null)

  const check = useCallback(async () => {
    try {
      setHealth(await agentHealth())
    } catch (err) {
      setHealth(null)
      toast.error(`Could not ask the agent's health: ${err instanceof Error ? err.message : err}`)
    }
  }, [])

  useEffect(() => { void check() }, [check])
  useEffect(() => {
    if (!pinning) return
    chatStore.markApplied(pinning, print)
    setPinning(null)
  }, [pinning, print])
  useEffect(() => { endRef.current?.scrollIntoView({ block: 'end' }) }, [state.lines, state.busy])
  // A failure hands the typed words back, and a busy turn may have cleared the box: follow the store.
  useEffect(() => { setText((old) => (old === state.draft ? old : state.draft)) }, [state.draft])

  const canShareFrames = health?.route.supports_vision !== false
  const ready = Boolean(health?.route.ok && health?.probe.ok)

  const connectLocalInkling = async () => {
    setConnectingInkling(true)
    try {
      await connectInkling()
      await check()
    } catch (error) {
      toast.error(error instanceof Error ? error.message : 'Could not connect to local Inkling.')
    } finally {
      setConnectingInkling(false)
    }
  }

  const send = async (spoken?: string) => {
    const message = (spoken ?? text).trim()
    if (!message || state.busy) return
    if (!project) return void toast.info('Open a video first, so the agent has something to edit.')
    if (!ready) return void toast.info('Choose an assistant model in AI Models.')
    if (!duration) return void toast.info('Wait for the video to finish loading, then send.')
    const history = state.lines
      .filter((l) => l.role === 'user' || l.turn?.reply)
      .slice(-8)
      .map((l) => ({ role: (l.role === 'user' ? 'user' : 'assistant') as 'user' | 'assistant', content: l.text }))
    chatStore.setDraft('')
    boxRef.current?.focus()
    await chatStore.send({ project, duration, video_path: videoPath, message, history, with_frame: canShareFrames && withFrame })
  }

  const apply = (turn: AgentTurn) => {
    try {
      onApply(turn.after)
      // The print is taken after the studio has the new project (the effect below), not from the answer: applying a cut
      // rewrites the clips, so the answer's own print would not match what the studio ends up holding.
      setPinning(turn.id)
      toast.success('Applied. Undo puts the project back.')
    } catch (err) {
      toast.error(`Could not apply: ${err instanceof Error ? err.message : err}`)
    }
  }

  return (
    <Card
      title={<><MessageSquareText className="w-4 h-4 text-signal-400" /> Assistant</>}
      right={
        health
          ? ready
            ? <Badge tone="emerald" title={health.route.label || health.route.model}>{health.route.model || 'ready'}</Badge>
            : <Badge tone="rose">model offline</Badge>
          : <Badge tone="ink">checking…</Badge>
      }
      className="min-w-0"
    >
      {!health && (
        <div className="mb-3 flex items-center gap-2 text-[11px] text-ink-400" aria-live="polite">
          <Loader2 className="w-3 h-3 animate-spin text-signal-400" /> asking the studio which model the assistant runs on…
        </div>
      )}

      {health && !ready && (
        <div className="mb-3 rounded-lg border border-amber-500/40 bg-amber-500/10 p-2.5 text-[11px] text-amber-200" role="alert">
          <div className="flex items-start gap-2">
            <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
            <div className="min-w-0 flex-1">
              <div className="font-medium text-amber-100">
                {health.route.ok ? 'The selected model is unavailable.' : 'No model is set for the assistant yet.'}
              </div>
              <div className="mt-0.5 break-words">{health.probe.message || health.route.message || 'Choose a compatible local model or provider in AI Models.'}</div>
              <div className="mt-2 flex flex-wrap gap-2">
                <button type="button" onClick={onOpenModels} className="inline-flex items-center gap-1.5 rounded-md border border-amber-500/40 px-2 py-1 text-[11px] text-amber-100 hover:bg-amber-500/10">
                  Open AI Models
                </button>
                {health.can_connect_inkling && (
                  <button type="button" disabled={connectingInkling} onClick={() => void connectLocalInkling()}
                    title="Connect to an Inkling 2 Mini server already running on this PC"
                    className="px-2 py-1 text-[11px] text-amber-100 hover:text-white disabled:opacity-50">
                    {connectingInkling ? 'Connecting…' : 'Connect local Inkling'}
                  </button>
                )}
                <button type="button" onClick={() => void check()} className="px-2 py-1 text-[11px] text-amber-200/80 hover:text-white">Check again</button>
              </div>
            </div>
          </div>
        </div>
      )}

      <div className="space-y-2.5 max-h-[min(52vh,520px)] overflow-y-auto pr-1" data-testid="agent-log" role="log" aria-live="polite" aria-label="Conversation with the assistant">
        {state.lines.length === 0 && (
          <div className="rounded-lg border border-ink-800 bg-ink-900/50 p-3 text-[11px] text-ink-400 leading-relaxed">
            <div className="text-ink-200 font-medium mb-1">Say what to change, in your own words.</div>
            <ul className="space-y-1">
              <li>“edit this video with great visuals”</li>
              <li>“zoom in where he shows the benchmark”</li>
              <li>“take the music down under the screen recording”</li>
            </ul>
            <div className="mt-2 text-ink-500">Ask for the whole video and it plans the pass, changes it, and shows every step. The reply is checked against the project before it is shown: a change it claims but the project does not show is marked.</div>
          </div>
        )}
        {state.lines.map((line, k) => (
          <Row key={k} line={line} print={print} applied={state.applied} askedAbout={state.askedAbout}
            onApply={() => line.turn && apply(line.turn)}
            onDrop={() => void chatStore.drop(line.turn?.id ?? '')}
            onUndoApply={onUndo} />
        ))}
        {state.busy && (
          <div className="flex items-center gap-2 text-[11px] text-ink-400" aria-live="polite">
            <Loader2 className="w-3 h-3 animate-spin text-signal-400" /> {PROGRESS[state.stage ?? ''] ?? 'Working on your request…'}
          </div>
        )}
        <div ref={endRef} />
      </div>

      {project && (
        <div className="mt-2.5 flex flex-wrap items-center gap-1.5" data-testid="agent-passes">
          <span className="text-[10px] uppercase tracking-wide text-ink-500">Whole video</span>
          {[
            { label: 'Clean pass', ask: 'give this video the clean look' },
            { label: 'Punchy pass', ask: 'give this video the punchy look' },
            { label: 'Cinematic pass', ask: 'give this video the cinematic look, great visuals' },
            { label: 'Marketing intro', ask: 'make this a marketing intro' },
          ].map(({ label, ask }) => (
            <button key={label} type="button" disabled={state.busy || !ready} onClick={() => void send(ask)}
              className="rounded-md bg-ink-800 px-2 py-0.5 text-[11px] text-ink-200 hover:bg-ink-750 hover:text-white disabled:opacity-40">
              {label}
            </button>
          ))}
        </div>
      )}

      <div className="mt-2.5">
        <label htmlFor="agent-message" className="sr-only">Message for the assistant</label>
        <textarea
          id="agent-message"
          ref={boxRef}
          value={text}
          onChange={(e) => { setText(e.target.value); chatStore.setDraft(e.target.value) }}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault()
              void send()
            }
          }}
          rows={2}
          placeholder={project ? 'What should change? Enter to send, Shift+Enter for a new line.' : 'Open a video first.'}
          disabled={!project}
          className={`${inputCls} resize-y min-h-[46px]`}
          data-testid="agent-input"
        />
        <div className="mt-1.5 flex flex-wrap items-center gap-2">
          {state.busy ? (
            <button type="button" onClick={() => chatStore.cancel()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/50 px-2.5 py-1.5 text-[11px] font-semibold text-rose-200 hover:bg-rose-500/10">
              <Square className="w-3 h-3" /> Stop waiting
            </button>
          ) : (
            <button type="button" onClick={() => void send()} disabled={!text.trim() || !project || !duration}
              className="inline-flex items-center gap-1.5 rounded-lg bg-signal-500 hover:bg-signal-400 px-2.5 py-1.5 text-[11px] font-semibold text-white disabled:opacity-40">
              <Send className="w-3 h-3" /> Send
            </button>
          )}
          {canShareFrames ? <button type="button" role="switch" aria-checked={withFrame} onClick={() => setWithFrame(!withFrame)}
            title="Share up to three frames from the kept footage"
            className={`inline-flex items-center gap-1 rounded-md px-2 py-1 text-[11px] transition ${withFrame ? 'bg-signal-950 text-signal-200' : 'bg-ink-800 text-ink-300 hover:bg-ink-750 hover:text-ink-100'}`}>
            {withFrame ? <Check className="w-3 h-3" /> : <X className="w-3 h-3" />} Share video frames
          </button> : <span className="text-[11px] text-ink-400">This model edits from the timeline and captions.</span>}
          {state.lines.length > 0 && (
            <button type="button" onClick={() => chatStore.clear()} className="ml-auto inline-flex items-center gap-1 text-[10px] text-ink-500 hover:text-ink-200">
              <Undo2 className="w-3 h-3" /> clear the log
            </button>
          )}
          <span className="inline-flex items-center gap-1 text-[10px] text-ink-500"><Sparkles className="w-3 h-3" /> checked before shown</span>
        </div>
      </div>
    </Card>
  )
}
