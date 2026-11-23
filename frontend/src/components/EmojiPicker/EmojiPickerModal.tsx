import React from 'react'
import { X, Trash2 } from 'lucide-react'
import type { Word } from '../../types'

interface EmojiPickerModalProps {
  isOpen: boolean
  onClose: () => void
  word: Word | null
  captionId: string | null
  onSelectEmoji: (capId: string, wordId: string, emoji: string | null) => void
}

const EMOJI_SETS = [
  {
    category: '🔥 Hype & Viral',
    emojis: ['🔥', '⚡', '💥', '💣', '✨', '🚀', '🤯', '😱', '💯', '🏆', '👑', '⭐', '🎉', '🎊'],
  },
  {
    category: '💰 Money & Wealth',
    emojis: ['💰', '💵', '💸', '🤑', '💎', '📈', '🥇', '🥈', '🔑', '🎯', '💼', '🏢', '🤝', '🏷️'],
  },
  {
    category: '😂 Moods & Faces',
    emojis: ['😂', '🤣', '😎', '😍', '🥳', '🤫', '🤔', '😭', '😢', '😡', '🤬', '🥺', '🥶', '🤢'],
  },
  {
    category: '💪 Gestures & Body',
    emojis: ['👋', '👍', '👎', '✌️', '🤞', '👊', '👏', '🙌', '💪', '🧠', '👀', '❤️', '💔', '🔥'],
  },
  {
    category: '🚗 Objects & Daily',
    emojis: ['📱', '💻', '🎥', '📸', '💡', '⏰', '⏳', '🚗', '✈️', '🎵', '☕', '🍕', '🌍', '🇮🇷'],
  },
]

export const EmojiPickerModal: React.FC<EmojiPickerModalProps> = ({
  isOpen,
  onClose,
  word,
  captionId,
  onSelectEmoji,
}) => {
  if (!isOpen || !word || !captionId) return null

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center modal-backdrop bg-ink-950/75 backdrop-blur-md p-4">
      <div className="glass modal-pop rounded-2xl w-full max-w-sm overflow-hidden">
        {/* Header */}
        <div className="p-3.5 border-b border-ink-700 flex items-center justify-between bg-ink-925">
          <div className="text-xs font-bold text-ink-200 flex items-center gap-2">
            <span>Assign Emoji for:</span>
            <span className="px-2 py-0.5 rounded bg-signal-500/20 text-signal-300 font-mono">
              "{word.text}"
            </span>
          </div>
          <button
            onClick={onClose}
            className="p-1 rounded-lg hover:bg-ink-800 text-ink-400 hover:text-white transition"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Emojis Grid */}
        <div className="p-4 max-h-80 overflow-y-auto space-y-4">
          {EMOJI_SETS.map((set, idx) => (
            <div key={idx}>
              <div className="text-[11px] font-semibold text-ink-400 mb-2">{set.category}</div>
              <div className="grid grid-cols-7 gap-2">
                {set.emojis.map((em, eIdx) => (
                  <button
                    key={eIdx}
                    onClick={() => {
                      onSelectEmoji(captionId, word.id, em)
                      onClose()
                    }}
                    className="w-10 h-10 rounded-xl hover:bg-ink-800 text-2xl flex items-center justify-center hover:scale-125 transition-transform"
                  >
                    {em}
                  </button>
                ))}
              </div>
            </div>
          ))}
        </div>

        {/* Footer with Remove Button */}
        {word.emoji && (
          <div className="p-3 border-t border-ink-700 bg-ink-925 flex justify-end">
            <button
              onClick={() => {
                onSelectEmoji(captionId, word.id, null)
                onClose()
              }}
              className="px-3 py-1.5 rounded-lg bg-rose-500/10 hover:bg-rose-500/20 text-rose-400 text-xs font-semibold flex items-center gap-1.5 transition"
            >
              <Trash2 className="w-3.5 h-3.5" />
              Remove Emoji
            </button>
          </div>
        )}
      </div>
    </div>
  )
}
