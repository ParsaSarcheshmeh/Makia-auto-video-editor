import React, { useEffect, useState } from 'react'
import QRCode from 'qrcode'
import { Check, Copy, Eye, EyeOff, RefreshCw, Smartphone } from 'lucide-react'
import type { AiOverview } from '../../lib/ai'
import { copyPlain } from '../../lib/links'
import { toast } from '../../lib/toast'
import { Card } from './aiUi'

interface Props {
  prefs: AiOverview['prefs']
  owner: boolean
  onChanged: () => void
}

const CopyRow: React.FC<{ label: string; value: string; secret?: boolean }> = ({ label, value, secret }) => {
  const [shown, setShown] = useState(!secret)
  const [done, setDone] = useState(false)
  const copy = async () => {
    if (await copyPlain(value)) {
      setDone(true)
      window.setTimeout(() => setDone(false), 1500)
    } else toast.error('Could not copy: select the text and copy it by hand')
  }
  return (
    <div className="min-w-0">
      <div className="text-[10px] text-ink-500 mb-1">{label}</div>
      <div className="flex items-center gap-1.5">
        <code className="flex-1 min-w-0 truncate bg-ink-950 border border-ink-700 rounded-lg px-2 py-1.5 text-[11px] text-ink-200 select-text">
          {shown ? value : '•'.repeat(24)}
        </code>
        {secret && (
          <button onClick={() => setShown((s) => !s)} className="p-1.5 rounded-md bg-ink-800 hover:bg-ink-700 text-ink-300" aria-label={shown ? 'Hide key' : 'Show key'}>
            {shown ? <EyeOff className="w-3.5 h-3.5" /> : <Eye className="w-3.5 h-3.5" />}
          </button>
        )}
        <button onClick={() => void copy()} className="p-1.5 rounded-md bg-ink-800 hover:bg-ink-700 text-ink-300" aria-label={`Copy ${label}`}>
          {done ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
        </button>
      </div>
    </div>
  )
}

/**
 * Serve this computer's local models to other devices (a phone chat app,
 * another laptop) as an OpenAI-style server protected by a key.
 */
export const GatewayCard: React.FC<Props> = ({ prefs, owner, onChanged }) => {
  const [qr, setQr] = useState('')
  const url = prefs.serve_urls[0] || ''

  useEffect(() => {
    if (!url) {
      setQr('')
      return
    }
    QRCode.toDataURL(url, { margin: 1, width: 180, color: { dark: '#0c0d12', light: '#ffffff' } }).then(setQr).catch(() => setQr(''))
  }, [url])

  const put = async (body: Record<string, unknown>) => {
    const res = await fetch('/api/ai/prefs', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
    if (!res.ok) toast.error('Only the owner of this computer can change this')
    onChanged()
  }

  return (
    <Card title={<><Smartphone className="w-4 h-4 text-fuchsia-400" /> Use my models on other devices</>}>
      <p className="text-[11px] text-ink-400 leading-relaxed">
        Turn this on and your phone or another computer can chat with the models installed here, using any app that accepts an
        “OpenAI-compatible server”. It needs the key below, so nobody else on the network can use it.
      </p>
      <label className="flex items-center gap-2 mt-3 text-xs text-ink-200 cursor-pointer select-none">
        <input type="checkbox" className="accent-signal-500 w-4 h-4" checked={prefs.serve_enabled} disabled={!owner} onChange={(e) => void put({ serve_enabled: e.target.checked })} />
        Serve my local models on the network
      </label>
      {prefs.serve_enabled && owner && (
        <div className="mt-3 grid gap-3 md:grid-cols-[1fr_auto]">
          <div className="space-y-2.5 min-w-0">
            {prefs.serve_urls.length ? (
              prefs.serve_urls.map((u) => <CopyRow key={u} label="Address (use this in the other app)" value={u} />)
            ) : (
              <p className="text-[11px] text-amber-300">No network address found. Connect this computer to Wi-Fi.</p>
            )}
            <CopyRow label="API key (password)" value={prefs.serve_key} secret />
            <button onClick={() => void put({ rotate_serve_key: true })} className="flex items-center gap-1 text-[11px] text-ink-400 hover:text-white">
              <RefreshCw className="w-3 h-3" /> Make a new key (old one stops working)
            </button>
          </div>
          {qr && (
            <div className="text-center">
              <img src={qr} alt="QR code of the address" className="w-[120px] h-[120px] rounded-lg bg-white p-1 mx-auto" />
              <div className="text-[10px] text-ink-500 mt-1">Scan for the address</div>
            </div>
          )}
        </div>
      )}
      {prefs.serve_enabled && (
        <ul className="mt-3 text-[11px] text-ink-400 space-y-1 list-disc pl-4 leading-relaxed">
          <li>Both devices must be on the same Wi-Fi. If the phone cannot connect, run <code className="text-ink-200">sudo ufw allow 8000/tcp</code> once on this laptop.</li>
          <li>In the phone app choose “OpenAI compatible”, paste the address and the key, and pick any model listed.</li>
          <li>Models load when first used, so the first answer can take a few seconds.</li>
        </ul>
      )}
    </Card>
  )
}
