import { motion } from 'motion/react'
import { useState } from 'react'
import data from '../data.json'
import type { Engine } from '../engine'

const PARTS: Record<string, string> = {
  weights: 'Trained weights',
  embeddings: 'Word embeddings',
  vocabulary: 'Vocabulary',
}
const size = (bytes: number) => (bytes < 1024 ? `${bytes} bytes` : `${(bytes / 1024).toFixed(0)} KB`)

export function FileStrip({ engine }: { engine?: Engine }) {
  const [damage, setDamage] = useState<{ at: number; error: string } | null>(null)
  const { bytes, sections } = data.file
  const main = sections.filter((s) => s.name in PARTS)

  function corrupt() {
    if (!engine) return
    const at = Math.floor(Math.random() * (bytes - 32))
    setDamage({ at, error: engine.loadCorrupted(at) })
  }

  return (
    <div className="file">
      <motion.div className="file-bar" initial="hidden" whileInView="shown" viewport={{ once: true, amount: 0.6 }}>
        {main.map((section, i) => (
          <motion.div key={section.name} className={`file-part ${section.name}`} style={{ flexGrow: section.bytes }}
            variants={{
              hidden: { clipPath: 'inset(0 100% 0 0)' },
              shown: { clipPath: 'inset(0 0% 0 0)', transition: { delay: i * 0.25, duration: 0.7, ease: [0.6, 0, 0.2, 1] } },
            }} />
        ))}
        {damage && (
          <motion.i key={damage.at} className="file-hit" style={{ left: `${(damage.at / bytes) * 100}%` }}
            initial={{ scaleY: 0, opacity: 0 }} animate={{ scaleY: 1, opacity: 1 }} transition={{ type: 'spring', stiffness: 300, damping: 16 }} />
        )}
      </motion.div>
      <ul className="file-key">
        {main.map((section) => (
          <li key={section.name}><i className={section.name} aria-hidden="true" />{PARTS[section.name]}, {size(section.bytes)}</li>
        ))}
      </ul>
      <div className="file-test">
        <button type="button" className="button quiet" onClick={corrupt} disabled={!engine}>Flip one random bit</button>
        <p aria-live="polite">
          {damage
            ? <>Flipped one bit in byte {damage.at.toLocaleString('en')} of a copy. The loader said: <b>{damage.error}.</b></>
            : 'The last 32 bytes are a SHA-256 checksum. Damage a copy and see if it still loads.'}
        </p>
      </div>
    </div>
  )
}
