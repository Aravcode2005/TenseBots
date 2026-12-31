import { AnimatePresence, motion, useInView } from 'motion/react'
import { useCallback, useEffect, useRef, useState, type CSSProperties } from 'react'
import { css, diverge } from '../color'
import { EXAMPLES, INTENTS } from '../content'
import type { Engine, Prediction } from '../engine'

const LIMIT = 0.75
const STEP = 65

/** One hidden state (32 numbers) as a single striped column. */
function stripes(state: number[]): string {
  const share = 100 / state.length
  return `linear-gradient(to bottom, ${state.map((v, i) => `${css(diverge(v, LIMIT))} ${i * share}% ${(i + 1) * share}%`).join(', ')})`
}

export function Console({ engine, failure }: { engine?: Engine; failure?: string }) {
  const root = useRef<HTMLDivElement>(null)
  const visible = useInView(root, { once: true, amount: 0.35 })
  const [text, setText] = useState(EXAMPLES[0].text)
  const [run, setRun] = useState<{ id: number; result: Prediction } | null>(null)
  const [problem, setProblem] = useState('')

  const ask = useCallback((request: string) => {
    if (!engine) return
    try {
      const result = engine.classify(request)
      setProblem('')
      setRun((last) => ({ id: (last?.id ?? 0) + 1, result }))
    } catch {
      setRun(null)
      setProblem('Type a request with at least one word or number.')
    }
  }, [engine])

  const greeted = useRef(false)
  useEffect(() => {
    if (engine && visible && !greeted.current) { greeted.current = true; ask(EXAMPLES[0].text) }
  }, [engine, visible, ask])

  const result = run?.result
  const count = result?.tokens.length ?? 0
  const settle = (count * STEP + 450) / 1000
  const best = result ? result.probabilities.indexOf(Math.max(...result.probabilities)) : -1
  const label = result && engine ? engine.info.labels[best] : ''

  return (
    <div className="console" ref={root}>
      <form onSubmit={(event) => { event.preventDefault(); ask(text) }}>
        <label htmlFor="request">Your request</label>
        <div className="ask">
          <input id="request" value={text} maxLength={160} autoComplete="off" spellCheck={false} onChange={(event) => setText(event.target.value)} />
          <button className="button" disabled={!engine}>{engine ? 'Send it' : 'Loading model'}</button>
        </div>
      </form>
      <div className="examples" aria-label="Example requests">
        {EXAMPLES.map((example) => (
          <button key={example.label} type="button" disabled={!engine} aria-pressed={text === example.text}
            onClick={() => { setText(example.text); ask(example.text) }}>{example.label}</button>
        ))}
      </div>

      {(problem || failure) && <p className="problem" role="alert">{problem || `The model could not load (${failure}). Reload the page to try again.`}</p>}

      <div className="readout">
        <div className="reading">
          <div className="reading-scroll" tabIndex={0} role="group" aria-label="How the network read each word">
            {result && (
              <div className="words" key={run!.id}>
                {result.tokens.map((token, i) => (
                  <div className="word" key={i}>
                    <i className="state forward" style={{ background: stripes(result.forward[i]), '--wait': `${i * STEP}ms` } as CSSProperties} />
                    <span className={result.known[i] ? '' : 'unknown'}>{token}</span>
                    <i className="state backward" style={{ background: stripes(result.backward[i]), '--wait': `${(count - 1 - i) * STEP}ms` } as CSSProperties} />
                  </div>
                ))}
              </div>
            )}
          </div>
          <p className="reading-note">
            Above each word: its memory so far, reading forward. Below: the same, reading backward.
            {result?.known.includes(false) && <> <span className="unknown">Underlined</span> words are new to it.</>}
          </p>
        </div>

        <div className="verdict">
          <div className="verdict-head" aria-live="polite">
            <AnimatePresence mode="wait">
              {result && (
                <motion.div key={run!.id} initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, transition: { duration: 0.12 } }} transition={{ delay: settle, duration: 0.5, ease: [0.2, 0.8, 0.2, 1] }}>
                  <strong>{INTENTS[label].name}</strong>
                  <span>{INTENTS[label].job}</span>
                </motion.div>
              )}
            </AnimatePresence>
          </div>
          <ul>
            {engine?.info.labels.map((name, i) => {
              const share = result?.probabilities[i] ?? 0
              return (
                <li key={name} className={i === best ? 'is-best' : ''}>
                  <span>{INTENTS[name].name}</span>
                  <span className="bar"><motion.i initial={{ scaleX: 0 }} animate={{ scaleX: share }}
                    transition={{ delay: result ? settle - 0.2 + i * 0.04 : 0, type: 'spring', stiffness: 90, damping: 18 }} /></span>
                  <span className="percent">{result ? `${(share * 100).toFixed(share < 0.0995 ? 1 : 0)}%` : ''}</span>
                </li>
              )
            })}
          </ul>
          <p className="timing">{result ? `Answered in ${Math.max(0.1, result.milliseconds).toFixed(1)} ms, on your device` : ' '}</p>
        </div>
      </div>
    </div>
  )
}
