import { motion } from 'motion/react'
import { useEffect, useState, type ReactNode } from 'react'
import { Console } from './components/Console'
import { FileStrip } from './components/FileStrip'
import { Results } from './components/Results'
import { DIAGRAM_CSS, SystemDiagram } from './components/SystemDiagram'
import { WeightField } from './components/WeightField'
import { GITHUB } from './content'
import { loadEngine, type Engine } from './engine'

const rise = {
  initial: { opacity: 0, y: 28 }, whileInView: { opacity: 1, y: 0 },
  viewport: { once: true, amount: 0.25 }, transition: { duration: 0.8, ease: [0.2, 0.8, 0.2, 1] as const },
}

function Mark() {
  return (
    <svg className="mark" viewBox="0 0 32 32" aria-hidden="true">
      {[2, 12, 22].map((x, i) => <rect key={x} className="mark-top" style={{ animationDelay: `${i * 90}ms` }} x={x} y="4" width="8" height="10" rx="2.5" />)}
      {[2, 12, 22].map((x, i) => <rect key={x} className={i ? 'mark-low' : 'mark-low is-hot'} style={{ animationDelay: `${(2 - i) * 90}ms` }} x={x} y="18" width="8" height="10" rx="2.5" />)}
    </svg>
  )
}

function Headline() {
  const words = 'What if your next engineering hire was a binary file?'.split(' ')
  return (
    <h1>
      {words.map((word, i) => (
        <span className="lift" key={i}>
          <motion.span initial={{ y: '105%' }} animate={{ y: 0 }} transition={{ delay: 0.05 + i * 0.05, duration: 0.8, ease: [0.2, 0.8, 0.2, 1] }}>{word}</motion.span>{' '}
        </span>
      ))}
    </h1>
  )
}

function Section({ id, title, lead, children }: { id: string; title: string; lead: ReactNode; children: ReactNode }) {
  return (
    <section id={id} aria-labelledby={`${id}-title`}>
      <motion.header {...rise}><h2 id={`${id}-title`}>{title}</h2><p>{lead}</p></motion.header>
      {children}
    </section>
  )
}

const CREW = [
  { name: 'Orion', role: 'Monitoring', state: 'Prototype', note: 'Answers monitoring questions on a local Qwen3 1.7B model. Runs on its own today.' },
  { name: 'Atlas', role: 'CI/CD', state: 'Planned', note: 'Builds, pipelines and releases.' },
  { name: 'Zeus', role: 'Infrastructure security', state: 'Planned', note: 'Hardening the machines everything runs on.' },
  { name: 'Exodeus', role: 'Cloud security', state: 'Planned', note: 'Cloud accounts, exposure and policy.' },
  { name: 'Mythex', role: 'Version operations', state: 'Planned', note: 'Versions, upgrades and history.' },
]

const ROADMAP = [
  { when: 'Working', items: ['Network, training and gradients written by hand in C++', 'Checkpoints that refuse to load when damaged', 'Live predictions in the browser and through an API', 'Scored on 106 unseen requests'] },
  { when: 'Next', items: ['More varied training data, and a higher score on new requests', 'Send monitoring requests straight to Orion', 'Ask a person when the model is unsure'] },
  { when: 'Later', items: ['The rest of the crew', 'Approval before any risky action', 'Agents that improve from work that was checked'] },
]

export default function App() {
  const [engine, setEngine] = useState<Engine>()
  const [failure, setFailure] = useState<string>()
  useEffect(() => {
    loadEngine().then(setEngine, (error: unknown) => setFailure(error instanceof Error ? error.message : 'unknown error'))
  }, [])

  return (
    <>
      <style>{DIAGRAM_CSS}</style>
      <a className="skip" href="#main">Skip to content</a>
      <nav aria-label="Main">
        <a className="brand" href="#top"><Mark />TenseBots</a>
        <div className="links">
          <a href="#try">Try it</a><a href="#system">How it works</a><a href="#results">Results</a><a href="#crew">The crew</a>
        </div>
        <a className="button small" href={GITHUB}>GitHub</a>
      </nav>

      <main id="main">
        <div className="hero" id="top">
          <Headline />
          <motion.div className="hero-side" initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.55, duration: 0.8 }}>
            <p>TenseBots is building AI engineers for DevSecOps, from the weights up. First comes the part that reads a request and decides who should take it.</p>
            <a className="button" href="#try">Give it a request</a>
          </motion.div>
        </div>
        <WeightField info={engine?.info} />

        <Section id="try" title="Give it a job"
          lead="It reads your sentence in both directions, then picks one of six types of work. This is the real C++ network, compiled for your browser, so nothing you type leaves this page. It is an early model and gets about half of new requests wrong.">
          <motion.div {...rise}><Console engine={engine} failure={failure} /></motion.div>
        </Section>

        <Section id="system" title="One engine, two ways in"
          lead="The website and the API run the same source code and the same model file. We check that they agree on every request in the dataset.">
          <motion.div {...rise} viewport={{ once: true, amount: 0.1 }} className="diagram" tabIndex={0} role="group" aria-label="System design diagram, scrolls sideways on small screens"><SystemDiagram /></motion.div>
        </Section>

        <Section id="file" title="The whole thing fits in 200 KB"
          lead="The network needs no Python, no ML framework and no GPU. The weights, the vocabulary and the training record live in one file with a format of its own.">
          <motion.div {...rise}><FileStrip engine={engine} /></motion.div>
        </Section>

        <Section id="results" title="It learned the lessons. Now it has to generalise."
          lead="It nearly memorised its training set, and does three times better than chance on requests it has never seen. Closing that gap is the next milestone.">
          <Results />
        </Section>

        <Section id="crew" title="A small crew of specialists"
          lead="Each agent gets one job and clear limits. The network decides who takes a request. Orion exists as a prototype, and the others are on paper.">
          <ul className="crew">
            {CREW.map((agent, i) => (
              <motion.li key={agent.name} {...rise} transition={{ ...rise.transition, delay: i * 0.07 }} className={agent.state === 'Planned' ? 'is-planned' : ''}>
                <h3>{agent.name}</h3><p className="role">{agent.role}</p><p>{agent.note}</p><span className="state-tag">{agent.state}</span>
              </motion.li>
            ))}
          </ul>
          <div className="roadmap">
            {ROADMAP.map((stage, i) => (
              <motion.div key={stage.when} {...rise} transition={{ ...rise.transition, delay: i * 0.1 }}>
                <h3>{stage.when}</h3><ul>{stage.items.map((item) => <li key={item}>{item}</li>)}</ul>
              </motion.div>
            ))}
          </div>
        </Section>
      </main>

      <footer>
        <motion.div {...rise}>
          <h2>Built in the open, from the first matrix multiply.</h2>
          <p>If you invest in early infrastructure, or want to build this with us, write to Arav.</p>
          <div className="footer-actions">
            <a className="button light" href="mailto:aravlead@gmail.com?subject=TenseBots">Email Arav</a>
            <a className="button outline" href={GITHUB}>Read the source</a>
          </div>
        </motion.div>
        <div className="footer-end"><span>TenseBots, by <a href="https://unfiltered-tau.vercel.app">Arav Gupta</a></span><span>MIT licensed</span></div>
      </footer>
    </>
  )
}
