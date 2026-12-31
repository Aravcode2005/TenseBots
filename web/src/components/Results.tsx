import { motion } from 'motion/react'
import { useState } from 'react'
import { INTENTS } from '../content'
import data from '../data.json'

const { curve, evaluation } = data
const W = 640, H = 300, LEFT = 46, RIGHT = 16, TOP = 16, BOTTOM = 36
const x = (epoch: number) => LEFT + (epoch / 2000) * (W - LEFT - RIGHT)
const y = (accuracy: number) => TOP + (1 - accuracy / 100) * (H - TOP - BOTTOM)
const line = curve.map((p, i) => `${i ? 'L' : 'M'}${x(p.epoch).toFixed(1)} ${y(p.accuracy).toFixed(1)}`).join('')
const percent = (value: number, digits = 1) => `${(value * 100).toFixed(digits)}%`

function Curve() {
  const [index, setIndex] = useState<number | null>(null)
  const point = index === null ? null : curve[index]
  const unseen = evaluation.heldout.accuracy * 100
  return (
    <figure className="chart">
      <figcaption><b>Accuracy while training</b><span>Share of the 400 training requests answered correctly</span></figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} role="img"
        aria-label={`Training accuracy rises from ${curve[0].accuracy}% to 100% by update 1,160. The released checkpoint, from update 1,000, scores ${percent(evaluation.heldout.accuracy)} on unseen requests.`}
        onPointerLeave={() => setIndex(null)}
        onPointerMove={(event) => {
          const box = event.currentTarget.getBoundingClientRect()
          const epoch = (((event.clientX - box.left) / box.width) * W - LEFT) / (W - LEFT - RIGHT) * 2000
          setIndex(Math.min(curve.length - 1, Math.max(0, Math.round(epoch / 20))))
        }}>
        {[0, 25, 50, 75, 100].map((tick) => (
          <g key={tick}><line className="grid" x1={LEFT} x2={W - RIGHT} y1={y(tick)} y2={y(tick)} /><text x={LEFT - 8} y={y(tick) + 4} textAnchor="end">{tick}%</text></g>
        ))}
        {[0, 500, 1000, 1500, 2000].map((tick) => <text key={tick} x={x(tick)} y={H - 12} textAnchor={tick === 2000 ? 'end' : 'middle'}>{tick.toLocaleString('en')}{tick === 2000 ? ' updates' : ''}</text>)}
        <motion.path className="curve" d={line} initial={{ pathLength: 0 }} whileInView={{ pathLength: 1 }} viewport={{ once: true, amount: 0.5 }} transition={{ duration: 2.2, ease: [0.4, 0, 0.2, 1] }} />
        <motion.g initial={{ opacity: 0 }} whileInView={{ opacity: 1 }} viewport={{ once: true, amount: 0.5 }} transition={{ delay: 1.8, duration: 0.6 }}>
          <line className="gap" x1={x(1000)} x2={x(1000)} y1={y(98.25) + 8} y2={y(unseen) - 8} />
          <circle className="dot-train" cx={x(1000)} cy={y(98.25)} r="5" />
          <circle className="dot-unseen" cx={x(1000)} cy={y(unseen)} r="6" />
          <text className="mark" x={x(1000) + 14} y={y(unseen) + 5}>Released model on new requests, {unseen.toFixed(1)}%</text>
        </motion.g>
        {point && (
          <g className="cross"><line x1={x(point.epoch)} x2={x(point.epoch)} y1={TOP} y2={H - BOTTOM} /><circle cx={x(point.epoch)} cy={y(point.accuracy)} r="5" />
            <text x={Math.min(Math.max(x(point.epoch), LEFT + 90), W - 110)} y={H - BOTTOM - 10} textAnchor="middle">Update {point.epoch.toLocaleString('en')}: {point.accuracy}%</text></g>
        )}
      </svg>
    </figure>
  )
}

export function Results() {
  const { train, heldout } = evaluation
  const classes = Object.entries(heldout.classes).sort(([, a], [, b]) => b.recall - a.recall)
  return (
    <>
      <div className="scores">
        <p><b>{percent(train.accuracy, 2)}</b><span>on the 400 requests it trained on</span></p>
        <p><b>{percent(heldout.accuracy)}</b><span>on 106 requests it had never seen</span></p>
        <p><b>16.7%</b><span>what guessing at random would score</span></p>
      </div>
      <div className="charts">
        <Curve />
        <figure className="chart">
          <figcaption><b>New requests, by type</b><span>Correct answers out of the unseen requests of each type</span></figcaption>
          <ul className="recall">
            {classes.map(([label, score], i) => (
              <li key={label}>
                <span>{INTENTS[label].name}</span>
                <span className="bar"><motion.i initial={{ scaleX: 0 }} whileInView={{ scaleX: score.recall }} viewport={{ once: true }} transition={{ delay: 0.15 + i * 0.07, duration: 0.9, ease: [0.2, 0.8, 0.2, 1] }} /></span>
                <span className="percent">{score.correct} of {score.support}</span>
              </li>
            ))}
          </ul>
        </figure>
      </div>
    </>
  )
}
