import { useCallback, useEffect, useRef, useState } from 'react'
import { css, diverge, INK, mix } from '../color'
import type { ModelInfo } from '../engine'

// Grid units: three gates per direction, forward above backward, then the output layer.
const GATE = 51, GATE_GAP = 4, OUTPUT_X = 3 * GATE + 2 * GATE_GAP + 6
const COLUMNS = OUTPUT_X + 6, BACKWARD_Y = 36, ROWS = 71, MARGIN = 7
const SLAB_COLUMNS = 142, SLAB_ROWS = 69
const HOLD = 700, SPREAD = 1100, TRAVEL = 1150, UNFOLD = HOLD + SPREAD + TRAVEL
const SWEEP = 2600, SWEEPS = 2
const LIMIT = 0.5

interface Cell { x: number; y: number; fromX: number; fromY: number; delay: number; value: number; tensor: string; row: number; col: number; way: number }

function layout(info: ModelInfo): Cell[] {
  const cells: Cell[] = []
  for (const { name, rows, cols } of info.tensors) {
    const [part, kind] = name.split('.')
    for (let col = 0; col < cols; col++) {
      for (let row = 0; row < rows; row++) {
        const i = cells.length
        let x: number, y: number
        if (part === 'dense') {
          x = OUTPUT_X + row
          y = kind === 'b' ? 70 : col + (col >= 32 ? BACKWARD_Y - 32 : 0)
        } else {
          x = 'rzh'.indexOf(kind[1]) * (GATE + GATE_GAP) + { W: 0, U: 17, b: 50 }[kind[0]]! + col
          y = row + (part === 'bwd' ? BACKWARD_Y : 0)
        }
        const wobble = ((i * 7919) % 1000) / 1000
        cells.push({
          x, y, tensor: name, row, col, value: info.weights[i],
          fromX: (COLUMNS - SLAB_COLUMNS) / 2 + (i % SLAB_COLUMNS),
          fromY: (ROWS - SLAB_ROWS) / 2 + Math.floor(i / SLAB_COLUMNS),
          delay: HOLD + (x / COLUMNS) * SPREAD * 0.75 + wobble * SPREAD * 0.25,
          way: part === 'dense' ? 0 : part === 'fwd' ? 1 : -1,
        })
      }
    }
  }
  return cells
}

const ease = (t: number) => (t < 0.5 ? 8 * t ** 4 : 1 - (-2 * t + 2) ** 4 / 2)

export function WeightField({ info }: { info?: ModelInfo }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const cells = useRef<Cell[]>([])
  const frame = useRef(0)
  const started = useRef<number | null>(null)
  const [settled, setSettled] = useState(false)
  const [hover, setHover] = useState<{ cell: Cell; left: number; top: number } | null>(null)

  const draw = useCallback((elapsed: number) => {
    const node = canvas.current
    const context = node?.getContext('2d')
    if (!node || !context) return
    const ratio = Math.min(devicePixelRatio || 1, 2)
    const width = Math.round(node.clientWidth * ratio), height = Math.round(node.clientHeight * ratio)
    if (node.width !== width || node.height !== height) { node.width = width; node.height = height }
    const pitch = width / COLUMNS
    const size = pitch * 0.86
    const sweepTime = elapsed - UNFOLD
    const front = sweepTime > 0 && sweepTime < SWEEP * SWEEPS ? ((sweepTime % SWEEP) / SWEEP) * 1.3 - 0.15 : null
    context.clearRect(0, 0, width, height)
    for (const cell of cells.current) {
      const raw = Math.min(1, Math.max(0, (elapsed - cell.delay) / TRAVEL))
      const t = ease(raw)
      const lift = Math.sin(Math.PI * t) * (cell.way || 0.4) * -5
      let color = diverge(cell.value, LIMIT)
      if (t < 1) color = mix(cell.value > 0 ? INK : [176, 190, 210], color, t)
      let grow = 0
      if (front !== null && cell.way) {
        const at = cell.way > 0 ? cell.x / OUTPUT_X : 1 - cell.x / OUTPUT_X
        const glow = Math.exp(-(((at - front) / 0.045) ** 2))
        color = mix(color, INK, glow * 0.55)
        grow = glow * pitch * 0.14
      }
      context.fillStyle = css(color)
      context.fillRect(
        (cell.fromX + (cell.x - cell.fromX) * t) * pitch - grow / 2,
        (MARGIN + cell.fromY + (cell.y - cell.fromY) * t + lift) * pitch - grow / 2,
        size + grow, size + grow,
      )
    }
  }, [])

  const play = useCallback(() => {
    cancelAnimationFrame(frame.current)
    const end = UNFOLD + SWEEP * SWEEPS
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) {
      started.current = -Infinity
      setSettled(true)
      draw(end)
      return
    }
    setSettled(false)
    setHover(null)
    started.current = performance.now()
    const step = (now: number) => {
      const elapsed = now - started.current!
      draw(Math.max(0, elapsed))
      if (elapsed > UNFOLD - 300) setSettled(true)
      if (elapsed < end) frame.current = requestAnimationFrame(step)
    }
    frame.current = requestAnimationFrame(step)
  }, [draw])

  useEffect(() => {
    if (!info || !canvas.current) return
    cells.current = layout(info)
    play()
    const resize = new ResizeObserver(() => {
      if (started.current !== null) draw(performance.now() - started.current)
    })
    resize.observe(canvas.current)
    return () => { cancelAnimationFrame(frame.current); resize.disconnect() }
  }, [info, play, draw])

  function point(event: React.PointerEvent<HTMLCanvasElement>) {
    if (!settled) return
    const box = event.currentTarget.getBoundingClientRect()
    const pitch = box.width / COLUMNS
    const left = event.clientX - box.left, top = event.clientY - box.top
    const x = Math.floor(left / pitch), y = Math.floor(top / pitch) - MARGIN
    const cell = cells.current.find((c) => c.x === x && c.y === y)
    setHover(cell ? { cell, left: Math.min(Math.max(left, 90), box.width - 90), top: top - MARGIN * pitch } : null)
  }

  return (
    <figure className={`field ${settled ? 'is-settled' : ''}`}>
      <div className="field-gates" aria-hidden="true">
        <span>What to forget</span><span>What to keep</span><span>What to add</span><span className="field-out">Answer</span>
      </div>
      <div className="field-stage" style={{ aspectRatio: `${COLUMNS} / ${ROWS}` }}>
        <canvas
          ref={canvas} role="img" style={{ top: `${(-MARGIN / ROWS) * 100}%`, height: `${((ROWS + 2 * MARGIN) / ROWS) * 100}%` }} onPointerMove={point} onPointerLeave={() => setHover(null)}
          aria-label="All 9,798 trained parameters of the network, drawn as coloured cells. The top half reads a sentence forward, the bottom half reads it backward, and six columns on the right give the answer."
        />
        {hover && (
          <div className="tip" style={{ left: hover.left, top: hover.top }}>
            <b>{hover.cell.value.toFixed(4)}</b>
            <span>{hover.cell.tensor}[{hover.cell.row}, {hover.cell.col}]</span>
          </div>
        )}
      </div>
      <figcaption>
        <span>Every trained number in the network. The top half reads your sentence forward, the bottom half reads it backward.</span>
        <span className="scale"><i className="scale-bar" aria-hidden="true" />negative to positive</span>
        <button type="button" className="text-button" onClick={play} disabled={!info}>Replay</button>
      </figcaption>
    </figure>
  )
}
