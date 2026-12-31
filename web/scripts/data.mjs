// Builds src/data.json from the real training log, evaluation and checkpoint,
// so no number on the page is typed by hand.
import { readFileSync, writeFileSync } from 'node:fs'

const nn = new URL('../../neuralnetwork/', import.meta.url)
const read = (path) => readFileSync(new URL(path, nn))

const curve = [...read('results/results.txt').toString().matchAll(/^Epoch (\d+) \| Train loss (\S+) \| Train accuracy (\S+)%/gm)]
  .map(([, epoch, loss, accuracy]) => ({ epoch: +epoch, loss: +loss, accuracy: +accuracy }))
  .filter((p) => p.epoch <= 2000 && p.epoch % 20 === 0)

// Walk the TSNB v1 layout to measure each section.
const file = read('models/model.bin')
let at = 0
const u32 = () => { const v = file.readUInt32LE(at); at += 4; return v }
const text = () => { const n = u32(); at += n; return file.toString('utf8', at - n, at) }
const sections = []
let from = 0
const close = (name) => { sections.push({ name, bytes: at - from }); from = at }
at = 8; text(); at += 8; const tensors = u32(); at += 2; close('header')
text(); at += 32; close('architecture')
at += 28; if (file[at++]) at += 8; if (file[at++]) at += 8; at += 8; text(); at += 12; text(); text(); close('training')
let weights = 0, embeddings = 0
for (let i = 0; i < tensors; i++) {
  const start = at, name = text()
  at += 8; const size = Number(file.readBigUInt64LE(at)); at += 8 + size
  if (name === 'embedding.weight') embeddings += at - start; else weights += at - start
}
if (weights + embeddings !== at - from) throw new Error('tensor sizes do not add up')
sections.push({ name: 'weights', bytes: weights }, { name: 'embeddings', bytes: embeddings }); from = at
for (let maps = 0; maps < 2; maps++) for (let n = u32(); n > 0; n--) { text(); at += 4 }
at += 8; for (let i = 0; i < 4; i++) text(); close('vocabulary')
at += 32; close('checksum')
if (at !== file.length) throw new Error(`parsed ${at} of ${file.length} bytes`)

const evaluation = JSON.parse(read('results/evaluation.json'))
writeFileSync(new URL('../src/data.json', import.meta.url),
  JSON.stringify({ curve, file: { bytes: file.length, sections }, evaluation }) + '\n')
