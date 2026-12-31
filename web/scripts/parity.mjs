// The browser engine must agree with the native CLI on every dataset row.
import { spawnSync } from 'node:child_process'
import { readFileSync } from 'node:fs'
import createModule from '../src/engine/tensebots.mjs'

const root = new URL('../../neuralnetwork/', import.meta.url)
const module = await createModule({ wasmBinary: readFileSync(new URL('../src/engine/tensebots.wasm', import.meta.url)) })
const call = (name, argument) => JSON.parse(module.ccall(name, 'string', ['string'], [argument]))
const model = readFileSync(new URL('../public/model.bin', import.meta.url))
if (!model.equals(readFileSync(new URL('models/model.bin', root)))) throw new Error('public/model.bin is out of date')
module.FS.writeFile('/model.bin', model)
const info = call('tb_load', '/model.bin')
if (info.error) throw new Error(info.error)

const rows = readFileSync(new URL('data/tensebots_intent_500.csv', root), 'utf8').trim().split(/\r?\n/).slice(1)
  .map((line) => line.slice(0, line.lastIndexOf(',')))
let checked = 0, spent = 0
for (const text of rows) {
  const native = spawnSync('./build/tensebots', ['--predict'], { cwd: root, input: text + '\n' }).stdout.toString()
  const [, confidence, label] = native.match(/Confidence:(\S+)%\n.* : (\S+)/)
  const began = performance.now()
  const { probabilities: p } = call('tb_classify', text)
  spent += performance.now() - began
  const best = p.indexOf(Math.max(...p))
  if (info.labels[best] !== label || Number((p[best] * 100).toPrecision(6)) !== Number(confidence))
    throw new Error(`mismatch on "${text}": ${native} vs ${info.labels[best]} ${p[best] * 100}`)
  checked++
}
if (call('tb_classify', '!!!').error !== 'Empty input') throw new Error('empty input was accepted')
const corrupt = Buffer.from(model); corrupt[9000] ^= 1
module.FS.writeFile('/corrupt.bin', corrupt)
if (call('tb_load', '/corrupt.bin').error !== 'Checkpoint checksum mismatch') throw new Error('corruption was accepted')
if (call('tb_classify', rows[0]).error) throw new Error('engine unusable after a rejected checkpoint')
console.log(`browser engine matches native CLI on ${checked}/${rows.length} rows, ${(spent / checked).toFixed(2)} ms per request`)
