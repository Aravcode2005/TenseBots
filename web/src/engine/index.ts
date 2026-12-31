import wasmUrl from './tensebots.wasm?url'
import createModule from './tensebots.mjs'

export interface ModelInfo {
  epoch: number
  loss: number
  accuracy: number
  vocabulary: number
  labels: string[]
  tensors: { name: string; rows: number; cols: number }[]
  /** All trained parameters, column-major per tensor, in `tensors` order. */
  weights: Float64Array
}

export interface Prediction {
  tokens: string[]
  known: boolean[]
  /** Hidden state after each token: [token][32]. Both are in sentence order. */
  forward: number[][]
  backward: number[][]
  probabilities: number[]
  milliseconds: number
}

export interface Engine {
  info: ModelInfo
  classify(text: string): Prediction
  /** Flips one byte in a copy of the checkpoint and returns the loader's error. */
  loadCorrupted(offset: number): string
}

async function start(): Promise<Engine> {
  const [module, model] = await Promise.all([
    createModule({ locateFile: () => wasmUrl }),
    fetch('/model.bin').then((r) => {
      if (!r.ok) throw new Error(`model.bin: HTTP ${r.status}`)
      return r.arrayBuffer()
    }),
  ])
  const bytes = new Uint8Array(model)
  const call = (name: string, argument: string) => JSON.parse(module.ccall(name, 'string', ['string'], [argument]))

  module.FS.writeFile('/model.bin', bytes)
  const info = call('tb_load', '/model.bin')
  if (info.error) throw new Error(info.error)
  const first = module.ccall('tb_weights', 'number', [], []) / 8
  const count = module.ccall('tb_weight_count', 'number', [], [])
  info.weights = module.HEAPF64.slice(first, first + count)

  return {
    info,
    classify(text) {
      const began = performance.now()
      const result = call('tb_classify', text)
      if (result.error) throw new Error(result.error)
      return { ...result, milliseconds: performance.now() - began }
    },
    loadCorrupted(offset) {
      const copy = bytes.slice()
      copy[offset] ^= 1
      module.FS.writeFile('/corrupt.bin', copy)
      const result = call('tb_load', '/corrupt.bin')
      module.FS.unlink('/corrupt.bin')
      return result.error ?? ''
    },
  }
}

let engine: Promise<Engine> | undefined
export const loadEngine = () => (engine ??= start())
