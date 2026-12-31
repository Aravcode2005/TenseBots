interface TenseBotsModule {
  ccall(name: string, returns: 'string', types: string[], values: unknown[]): string
  ccall(name: string, returns: 'number', types: string[], values: unknown[]): number
  FS: { writeFile(path: string, data: Uint8Array): void; unlink(path: string): void }
  HEAPF64: Float64Array
}
export default function createModule(options?: object): Promise<TenseBotsModule>
