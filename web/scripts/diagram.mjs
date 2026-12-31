// Renders the website's system diagram to docs/assets/system-design.svg.
import { writeFileSync } from 'node:fs'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

const vite = await createServer({ server: { middlewareMode: true }, appType: 'custom', logLevel: 'error' })
const { SystemDiagram, DIAGRAM_CSS } = await vite.ssrLoadModule('/src/components/SystemDiagram.tsx')
const svg = renderToStaticMarkup(createElement(SystemDiagram))
  .replace('viewBox="0 0 1200 772"', 'viewBox="-24 -24 1248 820"')
  .replace('<defs>', `<style>${DIAGRAM_CSS}</style><rect x="-24" y="-24" width="1248" height="820" rx="16" fill="#ffffff"/><defs>`)
writeFileSync(new URL('../../docs/assets/system-design.svg', import.meta.url), svg + '\n')
await vite.close()
