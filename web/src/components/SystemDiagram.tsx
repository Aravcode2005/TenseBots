// The system as it runs today. scripts/diagram.mjs renders this same component to
// docs/assets/system-design.svg, so the README and the website cannot disagree.
export const DIAGRAM_CSS = `
.sd{font-family:'Schibsted Grotesk Variable','Schibsted Grotesk',system-ui,-apple-system,'Segoe UI',Helvetica,Arial,sans-serif}
.sd-lane{fill:#fff;stroke:#d5dfec}
.sd-title{font-size:16px;font-weight:650;fill:#0a1730}
.sd-box{fill:#f4f7fb;stroke:#b9c9de}
.sd-core{fill:#fff;stroke:#1e66d6;stroke-width:1.5}
.sd-name{font-size:15px;font-weight:620;fill:#0a1730}
.sd-note{font-size:12.5px;fill:#54637b}
.sd-label{font-size:12.5px;fill:#54637b}
.sd-edge{fill:none;stroke:#8a9bb3;stroke-width:1.5}
.sd-dash{stroke-dasharray:5 5}
.sd-off{fill:none;stroke:#8a9bb3;stroke-dasharray:5 5}
.sd-pulse{fill:none;stroke:#f26430;stroke-width:3;stroke-linecap:round;stroke-dasharray:.16 2;stroke-dashoffset:.18;opacity:0;animation:sd-run 6s linear infinite;animation-delay:var(--at)}
@keyframes sd-run{0%{stroke-dashoffset:.18;opacity:0}1%{opacity:1}9%{opacity:1}10%{stroke-dashoffset:-1;opacity:0}100%{stroke-dashoffset:-1;opacity:0}}
@media (prefers-reduced-motion:reduce){.sd-pulse{animation:none}}
`

function Box({ x, y, w, h = 58, name, note, note2, kind = 'sd-box' }: { x: number; y: number; w: number; h?: number; name: string; note?: string; note2?: string; kind?: string }) {
  const lines = [note, note2].filter(Boolean) as string[]
  const top = y + h / 2 + 5 - lines.length * 8.5
  return (
    <g>
      <rect className={kind} x={x} y={y} width={w} height={h} rx="8" />
      <text className="sd-name" x={x + w / 2} y={top} textAnchor="middle">{name}</text>
      {lines.map((line, i) => <text key={line} className="sd-note" x={x + w / 2} y={top + 18 + i * 16} textAnchor="middle">{line}</text>)}
    </g>
  )
}

function Edge({ d, at, dashed }: { d: string; at?: number; dashed?: boolean }) {
  return (
    <>
      <path className={`sd-edge ${dashed ? 'sd-dash' : ''}`} d={d} markerEnd="url(#sd-arrow)" />
      {at !== undefined && <path className="sd-pulse" d={d} pathLength={1} style={{ ['--at' as string]: `${at}s` }} />}
    </>
  )
}

export function SystemDiagram() {
  return (
    <svg className="sd" viewBox="0 0 1200 772" role="img" aria-labelledby="sd-t sd-d" xmlns="http://www.w3.org/2000/svg">
      <title id="sd-t">TenseBots system design, as it runs today</title>
      <desc id="sd-d">A request enters through the website, which runs the C++ engine as WebAssembly, or through the FastAPI server, which passes it to the native C++ program. Both use the same network: tokenizer, word IDs, embeddings, forward and backward GRU, joined state, dense layer with softmax, and the intent. Training runs offline and writes model.bin. Handing the intent to Orion is not connected yet.</desc>
      <defs>
        <marker id="sd-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path d="M0 .5 7 4 0 7.5" fill="none" stroke="#8a9bb3" strokeWidth="1.4" /></marker>
      </defs>

      <rect className="sd-lane" x="1" y="1" width="1198" height="112" rx="14" />
      <text className="sd-title" x="24" y="34">On the website</text>
      <text className="sd-note" x="24" y="56">Nothing leaves the browser</text>
      <Box x={262} y={28} w={150} name="Visitor" note="types a request" />
      <Edge d="M412 57H486" at={0} />
      <Box x={492} y={28} w={210} name="React page" note="web/src" />
      <Edge d="M702 57H846" at={0.45} />
      <text className="sd-label" x="774" y="48" textAnchor="middle">text</text>
      <Box x={852} y={28} w={250} name="tensebots.wasm" note="wasm.cpp, returns JSON" />

      <rect className="sd-lane" x="1" y="129" width="1198" height="146" rx="14" />
      <text className="sd-title" x="24" y="162">Through the API</text>
      <text className="sd-note" x="24" y="184">One process per request</text>
      <Box x={262} y={164} w={150} h={76} name="API client" note="POST /api/tensebots" note2="/v0/query" />
      <Edge d="M412 190H486" at={0} />
      <Edge d="M492 220H418" at={3.7} />
      <text className="sd-label" x="452" y="238" textAnchor="middle">JSON</text>
      <Box x={492} y={156} w={210} h={92} name="tenseserver.py" note="FastAPI on port 9000" note2="tokens via pybind11" />
      <Edge d="M702 190H756" at={0.45} />
      <Edge d="M762 220H708" at={3.2} />
      <Box x={762} y={164} w={118} h={76} name="bridge.sh" note="subprocess" />
      <Edge d="M880 190H934" at={0.9} />
      <text className="sd-label" x="907" y="180" textAnchor="middle">stdin</text>
      <Edge d="M940 220H886" at={2.7} />
      <text className="sd-label" x="911" y="238" textAnchor="middle">stdout</text>
      <Box x={940} y={164} w={236} h={76} name="tensebots --predict" note="native C++ program" />

      <path className="sd-edge" d="M1102 57H1188V300H1058" />
      <text className="sd-label" x="600" y="292" textAnchor="middle">both run the same C++ source and the same model.bin</text>

      <rect className="sd-core" x="1" y="322" width="1198" height="222" rx="14" />
      <Edge d="M1058 240V300H110V366" at={1.35} />
      <text className="sd-title" x="196" y="352">The network</text>
      <text className="sd-note" x="322" y="352">neuralnetwork/src, double precision, 9,798 trained parameters</text>
      <Box x={24} y={372} w={172} h={130} name="Tokenizer" note="lowercase, split on" note2="anything not a-z 0-9 _" />
      <Edge d="M196 437H222" at={1.8} />
      <Box x={228} y={372} w={132} h={130} name="Word IDs" note="881 known words" note2="new word = 1" />
      <Edge d="M360 437H386" at={1.9} />
      <Box x={392} y={372} w={132} h={130} name="Embeddings" note="16 numbers" note2="per word" />
      <Edge d="M524 420C540 420 540 399 556 399" at={2} />
      <Edge d="M524 454C540 454 540 475 556 475" at={2} />
      <Box x={562} y={372} w={176} h={54} name="Forward GRU" note="32 numbers" />
      <Box x={562} y={448} w={176} h={54} name="Backward GRU" note="32 numbers" />
      <Edge d="M738 399C754 399 754 420 770 420" at={2.1} />
      <Edge d="M738 475C754 475 754 454 770 454" at={2.1} />
      <Box x={776} y={372} w={104} h={130} name="Join" note="64 numbers" />
      <Edge d="M880 437H906" at={2.2} />
      <Box x={912} y={372} w={124} h={130} name="Dense" note="6 scores," note2="then softmax" />
      <Edge d="M1036 437H1062" at={2.3} />
      <Box x={1068} y={372} w={108} h={130} name="Intent" note="the highest" note2="of six" />
      <text className="sd-note" x="24" y="528">Intents: CI_CD, IAM_SECURITY, OTHER, MONITORING, NETWORK_SECURITY, VULNERABILITY</text>

      <rect className="sd-lane" x="1" y="586" width="838" height="185" rx="14" />
      <text className="sd-title" x="24" y="619">Training, offline</text>
      <Box x={24} y={644} w={212} h={92} name="Dataset" note="506 labelled requests" note2="first 400 used to train" />
      <Edge d="M236 690H290" />
      <Box x={296} y={644} w={262} h={92} name="tensebots --train" note="full-batch gradient descent" note2="BPTT, clipping at 1.0" />
      <Edge d="M558 690H612" />
      <Box x={618} y={644} w={198} h={92} name="model.bin" note="TSNB v1, 200 KB" note2="21 tensors + vocabulary" />
      <Edge d="M717 644V550" />
      <text className="sd-label" x="729" y="571">loaded only if SHA-256 matches</text>

      <rect className="sd-off" x="861" y="586" width="338" height="185" rx="14" />
      <text className="sd-title" x="884" y="619">Not connected yet</text>
      <Edge d="M1122 502V638" dashed />
      <Box x={884} y={644} w={292} h={92} name="Orion, monitoring agent" note="works alone today, on a local" note2="Qwen3 1.7B through Ollama" />
    </svg>
  )
}
