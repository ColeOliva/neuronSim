import type { PartId } from "../anatomy";

export function AnatomyDiagram({ selectedPart }: { selectedPart: PartId }) {
  return (
    <svg className="anatomy-diagram" viewBox="0 0 260 80" role="img" aria-label="Neuron shape overview">
      <path
        className={`diagram-line dendrite-line ${selectedPart === "dendrites" ? "is-selected" : ""}`}
        d="M92 39 C70 39 62 19 42 15 M72 31 C60 22 60 8 48 6 M70 43 C54 48 48 68 33 70 M74 42 C58 55 64 67 52 74 M89 35 C79 22 83 12 75 6"
      />
      <path
        className={`diagram-line soma-line ${selectedPart === "soma" ? "is-selected" : ""}`}
        d="M92 39 C99 21 118 20 125 36 C133 53 117 61 102 57 C90 54 85 45 92 39Z"
      />
      <path
        className={`diagram-line hillock-line ${selectedPart === "hillock" ? "is-selected" : ""}`}
        d="M123 34 L137 39 L123 46 Z"
      />
      <path
        className={`diagram-line axon-line ${selectedPart === "axon" || selectedPart === "nodes" ? "is-selected" : ""}`}
        d="M137 40 C158 38 176 43 200 39"
      />
      <path
        className={`diagram-myelin ${selectedPart === "myelin" ? "is-selected" : ""}`}
        d="M143 34 L156 35 L156 44 L143 43ZM162 35 L175 35 L175 44 L162 44ZM181 35 L193 34 L193 43 L181 44Z"
      />
      {selectedPart === "nodes" && (
        <>
          <circle cx="159" cy="40" r="3" className="diagram-node-glow" />
          <circle cx="178" cy="40" r="3" className="diagram-node-glow" />
        </>
      )}
      <path
        className={`diagram-line terminal-line ${selectedPart === "terminals" ? "is-selected" : ""}`}
        d="M200 39 C212 36 213 24 226 21 M200 39 C215 39 221 40 234 34 M200 39 C212 44 214 57 227 62 M211 37 C217 30 216 24 222 18"
      />
      <circle cx="107" cy="40" r="4.5" className={`diagram-nucleus ${selectedPart === "soma" ? "is-selected" : ""}`} />
      <text x="30" y="11">INPUT</text>
      <text x="121" y="21">AIS</text>
      <text x="218" y="75">OUTPUT</text>
    </svg>
  );
}

export function StructureDetailDiagram({ selectedPart }: { selectedPart: PartId }) {
  if (selectedPart === "dendrites") {
    return (
      <svg className="structure-detail-diagram" viewBox="0 0 260 98" role="img" aria-label="Dendritic spine receiving AMPA synapse">
        <path d="M18 68 C78 60 155 62 244 56" fill="none" stroke="#64d7c5" strokeWidth="10" strokeLinecap="round" opacity=".55" />
        <path d="M96 61 C96 48 84 44 86 33 C88 23 112 23 114 33 C116 44 104 48 104 61" fill="rgba(100,215,197,.22)" stroke="#64d7c5" strokeWidth="1.5" />
        <ellipse cx="100" cy="18" rx="18" ry="8" fill="rgba(255,139,167,.22)" stroke="#ff8ba7" strokeWidth="1.2" />
        <circle cx="93" cy="17" r="2.2" fill="#ffd27a" />
        <circle cx="101" cy="19" r="2.2" fill="#ffd27a" />
        <circle cx="108" cy="16" r="2.2" fill="#ffd27a" />
        <path d="M148 59 C148 48 140 44 142 36 C144 28 164 28 166 36 C168 44 160 48 160 59" fill="rgba(100,215,197,.18)" stroke="#64d7c5" strokeWidth="1.2" />
        <line x1="88" y1="27" x2="112" y2="27" stroke="#ffe18a" strokeWidth="1.6" strokeDasharray="3 2" />
        <text x="16" y="88">DENDRITE SHAFT</text>
        <text x="122" y="18">BOUTON</text>
        <text x="174" y="40">SPINE NECK</text>
        <text x="64" y="10">Ca²⁺ · AMPA PSD</text>
      </svg>
    );
  }
  if (selectedPart === "soma") {
    return (
      <svg className="structure-detail-diagram" viewBox="0 0 260 98" role="img" aria-label="Cross-section of soma showing organelles">
        <ellipse cx="128" cy="49" rx="74" ry="34" fill="rgba(245,185,110,.12)" stroke="#f5b96e" strokeWidth="1.6" />
        <circle cx="116" cy="49" r="16" fill="rgba(217,123,89,.35)" stroke="#d97b59" strokeWidth="1.4" />
        <circle cx="119" cy="48" r="5" fill="#ffbb8a" />
        <path d="M92 38 C85 45 85 57 94 64 M140 34 C149 44 149 58 139 66" fill="none" stroke="#c5a3ff" strokeWidth="2.2" strokeLinecap="round" />
        <ellipse cx="164" cy="40" rx="8" ry="4" transform="rotate(-24 164 40)" fill="rgba(87,217,163,.3)" stroke="#57d9a3" strokeWidth="1.1" />
        <ellipse cx="160" cy="62" rx="7" ry="3.5" transform="rotate(18 160 62)" fill="rgba(87,217,163,.3)" stroke="#57d9a3" strokeWidth="1.1" />
        <text x="12" y="20">MEMBRANE</text>
        <text x="12" y="54">NUCLEUS</text>
        <text x="180" y="34">MITOCHONDRIA</text>
        <text x="180" y="70">ROUGH ER / NISSL</text>
      </svg>
    );
  }
  if (selectedPart === "hillock") {
    return (
      <svg className="structure-detail-diagram" viewBox="0 0 260 98" role="img" aria-label="Axon hillock and initial segment trigger zone">
        <path d="M18 16 C64 16 78 34 114 38 L244 40 L244 58 L114 60 C78 64 64 82 18 82 Z" fill="rgba(255,209,102,.1)" stroke="#ffd166" strokeWidth="1.4" />
        <rect x="108" y="37" width="60" height="24" rx="4" fill="rgba(255,209,102,.22)" stroke="#ffe18a" strokeWidth="1.3" strokeDasharray="3 2" />
        <line x1="120" y1="35" x2="120" y2="63" stroke="#64d7c5" strokeWidth="2" />
        <line x1="136" y1="35" x2="136" y2="63" stroke="#64d7c5" strokeWidth="2" />
        <line x1="152" y1="35" x2="152" y2="63" stroke="#64d7c5" strokeWidth="2" />
        <text x="20" y="52">SOMA</text>
        <text x="108" y="24">HIGH Nav DENSITY</text>
        <text x="116" y="78">AIS · SPIKE IGNITION</text>
        <text x="202" y="26">AXON →</text>
      </svg>
    );
  }
  if (selectedPart === "terminals") {
    return (
      <svg className="structure-detail-diagram" viewBox="0 0 260 98" role="img" aria-label="Diagram of an axon terminal and synaptic cleft">
        <path className="detail-axon" d="M12 49 H104 C118 49 124 25 144 25 C166 25 168 73 144 73 C126 73 118 49 104 49" />
        <path className="detail-terminal" d="M145 26 C168 18 188 28 190 48 C192 68 171 79 150 72" />
        <circle className="detail-vesicle" cx="160" cy="39" r="4" />
        <circle className="detail-vesicle" cx="174" cy="46" r="4" />
        <circle className="detail-vesicle" cx="160" cy="59" r="4" />
        <path className="detail-cleft" d="M196 27 V71" />
        <path className="detail-postsynaptic" d="M214 26 V72 M222 30 V68 M230 35 V63" />
        <text x="12" y="18">AXON</text>
        <text x="140" y="13">BOUTON</text>
        <text x="186" y="90">CLEFT</text>
        <text x="210" y="18">RECEPTORS</text>
      </svg>
    );
  }
  if (selectedPart === "axon" || selectedPart === "myelin" || selectedPart === "nodes") {
    return (
      <svg className="structure-detail-diagram" viewBox="0 0 260 98" role="img" aria-label="Myelinated axon with Nodes of Ranvier">
        <path className="detail-axon-core" d="M12 52 H248" />
        <rect className="detail-myelin" x="40" y="36" width="58" height="32" rx="13" />
        <rect className="detail-myelin" x="116" y="36" width="58" height="32" rx="13" />
        <rect className="detail-myelin" x="192" y="36" width="44" height="32" rx="13" />
        <path className="detail-signal" d="M14 52 H38 M100 52 H114 M176 52 H190 M238 52 H248" />
        <circle cx="107" cy="52" r="5" fill="#ffe18a" opacity={selectedPart === "nodes" ? 0.95 : 0.4} />
        <circle cx="183" cy="52" r="5" fill="#ffe18a" opacity={selectedPart === "nodes" ? 0.95 : 0.4} />
        <text x="12" y="20">SALTATORY FLOW</text>
        <text x="53" y="86">MYELIN</text>
        <text x="90" y="28">NODE · Nav</text>
        <text x="198" y="86">AXON</text>
      </svg>
    );
  }
  return (
    <svg className="structure-detail-diagram" viewBox="0 0 260 98" role="img" aria-label="Extracellular dipole field potential diagram">
      <defs>
        <radialGradient id="lfp-sink" cx="38%" cy="48%" r="42%">
          <stop offset="0%" stopColor="#42d4eb" stopOpacity=".55" />
          <stop offset="100%" stopColor="#42d4eb" stopOpacity="0" />
        </radialGradient>
        <radialGradient id="lfp-source" cx="68%" cy="48%" r="38%">
          <stop offset="0%" stopColor="#f5b96e" stopOpacity=".5" />
          <stop offset="100%" stopColor="#f5b96e" stopOpacity="0" />
        </radialGradient>
      </defs>
      <rect x="10" y="10" width="240" height="72" rx="6" fill="rgba(14,22,36,.8)" stroke="rgba(165,184,213,.15)" />
      <rect x="10" y="10" width="240" height="72" rx="6" fill="url(#lfp-sink)" />
      <rect x="10" y="10" width="240" height="72" rx="6" fill="url(#lfp-source)" />
      <line x1="76" y1="46" x2="188" y2="46" stroke="#e4edf7" strokeWidth="2.5" strokeLinecap="round" opacity=".65" />
      <circle cx="96" cy="46" r="5" fill="#42d4eb" />
      <circle cx="170" cy="46" r="5" fill="#f5b96e" />
      <text x="64" y="29">−Φ SINK (Na⁺ IN)</text>
      <text x="148" y="29">+Φ SOURCE</text>
      <text x="72" y="72">Σ Iₘ = 0 · BAYES POSTERIOR</text>
    </svg>
  );
}
