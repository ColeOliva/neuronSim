import { useRef, useState, type CSSProperties } from "react";
import {
  ArrowLeft,
  Eye,
  Focus,
  MousePointer2,
  Pause,
  Play,
  RotateCcw,
  Zap,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { HERO_PARTS, type HeroPartId } from "../singleNeuronParts";
import SingleNeuronHeroScene, {
  type HeroLayers,
  type HeroTelemetry,
} from "../viewer/SingleNeuronHeroScene";
import PatchLab from "./PatchLab";

function heatColor(v: number) {
  const t = Math.max(0, Math.min(1, (v + 65) / 95));
  const r = Math.round(54 + (255 - 54) * t);
  const g = Math.round(80 + (227 - 80) * t);
  const b = Math.round(112 + (133 - 112) * (1 - Math.abs(t - 0.5) * 1.4));
  return `rgb(${r},${g},${b})`;
}

export default function SingleNeuronPage({ onBackToCluster }: { onBackToCluster: () => void }) {
  const [selectedPart, setSelectedPart] = useState<HeroPartId>("overview");
  const [membraneOpacity, setMembraneOpacity] = useState(0.32);
  const [playing, setPlaying] = useState(true);
  const [stimCurrent, setStimCurrent] = useState(28);
  const [zapSeq, setZapSeq] = useState(0);
  const [layers, setLayers] = useState<HeroLayers>({
    organelles: true,
    channels: true,
    myelin: true,
    cytoskeleton: true,
    labels: true,
  });
  const [telem, setTelem] = useState<HeroTelemetry>({
    voltage: -65,
    terminalVoltage: -65,
    m: 0.05,
    h: 0.6,
    n: 0.32,
    iNa: 0,
    iK: 0,
    iLeak: 0,
    timeMs: 0,
    compartmentVoltages: new Float32Array(40).fill(-65),
  });
  const [cameraCmd, setCameraCmd] = useState<
    { type: "zoom"; amount: number; seq: number } | { type: "reset"; seq: number } | null
  >(null);
  const seqRef = useRef(0);

  const spec = HERO_PARTS.find((p) => p.id === selectedPart) ?? HERO_PARTS[0];

  const toggleLayer = (key: keyof HeroLayers) => {
    setLayers((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const sendZoom = (amount: number) => {
    seqRef.current += 1;
    setCameraCmd({ type: "zoom", amount, seq: seqRef.current });
  };

  const sendReset = () => {
    setSelectedPart("overview");
    seqRef.current += 1;
    setCameraCmd({ type: "reset", seq: seqRef.current });
  };

  return (
    <div className="hero-page">
      <section className="hero-intro">
        <div>
          <div className="eyebrow"><span className="eyebrow-line" /> SINGLE-CELL ULTRA-DETAIL EXPLORER</div>
          <h1>Inside a single pyramidal neuron.</h1>
          <p>
            Zoom seamlessly from the 150 µm dendritic arbor into the nucleus &amp; NPC pores, mitochondria cristae,
            rough ER ribosomes, Golgi stack, myelin lamellae, Nodes of Ranvier, and the 20 nm synaptic cleft.
          </p>
        </div>
        <button className="chip-toggle hero-back-btn" onClick={onBackToCluster}>
          <ArrowLeft size={13} /> BACK TO CLUSTER LAB
        </button>
      </section>

      <section className="hero-workspace">
        <div className="viewer-card hero-viewer-card">
          <div className="viewer-topline hero-topline">
            <div className="scene-index">
              <span>{spec.shortName.toUpperCase()}</span> / {spec.scaleLabel.toUpperCase()}
            </div>
            <div className="hero-layer-chips">
              <button className={`chip-toggle ${layers.organelles ? "active" : ""}`} onClick={() => toggleLayer("organelles")}>ORGANELLES</button>
              <button className={`chip-toggle ${layers.channels ? "active" : ""}`} onClick={() => toggleLayer("channels")}>CHANNELS</button>
              <button className={`chip-toggle ${layers.myelin ? "active" : ""}`} onClick={() => toggleLayer("myelin")}>MYELIN</button>
              <button className={`chip-toggle ${layers.cytoskeleton ? "active" : ""}`} onClick={() => toggleLayer("cytoskeleton")}>TRACKS</button>
              <button className={`chip-toggle ${layers.labels ? "active" : ""}`} onClick={() => toggleLayer("labels")}>LABELS</button>
            </div>
          </div>

          <div className="scene-stage hero-stage">
            <div className="stage-glow stage-glow-teal" />
            <div className="stage-glow stage-glow-violet" />
            <div className="stage-vignette" />
            <div className="scene-render">
              <SingleNeuronHeroScene
                selectedPart={selectedPart}
                membraneOpacity={membraneOpacity}
                layers={layers}
                playing={playing}
                zapSeq={zapSeq}
                stimCurrent={stimCurrent}
                cameraCmd={cameraCmd}
                onSelectPart={setSelectedPart}
                onTelemetry={setTelem}
              />
            </div>

            <div className="hud-top-left">
              <span className="hud-chip">V<sub>soma</sub> = {telem.voltage.toFixed(1)} mV</span>
              <span className="hud-chip">V<sub>term</sub> = {telem.terminalVoltage.toFixed(1)} mV</span>
              <span className="hud-chip hud-bayes">
                m {telem.m.toFixed(2)} · h {telem.h.toFixed(2)} · n {telem.n.toFixed(2)}
              </span>
            </div>

            <div className="scene-tools">
              <button className="icon-button" onClick={() => sendZoom(1)} aria-label="Zoom in"><ZoomIn size={15} /></button>
              <button className="icon-button" onClick={() => sendZoom(-1)} aria-label="Zoom out"><ZoomOut size={15} /></button>
              <span className="tool-separator" />
              <button className="icon-button" onClick={sendReset} aria-label="Reset camera"><RotateCcw size={14} /></button>
            </div>

            <div className="drag-hint"><MousePointer2 size={12} /> CLICK ANY ORGANELLE · SCROLL TO 20 nm</div>
            <div className="scene-caption" style={{ "--caption-color": spec.color } as CSSProperties}>
              <span className="caption-dot" />
              {spec.name} ({spec.scaleLabel})
            </div>
          </div>

          {/* 40-Compartment Live HH Axon Voltage Bar */}
          <div className="hero-axon-bar">
            <span>AIS</span>
            <div className="hero-comp-strip" role="img" aria-label="40-compartment Hodgkin-Huxley axon voltage profile">
              {Array.from(telem.compartmentVoltages, (v, i) => (
                <i key={i} style={{ backgroundColor: heatColor(v) }} title={`Comp ${i + 1}: ${v.toFixed(1)} mV`} />
              ))}
            </div>
            <span>CLEFT</span>
          </div>

          {/* Action Bar: Play / Membrane Cutaway / Current Clamp / Fire Spike */}
          <div className="hero-action-bar">
            <button className="play-button" onClick={() => setPlaying((p) => !p)}>
              {playing ? <Pause size={14} fill="currentColor" /> : <Play size={14} fill="currentColor" />}
              {playing ? "PAUSE" : "PLAY"}
            </button>
            <label className="hero-slider-inline">
              <span><Eye size={12} /> MEMBRANE {Math.round(membraneOpacity * 100)}%</span>
              <input
                type="range"
                min={0.05}
                max={0.95}
                step={0.01}
                value={membraneOpacity}
                onChange={(e) => setMembraneOpacity(Number(e.currentTarget.value))}
                style={{ "--range-progress": `${((membraneOpacity - 0.05) / 0.9) * 100}%` } as CSSProperties}
              />
            </label>
            <label className="hero-slider-inline">
              <span>I<sub>stim</sub> {stimCurrent} µA/cm²</span>
              <input
                type="range"
                min={10}
                max={45}
                step={1}
                value={stimCurrent}
                onChange={(e) => setStimCurrent(Number(e.currentTarget.value))}
                style={{ "--range-progress": `${((stimCurrent - 10) / 35) * 100}%` } as CSSProperties}
              />
            </label>
            <button className="stim-button" onClick={() => setZapSeq((s) => s + 1)}>
              <Zap size={14} /> FIRE ACTION POTENTIAL
            </button>
          </div>
        </div>

        {/* Right Landmarks Explorer Rail */}
        <aside className="inspector hero-inspector">
          <div className="inspector-body">
            <div className="inspector-heading-compact">
              <span className="eyebrow-small"><Focus size={11} /> 11 ZOOMABLE LANDMARKS</span>
              <span className="count-chip">40-COMP HH</span>
            </div>

            <div className="part-list">
              {HERO_PARTS.map((part, idx) => (
                <button
                  key={part.id}
                  className={`part-row ${selectedPart === part.id ? "selected" : ""}`}
                  onClick={() => setSelectedPart(part.id)}
                >
                  <span className="part-index">{String(idx + 1).padStart(2, "0")}</span>
                  <span className="part-swatch" style={{ "--part-color": part.color } as CSSProperties} />
                  <span className="part-label">
                    {part.shortName}
                    <small>{part.scaleLabel}</small>
                  </span>
                  <span className="part-chevron">↗</span>
                </button>
              ))}
            </div>

            <div className="detail-card">
              <div className="detail-topline">
                <span className="detail-category">
                  <span style={{ backgroundColor: spec.color }} /> {spec.scaleLabel}
                </span>
              </div>
              <h3>{spec.name}</h3>
              <p>{spec.description}</p>
            </div>

            <div className="bayes-metrics-grid hero-currents-grid">
              <div><span>I<sub>Na</sub></span><strong>{telem.iNa.toFixed(1)} µA</strong></div>
              <div><span>I<sub>K</sub></span><strong>{telem.iK.toFixed(1)} µA</strong></div>
              <div><span>I<sub>leak</sub></span><strong>{telem.iLeak.toFixed(2)} µA</strong></div>
              <div><span>TIME</span><strong>{telem.timeMs.toFixed(1)} ms</strong></div>
            </div>
          </div>
        </aside>
      </section>

      <PatchLab />
    </div>
  );
}
