import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import {
  Activity,
  AudioLines,
  BookOpen,
  CircleHelp,
  Eye,
  Focus,
  Layers,
  MousePointer2,
  Pause,
  Play,
  RotateCcw,
  Scan,
  Sigma,
  Sparkles,
  Zap,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { neuronParts, type PartId } from "./anatomy";
import { AnatomyDiagram, StructureDetailDiagram } from "./components/AnatomySchematics";
import {
  BayesDensityChart,
  MembraneAndLfpTrace,
  SpikeRasterChart,
} from "./components/ClusterCharts";
import PatchLab from "./components/PatchLab";
import {
  DEFAULT_CLUSTER_OPTIONS,
  simulateNeuronCluster,
  type ClusterOptions,
  type ClusterTopology,
} from "./simulation/neuronCluster";
import ClusterScene, { type FieldOverlayMode } from "./viewer/ClusterScene";

type ViewMode = "cluster" | "focus" | "schematic";
type InspectorTab = "anatomy" | "bayes" | "cell";

const TOPOLOGY_LABELS: Record<ClusterTopology, string> = {
  column: "Cortical Column",
  ring: "Recurrent Ring",
  feedforward: "Feedforward Chain",
  "ei-balance": "E/I Balance",
};

function fmt(v: number, d = 1) {
  return Number.isFinite(v) ? v.toFixed(d) : "—";
}

export default function App() {
  const [options, setOptions] = useState<ClusterOptions>(DEFAULT_CLUSTER_OPTIONS);
  const [viewMode, setViewMode] = useState<ViewMode>("cluster");
  const [fieldOverlay, setFieldOverlay] = useState<FieldOverlayMode>("posterior");
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>("anatomy");
  const [selectedNeuron, setSelectedNeuron] = useState(0);
  const [selectedPart, setSelectedPart] = useState<PartId>("soma");
  const [cutaway, setCutaway] = useState(false);
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState<0.5 | 1 | 2>(1);
  const [showAbout, setShowAbout] = useState(false);
  const [cameraCmd, setCameraCmd] = useState<
    | { type: "zoom"; amount: number; seq: number }
    | { type: "reset"; seq: number }
    | { type: "focusPart"; part: PartId; seq: number }
    | null
  >(null);
  const seqRef = useRef(0);
  const closeAboutRef = useRef<HTMLButtonElement>(null);

  const result = useMemo(() => simulateNeuronCluster(options), [options]);

  // Clamp selected neuron if neuron count shrinks
  const safeSelectedNeuron = Math.min(selectedNeuron, result.neurons.length - 1);
  const safeFrame = Math.min(frame, result.samples.length - 1);
  const sample = result.samples[safeFrame] ?? result.samples[0];
  const neuronMeta = result.neurons[safeSelectedNeuron] ?? result.neurons[0];
  const partMeta = neuronParts.find((p) => p.id === selectedPart) ?? neuronParts[1];
  const probe = sample.field.probes[safeSelectedNeuron] ?? sample.field.probes[0];

  const neuronV = sample.voltages[safeSelectedNeuron]?.[0] ?? -65;
  const activeSpikesNow = useMemo(() => {
    let count = 0;
    for (let i = 0; i < result.neurons.length; i += 1) {
      if ((sample.voltages[i]?.[0] ?? -65) > -20) count += 1;
    }
    return count;
  }, [result.neurons.length, sample.voltages]);

  const incomingSynapses = useMemo(
    () => result.synapses.filter((s) => s.target === safeSelectedNeuron),
    [result.synapses, safeSelectedNeuron],
  );
  const outgoingSynapses = useMemo(
    () => result.synapses.filter((s) => s.source === safeSelectedNeuron),
    [result.synapses, safeSelectedNeuron],
  );

  // Smooth playback loop looping continuously across the 70 ms cluster simulation
  useEffect(() => {
    if (!playing) return;
    const stepPerTick = speed === 2 ? 2 : 1;
    const intervalMs = speed === 0.5 ? 64 : 32;
    const timer = window.setInterval(() => {
      setFrame((prev) => {
        const next = prev + stepPerTick;
        return next >= result.samples.length ? 0 : next;
      });
    }, intervalMs);
    return () => window.clearInterval(timer);
  }, [playing, speed, result.samples.length]);

  useEffect(() => {
    if (!showAbout) return;
    const prevFocus = document.activeElement as HTMLElement | null;
    closeAboutRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setShowAbout(false);
    };
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
      prevFocus?.focus();
    };
  }, [showAbout]);

  const sendZoom = useCallback((amount: number) => {
    seqRef.current += 1;
    setCameraCmd({ type: "zoom", amount, seq: seqRef.current });
  }, []);

  const sendReset = useCallback(() => {
    seqRef.current += 1;
    setCameraCmd({ type: "reset", seq: seqRef.current });
  }, []);

  const handleSelectPart = useCallback((part: PartId) => {
    setSelectedPart(part);
    if (part === "field") {
      setViewMode("cluster");
      setFieldOverlay((curr) => (curr === "off" ? "posterior" : curr));
      return;
    }
    setViewMode("focus");
    if (part === "soma") setCutaway(true);
    seqRef.current += 1;
    setCameraCmd({ type: "focusPart", part, seq: seqRef.current });
  }, []);

  const handleSelectNeuron = useCallback((id: number) => {
    setSelectedNeuron(id);
  }, []);

  const updateOption = <K extends keyof ClusterOptions>(key: K, value: ClusterOptions[K]) => {
    setOptions((prev) => ({ ...prev, [key]: value }));
    if (key === "neuronCount" || key === "topology" || key === "seed" || key === "stimulusNeuron") {
      setFrame(0);
    }
  };

  const stimulateSelected = () => {
    setOptions((prev) => ({
      ...prev,
      stimulusNeuron: safeSelectedNeuron,
      stimulusCurrent: Math.max(26, prev.stimulusCurrent),
    }));
    setFrame(0);
    setPlaying(true);
  };

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="NeuronSim home">
          <span className="brand-mark"><Activity size={16} strokeWidth={2.2} /></span>
          <span>neuron<span className="brand-light">sim</span></span>
          <span className="brand-divider" />
          <span className="brand-edition">BIOPHYSICAL CLUSTER LAB</span>
        </a>
        <div className="topbar-right">
          <span className="prototype-status">
            <span /> {result.neurons.length} NEURONS · {result.synapses.length} SYNAPSES
          </span>
          <button
            className="icon-button help-button"
            aria-label="About this simulator"
            title="About this simulator"
            onClick={() => setShowAbout(true)}
          >
            <CircleHelp size={17} />
          </button>
        </div>
      </header>

      <section className="intro">
        <div className="eyebrow"><span className="eyebrow-line" /> MULTI-COMPARTMENT HODGKIN–HUXLEY &amp; BAYESIAN LFP</div>
        <div className="intro-row">
          <div>
            <h1>Interactive neural clusters, down to the organelle.</h1>
            <p>
              Simulate {result.neurons.length} coupled excitatory &amp; inhibitory neurons with real-time dipole potentials,
              conjugate Bayesian field estimation, and seamless macro-to-micro 3D zooming.
            </p>
          </div>
          <div className="kpi-strip">
            <div className="kpi-pill"><span>RATE</span><strong>{fmt(result.meanFiringRateHz, 1)} <small>Hz</small></strong></div>
            <div className="kpi-pill"><span>SYNC</span><strong>{fmt(result.synchronyIndex * 100, 0)}<small>%</small></strong></div>
            <div className="kpi-pill"><span>PEAK LFP</span><strong>{fmt(result.peakLfpUv, 1)} <small>µV</small></strong></div>
            <div className="kpi-pill"><span>ENTROPY</span><strong>{fmt(sample.field.entropyBits, 2)} <small>bits</small></strong></div>
          </div>
        </div>
      </section>

      {/* Cluster & Topology Controls Bar */}
      <section className="control-ribbon" aria-label="Cluster simulation controls">
        <div className="ribbon-group">
          <span className="ribbon-label">TOPOLOGY</span>
          <div className="segmented-control">
            {(Object.keys(TOPOLOGY_LABELS) as ClusterTopology[]).map((t) => (
              <button
                key={t}
                className={options.topology === t ? "active" : ""}
                onClick={() => updateOption("topology", t)}
              >
                {TOPOLOGY_LABELS[t]}
              </button>
            ))}
          </div>
        </div>
        <div className="ribbon-group">
          <span className="ribbon-label">CELLS</span>
          <div className="segmented-control compact">
            {[10, 12, 16].map((cnt) => (
              <button
                key={cnt}
                className={options.neuronCount === cnt ? "active" : ""}
                onClick={() => {
                  updateOption("neuronCount", cnt);
                  if (selectedNeuron >= cnt) setSelectedNeuron(0);
                }}
              >
                {cnt}
              </button>
            ))}
          </div>
        </div>
        <div className="ribbon-group">
          <span className="ribbon-label">LFP FIELD</span>
          <div className="segmented-control compact">
            {(["posterior", "uncertainty", "off"] as FieldOverlayMode[]).map((mode) => (
              <button
                key={mode}
                className={fieldOverlay === mode ? "active" : ""}
                onClick={() => setFieldOverlay(mode)}
              >
                {mode === "posterior" ? "μ POST" : mode === "uncertainty" ? "σ UNCERT" : "OFF"}
              </button>
            ))}
          </div>
        </div>
        <button className="run-button ribbon-cta" onClick={() => updateOption("seed", options.seed + 1)}>
          <RotateCcw size={13} /> NEW SEED ({options.seed})
        </button>
      </section>

      <section className="workspace">
        <div className={`viewer-card ${viewMode === "schematic" ? "diagram-mode" : ""}`}>
          <div className="viewer-topline">
            <div className="scene-index">
              <span>{viewMode === "focus" ? neuronMeta.label : "CLUSTER"}</span>
              {" / "}
              {viewMode === "focus"
                ? `${neuronMeta.cellType === "pyramidal" ? "PYRAMIDAL (E)" : "INTERNEURON (I)"} · ${partMeta.shortName.toUpperCase()}`
                : `${result.neurons.length} CELLS · ${result.compartments} COMP/AXON`}
            </div>
            <div className="viewer-topline-actions">
              <button
                className={`chip-toggle ${cutaway ? "active" : ""}`}
                onClick={() => setCutaway((c) => !c)}
                title="Toggle translucent soma membrane to inspect internal organelles"
                aria-pressed={cutaway}
              >
                <Eye size={13} /> CUTAWAY
              </button>
              <div className="view-switch" aria-label="View mode">
                <button className={viewMode === "cluster" ? "active" : ""} onClick={() => setViewMode("cluster")} aria-pressed={viewMode === "cluster"}>
                  <Layers size={13} /> CLUSTER
                </button>
                <button className={viewMode === "focus" ? "active" : ""} onClick={() => setViewMode("focus")} aria-pressed={viewMode === "focus"}>
                  <Scan size={13} /> FOCUS
                </button>
                <button className={viewMode === "schematic" ? "active" : ""} onClick={() => setViewMode("schematic")} aria-pressed={viewMode === "schematic"}>
                  <BookOpen size={13} /> 2D
                </button>
              </div>
            </div>
          </div>

          <div className="scene-stage">
            <div className="stage-glow stage-glow-teal" />
            <div className="stage-glow stage-glow-violet" />
            <div className="stage-vignette" />

            <div className="scene-render">
              <ClusterScene
                result={result}
                frame={safeFrame}
                selectedNeuron={safeSelectedNeuron}
                selectedPart={selectedPart}
                viewMode={viewMode}
                fieldOverlay={fieldOverlay}
                cutaway={cutaway}
                cameraCommand={cameraCmd}
                onSelectNeuron={handleSelectNeuron}
                onSelectPart={(part) => {
                  setSelectedPart(part);
                  setInspectorTab("anatomy");
                }}
              />
            </div>

            <div className="schematic-layer">
              <AnatomyDiagram selectedPart={selectedPart} />
              <span>{partMeta.name.toUpperCase()} · {partMeta.scaleLabel}</span>
            </div>

            {/* Live HUD telemetry */}
            <div className="hud-top-left">
              <span className="hud-chip"><i>t</i> = {fmt(sample.time, 2)} ms</span>
              <span className="hud-chip">{activeSpikesNow} ACTIVE</span>
              <span className="hud-chip hud-bayes">
                Φ({neuronMeta.label}) = {fmt(probe.posteriorMean, 1)} ± {fmt(probe.posteriorStd, 1)} µV
              </span>
            </div>

            <div className="scene-tools">
              <button className="icon-button" onClick={() => sendZoom(1)} aria-label="Zoom in" title="Zoom in (or scroll)"><ZoomIn size={15} /></button>
              <button className="icon-button" onClick={() => sendZoom(-1)} aria-label="Zoom out" title="Zoom out (or scroll)"><ZoomOut size={15} /></button>
              <span className="tool-separator" />
              <button className="icon-button" onClick={sendReset} aria-label="Reset camera" title="Reset camera"><RotateCcw size={14} /></button>
            </div>

            {fieldOverlay !== "off" && viewMode !== "schematic" && (
              <div className="lfp-legend">
                <span>{fieldOverlay === "posterior" ? "−Φ SINK" : "LOW σ"}</span>
                <i className={fieldOverlay === "posterior" ? "bar-diverging" : "bar-uncert"} />
                <span>{fieldOverlay === "posterior" ? "+Φ SOURCE" : "HIGH σ"}</span>
              </div>
            )}

            <div className="drag-hint"><MousePointer2 size={12} /> CLICK CELL · DRAG ORBIT · SCROLL DEEP-ZOOM</div>
            <div className="scene-caption" style={{ "--caption-color": partMeta.color } as CSSProperties}>
              <span className="caption-dot" />
              {viewMode === "focus" ? `${partMeta.name} (${partMeta.scaleLabel})` : `${neuronMeta.label} selected · ${fmt(neuronV, 1)} mV · P(spike) = ${fmt(sample.field.spikeProbabilities[safeSelectedNeuron] * 100, 0)}%`}
            </div>
          </div>

          {/* Synchronized Playback & Timeline Bar */}
          <div className="playback-bar">
            <button className="play-button" onClick={() => setPlaying((p) => !p)} aria-label={playing ? "Pause" : "Play"}>
              {playing ? <Pause size={14} fill="currentColor" /> : <Play size={14} fill="currentColor" />}
              {playing ? "PAUSE" : "PLAY"}
            </button>
            <div className="speed-switch">
              {([0.5, 1, 2] as const).map((s) => (
                <button key={s} className={speed === s ? "active" : ""} onClick={() => setSpeed(s)}>{s}×</button>
              ))}
            </div>
            <label className="timeline-control">
              <span className="sr-only">Simulation timeline</span>
              <input
                type="range"
                min={0}
                max={result.samples.length - 1}
                value={safeFrame}
                onChange={(e) => {
                  setPlaying(false);
                  setFrame(Number(e.currentTarget.value));
                }}
                style={{ "--range-progress": `${(safeFrame / Math.max(1, result.samples.length - 1)) * 100}%` } as CSSProperties}
              />
              <span>{fmt(sample.time, 1)} <small>/ {result.duration} ms</small></span>
            </label>
            <button className="stim-button" onClick={stimulateSelected} title={`Deliver depolarizing pulse to ${neuronMeta.label}`}>
              <Zap size={13} /> ZAP {neuronMeta.label}
            </button>
          </div>
        </div>

        {/* Right Context Inspector: Anatomy | Bayes | Cell */}
        <aside className="inspector">
          <div className="inspector-tabs" role="tablist" aria-label="Inspector sections">
            <button role="tab" aria-selected={inspectorTab === "anatomy"} className={inspectorTab === "anatomy" ? "active" : ""} onClick={() => setInspectorTab("anatomy")}>
              <Focus size={13} /> ANATOMY
            </button>
            <button role="tab" aria-selected={inspectorTab === "bayes"} className={inspectorTab === "bayes" ? "active" : ""} onClick={() => setInspectorTab("bayes")}>
              <Sparkles size={13} /> BAYES
            </button>
            <button role="tab" aria-selected={inspectorTab === "cell"} className={inspectorTab === "cell" ? "active" : ""} onClick={() => setInspectorTab("cell")}>
              <Sigma size={13} /> CELL {neuronMeta.label}
            </button>
          </div>

          {inspectorTab === "anatomy" && (
            <div className="inspector-body">
              <div className="inspector-heading-compact">
                <span className="eyebrow-small">CLICK TO ZOOM INTO STRUCTURE</span>
                <span className="count-chip">08 PARTS</span>
              </div>
              <div className="part-list" role="list">
                {neuronParts.map((part, idx) => (
                  <button
                    key={part.id}
                    className={`part-row ${selectedPart === part.id ? "selected" : ""}`}
                    onClick={() => handleSelectPart(part.id)}
                    aria-pressed={selectedPart === part.id}
                  >
                    <span className="part-index">0{idx + 1}</span>
                    <span className="part-swatch" style={{ "--part-color": part.color } as CSSProperties} />
                    <span className="part-label">
                      {part.shortName}
                      <small>{part.role}</small>
                    </span>
                    <span className="part-chevron">↗</span>
                  </button>
                ))}
              </div>

              <div className="detail-card">
                <div className="detail-topline">
                  <span className="detail-category"><span style={{ backgroundColor: partMeta.color }} /> {partMeta.scaleLabel}</span>
                </div>
                <h3>{partMeta.name}</h3>
                <p>{partMeta.description}</p>
                <StructureDetailDiagram selectedPart={selectedPart} />
              </div>
            </div>
          )}

          {inspectorTab === "bayes" && (
            <div className="inspector-body">
              <div className="inspector-heading-compact">
                <span className="eyebrow-small">CONJUGATE NORMAL–NORMAL · {neuronMeta.label}</span>
                <span className="count-chip">LFP (µV)</span>
              </div>

              <BayesDensityChart probe={probe} />
              <div className="bayes-legend">
                <span><i className="leg-prior" /> Prior</span>
                <span><i className="leg-lik" /> Likelihood</span>
                <span><i className="leg-post" /> Posterior</span>
                <span><i className="leg-true" /> True Φ</span>
              </div>

              <div className="bayes-metrics-grid">
                <div><span>POSTERIOR μ</span><strong>{fmt(probe.posteriorMean, 2)} µV</strong></div>
                <div><span>POSTERIOR σ</span><strong>±{fmt(probe.posteriorStd, 2)} µV</strong></div>
                <div><span>95% CI</span><strong>[{fmt(probe.posteriorMean - 1.96 * probe.posteriorStd, 1)}, {fmt(probe.posteriorMean + 1.96 * probe.posteriorStd, 1)}]</strong></div>
                <div><span>LOG₁₀ BF₁₀</span><strong>{fmt(probe.log10BayesFactor, 2)}</strong></div>
                <div><span>P(SPIKE | Φ)</span><strong>{fmt(sample.field.spikeProbabilities[safeSelectedNeuron] * 100, 1)}%</strong></div>
                <div><span>E[# ACTIVE]</span><strong>{fmt(sample.field.expectedActiveNeurons, 2)} / {result.neurons.length}</strong></div>
              </div>

              <div className="bayes-sliders">
                <label className="slider-control">
                  <span>Prior uncertainty σ₀ <b>{options.priorUncertainty} <small>µV</small></b></span>
                  <input type="range" min={4} max={40} step={2} value={options.priorUncertainty} onChange={(e) => updateOption("priorUncertainty", Number(e.currentTarget.value))} style={{ "--range-progress": `${((options.priorUncertainty - 4) / 36) * 100}%` } as CSSProperties} />
                </label>
                <label className="slider-control">
                  <span>Observation noise σ<sub>obs</sub> <b>{options.observationNoise} <small>µV</small></b></span>
                  <input type="range" min={3} max={35} step={1} value={options.observationNoise} onChange={(e) => updateOption("observationNoise", Number(e.currentTarget.value))} style={{ "--range-progress": `${((options.observationNoise - 3) / 32) * 100}%` } as CSSProperties} />
                </label>
                <label className="slider-control">
                  <span>Ephaptic feedback <b>{fmt(options.ephapticCoupling, 2)}×</b></span>
                  <input type="range" min={0} max={1.5} step={0.05} value={options.ephapticCoupling} onChange={(e) => updateOption("ephapticCoupling", Number(e.currentTarget.value))} style={{ "--range-progress": `${(options.ephapticCoupling / 1.5) * 100}%` } as CSSProperties} />
                </label>
                <label className="slider-control">
                  <span>Synaptic gain <b>{fmt(options.synapticGain, 2)}×</b></span>
                  <input type="range" min={0.2} max={2.2} step={0.05} value={options.synapticGain} onChange={(e) => updateOption("synapticGain", Number(e.currentTarget.value))} style={{ "--range-progress": `${((options.synapticGain - 0.2) / 2.0) * 100}%` } as CSSProperties} />
                </label>
                <label className="slider-control">
                  <span>Vesicle release p<sub>rel</sub> <b>{fmt(options.releaseProbability * 100, 0)}%</b></span>
                  <input type="range" min={0.2} max={1} step={0.02} value={options.releaseProbability} onChange={(e) => updateOption("releaseProbability", Number(e.currentTarget.value))} style={{ "--range-progress": `${((options.releaseProbability - 0.2) / 0.8) * 100}%` } as CSSProperties} />
                </label>
              </div>
            </div>
          )}

          {inspectorTab === "cell" && (
            <div className="inspector-body">
              <div className="inspector-heading-compact">
                <span className="eyebrow-small">{neuronMeta.cellType === "pyramidal" ? "EXCITATORY PYRAMIDAL" : "INHIBITORY INTERNEURON"}</span>
                <span className="count-chip">{neuronMeta.label}</span>
              </div>

              <div className="bayes-metrics-grid">
                <div><span>SOMA V<sub>m</sub></span><strong>{fmt(neuronV, 1)} mV</strong></div>
                <div><span>LAYER</span><strong>L{neuronMeta.layer + 1}</strong></div>
                <div><span>g<sub>Na</sub> / g<sub>K</sub></span><strong>{neuronMeta.gNa}/{neuronMeta.gK}</strong></div>
                <div><span>m / h / n</span><strong>{fmt(sample.somaM[safeSelectedNeuron], 2)}/{fmt(sample.somaH[safeSelectedNeuron], 2)}/{fmt(sample.somaN[safeSelectedNeuron], 2)}</strong></div>
                <div><span>I<sub>Na</sub></span><strong>{fmt(sample.somaINa[safeSelectedNeuron], 1)} µA</strong></div>
                <div><span>I<sub>K</sub></span><strong>{fmt(sample.somaIK[safeSelectedNeuron], 1)} µA</strong></div>
                <div><span>I<sub>syn</sub></span><strong>{fmt(sample.somaISyn[safeSelectedNeuron], 2)} µA</strong></div>
                <div><span>I<sub>eph</sub></span><strong>{fmt(sample.somaIEphaptic[safeSelectedNeuron], 3)} µA</strong></div>
              </div>

              <label className="slider-control cell-stim-slider">
                <span>Pulse I<sub>stim</sub> <b>{options.stimulusCurrent} <small>µA/cm²</small></b></span>
                <input type="range" min={0} max={45} step={1} value={options.stimulusCurrent} onChange={(e) => updateOption("stimulusCurrent", Number(e.currentTarget.value))} style={{ "--range-progress": `${(options.stimulusCurrent / 45) * 100}%` } as CSSProperties} />
              </label>

              <button className="run-button full-btn" onClick={stimulateSelected}>
                <Zap size={13} /> STIMULATE {neuronMeta.label} (t = {options.stimulusStart} ms)
              </button>

              <div className="synapse-list-box">
                <div className="syn-box-title">INCOMING ({incomingSynapses.length})</div>
                <div className="syn-chips">
                  {incomingSynapses.slice(0, 8).map((s) => {
                    const active = (sample.synapticConductances[s.id] ?? 0) > 0.03;
                    return (
                      <button
                        key={s.id}
                        className={`syn-chip ${s.type} ${active ? "active" : ""}`}
                        onClick={() => setSelectedNeuron(s.source)}
                      >
                        {result.neurons[s.source].label} → {s.receptor} ({fmt(sample.synapticConductances[s.id] ?? 0, 2)})
                      </button>
                    );
                  })}
                  {incomingSynapses.length === 0 && <span className="syn-empty">No incoming synapses</span>}
                </div>

                <div className="syn-box-title">OUTGOING ({outgoingSynapses.length})</div>
                <div className="syn-chips">
                  {outgoingSynapses.slice(0, 8).map((s) => {
                    const active = (sample.synapticConductances[s.id] ?? 0) > 0.03;
                    return (
                      <button
                        key={s.id}
                        className={`syn-chip ${s.type} ${active ? "active" : ""}`}
                        onClick={() => setSelectedNeuron(s.target)}
                      >
                        → {result.neurons[s.target].label} ({fmt(s.delay, 1)}ms)
                      </button>
                    );
                  })}
                  {outgoingSynapses.length === 0 && <span className="syn-empty">Output projection</span>}
                </div>
              </div>
            </div>
          )}

          <div className="model-note">
            <AudioLines size={13} />
            <span><b>Dale’s law enforced</b> — E cells release AMPA (0 mV); I cells release GABA<sub>A</sub> (−75 mV). Click any part to zoom in.</span>
          </div>
        </aside>
      </section>

      {/* Synchronized Cluster Analytics: Raster + Dual Vm / Bayesian LFP Trace */}
      <section className="analytics-grid" aria-label="Network telemetry">
        <div className="analytics-card">
          <div className="analytics-head">
            <div>
              <span className="plot-overline">POPULATION ACTIVITY</span>
              <h3>Spike raster ({result.neurons.length} neurons · {result.spikes.length} spikes)</h3>
            </div>
            <span className="trace-legend-inline">
              <span><i style={{ background: "#f5b96e" }} /> E</span>
              <span><i style={{ background: "#c49bff" }} /> I</span>
            </span>
          </div>
          <SpikeRasterChart
            result={result}
            frame={safeFrame}
            selectedNeuron={safeSelectedNeuron}
            onSelectNeuron={handleSelectNeuron}
            onFrameChange={(next) => {
              setPlaying(false);
              setFrame(next);
            }}
          />
        </div>

        <div className="analytics-card">
          <div className="analytics-head">
            <div>
              <span className="plot-overline">PROBE TELEMETRY · {neuronMeta.label}</span>
              <h3>V<sub>m</sub> (mV) &amp; Bayesian LFP posterior (μ ± 2σ)</h3>
            </div>
            <span className="trace-legend-inline">
              <span><i style={{ background: "#f5b96e" }} /> V<sub>m</sub></span>
              <span><i style={{ background: "#63d8e6" }} /> Φ ± 95% CI</span>
            </span>
          </div>
          <MembraneAndLfpTrace
            result={result}
            frame={safeFrame}
            selectedNeuron={safeSelectedNeuron}
            onFrameChange={(next) => {
              setPlaying(false);
              setFrame(next);
            }}
          />
        </div>
      </section>

      {/* Exact Stochastic Single-Patch Markov Comparison & Equations */}
      <PatchLab />

      <footer className="page-footer">
        <div><span className="footer-logo">N</span> NEURONSIM <span className="footer-divider">/</span> BIOPHYSICAL CLUSTER &amp; BAYESIAN FIELD SIMULATOR</div>
        <div className="footer-right"><span>HODGKIN–HUXLEY · RUSH–LARSEN · NORMAL–NORMAL BAYES</span></div>
      </footer>

      {showAbout && (
        <div className="dialog-backdrop" onMouseDown={(e) => { if (e.target === e.currentTarget) setShowAbout(false); }}>
          <section className="about-dialog" role="dialog" aria-modal="true" aria-labelledby="about-title">
            <button ref={closeAboutRef} className="icon-button dialog-close" onClick={() => setShowAbout(false)} aria-label="Close about dialog">×</button>
            <span className="eyebrow-small">NEURONSIM · ARCHITECTURE</span>
            <h2 id="about-title">Biophysical ODEs meet Bayesian field inference.</h2>
            <p>
              Each neuron in the 10–16 cell cluster integrates a 24-compartment Hodgkin–Huxley cable using
              Rush–Larsen exponential gating. Synapses follow Dale’s law with delayed bi-exponential AMPA/GABA<sub>A</sub>
              conductances and probabilistic vesicle release.
            </p>
            <p>
              The extracellular potential slice computes Kirchhoff-conserved transmembrane dipole currents
              (ΣI<sub>m</sub> = 0) and updates a conjugate Normal–Normal Bayesian posterior across space and
              per-cell probes — quantifying uncertainty (σ), Bayes Factors, Shannon entropy, and ephaptic feedback.
            </p>
            <p>
              Anatomy is illustrative and not to scale; zoom directly into any neuron and enable Cutaway to
              explore dendritic spines, soma organelles, the axon initial segment, tapered myelin, Nodes of Ranvier, and vesicular boutons.
            </p>
          </section>
        </div>
      )}
    </main>
  );
}
