import { useCallback, useEffect, useRef, useState, type CSSProperties } from "react";
import {
  Activity,
  AudioLines,
  BookOpen,
  CircleHelp,
  Eye,
  FlaskConical,
  Focus,
  Layers,
  MousePointer2,
  Pause,
  Play,
  RotateCcw,
  Scan,
  Sigma,
  Sparkles,
  SunMedium,
  Zap,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { neuronParts, type PartId } from "./anatomy";
import { AnatomyDiagram, StructureDetailDiagram } from "./components/AnatomySchematics";
import { BayesDensityChart } from "./components/ClusterCharts";
import {
  clearLiveHistory,
  LiveOscilloscopeCanvas,
  LivePsdCanvas,
  LiveRasterCanvas,
  pushLiveHistory,
  type LiveHistoryBuffers,
} from "./components/LiveCharts";
import PatchLab from "./components/PatchLab";
import SingleNeuronPage from "./components/SingleNeuronPage";
import type { WorkerCommand, WorkerMessage } from "./simulation/clusterWorker";
import {
  DEFAULT_LIVE_PARAMS,
  type LiveFrameSnapshot,
  type LiveSimParams,
  type LiveTopology,
  type LiveTopologySnapshot,
} from "./simulation/liveEngine";
import MassiveClusterScene, { type FieldOverlayMode } from "./viewer/MassiveClusterScene";

type ViewMode = "cluster" | "focus" | "schematic";
type InspectorTab = "anatomy" | "bayes" | "lab" | "cell";

const TOPOLOGY_LABELS: Record<LiveTopology, string> = {
  slab: "Cortical Slab",
  columns: "Dual Columns",
  ring: "Traveling Ring",
  "ei-balance": "E/I Balance",
};

function fmt(v: number, d = 1) {
  return Number.isFinite(v) ? v.toFixed(d) : "—";
}

export default function App() {
  const [page, setPage] = useState<"cluster" | "single">("cluster");
  const [params, setParams] = useState<LiveSimParams>(DEFAULT_LIVE_PARAMS);
  const [topology, setTopology] = useState<LiveTopologySnapshot | null>(null);
  const [hud, setHud] = useState<LiveFrameSnapshot | null>(null);
  const [viewMode, setViewMode] = useState<ViewMode>("cluster");
  const [fieldOverlay, setFieldOverlay] = useState<FieldOverlayMode>("posterior");
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>("anatomy");
  const [selectedNeuron, setSelectedNeuron] = useState(0);
  const [selectedPart, setSelectedPart] = useState<PartId>("soma");
  const [cutaway, setCutaway] = useState(false);
  const [paused, setPaused] = useState(false);
  const [speed, setSpeed] = useState<0.5 | 1 | 2>(1);
  const [showAbout, setShowAbout] = useState(false);
  const [cameraCmd, setCameraCmd] = useState<
    | { type: "zoom"; amount: number; seq: number }
    | { type: "reset"; seq: number }
    | { type: "focusPart"; part: PartId; seq: number }
    | null
  >(null);

  const workerRef = useRef<Worker | null>(null);
  const frameRef = useRef<LiveFrameSnapshot | null>(null);
  const topologyRef = useRef<LiveTopologySnapshot | null>(null);
  const historyRef = useRef<LiveHistoryBuffers>({
    spikes: [],
    times: [],
    heroVm: [],
    lfpMean: [],
    lfpStd: [],
  });
  const lastHudUpdateRef = useRef(0);
  const seqRef = useRef(0);
  const closeAboutRef = useRef<HTMLButtonElement>(null);

  const post = useCallback((cmd: WorkerCommand) => {
    workerRef.current?.postMessage(cmd);
  }, []);

  // Boot off-thread Web Worker immediately (ZERO buffering on load!)
  useEffect(() => {
    const worker = new Worker(new URL("./simulation/clusterWorker.ts", import.meta.url), {
      type: "module",
    });
    workerRef.current = worker;

    worker.onmessage = (event: MessageEvent<WorkerMessage>) => {
      const msg = event.data;
      if (msg.type === "topology") {
        topologyRef.current = msg.topology;
        clearLiveHistory(historyRef.current);
        setTopology(msg.topology);
        setSelectedNeuron((curr) => Math.min(curr, msg.topology.neurons.length - 1));
      } else if (msg.type === "frame") {
        frameRef.current = msg.frame;
        if (topologyRef.current) {
          pushLiveHistory(historyRef.current, msg.frame, topologyRef.current);
        }
        // Throttle React DOM HUD updates to ~8 Hz while 3D WebGL + canvases run at 60 FPS!
        const now = performance.now();
        if (now - lastHudUpdateRef.current >= 120) {
          lastHudUpdateRef.current = now;
          setHud(msg.frame);
        }
      }
    };

    worker.postMessage({ type: "init", params: DEFAULT_LIVE_PARAMS } satisfies WorkerCommand);

    return () => {
      worker.terminate();
      workerRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (!showAbout) return;
    const prevFocus = document.activeElement as HTMLElement | null;
    closeAboutRef.current?.focus();
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setShowAbout(false); };
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
      prevFocus?.focus();
    };
  }, [showAbout]);

  const updateParam = <K extends keyof LiveSimParams>(key: K, value: LiveSimParams[K]) => {
    setParams((prev) => {
      const next = { ...prev, [key]: value };
      if (key === "neuronCount" || key === "topology" || key === "seed") {
        post({ type: "rebuild", params: next });
      } else {
        post({ type: "setParams", params: { [key]: value } });
      }
      return next;
    });
  };

  const handleSelectNeuron = useCallback((id: number) => {
    setSelectedNeuron(id);
    post({ type: "setHero", neuronId: id });
  }, [post]);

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

  const togglePause = () => {
    setPaused((p) => {
      const next = !p;
      post({ type: "setPaused", paused: next });
      return next;
    });
  };

  const changeSpeed = (nextSpeed: 0.5 | 1 | 2) => {
    setSpeed(nextSpeed);
    post({ type: "setSpeed", speed: nextSpeed });
  };

  const sendZoom = (amount: number) => {
    seqRef.current += 1;
    setCameraCmd({ type: "zoom", amount, seq: seqRef.current });
  };

  const sendReset = () => {
    seqRef.current += 1;
    setCameraCmd({ type: "reset", seq: seqRef.current });
  };

  const zapSelected = () => {
    post({ type: "zap", neuronId: selectedNeuron, current: 32, durationMs: 14 });
  };

  const fireOpto = (mode: "chr2" | "nphr") => {
    post({ type: "opto", mode, x: params.probeX, z: params.probeZ, radius: 13, durationMs: 160 });
  };

  const neuronMeta = topology?.neurons[selectedNeuron] ?? topology?.neurons[0];
  const partMeta = neuronParts.find((p) => p.id === selectedPart) ?? neuronParts[1];
  const probe = hud?.probe;

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="NeuronSim home">
          <span className="brand-mark"><Activity size={16} strokeWidth={2.2} /></span>
          <span>neuron<span className="brand-light">sim</span></span>
          <span className="brand-divider" />
          <span className="brand-edition">LIVE CORTICAL LAB · WEB WORKER</span>
        </a>
        <div className="topbar-right">
          <div className="segmented-control top-page-switch" role="tablist" aria-label="Workspace mode">
            <button role="tab" aria-selected={page === "cluster"} className={page === "cluster" ? "active" : ""} onClick={() => setPage("cluster")}>
              CLUSTER LAB
            </button>
            <button role="tab" aria-selected={page === "single"} className={page === "single" ? "active" : ""} onClick={() => setPage("single")}>
              SINGLE NEURON
            </button>
          </div>
          <span className="prototype-status">
            <span />
            {page === "single"
              ? "FULL DETAIL · 40-COMP HH"
              : topology
                ? `${topology.neurons.length} NEURONS · ${topology.synapseCount.toLocaleString()} SYNAPSES`
                : "INITIALIZING…"}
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

      {page === "single" ? (
        <SingleNeuronPage onBackToCluster={() => setPage("cluster")} />
      ) : (
      <>
      <section className="intro">
        <div className="eyebrow"><span className="eyebrow-line" /> REAL-TIME HYBRID LOD · ZERO-BUFFER STREAMING</div>
        <div className="intro-row">
          <div>
            <h1>Readable neural circuits, down to the organelle.</h1>
            <p>
              Explore 1 to 64 coupled E/I neurons live off-thread with STDP plasticity, virtual optogenetics,
              pharmacology, Bayesian LFP inference — or switch to <b>Single Neuron</b> for full sub-cellular detail.
            </p>
          </div>
          <div className="kpi-strip">
            <div className="kpi-pill"><span>RATE</span><strong>{fmt(hud?.meanFiringRateHz ?? 0, 1)} <small>Hz</small></strong></div>
            <div className="kpi-pill"><span>SYNC</span><strong>{fmt((hud?.synchronyIndex ?? 0) * 100, 0)}<small>%</small></strong></div>
            <div className="kpi-pill"><span>STDP Δw</span><strong>{fmt((hud?.meanWeightRatio ?? 1) * 100, 0)}<small>%</small></strong></div>
            <div className="kpi-pill"><span>ENTROPY</span><strong>{fmt(hud?.entropyBits ?? 0, 1)} <small>bits</small></strong></div>
          </div>
        </div>
      </section>

      {/* Top Topology, Scale & Field Ribbon */}
      <section className="control-ribbon" aria-label="Cluster simulation controls">
        <div className="ribbon-group">
          <span className="ribbon-label">TOPOLOGY</span>
          <div className="segmented-control">
            {(Object.keys(TOPOLOGY_LABELS) as LiveTopology[]).map((t) => (
              <button key={t} className={params.topology === t ? "active" : ""} onClick={() => updateParam("topology", t)}>
                {TOPOLOGY_LABELS[t]}
              </button>
            ))}
          </div>
        </div>
        <div className="ribbon-group">
          <span className="ribbon-label">CELLS</span>
          <div className="segmented-control compact">
            {[1, 2, 4, 8, 16, 32, 64].map((cnt) => (
              <button
                key={cnt}
                className={params.neuronCount === cnt ? "active" : ""}
                onClick={() => {
                  if (cnt === 1) {
                    setPage("single");
                  } else {
                    updateParam("neuronCount", cnt);
                  }
                }}
                title={cnt === 1 ? "Open full-detail Single Neuron explorer" : `Simulate ${cnt} coupled neurons`}
              >
                {cnt}
              </button>
            ))}
          </div>
        </div>
        <div className="ribbon-group">
          <span className="ribbon-label">LFP</span>
          <div className="segmented-control compact">
            {(["posterior", "uncertainty", "off"] as FieldOverlayMode[]).map((mode) => (
              <button key={mode} className={fieldOverlay === mode ? "active" : ""} onClick={() => setFieldOverlay(mode)}>
                {mode === "posterior" ? "μ POST" : mode === "uncertainty" ? "σ UNCERT" : "OFF"}
              </button>
            ))}
          </div>
        </div>
        <button
          className={`chip-toggle ${params.stdpEnabled ? "active" : ""}`}
          onClick={() => updateParam("stdpEnabled", !params.stdpEnabled)}
          title="Toggle live Spike-Timing-Dependent Plasticity"
        >
          STDP {params.stdpEnabled ? "ON" : "OFF"}
        </button>
        <button className="run-button ribbon-cta" onClick={() => updateParam("seed", params.seed + 1)}>
          <RotateCcw size={13} /> RESEED ({params.seed})
        </button>
      </section>

      <section className="workspace">
        <div className={`viewer-card ${viewMode === "schematic" ? "diagram-mode" : ""}`}>
          <div className="viewer-topline">
            <div className="scene-index">
              <span>{viewMode === "focus" && neuronMeta ? neuronMeta.label : "LIVE SLAB"}</span>
              {" / "}
              {viewMode === "focus" && neuronMeta
                ? `${neuronMeta.cellType === "pyramidal" ? "PYRAMIDAL (E)" : "INTERNEURON (I)"} · ${partMeta.shortName.toUpperCase()}`
                : `${topology?.neurons.length ?? params.neuronCount} CELLS · ${topology?.renderEdgeCount ?? 0} SHOWN EDGES`}
            </div>
            <div className="viewer-topline-actions">
              <button
                className={`chip-toggle ${cutaway ? "active" : ""}`}
                onClick={() => setCutaway((c) => !c)}
                aria-pressed={cutaway}
                title="Make soma membrane translucent to inspect internal organelles"
              >
                <Eye size={13} /> CUTAWAY
              </button>
              <div className="view-switch" aria-label="View mode">
                <button className={viewMode === "cluster" ? "active" : ""} onClick={() => setViewMode("cluster")}><Layers size={13} /> SLAB</button>
                <button className={viewMode === "focus" ? "active" : ""} onClick={() => setViewMode("focus")}><Scan size={13} /> FOCUS</button>
                <button className={viewMode === "schematic" ? "active" : ""} onClick={() => setViewMode("schematic")}><BookOpen size={13} /> 2D</button>
              </div>
            </div>
          </div>

          <div className="scene-stage">
            <div className="stage-glow stage-glow-teal" />
            <div className="stage-glow stage-glow-violet" />
            <div className="stage-vignette" />

            <div className="scene-render">
              <MassiveClusterScene
                topology={topology}
                frameRef={frameRef}
                selectedNeuron={selectedNeuron}
                selectedPart={selectedPart}
                viewMode={viewMode}
                fieldOverlay={fieldOverlay}
                cutaway={cutaway}
                probeX={params.probeX}
                probeZ={params.probeZ}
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

            <div className="hud-top-left">
              <span className="hud-chip"><i>t</i> = {fmt(hud?.timeMs ?? 0, 0)} ms</span>
              <span className="hud-chip">{hud?.activeSpikeCount ?? 0} SPIKING</span>
              {probe && (
                <span className="hud-chip hud-bayes">
                  PROBE Φ = {fmt(probe.posteriorMean, 1)} ± {fmt(probe.posteriorStd, 1)} µV
                </span>
              )}
              {params.ttxBlock > 0.05 && <span className="hud-chip hud-drug">TTX {Math.round(params.ttxBlock * 100)}%</span>}
              {params.bicucullineBlock > 0.05 && <span className="hud-chip hud-drug">BIC {Math.round(params.bicucullineBlock * 100)}%</span>}
            </div>

            <div className="scene-tools">
              <button className="icon-button" onClick={() => sendZoom(1)} aria-label="Zoom in"><ZoomIn size={15} /></button>
              <button className="icon-button" onClick={() => sendZoom(-1)} aria-label="Zoom out"><ZoomOut size={15} /></button>
              <span className="tool-separator" />
              <button className="icon-button" onClick={sendReset} aria-label="Reset camera"><RotateCcw size={14} /></button>
            </div>

            {fieldOverlay !== "off" && viewMode === "cluster" && (
              <div className="lfp-legend">
                <span>{fieldOverlay === "posterior" ? "−Φ SINK" : "LOW σ"}</span>
                <i className={fieldOverlay === "posterior" ? "bar-diverging" : "bar-uncert"} />
                <span>{fieldOverlay === "posterior" ? "+Φ SOURCE" : "HIGH σ"}</span>
              </div>
            )}

            <div className="drag-hint"><MousePointer2 size={12} /> CLICK ANY CELL · DRAG ORBIT · SCROLL DEEP-ZOOM</div>
            <div className="scene-caption" style={{ "--caption-color": partMeta.color } as CSSProperties}>
              <span className="caption-dot" />
              {viewMode === "focus"
                ? `${partMeta.name} (${partMeta.scaleLabel})`
                : `${neuronMeta?.label ?? "E1"} selected · Hero HH Vₘ = ${fmt(hud?.heroAxonVoltages[0] ?? -65, 1)} mV`}
            </div>
          </div>

          {/* Live Perturbation & Playback Bar */}
          <div className="playback-bar live-bar">
            <button className="play-button" onClick={togglePause}>
              {paused ? <Play size={14} fill="currentColor" /> : <Pause size={14} fill="currentColor" />}
              {paused ? "RESUME" : "PAUSE"}
            </button>
            <div className="speed-switch">
              {([0.5, 1, 2] as const).map((s) => (
                <button key={s} className={speed === s ? "active" : ""} onClick={() => changeSpeed(s)}>{s}×</button>
              ))}
            </div>
            <div className="live-actions-spacer" />
            <button className="opto-button chr2" onClick={() => fireOpto("chr2")} title="Shine blue ChR2 optogenetic laser at probe">
              <SunMedium size={13} /> ChR2 LASER
            </button>
            <button className="opto-button nphr" onClick={() => fireOpto("nphr")} title="Shine amber NpHR silencing laser at probe">
              <SunMedium size={13} /> NpHR SILENCE
            </button>
            <button className="stim-button" onClick={zapSelected}>
              <Zap size={13} /> ZAP {neuronMeta?.label ?? "CELL"}
            </button>
          </div>
        </div>

        {/* Right Tabbed Inspector: Anatomy | Bayes | Lab | Cell */}
        <aside className="inspector">
          <div className="inspector-tabs four-tabs" role="tablist">
            <button className={inspectorTab === "anatomy" ? "active" : ""} onClick={() => setInspectorTab("anatomy")}><Focus size={12} /> PARTS</button>
            <button className={inspectorTab === "bayes" ? "active" : ""} onClick={() => setInspectorTab("bayes")}><Sparkles size={12} /> BAYES</button>
            <button className={inspectorTab === "lab" ? "active" : ""} onClick={() => setInspectorTab("lab")}><FlaskConical size={12} /> LAB</button>
            <button className={inspectorTab === "cell" ? "active" : ""} onClick={() => setInspectorTab("cell")}><Sigma size={12} /> {neuronMeta?.label ?? "CELL"}</button>
          </div>

          {inspectorTab === "anatomy" && (
            <div className="inspector-body">
              <div className="inspector-heading-compact">
                <span className="eyebrow-small">CLICK TO FLY INTO HERO NEURON</span>
                <span className="count-chip">08 PARTS</span>
              </div>
              <div className="part-list">
                {neuronParts.map((part, idx) => (
                  <button
                    key={part.id}
                    className={`part-row ${selectedPart === part.id ? "selected" : ""}`}
                    onClick={() => handleSelectPart(part.id)}
                  >
                    <span className="part-index">0{idx + 1}</span>
                    <span className="part-swatch" style={{ "--part-color": part.color } as CSSProperties} />
                    <span className="part-label">{part.shortName}<small>{part.role}</small></span>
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

          {inspectorTab === "bayes" && probe && (
            <div className="inspector-body">
              <div className="inspector-heading-compact">
                <span className="eyebrow-small">PROBE POSTERIOR · NORMAL–NORMAL</span>
                <span className="count-chip">32×32</span>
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
                <div><span>E[# ACTIVE]</span><strong>{fmt(hud?.expectedActive ?? 0, 1)} / {params.neuronCount}</strong></div>
                <div><span>ENTROPY</span><strong>{fmt(hud?.entropyBits ?? 0, 1)} bits</strong></div>
              </div>
              <div className="bayes-sliders">
                <label className="slider-control">
                  <span>Prior uncertainty σ₀ <b>{params.priorUncertainty} <small>µV</small></b></span>
                  <input type="range" min={4} max={40} step={2} value={params.priorUncertainty} onChange={(e) => updateParam("priorUncertainty", Number(e.currentTarget.value))} style={{ "--range-progress": `${((params.priorUncertainty - 4) / 36) * 100}%` } as CSSProperties} />
                </label>
                <label className="slider-control">
                  <span>Observation noise σ<sub>obs</sub> <b>{params.observationNoise} <small>µV</small></b></span>
                  <input type="range" min={3} max={35} step={1} value={params.observationNoise} onChange={(e) => updateParam("observationNoise", Number(e.currentTarget.value))} style={{ "--range-progress": `${((params.observationNoise - 3) / 32) * 100}%` } as CSSProperties} />
                </label>
                <label className="slider-control">
                  <span>Ephaptic feedback <b>{fmt(params.ephapticCoupling, 2)}×</b></span>
                  <input type="range" min={0} max={1.5} step={0.05} value={params.ephapticCoupling} onChange={(e) => updateParam("ephapticCoupling", Number(e.currentTarget.value))} style={{ "--range-progress": `${(params.ephapticCoupling / 1.5) * 100}%` } as CSSProperties} />
                </label>
              </div>
            </div>
          )}

          {inspectorTab === "lab" && (
            <div className="inspector-body">
              <div className="inspector-heading-compact">
                <span className="eyebrow-small">PHARMACOLOGY, OPTO &amp; PROBE</span>
                <span className="count-chip">LIVE</span>
              </div>
              <div className="bayes-sliders">
                <label className="slider-control">
                  <span>TTX (Na⁺ block) <b>{Math.round(params.ttxBlock * 100)}%</b></span>
                  <input type="range" min={0} max={1} step={0.02} value={params.ttxBlock} onChange={(e) => updateParam("ttxBlock", Number(e.currentTarget.value))} style={{ "--range-progress": `${params.ttxBlock * 100}%` } as CSSProperties} />
                </label>
                <label className="slider-control">
                  <span>Bicuculline (GABA<sub>A</sub> block) <b>{Math.round(params.bicucullineBlock * 100)}%</b></span>
                  <input type="range" min={0} max={1} step={0.02} value={params.bicucullineBlock} onChange={(e) => updateParam("bicucullineBlock", Number(e.currentTarget.value))} style={{ "--range-progress": `${params.bicucullineBlock * 100}%` } as CSSProperties} />
                </label>
                <label className="slider-control">
                  <span>Thalamic drive I<sub>bg</sub> <b>{fmt(params.backgroundDrive, 1)}</b></span>
                  <input type="range" min={0} max={11} step={0.2} value={params.backgroundDrive} onChange={(e) => updateParam("backgroundDrive", Number(e.currentTarget.value))} style={{ "--range-progress": `${(params.backgroundDrive / 11) * 100}%` } as CSSProperties} />
                </label>
                <label className="slider-control">
                  <span>Synaptic gain <b>{fmt(params.synapticGain, 2)}×</b></span>
                  <input type="range" min={0.1} max={2.5} step={0.05} value={params.synapticGain} onChange={(e) => updateParam("synapticGain", Number(e.currentTarget.value))} style={{ "--range-progress": `${((params.synapticGain - 0.1) / 2.4) * 100}%` } as CSSProperties} />
                </label>
                <label className="slider-control">
                  <span>STDP learning rate <b>{fmt(params.stdpRate, 2)}×</b></span>
                  <input type="range" min={0} max={2} step={0.05} value={params.stdpRate} onChange={(e) => updateParam("stdpRate", Number(e.currentTarget.value))} style={{ "--range-progress": `${(params.stdpRate / 2) * 100}%` } as CSSProperties} />
                </label>
                <label className="slider-control">
                  <span>Probe / Laser X <b>{params.probeX}</b></span>
                  <input type="range" min={-24} max={24} step={1} value={params.probeX} onChange={(e) => updateParam("probeX", Number(e.currentTarget.value))} style={{ "--range-progress": `${((params.probeX + 24) / 48) * 100}%` } as CSSProperties} />
                </label>
                <label className="slider-control">
                  <span>Probe / Laser Z <b>{params.probeZ}</b></span>
                  <input type="range" min={-20} max={20} step={1} value={params.probeZ} onChange={(e) => updateParam("probeZ", Number(e.currentTarget.value))} style={{ "--range-progress": `${((params.probeZ + 20) / 40) * 100}%` } as CSSProperties} />
                </label>
              </div>
              <button className="run-button full-btn" onClick={() => post({ type: "resetWeights" })}>
                <RotateCcw size={12} /> RESET STDP WEIGHTS
              </button>
              <p className="lab-tip">
                <b>Try this:</b> Raise Bicuculline to 60–80% to trigger epileptiform cortical waves, or fire ChR2 laser while watching the Gamma PSD peak surge!
              </p>
            </div>
          )}

          {inspectorTab === "cell" && neuronMeta && hud && (
            <div className="inspector-body">
              <div className="inspector-heading-compact">
                <span className="eyebrow-small">{neuronMeta.cellType === "pyramidal" ? "EXCITATORY RS" : "INHIBITORY FS"}</span>
                <span className="count-chip">{neuronMeta.label} · L{neuronMeta.layer + 1}</span>
              </div>
              <div className="bayes-metrics-grid">
                <div><span>HH SOMA V<sub>m</sub></span><strong>{fmt(hud.heroAxonVoltages[0] ?? -65, 1)} mV</strong></div>
                <div><span>POP V<sub>m</sub></span><strong>{fmt(hud.voltages[selectedNeuron] ?? -65, 1)} mV</strong></div>
                <div><span>m / h / n</span><strong>{fmt(hud.heroM, 2)}/{fmt(hud.heroH, 2)}/{fmt(hud.heroN, 2)}</strong></div>
                <div><span>I<sub>Na</sub> / I<sub>K</sub></span><strong>{fmt(hud.heroINa, 0)}/{fmt(hud.heroIK, 0)}</strong></div>
              </div>
              <button className="run-button full-btn" onClick={zapSelected}>
                <Zap size={13} /> ZAP {neuronMeta.label} NOW
              </button>
              <button className="chip-toggle full-btn" onClick={() => setPage("single")} style={{ justifyContent: "center" }}>
                <Focus size={13} /> OPEN FULL-DETAIL NEURON VIEW
              </button>
              <div className="synapse-list-box">
                <div className="syn-box-title">INCOMING ({hud.incomingHero.length}+)</div>
                <div className="syn-chips">
                  {hud.incomingHero.map((s) => (
                    <button key={`in-${s.source}`} className={`syn-chip ${s.isInhib ? "inhibitory" : "excitatory"} active`} onClick={() => handleSelectNeuron(s.source)}>
                      {topology?.neurons[s.source]?.label ?? s.source} ({fmt(s.weight, 2)})
                    </button>
                  ))}
                </div>
                <div className="syn-box-title">OUTGOING ({hud.outgoingHero.length}+)</div>
                <div className="syn-chips">
                  {hud.outgoingHero.map((s) => (
                    <button key={`out-${s.target}`} className={`syn-chip ${s.isInhib ? "inhibitory" : "excitatory"} active`} onClick={() => handleSelectNeuron(s.target)}>
                      → {topology?.neurons[s.target]?.label ?? s.target} ({fmt(s.weight, 2)})
                    </button>
                  ))}
                </div>
              </div>
            </div>
          )}

          <div className="model-note">
            <AudioLines size={13} />
            <span><b>Hybrid LOD:</b> 100% live population ODEs in Web Worker + 24-compartment HH on the focused hero cell.</span>
          </div>
        </aside>
      </section>

      {/* 60 FPS HTML5 Canvas Telemetry Row */}
      <section className="analytics-grid three-col" aria-label="Live streaming telemetry">
        <div className="analytics-card">
          <div className="analytics-head">
            <div><span className="plot-overline">60 FPS CANVAS</span><h3>Live spike raster ({params.neuronCount} cells)</h3></div>
            <span className="trace-legend-inline">
              <span><i style={{ background: "#f5b96e" }} /> E</span>
              <span><i style={{ background: "#c49bff" }} /> I</span>
            </span>
          </div>
          <LiveRasterCanvas
            historyRef={historyRef}
            frameRef={frameRef}
            selectedNeuron={selectedNeuron}
            onSelectNeuron={handleSelectNeuron}
          />
        </div>

        <div className="analytics-card">
          <div className="analytics-head">
            <div><span className="plot-overline">OSCILLOSCOPE · {neuronMeta?.label ?? "E1"}</span><h3>Hero V<sub>m</sub> &amp; LFP μ ± 95% CI</h3></div>
            <span className="trace-legend-inline">
              <span><i style={{ background: "#f5b96e" }} /> V<sub>m</sub></span>
              <span><i style={{ background: "#63d8e6" }} /> Φ CI</span>
            </span>
          </div>
          <LiveOscilloscopeCanvas historyRef={historyRef} frameRef={frameRef} />
        </div>

        <div className="analytics-card">
          <div className="analytics-head">
            <div><span className="plot-overline">BRAINWAVE PSD (DFT)</span><h3>LFP power spectrum</h3></div>
            <span className="trace-legend-inline">
              <span>θ {Math.round((hud?.bandPowers.theta ?? 0) * 100)}%</span>
              <span>β {Math.round((hud?.bandPowers.beta ?? 0) * 100)}%</span>
              <span>γ {Math.round((hud?.bandPowers.gamma ?? 0) * 100)}%</span>
            </span>
          </div>
          <LivePsdCanvas frameRef={frameRef} />
        </div>
      </section>

      {/* Single-Patch Exact Markov HH Reference */}
      <PatchLab />
      </>
      )}

      <footer className="page-footer">
        <div><span className="footer-logo">N</span> NEURONSIM <span className="footer-divider">/</span> LARGE-SCALE BIOPHYSICAL CORTICAL LAB</div>
        <div className="footer-right"><span>WEB WORKER · GPU INSTANCING · STDP · BAYESIAN LFP</span></div>
      </footer>

      {showAbout && (
        <div className="dialog-backdrop" onMouseDown={(e) => { if (e.target === e.currentTarget) setShowAbout(false); }}>
          <section className="about-dialog" role="dialog" aria-modal="true" aria-labelledby="about-title">
            <button ref={closeAboutRef} className="icon-button dialog-close" onClick={() => setShowAbout(false)} aria-label="Close">×</button>
            <span className="eyebrow-small">NEURONSIM · HYBRID LOD ENGINE</span>
            <h2 id="about-title">Zero-buffer cortical scale meets organelle zoom.</h2>
            <p>
              All 64–512 neurons run conductance-based Izhikevich cortical RS/FS differential equations with
              delayed AMPA/GABA<sub>A</sub> synapses and online STDP learning inside a dedicated Web Worker.
              Rendering uses GPU instancing so all somas, dendrites, axons, and up to 1,200 glowing edges stream in only 4 draw calls.
            </p>
            <p>
              Click any neuron and switch to <b>Focus</b> to seamlessly swap in a full 24-compartment Hodgkin–Huxley
              cable with translucent Cutaway soma, nucleus, mitochondria, rough ER, dendritic spines, AIS, tapered myelin,
              Nodes of Ranvier, and vesicular boutons.
            </p>
          </section>
        </div>
      )}
    </main>
  );
}
