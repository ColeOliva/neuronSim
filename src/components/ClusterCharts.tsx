import { useMemo } from "react";
import { normalPdf, type BayesianProbeSnapshot } from "../simulation/bayesianField";
import type { ClusterResult } from "../simulation/neuronCluster";

const RASTER_W = 640;
const RASTER_H = 190;
const TRACE_W = 640;
const TRACE_H = 190;

/** Interactive spike raster across all 10–16 neurons. Click a row to select neuron; click anywhere to scrub time. */
export function SpikeRasterChart({
  result,
  frame,
  selectedNeuron,
  onSelectNeuron,
  onFrameChange,
}: {
  result: ClusterResult;
  frame: number;
  selectedNeuron: number;
  onSelectNeuron: (id: number) => void;
  onFrameChange: (nextFrame: number) => void;
}) {
  const pad = { l: 40, r: 14, t: 12, b: 24 };
  const plotW = RASTER_W - pad.l - pad.r;
  const plotH = RASTER_H - pad.t - pad.b;
  const nCount = result.neurons.length;
  const rowH = plotH / nCount;
  const time = result.samples[frame]?.time ?? 0;
  const cursorX = pad.l + (time / result.duration) * plotW;

  const handleSvgClick = (event: React.MouseEvent<SVGSVGElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();
    const x = ((event.clientX - rect.left) / rect.width) * RASTER_W;
    const y = ((event.clientY - rect.top) / rect.height) * RASTER_H;
    if (x < pad.l || x > RASTER_W - pad.r) return;
    const t = Math.max(0, Math.min(result.duration, ((x - pad.l) / plotW) * result.duration));
    const targetFrame = Math.min(result.samples.length - 1, Math.round(t / result.sampleInterval));
    onFrameChange(targetFrame);
    const row = Math.floor((y - pad.t) / rowH);
    if (row >= 0 && row < nCount) onSelectNeuron(row);
  };

  return (
    <svg
      className="analytics-svg raster-svg"
      viewBox={`0 0 ${RASTER_W} ${RASTER_H}`}
      onClick={handleSvgClick}
      role="img"
      aria-label="Spike raster plot across all neurons"
    >
      {/* Subtle row bands */}
      {result.neurons.map((n, idx) => {
        const y = pad.t + idx * rowH;
        const selected = idx === selectedNeuron;
        return (
          <g key={n.id}>
            <rect
              x={pad.l}
              y={y}
              width={plotW}
              height={rowH}
              fill={selected ? "rgba(100, 215, 197, 0.11)" : idx % 2 === 0 ? "rgba(255,255,255,0.015)" : "transparent"}
            />
            <text
              x={pad.l - 6}
              y={y + rowH * 0.68}
              textAnchor="end"
              className={`raster-label ${n.cellType === "interneuron" ? "is-inh" : ""} ${selected ? "is-selected" : ""}`}
            >
              {n.label}
            </text>
          </g>
        );
      })}

      {/* Vertical time grid */}
      {[0, 10, 20, 30, 40, 50, 60, 70].map((t) => {
        const x = pad.l + (t / result.duration) * plotW;
        return (
          <g key={t}>
            <line x1={x} x2={x} y1={pad.t} y2={pad.t + plotH} className="chart-gridline chart-gridline-vertical" />
            <text x={x} y={RASTER_H - 6} textAnchor="middle" className="chart-axis-label">{t}</text>
          </g>
        );
      })}

      {/* Stimulus window */}
      <rect
        x={pad.l + (result.options.stimulusStart / result.duration) * plotW}
        y={pad.t}
        width={(result.options.stimulusDuration / result.duration) * plotW}
        height={plotH}
        className="stimulus-window"
      />

      {/* Spike ticks */}
      {result.spikes.map((sp, i) => {
        const x = pad.l + (sp.time / result.duration) * plotW;
        const y = pad.t + sp.neuron * rowH;
        const color = sp.cellType === "interneuron" ? "#c49bff" : "#f5b96e";
        const past = sp.time <= time;
        return (
          <line
            key={`${sp.neuron}-${sp.time}-${i}`}
            x1={x}
            x2={x}
            y1={y + 1.5}
            y2={y + rowH - 1.5}
            stroke={color}
            strokeWidth={sp.neuron === selectedNeuron ? 2.4 : 1.7}
            opacity={past ? 0.98 : 0.34}
          />
        );
      })}

      {/* Playhead cursor */}
      <line x1={cursorX} x2={cursorX} y1={pad.t} y2={pad.t + plotH} className="chart-cursor" />
      <text x={RASTER_W - pad.r} y={RASTER_H - 6} textAnchor="end" className="chart-unit-label">ms</text>
    </svg>
  );
}

/** Dual-panel trace showing selected neuron soma V_m(t) AND Bayesian posterior LFP μ(t) ± 2σ(t) credible band. */
export function MembraneAndLfpTrace({
  result,
  frame,
  selectedNeuron,
  onFrameChange,
}: {
  result: ClusterResult;
  frame: number;
  selectedNeuron: number;
  onFrameChange: (nextFrame: number) => void;
}) {
  const pad = { l: 42, r: 42, t: 14, b: 24 };
  const plotW = TRACE_W - pad.l - pad.r;
  const plotH = TRACE_H - pad.t - pad.b;

  const { vmPath, lfpPath, ciPath, lfpLimit } = useMemo(() => {
    const xAt = (t: number) => pad.l + (t / result.duration) * plotW;
    const yVm = (v: number) => pad.t + ((48 - v) / 138) * plotH;

    let maxAbs = 20;
    for (const s of result.samples) {
      const p = s.field.probes[selectedNeuron];
      if (!p) continue;
      maxAbs = Math.max(maxAbs, Math.abs(p.posteriorMean) + p.posteriorStd * 2.1);
    }
    const yLfp = (u: number) => pad.t + ((maxAbs - u) / (2 * maxAbs)) * plotH;

    const vmPts: string[] = [];
    const lfpPts: string[] = [];
    const upper: string[] = [];
    const lower: string[] = [];

    for (let i = 0; i < result.samples.length; i += 1) {
      const s = result.samples[i];
      const x = xAt(s.time);
      const v = s.voltages[selectedNeuron]?.[0] ?? -65;
      const p = s.field.probes[selectedNeuron];
      const mu = p?.posteriorMean ?? 0;
      const sig = p?.posteriorStd ?? 0;
      vmPts.push(`${i === 0 ? "M" : "L"}${x.toFixed(1)},${yVm(v).toFixed(1)}`);
      lfpPts.push(`${i === 0 ? "M" : "L"}${x.toFixed(1)},${yLfp(mu).toFixed(1)}`);
      upper.push(`${i === 0 ? "M" : "L"}${x.toFixed(1)},${yLfp(mu + 1.96 * sig).toFixed(1)}`);
      lower.unshift(`L${x.toFixed(1)},${yLfp(mu - 1.96 * sig).toFixed(1)}`);
    }

    return {
      vmPath: vmPts.join(" "),
      lfpPath: lfpPts.join(" "),
      ciPath: `${upper.join(" ")} ${lower.join(" ")} Z`,
      lfpLimit: maxAbs,
    };
  }, [result, selectedNeuron, plotW, plotH]);

  const time = result.samples[frame]?.time ?? 0;
  const cursorX = pad.l + (time / result.duration) * plotW;
  const currentV = result.samples[frame]?.voltages[selectedNeuron]?.[0] ?? -65;
  const currentProbe = result.samples[frame]?.field.probes[selectedNeuron];
  const currentVy = pad.t + ((48 - currentV) / 138) * plotH;
  const currentLfpY = pad.t + ((lfpLimit - (currentProbe?.posteriorMean ?? 0)) / (2 * lfpLimit)) * plotH;

  const handleClick = (event: React.MouseEvent<SVGSVGElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();
    const x = ((event.clientX - rect.left) / rect.width) * TRACE_W;
    const t = Math.max(0, Math.min(result.duration, ((x - pad.l) / plotW) * result.duration));
    onFrameChange(Math.min(result.samples.length - 1, Math.round(t / result.sampleInterval)));
  };

  return (
    <svg
      className="analytics-svg"
      viewBox={`0 0 ${TRACE_W} ${TRACE_H}`}
      onClick={handleClick}
      role="img"
      aria-label="Membrane voltage and Bayesian extracellular potential trace"
    >
      {[-80, -40, 0, 40].map((v) => {
        const y = pad.t + ((48 - v) / 138) * plotH;
        return (
          <g key={v}>
            <line x1={pad.l} x2={TRACE_W - pad.r} y1={y} y2={y} className="chart-gridline" />
            <text x={pad.l - 6} y={y + 3} textAnchor="end" className="chart-axis-label">{v}</text>
          </g>
        );
      })}
      <text x={TRACE_W - pad.r + 6} y={pad.t + 8} className="chart-axis-label lfp-axis">+{lfpLimit.toFixed(0)}</text>
      <text x={TRACE_W - pad.r + 6} y={pad.t + plotH / 2 + 3} className="chart-axis-label lfp-axis">0 µV</text>
      <text x={TRACE_W - pad.r + 6} y={pad.t + plotH} className="chart-axis-label lfp-axis">−{lfpLimit.toFixed(0)}</text>

      {[0, 10, 20, 30, 40, 50, 60, 70].map((t) => {
        const x = pad.l + (t / result.duration) * plotW;
        return (
          <g key={t}>
            <line x1={x} x2={x} y1={pad.t} y2={pad.t + plotH} className="chart-gridline chart-gridline-vertical" />
            <text x={x} y={TRACE_H - 6} textAnchor="middle" className="chart-axis-label">{t}</text>
          </g>
        );
      })}

      {/* 95% Bayesian Credible Interval around extracellular LFP */}
      <path d={ciPath} fill="rgba(99, 216, 230, 0.16)" stroke="none" />
      <path d={lfpPath} fill="none" stroke="#63d8e6" strokeWidth="1.5" opacity="0.9" />
      <path d={vmPath} fill="none" stroke="#f5b96e" strokeWidth="2.0" />

      <line x1={cursorX} x2={cursorX} y1={pad.t} y2={pad.t + plotH} className="chart-cursor" />
      <circle cx={cursorX} cy={currentLfpY} r="3" fill="#b8f7ff" stroke="#42bfd0" strokeWidth="1.2" />
      <circle cx={cursorX} cy={currentVy} r="3.8" fill="#fff0d4" stroke="#f1b86d" strokeWidth="1.8" />
      <text x={6} y={10} className="chart-unit-label">mV</text>
      <text x={TRACE_W - 6} y={10} textAnchor="end" className="chart-unit-label lfp-axis">µV</text>
    </svg>
  );
}

/** Live Prior vs. Likelihood vs. Posterior Normal–Normal density chart for the selected probe! */
export function BayesDensityChart({ probe }: { probe: BayesianProbeSnapshot }) {
  const W = 286;
  const H = 128;
  const pad = { l: 10, r: 10, t: 10, b: 22 };
  const plotW = W - pad.l - pad.r;
  const plotH = H - pad.t - pad.b;

  const minX = Math.min(
    probe.priorMean - 3 * probe.priorStd,
    probe.likelihoodMean - 2.6 * probe.likelihoodStd,
    -28,
  );
  const maxX = Math.max(
    probe.priorMean + 3 * probe.priorStd,
    probe.likelihoodMean + 2.6 * probe.likelihoodStd,
    28,
  );
  const steps = 64;

  const samples = useMemo(() => {
    const xs: number[] = [];
    const prior: number[] = [];
    const lik: number[] = [];
    const post: number[] = [];
    let maxY = 1e-4;
    for (let i = 0; i <= steps; i += 1) {
      const x = minX + (i / steps) * (maxX - minX);
      const pv = normalPdf(x, probe.priorMean, probe.priorStd);
      const lv = normalPdf(x, probe.likelihoodMean, probe.likelihoodStd);
      const qv = normalPdf(x, probe.posteriorMean, probe.posteriorStd);
      xs.push(x);
      prior.push(pv);
      lik.push(lv);
      post.push(qv);
      maxY = Math.max(maxY, pv, lv, qv);
    }
    return { xs, prior, lik, post, maxY };
  }, [probe, minX, maxX]);

  const toPath = (ys: number[]) =>
    ys
      .map((y, i) => {
        const px = pad.l + ((samples.xs[i] - minX) / (maxX - minX)) * plotW;
        const py = pad.t + (1 - y / samples.maxY) * plotH;
        return `${i === 0 ? "M" : "L"}${px.toFixed(1)},${py.toFixed(1)}`;
      })
      .join(" ");

  const zeroX = pad.l + ((0 - minX) / (maxX - minX)) * plotW;
  const trueX = pad.l + ((probe.trueLfp - minX) / (maxX - minX)) * plotW;
  const postPath = toPath(samples.post);

  return (
    <svg className="bayes-svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Bayesian prior, likelihood, and posterior potential distributions">
      <line x1={pad.l} x2={W - pad.r} y1={pad.t + plotH} y2={pad.t + plotH} className="chart-gridline" />
      <line x1={zeroX} x2={zeroX} y1={pad.t} y2={pad.t + plotH} stroke="rgba(165,184,213,.22)" strokeDasharray="2 2" />
      <line x1={trueX} x2={trueX} y1={pad.t} y2={pad.t + plotH} stroke="#f5b96e" strokeWidth="1" opacity="0.6" />

      <path d={toPath(samples.prior)} fill="none" stroke="#8b9bb4" strokeWidth="1.3" strokeDasharray="3 2" />
      <path d={toPath(samples.lik)} fill="none" stroke="#a99bff" strokeWidth="1.4" opacity="0.85" />
      <path d={`${postPath} L${W - pad.r},${pad.t + plotH} L${pad.l},${pad.t + plotH} Z`} fill="rgba(99,216,230,0.18)" />
      <path d={postPath} fill="none" stroke="#63d8e6" strokeWidth="2.1" />

      <text x={pad.l} y={H - 6} className="chart-axis-label">{minX.toFixed(0)}</text>
      <text x={zeroX} y={H - 6} textAnchor="middle" className="chart-axis-label">0 µV</text>
      <text x={W - pad.r} y={H - 6} textAnchor="end" className="chart-axis-label">+{maxX.toFixed(0)}</text>
    </svg>
  );
}
