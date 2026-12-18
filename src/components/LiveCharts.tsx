import { useEffect, useRef } from "react";
import { PSD_BINS, type LiveFrameSnapshot, type LiveTopologySnapshot } from "../simulation/liveEngine";

export type LiveHistoryBuffers = {
  /** Ring of rolling spikes for canvas raster */
  spikes: Array<{ neuron: number; timeMs: number; isInhib: boolean }>;
  /** Rolling oscilloscope traces */
  times: number[];
  heroVm: number[];
  lfpMean: number[];
  lfpStd: number[];
};

const MAX_HISTORY_SAMPLES = 220;
const MAX_RASTER_SPIKES = 3500;

export function pushLiveHistory(
  history: LiveHistoryBuffers,
  frame: LiveFrameSnapshot,
  topology: LiveTopologySnapshot,
) {
  history.times.push(frame.timeMs);
  history.heroVm.push(frame.heroAxonVoltages[0] ?? frame.voltages[frame.heroNeuron] ?? -65);
  history.lfpMean.push(frame.probe.posteriorMean);
  history.lfpStd.push(frame.probe.posteriorStd);
  if (history.times.length > MAX_HISTORY_SAMPLES) {
    history.times.shift();
    history.heroVm.shift();
    history.lfpMean.shift();
    history.lfpStd.shift();
  }

  const rs = frame.recentSpikes;
  for (let i = 0; i < rs.length; i += 2) {
    const id = rs[i];
    const t = rs[i + 1];
    const meta = topology.neurons[id];
    history.spikes.push({ neuron: id, timeMs: t, isInhib: meta?.cellType === "interneuron" });
  }
  const cutoff = frame.timeMs - 650;
  while (history.spikes.length > 0 && (history.spikes[0].timeMs < cutoff || history.spikes.length > MAX_RASTER_SPIKES)) {
    history.spikes.shift();
  }
}

export function clearLiveHistory(history: LiveHistoryBuffers) {
  history.spikes.length = 0;
  history.times.length = 0;
  history.heroVm.length = 0;
  history.lfpMean.length = 0;
  history.lfpStd.length = 0;
}

/** 60 FPS live scrolling spike raster canvas (handles 512 neurons effortlessly!). */
export function LiveRasterCanvas({
  historyRef,
  frameRef,
  selectedNeuron,
  onSelectNeuron,
}: {
  historyRef: React.MutableRefObject<LiveHistoryBuffers>;
  frameRef: React.MutableRefObject<LiveFrameSnapshot | null>;
  selectedNeuron: number;
  onSelectNeuron: (id: number) => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    let raf = 0;
    const draw = () => {
      raf = requestAnimationFrame(draw);
      const canvas = canvasRef.current;
      const live = frameRef.current;
      if (!canvas || !live) return;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      const W = canvas.width;
      const H = canvas.height;
      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = "rgba(7, 12, 20, 0.7)";
      ctx.fillRect(0, 0, W, H);

      const nCount = Math.max(1, live.neuronCount);
      const tEnd = live.timeMs;
      const windowMs = 600;
      const tStart = tEnd - windowMs;

      // Subtle vertical grid lines
      ctx.strokeStyle = "rgba(160, 179, 207, 0.08)";
      ctx.lineWidth = 1;
      for (let g = 1; g < 6; g += 1) {
        const x = (g / 6) * W;
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, H);
        ctx.stroke();
      }

      // Highlight selected neuron row
      const selY = (selectedNeuron / nCount) * H;
      ctx.fillStyle = "rgba(100, 215, 197, 0.16)";
      ctx.fillRect(0, selY, W, Math.max(2, H / nCount));

      const tickH = Math.max(1.8, Math.min(4.5, H / nCount));
      const spikes = historyRef.current.spikes;
      for (let i = 0; i < spikes.length; i += 1) {
        const sp = spikes[i];
        if (sp.timeMs < tStart) continue;
        const x = ((sp.timeMs - tStart) / windowMs) * W;
        const y = (sp.neuron / nCount) * H;
        ctx.fillStyle = sp.neuron === selectedNeuron
          ? "#72ffe7"
          : sp.isInhib
            ? "rgba(196, 155, 255, 0.9)"
            : "rgba(245, 185, 110, 0.85)";
        ctx.fillRect(x, y, 2.2, tickH);
      }

      ctx.fillStyle = "#7c8ca3";
      ctx.font = "10px 'DM Mono', monospace";
      ctx.fillText(`-${windowMs} ms`, 6, H - 6);
      ctx.fillText(`live (${nCount} cells)`, W - 96, H - 6);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [historyRef, frameRef, selectedNeuron]);

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const live = frameRef.current;
    if (!live) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const fracY = Math.max(0, Math.min(0.999, (e.clientY - rect.top) / rect.height));
    onSelectNeuron(Math.floor(fracY * live.neuronCount));
  };

  return (
    <canvas
      ref={canvasRef}
      width={520}
      height={165}
      className="live-canvas"
      onClick={handleClick}
      aria-label="Live scrolling spike raster"
    />
  );
}

/** 60 FPS live oscilloscope showing hero HH soma V_m + Bayesian LFP μ ± 2σ CI band! */
export function LiveOscilloscopeCanvas({
  historyRef,
  frameRef,
}: {
  historyRef: React.MutableRefObject<LiveHistoryBuffers>;
  frameRef: React.MutableRefObject<LiveFrameSnapshot | null>;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    let raf = 0;
    const draw = () => {
      raf = requestAnimationFrame(draw);
      const canvas = canvasRef.current;
      const live = frameRef.current;
      if (!canvas || !live) return;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      const W = canvas.width;
      const H = canvas.height;
      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = "rgba(7, 12, 20, 0.7)";
      ctx.fillRect(0, 0, W, H);

      const h = historyRef.current;
      const n = h.times.length;
      if (n < 2) return;

      // Grid
      ctx.strokeStyle = "rgba(160, 179, 207, 0.1)";
      ctx.lineWidth = 1;
      for (let g = 1; g < 4; g += 1) {
        const y = (g / 4) * H;
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(W, y);
        ctx.stroke();
      }

      let maxAbsLfp = 18;
      for (let i = 0; i < n; i += 1) {
        const a = Math.abs(h.lfpMean[i]) + 2 * h.lfpStd[i];
        if (a > maxAbsLfp) maxAbsLfp = a;
      }
      const xAt = (i: number) => (i / (MAX_HISTORY_SAMPLES - 1)) * W;
      const yLfp = (val: number) => H * 0.5 - (val / maxAbsLfp) * (H * 0.42);
      const yVm = (vm: number) => H - 14 - ((vm + 88) / 138) * (H - 26);

      // 95% Bayesian CI band
      ctx.fillStyle = "rgba(99, 216, 230, 0.18)";
      ctx.beginPath();
      for (let i = 0; i < n; i += 1) {
        const x = xAt(i);
        const y = yLfp(h.lfpMean[i] + 1.96 * h.lfpStd[i]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      for (let i = n - 1; i >= 0; i -= 1) {
        ctx.lineTo(xAt(i), yLfp(h.lfpMean[i] - 1.96 * h.lfpStd[i]));
      }
      ctx.closePath();
      ctx.fill();

      // Posterior mean LFP line
      ctx.strokeStyle = "#63d8e6";
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      for (let i = 0; i < n; i += 1) {
        const x = xAt(i);
        const y = yLfp(h.lfpMean[i]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      // Hero HH soma membrane potential V_m
      ctx.strokeStyle = "#f5b96e";
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      for (let i = 0; i < n; i += 1) {
        const x = xAt(i);
        const y = yVm(h.heroVm[i]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      ctx.fillStyle = "#63d8e6";
      ctx.font = "10px 'DM Mono', monospace";
      ctx.fillText(`Φ ${live.probe.posteriorMean.toFixed(1)} ± ${live.probe.posteriorStd.toFixed(1)} µV`, 8, 14);
      ctx.fillStyle = "#f5b96e";
      ctx.fillText(`Vₘ ${live.heroAxonVoltages[0]?.toFixed(1) ?? "-65.0"} mV`, W - 92, 14);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [historyRef, frameRef]);

  return (
    <canvas
      ref={canvasRef}
      width={520}
      height={165}
      className="live-canvas"
      aria-label="Live membrane voltage and Bayesian LFP trace"
    />
  );
}

/** Real-time LFP Power Spectral Density (PSD) brainwave analyzer (Theta / Beta / Gamma)! */
export function LivePsdCanvas({
  frameRef,
}: {
  frameRef: React.MutableRefObject<LiveFrameSnapshot | null>;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    let raf = 0;
    const draw = () => {
      raf = requestAnimationFrame(draw);
      const canvas = canvasRef.current;
      const live = frameRef.current;
      if (!canvas || !live) return;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      const W = canvas.width;
      const H = canvas.height;
      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = "rgba(7, 12, 20, 0.7)";
      ctx.fillRect(0, 0, W, H);

      const bins = live.psdBins;
      const barW = (W - 20) / PSD_BINS;
      const baseLine = H - 22;
      const maxH = H - 36;

      for (let k = 0; k < PSD_BINS; k += 1) {
        const freq = (k + 1) * 2.5;
        const val = Math.max(0.03, bins[k] ?? 0);
        const bh = val * maxH;
        const x = 10 + k * barW;
        if (freq <= 10) ctx.fillStyle = "rgba(100, 215, 197, 0.85)"; // Theta/Delta
        else if (freq <= 30) ctx.fillStyle = "rgba(169, 155, 255, 0.85)"; // Alpha/Beta
        else ctx.fillStyle = "rgba(245, 185, 110, 0.88)"; // Gamma
        ctx.fillRect(x + 1, baseLine - bh, Math.max(1.5, barW - 2), bh);
      }

      ctx.fillStyle = "#7c8ca3";
      ctx.font = "10px 'DM Mono', monospace";
      ctx.fillText("2.5 Hz", 10, H - 7);
      ctx.fillText("30 Hz", W * 0.25, H - 7);
      ctx.fillText("60 Hz", W * 0.5, H - 7);
      ctx.fillText("120 Hz", W - 46, H - 7);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [frameRef]);

  return (
    <canvas
      ref={canvasRef}
      width={360}
      height={165}
      className="live-canvas"
      aria-label="Live LFP power spectral density"
    />
  );
}
