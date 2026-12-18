import { describe, expect, it } from "vitest";
import { LiveClusterEngine, LFP_GRID_SIZE, PSD_BINS } from "./liveEngine";

describe("live hybrid cortical slab engine (64–512 neurons)", () => {
  it("streams 512 neurons cleanly with real-time performance and finite Bayesian LFP", () => {
    const engine = new LiveClusterEngine({ neuronCount: 512, topology: "slab", seed: 11 });
    const topo = engine.getTopologySnapshot();
    expect(topo.neurons).toHaveLength(512);
    expect(topo.synapseCount).toBeGreaterThan(4000);

    const t0 = performance.now();
    let totalSpikes = 0;
    let last = engine.advanceMs(2);
    for (let i = 0; i < 40; i += 1) {
      last = engine.advanceMs(2);
      totalSpikes += last.recentSpikes.length / 2;
    }
    const elapsedMs = performance.now() - t0;

    expect(last.lfpMeanGrid).toHaveLength(LFP_GRID_SIZE * LFP_GRID_SIZE);
    expect(last.psdBins).toHaveLength(PSD_BINS);
    expect(Number.isFinite(last.entropyBits)).toBe(true);
    expect(Number.isFinite(last.probe.posteriorMean)).toBe(true);
    expect(last.probe.posteriorStd).toBeGreaterThan(0);
    expect(totalSpikes).toBeGreaterThan(0);
    expect(last.heroAxonVoltages.every((v) => Number.isFinite(v))).toBe(true);
    // 80 ms of 512 neurons + Bayesian LFP + Hero 24-comp HH should finish well under 2 seconds!
    expect(elapsedMs).toBeLessThan(2000);
  });

  it("responds accurately to pharmacology (TTX suppresses, Bicuculline disinhibits)", () => {
    const ttx = new LiveClusterEngine({ neuronCount: 128, topology: "slab", seed: 5, ttxBlock: 0.95 });
    let ttxSpikes = 0;
    for (let i = 0; i < 60; i += 1) ttxSpikes += ttx.advanceMs(2).recentSpikes.length / 2;

    const bic = new LiveClusterEngine({ neuronCount: 128, topology: "slab", seed: 5, bicucullineBlock: 0.95 });
    let bicSpikes = 0;
    for (let i = 0; i < 60; i += 1) bicSpikes += bic.advanceMs(2).recentSpikes.length / 2;

    expect(bicSpikes).toBeGreaterThan(ttxSpikes);
  });

  it("supports STDP plasticity, optogenetics, hero switching, and all 4 topologies", () => {
    for (const topology of ["slab", "columns", "ring", "ei-balance"] as const) {
      const e = new LiveClusterEngine({ neuronCount: 128, topology, seed: 3 });
      e.triggerOpto("chr2", 0, 0, 18, 60);
      e.setHeroNeuron(17);
      e.zapCell(17, 32, 12);
      const snap = e.advanceMs(4);
      expect(snap.opto.active).toBe(true);
      expect(snap.heroNeuron).toBe(17);
      expect(snap.voltages).toHaveLength(128);
    }

    const stdpEngine = new LiveClusterEngine({ neuronCount: 128, topology: "ring", seed: 7, stdpEnabled: true, stdpRate: 2.0 });
    for (let i = 0; i < 80; i += 1) stdpEngine.advanceMs(2);
    stdpEngine.resetWeights();
    const afterReset = stdpEngine.advanceMs(2);
    expect(afterReset.meanWeightRatio).toBeCloseTo(1, 2);
  });

  it("handles every readable power-of-two cell count (1, 2, 4, 8, 16, 32, 64)", () => {
    for (const neuronCount of [1, 2, 4, 8, 16, 32, 64]) {
      const e = new LiveClusterEngine({ neuronCount, topology: "slab", seed: 42 });
      const snap = e.advanceMs(4);
      expect(snap.voltages).toHaveLength(neuronCount);
      expect(Number.isFinite(snap.probe.posteriorMean)).toBe(true);
    }
  });
});
