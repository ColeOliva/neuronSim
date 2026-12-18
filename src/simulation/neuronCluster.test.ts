import { describe, expect, it } from "vitest";
import { simulateNeuronCluster } from "./neuronCluster";

describe("biophysical multi-neuron cluster simulator", () => {
  it("simulates a 12-neuron cluster with Dale's law synapses and Bayesian LFP field", () => {
    const result = simulateNeuronCluster({
      neuronCount: 12,
      topology: "column",
      seed: 7,
    });

    expect(result.neurons).toHaveLength(12);
    expect(result.synapses.length).toBeGreaterThan(15);
    expect(result.samples.length).toBeGreaterThan(300);
    expect(result.spikes.length).toBeGreaterThanOrEqual(3);
    expect(result.peakLfpUv).toBeGreaterThan(0);

    // Dale's law: every synapse matches its source neuron's neurotransmitter identity
    for (const syn of result.synapses) {
      const source = result.neurons[syn.source];
      if (source.cellType === "pyramidal") {
        expect(syn.type).toBe("excitatory");
        expect(syn.receptor).toBe("AMPA");
        expect(syn.reversalPotential).toBe(0);
      } else {
        expect(syn.type).toBe("inhibitory");
        expect(syn.receptor).toBe("GABA_A");
        expect(syn.reversalPotential).toBe(-75);
      }
      expect(syn.source).not.toBe(syn.target);
    }

    // All voltages, conductances, and Bayesian statistics must stay finite
    for (const sample of result.samples) {
      expect(Number.isFinite(sample.field.entropyBits)).toBe(true);
      expect(sample.field.entropyBits).toBeGreaterThanOrEqual(0);
      expect(sample.field.entropyBits).toBeLessThanOrEqual(12.01);
      expect(sample.field.meanGrid.length).toBe(result.fieldConfig.gridSize ** 2);
      expect(sample.field.probes).toHaveLength(12);
      for (const p of sample.field.probes) {
        expect(Number.isFinite(p.posteriorMean)).toBe(true);
        expect(p.posteriorStd).toBeGreaterThan(0);
        expect(p.posteriorStd).toBeLessThanOrEqual(p.likelihoodStd);
      }
    }
  });

  it("supports 10, 12, and 16 neurons across topologies and reproduces seeded runs", () => {
    const a = simulateNeuronCluster({ neuronCount: 10, topology: "feedforward", seed: 12 });
    const b = simulateNeuronCluster({ neuronCount: 10, topology: "feedforward", seed: 12 });
    expect(a.spikes).toEqual(b.spikes);
    expect(a.peakLfpUv).toBe(b.peakLfpUv);

    const ring = simulateNeuronCluster({ neuronCount: 12, topology: "ring", seed: 5 });
    expect(ring.neurons).toHaveLength(12);
    expect(ring.spikes.length).toBeGreaterThan(0);

    const ei = simulateNeuronCluster({ neuronCount: 16, topology: "ei-balance", seed: 9 });
    expect(ei.neurons).toHaveLength(16);
    expect(ei.neurons.some((n) => n.cellType === "interneuron")).toBe(true);
    expect(ei.neurons.some((n) => n.cellType === "pyramidal")).toBe(true);
  });

  it("rejects out-of-range parameters", () => {
    expect(() => simulateNeuronCluster({ neuronCount: 5 })).toThrow(RangeError);
    expect(() => simulateNeuronCluster({ stimulusCurrent: 80 })).toThrow(RangeError);
    expect(() => simulateNeuronCluster({ priorUncertainty: 0 })).toThrow(RangeError);
  });
});
