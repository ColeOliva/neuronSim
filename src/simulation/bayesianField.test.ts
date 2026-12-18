import { describe, expect, it } from "vitest";
import {
  clusterEntropyBits,
  computeTransmembraneCurrents,
  conjugateNormalUpdate,
  normalCdf,
  posteriorSpikeProbability,
} from "./bayesianField";

describe("Bayesian extracellular potential field engine", () => {
  it("conserves Kirchhoff current sum across every neuron cable", () => {
    const voltages = new Float64Array([
      -65, -62, -45, -10, 32, 20, -25, -70, -72, -66, -65, -65,
    ]);
    const out = new Float64Array(voltages.length);
    computeTransmembraneCurrents(voltages, 3.2, out);

    let sum = 0;
    for (const v of out) sum += v;
    expect(Math.abs(sum)).toBeLessThan(1e-9);
    // Active depolarized peak acts as a current sink (negative axial divergence)
    expect(out[4]).toBeLessThan(0);
    // Neighboring passive compartments supply return current sources
    expect(out[1]).toBeGreaterThan(0);
  });

  it("performs exact conjugate Normal-Normal Bayesian updates", () => {
    // Equal variances => posterior mean is exact midpoint, variance halves
    const res = conjugateNormalUpdate(10, 4, 20, 4);
    expect(res.posteriorMean).toBeCloseTo(15, 6);
    expect(res.posteriorStd).toBeCloseTo(Math.sqrt(8), 6);

    // Stronger observation shifts posterior closer to likelihood
    const tightObs = conjugateNormalUpdate(0, 20, 50, 5);
    expect(tightObs.posteriorMean).toBeGreaterThan(45);
    expect(tightObs.posteriorStd).toBeLessThan(5);
    expect(tightObs.log10BayesFactor).toBeGreaterThan(10);

    // Posterior uncertainty is always strictly smaller than both prior and likelihood std
    expect(tightObs.posteriorStd).toBeLessThan(20);
    expect(tightObs.posteriorStd).toBeLessThan(5);
  });

  it("computes valid probit firing probabilities and bounded Shannon entropy", () => {
    expect(normalCdf(0)).toBeCloseTo(0.5, 5);
    expect(normalCdf(3)).toBeGreaterThan(0.99);
    expect(normalCdf(-3)).toBeLessThan(0.01);

    const low = posteriorSpikeProbability(-70, 0, 5, 0.5);
    const high = posteriorSpikeProbability(-10, 20, 5, 0.5);
    expect(low).toBeLessThan(0.05);
    expect(high).toBeGreaterThan(0.95);

    expect(clusterEntropyBits([0.5, 0.5, 0.5, 0.5])).toBeCloseTo(4, 3);
    expect(clusterEntropyBits([0, 0, 1, 1])).toBeLessThan(1e-4);
  });
});
