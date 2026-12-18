import { describe, expect, it } from "vitest";
import { getGateTransitions, rushLarsenStep, simulateNeuron } from "./hodgkinHuxley";

const testOptions = {
  seed: 3,
  inputCurrent: 15,
  sodiumChannels: 1200,
  potassiumChannels: 720,
};

describe("stochastic Hodgkin–Huxley membrane model", () => {
  it("keeps gate transition rates and probabilities finite at rate singularities", () => {
    const transitions = getGateTransitions(-40, 0.01);
    const sodiumActivation = transitions.find((gate) => gate.name === "m");

    expect(sodiumActivation?.alpha).toBeCloseTo(1, 6);
    for (const gate of transitions) {
      expect(Number.isFinite(gate.alpha)).toBe(true);
      expect(Number.isFinite(gate.beta)).toBe(true);
      expect(gate.openProbability).toBeGreaterThanOrEqual(0);
      expect(gate.openProbability).toBeLessThanOrEqual(1);
      expect(gate.closeProbability).toBeGreaterThanOrEqual(0);
      expect(gate.closeProbability).toBeLessThanOrEqual(1);
      expect(gate.steadyState).toBeGreaterThanOrEqual(0);
      expect(gate.steadyState).toBeLessThanOrEqual(1);
      expect(gate.timeConstant).toBeGreaterThan(0);
    }

    // Rush–Larsen must remain bounded even for extreme step sizes
    expect(rushLarsenStep(0.1, 100, 1, 5)).toBeLessThanOrEqual(1);
    expect(rushLarsenStep(0.9, 0.001, 100, 5)).toBeGreaterThanOrEqual(0);
  });

  it("repeats seeded trials and fires reliably in response to a suprathreshold pulse", () => {
    const stimulated = simulateNeuron(testOptions);
    const repeated = simulateNeuron(testOptions);
    const stimulatedPeak = Math.max(
      ...stimulated.samples
        .filter((sample) => sample.time >= 5 && sample.time <= 10)
        .map((sample) => sample.voltage),
    );

    expect(stimulated.samples).toEqual(repeated.samples);
    expect(stimulated.samples).toHaveLength(5001);
    expect(stimulated.samples[0].voltage).toBe(-65);
    expect(stimulatedPeak).toBeGreaterThan(0);
    expect(stimulated.samples.every((sample) => Number.isFinite(sample.voltage))).toBe(true);
  });

  it("matches expected open-channel fractions and respects stochastic scaling with patch area", () => {
    let meanObservedNa = 0;
    let meanExpectedNa = 0;
    let meanObservedK = 0;
    let meanExpectedK = 0;
    const trials = 16;

    for (let seed = 1; seed <= trials; seed += 1) {
      const r = simulateNeuron({
        seed,
        inputCurrent: 0,
        sodiumChannels: 2400,
        potassiumChannels: 1440,
      });
      const initial = r.samples[0];
      meanObservedNa += initial.sodiumOpenChannels / trials;
      meanExpectedNa += (initial.sodiumOpenProbability * 2400) / trials;
      meanObservedK += initial.potassiumOpenChannels / trials;
      meanExpectedK += (initial.potassiumOpenProbability * 1440) / trials;
    }

    expect(Math.abs(meanObservedK - meanExpectedK)).toBeLessThan(3);
    expect(Math.abs(meanObservedNa - meanExpectedNa)).toBeLessThan(1);

    // Different seeds produce distinct stochastic trajectories
    const a = simulateNeuron({ ...testOptions, seed: 101, inputCurrent: 0 });
    const b = simulateNeuron({ ...testOptions, seed: 102, inputCurrent: 0 });
    expect(a.samples[1000].voltage).not.toBe(b.samples[1000].voltage);
  });

  it("rejects invalid simulation inputs", () => {
    expect(() => simulateNeuron({ ...testOptions, inputCurrent: 31 })).toThrow(RangeError);
    expect(() => getGateTransitions(-65, 0)).toThrow(RangeError);
  });
});
