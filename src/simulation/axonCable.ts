import { getHhGateRates, HH_CONSTANTS, rushLarsenStep } from "./hodgkinHuxley";

export type CableSample = {
  time: number;
  voltages: Float32Array;
};

export type CableResult = {
  dt: number;
  duration: number;
  compartments: number;
  axialCoupling: number;
  samples: CableSample[];
};

export type SynapseType = "excitatory" | "inhibitory";

export type SynapseConnection = {
  source: number;
  target: number;
  type: SynapseType;
  peakConductance: number;
  delay: number;
  decayTime: number;
  reversalPotential: number;
};

export type NetworkSample = {
  time: number;
  voltages: Float32Array[];
  synapticConductances: Float32Array;
};

export type NetworkResult = {
  dt: number;
  duration: number;
  compartments: number;
  axialCoupling: number;
  connections: SynapseConnection[];
  samples: NetworkSample[];
};

export const AXON_COMPARTMENTS = 40;
export const NETWORK_NEURONS = 3;

const {
  DT,
  DURATION,
  CAPACITANCE,
  RESTING_POTENTIAL,
  MAX_SODIUM_CONDUCTANCE: SODIUM_CONDUCTANCE,
  MAX_POTASSIUM_CONDUCTANCE: POTASSIUM_CONDUCTANCE,
  LEAK_CONDUCTANCE,
  SODIUM_REVERSAL,
  POTASSIUM_REVERSAL,
  LEAK_REVERSAL,
  PULSE_START: STIMULUS_START,
  PULSE_END: STIMULUS_END,
} = HH_CONSTANTS;

const COMPARTMENTS = AXON_COMPARTMENTS;
const AXIAL_COUPLING = 5;
const NETWORK_CONNECTIONS: SynapseConnection[] = [
  { source: 0, target: 1, type: "excitatory", peakConductance: 0.5, delay: 0.5, decayTime: 2, reversalPotential: 0 },
  { source: 1, target: 2, type: "excitatory", peakConductance: 0.5, delay: 0.5, decayTime: 2, reversalPotential: 0 },
  { source: 0, target: 2, type: "inhibitory", peakConductance: 0.35, delay: 0.5, decayTime: 4, reversalPotential: -75 },
];

function steadyState(alpha: number, beta: number) {
  return alpha / (alpha + beta);
}

function roundTime(time: number) {
  return Math.round(time * 1e6) / 1e6;
}

function simulateCableNetwork(
  inputCurrent: number,
  neuronCount: number,
  connections: SynapseConnection[],
): NetworkResult {
  if (!Number.isFinite(inputCurrent) || inputCurrent < 0 || inputCurrent > 30) {
    throw new RangeError("Input current must be between 0 and 30 µA/cm².");
  }

  const totalCompartments = neuronCount * COMPARTMENTS;
  const voltage = new Float64Array(totalCompartments).fill(RESTING_POTENTIAL);
  const m = new Float64Array(totalCompartments);
  const h = new Float64Array(totalCompartments);
  const n = new Float64Array(totalCompartments);
  const initialRates = getHhGateRates(RESTING_POTENTIAL);
  m.fill(steadyState(initialRates.m.alpha, initialRates.m.beta));
  h.fill(steadyState(initialRates.h.alpha, initialRates.h.beta));
  n.fill(steadyState(initialRates.n.alpha, initialRates.n.beta));

  const nextVoltage = new Float64Array(totalCompartments);
  const synapticConductances = new Float64Array(connections.length);
  // Use integer step indices to avoid floating-point drift on delayed synaptic delivery
  const pendingEvents: Array<{ connection: number; triggerStep: number }> = [];
  const samples: NetworkSample[] = [];
  const stepCount = Math.round(DURATION / DT);
  const synapticDecay = connections.map((connection) => Math.exp(-DT / connection.decayTime));
  const delaySteps = connections.map((connection) => Math.max(1, Math.round(connection.delay / DT)));

  for (let step = 0; step <= stepCount; step += 1) {
    const time = roundTime(step * DT);
    for (let event = pendingEvents.length - 1; event >= 0; event -= 1) {
      if (pendingEvents[event].triggerStep > step) continue;
      const connection = pendingEvents[event].connection;
      synapticConductances[connection] += connections[connection].peakConductance;
      pendingEvents.splice(event, 1);
    }

    samples.push({
      time,
      voltages: Array.from({ length: neuronCount }, (_, neuron) =>
        Float32Array.from(voltage.subarray(neuron * COMPARTMENTS, (neuron + 1) * COMPARTMENTS))),
      synapticConductances: Float32Array.from(synapticConductances),
    });
    if (step === stepCount) break;

    for (let neuron = 0; neuron < neuronCount; neuron += 1) {
      const neuronStart = neuron * COMPARTMENTS;
      for (let compartment = 0; compartment < COMPARTMENTS; compartment += 1) {
        const index = neuronStart + compartment;
        const currentVoltage = voltage[index];
        const rates = getHhGateRates(currentVoltage);
        const sodiumCurrent = SODIUM_CONDUCTANCE * m[index] ** 3 * h[index]
          * (currentVoltage - SODIUM_REVERSAL);
        const potassiumCurrent = POTASSIUM_CONDUCTANCE * n[index] ** 4
          * (currentVoltage - POTASSIUM_REVERSAL);
        const leakCurrent = LEAK_CONDUCTANCE * (currentVoltage - LEAK_REVERSAL);
        const leftVoltage = compartment > 0 ? voltage[index - 1] : currentVoltage;
        const rightVoltage = compartment < COMPARTMENTS - 1
          ? voltage[index + 1]
          : currentVoltage;
        const axialCurrent = AXIAL_COUPLING * (leftVoltage - 2 * currentVoltage + rightVoltage);
        let synapticCurrent = 0;
        if (compartment === 0) {
          for (let connection = 0; connection < connections.length; connection += 1) {
            if (connections[connection].target !== neuron) continue;
            synapticCurrent += synapticConductances[connection]
              * (currentVoltage - connections[connection].reversalPotential);
          }
        }
        const stimulus = neuron === 0 && compartment === 0
          && time >= STIMULUS_START && time < STIMULUS_END
          ? inputCurrent
          : 0;

        nextVoltage[index] = currentVoltage + (DT / CAPACITANCE)
          * (stimulus - sodiumCurrent - potassiumCurrent - leakCurrent - synapticCurrent + axialCurrent);
        // Rush–Larsen exponential update keeps gates unconditionally in [0, 1]
        m[index] = rushLarsenStep(m[index], rates.m.alpha, rates.m.beta, DT);
        h[index] = rushLarsenStep(h[index], rates.h.alpha, rates.h.beta, DT);
        n[index] = rushLarsenStep(n[index], rates.n.alpha, rates.n.beta, DT);
      }
    }

    for (let connection = 0; connection < connections.length; connection += 1) {
      const { source } = connections[connection];
      const terminal = source * COMPARTMENTS + COMPARTMENTS - 1;
      if (voltage[terminal] <= 0 && nextVoltage[terminal] > 0) {
        pendingEvents.push({ connection, triggerStep: step + 1 + delaySteps[connection] });
      }
      synapticConductances[connection] *= synapticDecay[connection];
    }

    voltage.set(nextVoltage);
  }

  return {
    dt: DT,
    duration: DURATION,
    compartments: COMPARTMENTS,
    axialCoupling: AXIAL_COUPLING,
    connections,
    samples,
  };
}

export function simulateAxon(inputCurrent: number): CableResult {
  const result = simulateCableNetwork(inputCurrent, 1, []);
  return {
    dt: result.dt,
    duration: result.duration,
    compartments: result.compartments,
    axialCoupling: result.axialCoupling,
    samples: result.samples.map((sample) => ({
      time: sample.time,
      voltages: sample.voltages[0],
    })),
  };
}

export function simulateNeuronGroup(inputCurrent: number): NetworkResult {
  return simulateCableNetwork(inputCurrent, NETWORK_NEURONS, NETWORK_CONNECTIONS);
}
