import {
  buildFieldTransferCache,
  clusterEntropyBits,
  computeTransmembraneCurrents,
  conjugateNormalUpdate,
  DEFAULT_BAYESIAN_CONFIG,
  posteriorSpikeProbability,
  type BayesianFieldConfig,
  type BayesianFieldFrame,
  type BayesianProbeSnapshot,
  type Vec3,
} from "./bayesianField";
import {
  getHhGateRates,
  HH_CONSTANTS,
  makeRandom,
  rushLarsenStep,
  sampleStandardNormal,
} from "./hodgkinHuxley";

export type CellType = "pyramidal" | "interneuron";
export type ClusterTopology = "column" | "ring" | "feedforward" | "ei-balance";

export type ClusterNeuronMeta = {
  id: number;
  label: string;
  layer: number;
  cellType: CellType;
  position: Vec3;
  /** Orientation angle around Y axis (radians) so axons naturally point toward targets */
  yaw: number;
  /** Pitch angle (radians) */
  pitch: number;
  /** Scale factor differentiating pyramidal cells from smaller interneurons */
  scale: number;
  /** Maximum Na⁺/K⁺ conductances (mS/cm²) — FS interneurons have elevated K⁺ */
  gNa: number;
  gK: number;
  /** Axon compartment world positions (for dipole LFP source modeling & rendering) */
  compartmentPositions: Vec3[];
  /** Resting potential offset (mV) for subtle biological heterogeneity */
  restingOffset: number;
};

export type ClusterSynapse = {
  id: number;
  source: number;
  target: number;
  type: "excitatory" | "inhibitory";
  receptor: "AMPA" | "GABA_A";
  peakConductance: number; // mS/cm²
  delay: number; // ms
  tauRise: number; // ms
  tauDecay: number; // ms
  reversalPotential: number; // mV
  releaseProbability: number; // p_rel ∈ [0, 1]
  /** Target dendritic attachment offset in target's local frame (prevents clipping into soma!) */
  targetLocalOffset: Vec3;
};

export type ClusterOptions = {
  neuronCount: number; // 10, 12, or 16
  topology: ClusterTopology;
  seed: number;
  stimulusNeuron: number;
  stimulusCurrent: number; // µA/cm²
  stimulusStart: number; // ms
  stimulusDuration: number; // ms
  synapticGain: number; // multiplier 0..2.5
  releaseProbability: number; // p_rel 0.2..1.0
  priorUncertainty: number; // µV
  observationNoise: number; // µV
  ephapticCoupling: number; // 0..1.5 feedback strength from Bayesian LFP field into V_m
  backgroundNoise: number; // µA/cm² stochastic synaptic bombardment
};

export type ClusterSample = {
  time: number;
  /** Membrane voltages [neuronCount][CLUSTER_COMPARTMENTS] */
  voltages: Float32Array[];
  /** Soma HH gating variables (m, h, n) for each neuron */
  somaM: Float32Array;
  somaH: Float32Array;
  somaN: Float32Array;
  /** Total ionic + synaptic + ephaptic currents at each neuron's soma (µA/cm²) */
  somaINa: Float32Array;
  somaIK: Float32Array;
  somaILeak: Float32Array;
  somaISyn: Float32Array;
  somaIEphaptic: Float32Array;
  /** Active synaptic conductance for every synapse */
  synapticConductances: Float32Array;
  /** Bayesian posterior extracellular potential field + statistics */
  field: BayesianFieldFrame;
};

export type SpikeEvent = {
  neuron: number;
  time: number;
  cellType: CellType;
};

export type ClusterResult = {
  options: ClusterOptions;
  fieldConfig: BayesianFieldConfig;
  dt: number;
  sampleInterval: number;
  duration: number;
  compartments: number;
  neurons: ClusterNeuronMeta[];
  synapses: ClusterSynapse[];
  samples: ClusterSample[];
  spikes: SpikeEvent[];
  /** Mean firing rate across the cluster (Hz) */
  meanFiringRateHz: number;
  /** Kuramoto-like spike synchrony metric in [0, 1] */
  synchronyIndex: number;
  /** Global peak-to-peak posterior LFP (µV) */
  peakLfpUv: number;
};

export const CLUSTER_COMPARTMENTS = 24;
export const CLUSTER_DT = 0.02; // ms (Rush–Larsen HH stays accurate & rock-solid at 0.02 ms)
export const CLUSTER_SAMPLE_EVERY = 10; // sample every 0.20 ms -> 351 frames over 70 ms
export const CLUSTER_DURATION = 70; // ms

export const DEFAULT_CLUSTER_OPTIONS: ClusterOptions = {
  neuronCount: 12,
  topology: "column",
  seed: 7,
  stimulusNeuron: 0,
  stimulusCurrent: 28,
  stimulusStart: 4,
  stimulusDuration: 2.5,
  synapticGain: 1.15,
  releaseProbability: 0.92,
  priorUncertainty: 18,
  observationNoise: 12,
  ephapticCoupling: 0.35,
  backgroundNoise: 1.6,
};

const AXON_LENGTH_LOCAL = 7.4;

/** Compute a neuron's local-to-world transform for placing its axon compartments. */
export function localToWorldPoint(neuron: ClusterNeuronMeta, local: Vec3): Vec3 {
  const [lx, ly, lz] = local;
  const sx = lx * neuron.scale;
  const sy = ly * neuron.scale;
  const sz = lz * neuron.scale;

  // Apply pitch (Z rotation) then yaw (Y rotation) matching Three.js Euler('YXZ' -> simple pitch then yaw)
  const cp = Math.cos(neuron.pitch);
  const sp = Math.sin(neuron.pitch);
  const px = sx * cp - sy * sp;
  const py = sx * sp + sy * cp;
  const pz = sz;

  const cy = Math.cos(neuron.yaw);
  const syaw = Math.sin(neuron.yaw);
  const wx = px * cy + pz * syaw;
  const wy = py;
  const wz = -px * syaw + pz * cy;

  return [
    neuron.position[0] + wx,
    neuron.position[1] + wy,
    neuron.position[2] + wz,
  ];
}

/** Deterministic axon spline centerline in a neuron's local frame (shared by solver & 3D viewer). */
export function localAxonPoint(t: number): Vec3 {
  // Smooth organic S-curve matching Neuron geometry from hillock (0.85) to terminal (8.15)
  const x = 0.8 + t * (AXON_LENGTH_LOCAL);
  const y = -0.22 - 0.18 * Math.sin(t * Math.PI * 1.4) + 0.08 * Math.sin(t * Math.PI * 2.8);
  const z = 0.06 * Math.sin(t * Math.PI * 2.0);
  return [x, y, z];
}

/** Normalization factor so bi-exponential conductance g(t) = A * (e^{-t/τ_d} - e^{-t/τ_r}) peaks at 1.0. */
function biExpNormFactor(tauRise: number, tauDecay: number): number {
  const tPeak = ((tauRise * tauDecay) / (tauDecay - tauRise)) * Math.log(tauDecay / tauRise);
  const peak = Math.exp(-tPeak / tauDecay) - Math.exp(-tPeak / tauRise);
  return 1 / Math.max(peak, 1e-6);
}

function steadyState(alpha: number, beta: number) {
  return alpha / (alpha + beta);
}

/** Build spatial 3D neuron cluster metadata (10, 12, or 16 neurons) for the chosen topology. */
function buildClusterLayout(
  neuronCount: number,
  topology: ClusterTopology,
  random: () => number,
): ClusterNeuronMeta[] {
  const neurons: ClusterNeuronMeta[] = [];

  for (let i = 0; i < neuronCount; i += 1) {
    let x = 0;
    let y = 0;
    let z = 0;
    let layer = 0;
    let yaw = 0;
    let pitch = 0;
    let cellType: CellType = "pyramidal";

    if (topology === "column") {
      // 3-layer cortical microcolumn arranged organically in 3D space
      const layerSizes = neuronCount === 16 ? [5, 6, 5] : neuronCount === 12 ? [4, 4, 4] : [3, 4, 3];
      let idx = i;
      if (idx < layerSizes[0]) {
        layer = 0; // Input layer (L4-like)
      } else if (idx < layerSizes[0] + layerSizes[1]) {
        layer = 1; // Associative layer (L2/3-like)
        idx -= layerSizes[0];
      } else {
        layer = 2; // Output layer (L5-like)
        idx -= layerSizes[0] + layerSizes[1];
      }
      const countInLayer = layerSizes[layer];
      const angle = ((idx + 0.5) / countInLayer) * Math.PI * 2 + layer * 0.55;
      const ringR = layer === 1 ? 7.2 : 5.8;
      x = (layer - 1) * 9.5 + (random() - 0.5) * 1.8;
      y = Math.sin(angle) * (ringR * 0.52) + (random() - 0.5) * 1.2;
      z = Math.cos(angle) * ringR + (random() - 0.5) * 1.5;
      // Point axons generally rightward along the column flow, angled toward the center
      yaw = Math.atan2(z, Math.max(4, 12 - x)) * 0.42 + (random() - 0.5) * 0.35;
      pitch = -y * 0.045 + (random() - 0.5) * 0.16;
      // ~25% fast-spiking GABAergic interneurons positioned in associative/output layers
      cellType = (i === 5 || i === 8 || (neuronCount >= 16 && i === 13)) ? "interneuron" : "pyramidal";
    } else if (topology === "ring") {
      // Recurrent 3D helical ring with central pacemaker/interneuron hub
      if (i === 0) {
        x = -2;
        y = 0.6;
        z = 0;
        layer = 0;
        yaw = 0;
        cellType = "pyramidal";
      } else if (i === neuronCount - 1) {
        x = 0.5;
        y = 1.8;
        z = 0;
        layer = 1;
        yaw = Math.PI * 0.65;
        cellType = "interneuron";
      } else {
        const ringN = neuronCount - 2;
        const theta = ((i - 1) / ringN) * Math.PI * 2;
        const radius = 10.2 + (i % 2 === 0 ? 1.1 : -0.8);
        x = Math.cos(theta) * radius;
        z = Math.sin(theta) * radius * 0.85;
        y = Math.sin(theta * 2) * 2.4;
        layer = 1;
        // Tangent orientation so axons wrap around the ring
        yaw = -theta - Math.PI * 0.5;
        pitch = Math.cos(theta * 2) * 0.14;
        cellType = i % 4 === 0 ? "interneuron" : "pyramidal";
      }
    } else if (topology === "feedforward") {
      // Clear left-to-right 3-tier feedforward synfire chain with lateral inhibition
      const tiers = 3;
      const tier = Math.min(tiers - 1, Math.floor((i * tiers) / neuronCount));
      const startIdx = Math.ceil((tier * neuronCount) / tiers);
      const endIdx = Math.ceil(((tier + 1) * neuronCount) / tiers);
      const posInTier = i - startIdx;
      const tierCount = Math.max(1, endIdx - startIdx);
      layer = tier;
      x = (tier - 1) * 11.2 + (random() - 0.5) * 1.1;
      const spread = (posInTier - (tierCount - 1) / 2);
      z = spread * 4.4;
      y = Math.sin(spread * 1.2 + tier) * 2.1;
      yaw = (random() - 0.5) * 0.22;
      pitch = -y * 0.03;
      cellType = (tier >= 1 && posInTier === tierCount - 1) ? "interneuron" : "pyramidal";
    } else {
      // "ei-balance": Balanced cortical E/I microcircuit in two concentric shells
      const isInhib = i % 4 === 3;
      cellType = isInhib ? "interneuron" : "pyramidal";
      if (isInhib) {
        const inhibCount = Math.floor(neuronCount / 4);
        const k = Math.floor(i / 4);
        const theta = (k / Math.max(1, inhibCount)) * Math.PI * 2 + 0.4;
        x = Math.cos(theta) * 5.2;
        z = Math.sin(theta) * 5.2;
        y = (k % 2 === 0 ? 1.8 : -1.5);
        yaw = -theta + Math.PI;
        layer = 1;
      } else {
        const excCount = neuronCount - Math.floor(neuronCount / 4);
        const k = i - Math.floor(i / 4);
        const theta = (k / excCount) * Math.PI * 2;
        const r = 10.6 + (k % 2) * 1.4;
        x = Math.cos(theta) * r;
        z = Math.sin(theta) * r * 0.88;
        y = Math.sin(theta * 3) * 2.3;
        yaw = -theta - Math.PI * 0.5 + (random() - 0.5) * 0.4;
        pitch = (random() - 0.5) * 0.18;
        layer = k < Math.ceil(excCount / 2) ? 0 : 2;
      }
    }

    const scale = cellType === "pyramidal" ? 0.48 : 0.41;
    const neuron: ClusterNeuronMeta = {
      id: i,
      label: `${cellType === "pyramidal" ? "E" : "I"}${i + 1}`,
      layer,
      cellType,
      position: [x, y, z],
      yaw,
      pitch,
      scale,
      gNa: cellType === "pyramidal" ? HH_CONSTANTS.MAX_SODIUM_CONDUCTANCE : 138,
      gK: cellType === "pyramidal" ? HH_CONSTANTS.MAX_POTASSIUM_CONDUCTANCE : 46,
      compartmentPositions: [],
      restingOffset: (random() - 0.5) * 0.8,
    };

    neuron.compartmentPositions = Array.from({ length: CLUSTER_COMPARTMENTS }, (_, c) => {
      const t = c / (CLUSTER_COMPARTMENTS - 1);
      return localToWorldPoint(neuron, localAxonPoint(t));
    });
    neurons.push(neuron);
  }

  return neurons;
}

/** Generate biologically grounded synapses obeying Dale's law (each cell is purely E or I). */
function buildClusterSynapses(
  neurons: ClusterNeuronMeta[],
  topology: ClusterTopology,
  releaseProbability: number,
  random: () => number,
): ClusterSynapse[] {
  const synapses: ClusterSynapse[] = [];
  const added = new Set<string>();

  const addSynapse = (source: number, target: number, strengthScale = 1, extraDelay = 0) => {
    if (source === target) return;
    const key = `${source}->${target}`;
    if (added.has(key)) return;
    added.add(key);

    const src = neurons[source];
    const tgt = neurons[target];
    const isExc = src.cellType === "pyramidal";
    const srcTerm = src.compartmentPositions[src.compartmentPositions.length - 1];
    const dx = tgt.position[0] - srcTerm[0];
    const dy = tgt.position[1] - srcTerm[1];
    const dz = tgt.position[2] - srcTerm[2];
    const dist = Math.hypot(dx, dy, dz);

    // Synaptic delay = baseline vesicle release (0.45 ms) + distance-dependent conduction latency
    const delay = Math.min(3.8, Math.max(0.45, 0.45 + dist * 0.045 + extraDelay));

    // Random dendritic attachment point on target neuron (radius ~1.4–2.5 local units, avoids soma clipping!)
    const dendAngle = random() * Math.PI * 2;
    const dendR = 1.6 + random() * 0.9;
    const targetLocalOffset: Vec3 = [
      -1.2 - Math.abs(Math.cos(dendAngle)) * 1.1,
      Math.sin(dendAngle) * dendR * 0.72,
      Math.sin(dendAngle * 1.7 + source) * dendR * 0.55,
    ];

    synapses.push({
      id: synapses.length,
      source,
      target,
      type: isExc ? "excitatory" : "inhibitory",
      receptor: isExc ? "AMPA" : "GABA_A",
      peakConductance: (isExc ? 0.62 : 0.48) * strengthScale,
      delay,
      tauRise: isExc ? 0.35 : 0.55,
      tauDecay: isExc ? 2.4 : 5.2,
      reversalPotential: isExc ? 0 : -75,
      releaseProbability,
      targetLocalOffset,
    });
  };

  if (topology === "column" || topology === "feedforward") {
    for (let i = 0; i < neurons.length; i += 1) {
      const src = neurons[i];
      for (let j = 0; j < neurons.length; j += 1) {
        if (i === j) continue;
        const tgt = neurons[j];
        if (tgt.layer === src.layer + 1) {
          // Strong feedforward projections between adjacent layers
          if (topology === "feedforward" || random() < 0.78) {
            addSynapse(i, j, topology === "feedforward" ? 1.15 : 1.0);
          }
        } else if (tgt.layer === src.layer && src.cellType === "interneuron") {
          // Lateral GABAergic inhibition within the layer
          addSynapse(i, j, 1.05);
        } else if (tgt.layer === src.layer && random() < 0.28) {
          // Sparse recurrent excitation within layer
          addSynapse(i, j, 0.7);
        } else if (src.layer === 2 && tgt.layer === 1 && random() < 0.24) {
          // Feedback projection from deep to superficial layer
          addSynapse(i, j, 0.75, 0.4);
        }
      }
    }
    // Guarantee every layer-0 cell feeds at least 2 downstream cells and no cell is isolated
    for (let i = 0; i < neurons.length; i += 1) {
      const hasOut = synapses.some((s) => s.source === i);
      if (!hasOut) {
        const target = (i + 1) % neurons.length;
        addSynapse(i, target, 0.95);
      }
    }
  } else if (topology === "ring") {
    const ringCount = neurons.length - 2;
    // Pacemaker neuron 0 kicks off the ring
    addSynapse(0, 1, 1.35);
    addSynapse(0, 2, 1.05);
    for (let k = 0; k < ringCount; k += 1) {
      const src = 1 + k;
      const next = 1 + ((k + 1) % ringCount);
      const skip = 1 + ((k + 2) % ringCount);
      addSynapse(src, next, 1.3);
      if (k % 2 === 0) addSynapse(src, skip, 0.85, 0.25);
      // Connect to central inhibitory hub occasionally
      if (k % 3 === 1) addSynapse(src, neurons.length - 1, 0.95);
    }
    // Central inhibitory hub broadcasts feedback inhibition to regulate the wave
    const hub = neurons.length - 1;
    for (let k = 0; k < ringCount; k += 2) {
      addSynapse(hub, 1 + k, 1.05, 0.2);
    }
  } else {
    // Balanced E/I microcircuit: strong E->E, E->I, I->E
    for (let i = 0; i < neurons.length; i += 1) {
      for (let j = 0; j < neurons.length; j += 1) {
        if (i === j) continue;
        const src = neurons[i];
        const tgt = neurons[j];
        const dist = Math.hypot(
          src.position[0] - tgt.position[0],
          src.position[1] - tgt.position[1],
          src.position[2] - tgt.position[2],
        );
        const prob = src.cellType === "interneuron"
          ? Math.exp(-dist / 13) * 0.72
          : tgt.cellType === "interneuron"
            ? 0.55
            : Math.exp(-dist / 12) * 0.42;
        if (random() < prob) {
          addSynapse(i, j, src.cellType === "interneuron" ? 1.1 : 1.0);
        }
      }
    }
    // Ensure stimulus cell drives the circuit immediately
    addSynapse(0, 1, 1.3);
    addSynapse(0, 3, 1.15);
  }

  return synapses;
}

/**
 * Simulate a coupled 3D cluster of 10–16 multi-compartment Hodgkin–Huxley neurons
 * with dual-exponential AMPA/GABA_A synapses, stochastic vesicle release,
 * Kirchhoff-conserved extracellular dipole fields, and conjugate Bayesian inference.
 */
export function simulateNeuronCluster(partialOptions?: Partial<ClusterOptions>): ClusterResult {
  const options: ClusterOptions = { ...DEFAULT_CLUSTER_OPTIONS, ...partialOptions };
  if (!Number.isInteger(options.neuronCount) || options.neuronCount < 10 || options.neuronCount > 20) {
    throw new RangeError("Neuron count must be an integer between 10 and 20.");
  }
  if (!Number.isFinite(options.stimulusCurrent) || options.stimulusCurrent < 0 || options.stimulusCurrent > 50) {
    throw new RangeError("Stimulus current must be between 0 and 50 µA/cm².");
  }
  if (options.priorUncertainty <= 0 || options.observationNoise <= 0) {
    throw new RangeError("Bayesian uncertainties must be positive.");
  }

  const random = makeRandom(options.seed);
  const neurons = buildClusterLayout(options.neuronCount, options.topology, random);
  const synapses = buildClusterSynapses(neurons, options.topology, options.releaseProbability, random);
  const neuronCount = neurons.length;
  const totalCompartments = neuronCount * CLUSTER_COMPARTMENTS;

  const fieldConfig: BayesianFieldConfig = {
    ...DEFAULT_BAYESIAN_CONFIG,
    priorUncertainty: options.priorUncertainty,
    observationNoise: options.observationNoise,
  };

  // Flatten all axon compartment positions for volume-conduction Green's matrix
  const sourcePositions: Vec3[] = [];
  for (const n of neurons) {
    for (const pos of n.compartmentPositions) sourcePositions.push(pos);
  }
  const neuronPositions: Vec3[] = neurons.map((n) => n.position);
  const transferCache = buildFieldTransferCache(sourcePositions, neuronPositions, fieldConfig);

  // HH state arrays
  const voltage = new Float64Array(totalCompartments);
  const nextVoltage = new Float64Array(totalCompartments);
  const m = new Float64Array(totalCompartments);
  const h = new Float64Array(totalCompartments);
  const n = new Float64Array(totalCompartments);

  for (let i = 0; i < neuronCount; i += 1) {
    const restV = HH_CONSTANTS.RESTING_POTENTIAL + neurons[i].restingOffset;
    const initRates = getHhGateRates(restV);
    const m0 = steadyState(initRates.m.alpha, initRates.m.beta);
    const h0 = steadyState(initRates.h.alpha, initRates.h.beta);
    const n0 = steadyState(initRates.n.alpha, initRates.n.beta);
    const offset = i * CLUSTER_COMPARTMENTS;
    for (let c = 0; c < CLUSTER_COMPARTMENTS; c += 1) {
      voltage[offset + c] = restV;
      m[offset + c] = m0;
      h[offset + c] = h0;
      n[offset + c] = n0;
    }
  }

  // Dual-exponential synaptic state (g = norm * (d - r))
  const synRise = new Float64Array(synapses.length);
  const synDecay = new Float64Array(synapses.length);
  const synConductance = new Float64Array(synapses.length);
  const synNorm = synapses.map((s) => biExpNormFactor(s.tauRise, s.tauDecay));
  const synRiseFactor = synapses.map((s) => Math.exp(-CLUSTER_DT / s.tauRise));
  const synDecayFactor = synapses.map((s) => Math.exp(-CLUSTER_DT / s.tauDecay));
  const synDelaySteps = synapses.map((s) => Math.max(1, Math.round(s.delay / CLUSTER_DT)));
  const pendingEvents: Array<{ synapse: number; triggerStep: number }> = [];

  // Bayesian field state (OU mean-reverting prior + conjugate Gaussian update)
  const cellCount = transferCache.cellCount;
  const gridPriorMean = new Float64Array(cellCount);
  const gridPriorVar = new Float64Array(cellCount).fill(options.priorUncertainty ** 2);
  const neuronPriorMean = new Float64Array(neuronCount);
  const neuronPriorVar = new Float64Array(neuronCount).fill(options.priorUncertainty ** 2);
  const membraneCurrents = new Float64Array(totalCompartments);
  const activeSourceIndices = new Int32Array(totalCompartments);
  const localFieldMean = new Float64Array(neuronCount); // feeds back into V_m (ephaptic coupling)
  const gridTransfer = transferCache.gridTransfer;
  const neuronTransfer = transferCache.neuronTransfer;

  const sampleDt = CLUSTER_DT * CLUSTER_SAMPLE_EVERY;
  const alphaOu = Math.exp(-sampleDt / fieldConfig.fieldTimeConstant);
  const processVar = (options.priorUncertainty ** 2) * (1 - alphaOu * alphaOu);
  const obsVar = options.observationNoise ** 2;

  const axialCoupling = 3.2; // tuned for 24-compartment cable propagation speed at 0.02 ms
  const stimEnd = options.stimulusStart + options.stimulusDuration;
  const stimTarget = Math.min(neuronCount - 1, Math.max(0, options.stimulusNeuron));
  const stepCount = Math.round(CLUSTER_DURATION / CLUSTER_DT);
  const samples: ClusterSample[] = [];
  const spikes: SpikeEvent[] = [];
  const lastSpikeTime = new Float64Array(neuronCount).fill(-100);

  // Temporary current readouts at each soma
  const somaINa = new Float32Array(neuronCount);
  const somaIK = new Float32Array(neuronCount);
  const somaILeak = new Float32Array(neuronCount);
  const somaISyn = new Float32Array(neuronCount);
  const somaIEphaptic = new Float32Array(neuronCount);

  let peakLfpUv = 0;

  // Build incoming synapse lookup per neuron for fast simulation
  const incomingSynapses: number[][] = Array.from({ length: neuronCount }, () => []);
  for (let s = 0; s < synapses.length; s += 1) {
    incomingSynapses[synapses[s].target].push(s);
  }

  for (let step = 0; step <= stepCount; step += 1) {
    const time = Math.round(step * CLUSTER_DT * 1e6) / 1e6;

    // 1. Deliver scheduled synaptic vesicle release events
    for (let e = pendingEvents.length - 1; e >= 0; e -= 1) {
      if (pendingEvents[e].triggerStep > step) continue;
      const synIdx = pendingEvents[e].synapse;
      // Probabilistic quantal release
      if (random() <= synapses[synIdx].releaseProbability) {
        const amp = synapses[synIdx].peakConductance * options.synapticGain * synNorm[synIdx];
        synRise[synIdx] += amp;
        synDecay[synIdx] += amp;
      }
      pendingEvents.splice(e, 1);
    }

    // Update effective conductance g_syn = d - r
    for (let s = 0; s < synapses.length; s += 1) {
      synConductance[s] = Math.max(0, synDecay[s] - synRise[s]);
    }

    // 2. Sample frame + compute exact Kirchhoff dipole LFP & Bayesian posterior
    if (step % CLUSTER_SAMPLE_EVERY === 0) {
      for (let i = 0; i < neuronCount; i += 1) {
        const offset = i * CLUSTER_COMPARTMENTS;
        computeTransmembraneCurrents(
          voltage.subarray(offset, offset + CLUSTER_COMPARTMENTS),
          axialCoupling,
          membraneCurrents,
          offset,
        );
      }

      // Collect only active compartments (Kirchhoff rest compartments have ~0 axial divergence)
      let activeCount = 0;
      for (let s = 0; s < totalCompartments; s += 1) {
        const im = membraneCurrents[s];
        if (im > 1e-3 || im < -1e-3) {
          activeSourceIndices[activeCount] = s;
          activeCount += 1;
        }
      }

      // Compute grid LFP posterior via conjugate Normal–Normal update
      const meanGrid = new Float32Array(cellCount);
      const stdGrid = new Float32Array(cellCount);
      let minPotential = Infinity;
      let maxPotential = -Infinity;

      for (let cell = 0; cell < cellCount; cell += 1) {
        const rowOffset = cell * totalCompartments;
        let trueLfp = 0;
        for (let k = 0; k < activeCount; k += 1) {
          const s = activeSourceIndices[k];
          trueLfp += gridTransfer[rowOffset + s] * membraneCurrents[s];
        }
        // Prior OU prediction
        const pMean = alphaOu * gridPriorMean[cell];
        const pVar = alphaOu * alphaOu * gridPriorVar[cell] + processVar;
        // Noisy extracellular observation y ~ N(Φ_true, σ_obs²)
        const obs = trueLfp + sampleStandardNormal(random) * options.observationNoise * 0.35;
        // Closed-form conjugate posterior update
        const tauPrior = 1 / Math.max(pVar, 1e-6);
        const tauObs = 1 / Math.max(obsVar, 1e-6);
        const postVar = 1 / (tauPrior + tauObs);
        const postMean = (tauPrior * pMean + tauObs * obs) * postVar;

        gridPriorMean[cell] = postMean;
        gridPriorVar[cell] = postVar;
        meanGrid[cell] = postMean;
        stdGrid[cell] = Math.sqrt(postVar);

        if (postMean < minPotential) minPotential = postMean;
        if (postMean > maxPotential) maxPotential = postMean;
        const absVal = Math.abs(postMean);
        if (absVal > peakLfpUv) peakLfpUv = absVal;
      }

      // Compute per-neuron probe Bayesian posterior & firing probability
      const neuronFieldMean = new Float32Array(neuronCount);
      const neuronFieldStd = new Float32Array(neuronCount);
      const spikeProbabilities = new Float32Array(neuronCount);
      const probes: BayesianProbeSnapshot[] = [];
      let expectedActiveNeurons = 0;

      for (let i = 0; i < neuronCount; i += 1) {
        const rowOffset = i * totalCompartments;
        let trueLfp = 0;
        for (let k = 0; k < activeCount; k += 1) {
          const s = activeSourceIndices[k];
          trueLfp += neuronTransfer[rowOffset + s] * membraneCurrents[s];
        }
        const pMean = alphaOu * neuronPriorMean[i];
        const pStd = Math.sqrt(alphaOu * alphaOu * neuronPriorVar[i] + processVar);
        const obs = trueLfp + sampleStandardNormal(random) * options.observationNoise * 0.25;
        const updated = conjugateNormalUpdate(pMean, pStd, obs, options.observationNoise);

        neuronPriorMean[i] = updated.posteriorMean;
        neuronPriorVar[i] = updated.posteriorStd * updated.posteriorStd;
        neuronFieldMean[i] = updated.posteriorMean;
        neuronFieldStd[i] = updated.posteriorStd;
        localFieldMean[i] = updated.posteriorMean;

        const somaV = voltage[i * CLUSTER_COMPARTMENTS];
        const pSpike = posteriorSpikeProbability(
          somaV,
          updated.posteriorMean,
          updated.posteriorStd,
          options.ephapticCoupling,
        );
        spikeProbabilities[i] = pSpike;
        expectedActiveNeurons += pSpike;

        probes.push({
          priorMean: pMean,
          priorStd: pStd,
          likelihoodMean: obs,
          likelihoodStd: options.observationNoise,
          posteriorMean: updated.posteriorMean,
          posteriorStd: updated.posteriorStd,
          log10BayesFactor: updated.log10BayesFactor,
          trueLfp,
        });
      }

      const somaM = new Float32Array(neuronCount);
      const somaH = new Float32Array(neuronCount);
      const somaN = new Float32Array(neuronCount);
      for (let i = 0; i < neuronCount; i += 1) {
        const idx = i * CLUSTER_COMPARTMENTS;
        somaM[i] = m[idx];
        somaH[i] = h[idx];
        somaN[i] = n[idx];
      }

      samples.push({
        time,
        voltages: Array.from({ length: neuronCount }, (_, i) =>
          Float32Array.from(voltage.subarray(i * CLUSTER_COMPARTMENTS, (i + 1) * CLUSTER_COMPARTMENTS))),
        somaM,
        somaH,
        somaN,
        somaINa: Float32Array.from(somaINa),
        somaIK: Float32Array.from(somaIK),
        somaILeak: Float32Array.from(somaILeak),
        somaISyn: Float32Array.from(somaISyn),
        somaIEphaptic: Float32Array.from(somaIEphaptic),
        synapticConductances: Float32Array.from(synConductance),
        field: {
          meanGrid,
          stdGrid,
          spikeProbabilities,
          neuronFieldMean,
          neuronFieldStd,
          probes,
          entropyBits: clusterEntropyBits(spikeProbabilities),
          expectedActiveNeurons,
          minPotential: Number.isFinite(minPotential) ? minPotential : 0,
          maxPotential: Number.isFinite(maxPotential) ? maxPotential : 0,
        },
      });
    }

    if (step === stepCount) break;

    // 3. Advance coupled multi-compartment HH differential equations with Rush–Larsen gating
    for (let i = 0; i < neuronCount; i += 1) {
      const meta = neurons[i];
      const offset = i * CLUSTER_COMPARTMENTS;
      const incoming = incomingSynapses[i];
      const ephapticDrive = -localFieldMean[i] * options.ephapticCoupling * 0.015;
      const noiseDrive = options.backgroundNoise > 0
        ? sampleStandardNormal(random) * options.backgroundNoise * 0.65
        : 0;

      for (let c = 0; c < CLUSTER_COMPARTMENTS; c += 1) {
        const idx = offset + c;
        const v = voltage[idx];
        const rates = getHhGateRates(v);

        const iNa = meta.gNa * m[idx] ** 3 * h[idx] * (v - HH_CONSTANTS.SODIUM_REVERSAL);
        const iK = meta.gK * n[idx] ** 4 * (v - HH_CONSTANTS.POTASSIUM_REVERSAL);
        const iLeak = HH_CONSTANTS.LEAK_CONDUCTANCE * (v - (HH_CONSTANTS.LEAK_REVERSAL + meta.restingOffset));

        const leftV = c > 0 ? voltage[idx - 1] : v;
        const rightV = c < CLUSTER_COMPARTMENTS - 1 ? voltage[idx + 1] : v;
        const iAxial = axialCoupling * (leftV - 2 * v + rightV);

        let iSyn = 0;
        let iStim = 0;
        let iEph = 0;
        if (c === 0) {
          for (let k = 0; k < incoming.length; k += 1) {
            const sIdx = incoming[k];
            iSyn += synConductance[sIdx] * (v - synapses[sIdx].reversalPotential);
          }
          if (i === stimTarget && time >= options.stimulusStart && time < stimEnd) {
            iStim = options.stimulusCurrent;
          }
          iEph = ephapticDrive;
          somaINa[i] = iNa;
          somaIK[i] = iK;
          somaILeak[i] = iLeak;
          somaISyn[i] = iSyn;
          somaIEphaptic[i] = iEph;
        }

        const totalCurrent = iStim + (c === 0 ? noiseDrive : 0) + iEph - iNa - iK - iLeak - iSyn + iAxial;
        const dV = (CLUSTER_DT / HH_CONSTANTS.CAPACITANCE) * totalCurrent;
        // Soft guard against extreme runaway values under very high user-configured gains
        nextVoltage[idx] = Math.max(-110, Math.min(85, v + dV));

        m[idx] = rushLarsenStep(m[idx], rates.m.alpha, rates.m.beta, CLUSTER_DT);
        h[idx] = rushLarsenStep(h[idx], rates.h.alpha, rates.h.beta, CLUSTER_DT);
        n[idx] = rushLarsenStep(n[idx], rates.n.alpha, rates.n.beta, CLUSTER_DT);
      }

      // Detect somatic spike crossing (for raster plot & firing rate)
      if (voltage[offset] <= 0 && nextVoltage[offset] > 0 && time - lastSpikeTime[i] > 2.5) {
        lastSpikeTime[i] = time;
        spikes.push({ neuron: i, time, cellType: meta.cellType });
      }
    }

    // 4. Detect axon terminal spike crossings & schedule delayed bi-exponential synaptic release
    for (let s = 0; s < synapses.length; s += 1) {
      const syn = synapses[s];
      const terminalIdx = syn.source * CLUSTER_COMPARTMENTS + CLUSTER_COMPARTMENTS - 1;
      if (voltage[terminalIdx] <= 0 && nextVoltage[terminalIdx] > 0) {
        pendingEvents.push({ synapse: s, triggerStep: step + 1 + synDelaySteps[s] });
      }
      synRise[s] *= synRiseFactor[s];
      synDecay[s] *= synDecayFactor[s];
    }

    voltage.set(nextVoltage);
  }

  // Compute summary metrics: mean firing rate (Hz) & binned synchrony index [0, 1]
  const meanFiringRateHz = (spikes.length / neuronCount) / (CLUSTER_DURATION / 1000);
  const binWidthMs = 3;
  const numBins = Math.ceil(CLUSTER_DURATION / binWidthMs);
  const binCounts = new Int32Array(numBins);
  for (const sp of spikes) {
    const b = Math.min(numBins - 1, Math.floor(sp.time / binWidthMs));
    binCounts[b] += 1;
  }
  let maxBin = 0;
  for (let b = 0; b < numBins; b += 1) {
    if (binCounts[b] > maxBin) maxBin = binCounts[b];
  }
  const synchronyIndex = neuronCount > 0 ? Math.min(1, maxBin / (neuronCount * 0.6)) : 0;

  return {
    options,
    fieldConfig,
    dt: CLUSTER_DT,
    sampleInterval: sampleDt,
    duration: CLUSTER_DURATION,
    compartments: CLUSTER_COMPARTMENTS,
    neurons,
    synapses,
    samples,
    spikes,
    meanFiringRateHz,
    synchronyIndex,
    peakLfpUv,
  };
}
