import {
  clusterEntropyBits,
  conjugateNormalUpdate,
  posteriorSpikeProbability,
  type BayesianProbeSnapshot,
} from "./bayesianField";
import {
  getHhGateRates,
  HH_CONSTANTS,
  makeRandom,
  rushLarsenStep,
  sampleStandardNormal,
} from "./hodgkinHuxley";
import {
  CLUSTER_COMPARTMENTS,
  localAxonPoint,
  localToWorldPoint,
  type CellType,
  type ClusterNeuronMeta,
} from "./neuronCluster";

export type LiveTopology = "slab" | "columns" | "ring" | "ei-balance";

export type LiveSimParams = {
  neuronCount: number; // 64, 128, 256, 512
  topology: LiveTopology;
  seed: number;
  backgroundDrive: number; // tonic thalamic drive (default ~4.8)
  synapticGain: number; // 0..2.5
  ephapticCoupling: number; // 0..1.5
  priorUncertainty: number; // µV
  observationNoise: number; // µV
  ttxBlock: number; // 0..1 (Na+ channel blocker)
  bicucullineBlock: number; // 0..1 (GABA_A blocker)
  stdpEnabled: boolean;
  stdpRate: number; // 0..2
  probeX: number; // -24..24
  probeZ: number; // -20..20
};

export const DEFAULT_LIVE_PARAMS: LiveSimParams = {
  neuronCount: 16,
  topology: "slab",
  seed: 42,
  backgroundDrive: 5.1,
  synapticGain: 1.0,
  ephapticCoupling: 0.3,
  priorUncertainty: 18,
  observationNoise: 12,
  ttxBlock: 0,
  bicucullineBlock: 0,
  stdpEnabled: true,
  stdpRate: 1.0,
  probeX: 0,
  probeZ: 0,
};

export const LFP_GRID_SIZE = 32;
export const LFP_HALF_EXTENT_X = 28;
export const LFP_HALF_EXTENT_Z = 22;
export const LFP_SLICE_Y = -2.2;
export const PSD_BINS = 48; // 0..120 Hz (2.5 Hz per bin)
const LFP_BUFFER_LEN = 256; // 256 samples * 2 ms = 512 ms window

export type LiveTopologySnapshot = {
  neurons: ClusterNeuronMeta[];
  /** Edge lists for GPU LineSegments rendering (capped/subsampled cleanly for visual clarity) */
  edgeSource: Int32Array;
  edgeTarget: Int32Array;
  edgeIsInhib: Uint8Array;
  synapseCount: number;
  renderEdgeCount: number;
  halfExtentX: number;
  halfExtentZ: number;
};

export type LiveOptoState = {
  active: boolean;
  type: "chr2" | "nphr";
  x: number;
  z: number;
  radius: number;
  remainingMs: number;
};

export type LiveFrameSnapshot = {
  timeMs: number;
  stepCount: number;
  neuronCount: number;
  heroNeuron: number;
  voltages: Float32Array;
  adaptation: Float32Array;
  firedFlags: Uint8Array;
  heroAxonVoltages: Float32Array;
  heroM: number;
  heroH: number;
  heroN: number;
  heroINa: number;
  heroIK: number;
  heroISyn: number;
  lfpMeanGrid: Float32Array;
  lfpStdGrid: Float32Array;
  minLfp: number;
  maxLfp: number;
  probe: BayesianProbeSnapshot;
  entropyBits: number;
  expectedActive: number;
  meanFiringRateHz: number;
  synchronyIndex: number;
  meanWeightRatio: number;
  activeSpikeCount: number;
  /** Newly emitted spikes since previous snapshot: interleaved [neuronId, timeMs, ...] */
  recentSpikes: Float32Array;
  /** Normalized strength of each rendered visual edge [0..1] */
  renderEdgeActivity: Float32Array;
  /** Power spectral density bins (0..120 Hz) */
  psdBins: Float32Array;
  bandPowers: { theta: number; beta: number; gamma: number };
  opto: LiveOptoState;
  incomingHero: Array<{ source: number; isInhib: boolean; weight: number }>;
  outgoingHero: Array<{ target: number; isInhib: boolean; weight: number }>;
};

const MAX_RENDER_EDGES = 1200;
const SUBSTEPS_PER_MS = 4; // dt = 0.25 ms for crisp rock-solid Izhikevich + conductance integration
const DT = 1 / SUBSTEPS_PER_MS;

function buildLiveLayout(
  count: number,
  topology: LiveTopology,
  random: () => number,
): ClusterNeuronMeta[] {
  const neurons: ClusterNeuronMeta[] = [];

  for (let i = 0; i < count; i += 1) {
    let x = 0;
    let y = 0;
    let z = 0;
    let layer = 0;
    let yaw = 0;
    let pitch = 0;
    // ~22% fast-spiking GABAergic interneurons (Dale's law); small sets keep a crisp E/I mix
    const isInhib = count <= 1
      ? false
      : count === 2
        ? i === 1
        : count === 4
          ? i === 3
          : (i % 5 === 4);
    const cellType: CellType = isInhib ? "interneuron" : "pyramidal";

    if (count === 1) {
      x = -2.2;
      y = 0;
      z = 0;
      yaw = 0;
      pitch = 0;
      layer = 0;
    } else if (count === 2) {
      x = i === 0 ? -9.5 : 5.5;
      y = 0;
      z = 0;
      yaw = i === 0 ? 0 : Math.PI * 0.15;
      pitch = 0;
      layer = i;
    } else if (count <= 4) {
      const theta = (i / count) * Math.PI * 2 + 0.4;
      x = Math.cos(theta) * 10;
      z = Math.sin(theta) * 8;
      y = (i % 2 === 0 ? 1.5 : -1.5);
      yaw = -theta - Math.PI * 0.45;
      pitch = 0;
      layer = i % 2;
    } else if (count <= 8) {
      const theta = (i / count) * Math.PI * 2;
      x = Math.cos(theta) * 12.5;
      z = Math.sin(theta) * 10;
      y = Math.sin(theta * 2) * 2.4;
      yaw = -theta - Math.PI * 0.5;
      pitch = 0;
      layer = i % 3;
    } else if (topology === "slab") {
      // Multi-layer 3D cortical tissue block: L2/3 (top), L4 (middle), L5/6 (bottom)
      const frac = i / count;
      layer = frac < 0.36 ? 0 : frac < 0.68 ? 1 : 2;
      const spreadX = count <= 16 ? 30 : count <= 32 ? 36 : 42;
      const spreadZ = count <= 16 ? 22 : count <= 32 ? 27 : 32;
      x = (random() - 0.5) * spreadX;
      z = (random() - 0.5) * spreadZ;
      const baseLayerY = layer === 0 ? 4.8 : layer === 1 ? 0.6 : -3.4;
      y = baseLayerY + (random() - 0.5) * 2.1;
      yaw = (random() - 0.5) * Math.PI * 1.4;
      pitch = layer === 0 ? -0.18 + (random() - 0.5) * 0.25 : 0.08 + (random() - 0.5) * 0.28;
    } else if (topology === "columns") {
      // Two distinct competing cortical columns linked by long-range excitatory bridges
      const col = i < count / 2 ? -1 : 1;
      const localIdx = col < 0 ? i : i - Math.floor(count / 2);
      const colSize = Math.ceil(count / 2);
      layer = Math.min(2, Math.floor((localIdx / colSize) * 3));
      const r = Math.sqrt(random()) * 11.5;
      const theta = random() * Math.PI * 2;
      x = col * 14.5 + Math.cos(theta) * r;
      z = Math.sin(theta) * r * 1.15;
      y = (1 - layer) * 3.8 + (random() - 0.5) * 1.8;
      yaw = col < 0 ? (random() - 0.5) * 0.9 : Math.PI + (random() - 0.5) * 0.9;
      pitch = (random() - 0.5) * 0.28;
    } else if (topology === "ring") {
      // Thick 3D cortical torus supporting self-sustaining traveling waves!
      const theta = (i / count) * Math.PI * 2 + (random() - 0.5) * 0.08;
      const tubeR = 19.5 + (random() - 0.5) * 5.8;
      x = Math.cos(theta) * tubeR;
      z = Math.sin(theta) * tubeR * 0.78;
      y = (random() - 0.5) * 5.6 + Math.sin(theta * 2) * 1.6;
      layer = i % 3;
      yaw = -theta - Math.PI * 0.5 + (random() - 0.5) * 0.35;
      pitch = (random() - 0.5) * 0.22;
    } else {
      // E/I balanced spherical cortical shell
      const phi = Math.acos(1 - 2 * ((i + 0.5) / count));
      const theta = Math.PI * (1 + Math.sqrt(5)) * i;
      const radius = isInhib ? 11 + random() * 4.5 : 15.5 + random() * 6.5;
      x = radius * Math.sin(phi) * Math.cos(theta) * 1.15;
      y = radius * Math.cos(phi) * 0.42;
      z = radius * Math.sin(phi) * Math.sin(theta) * 0.95;
      layer = isInhib ? 1 : y > 0 ? 0 : 2;
      yaw = -theta + Math.PI * 0.5 + (random() - 0.5) * 0.5;
      pitch = (random() - 0.5) * 0.3;
    }

    const scale = count <= 4 ? 0.72 : count <= 16 ? 0.58 : count <= 32 ? 0.5 : isInhib ? 0.38 : 0.44;
    const neuron: ClusterNeuronMeta = {
      id: i,
      label: `${isInhib ? "I" : "E"}${i + 1}`,
      layer,
      cellType,
      position: [x, y, z],
      yaw,
      pitch,
      scale,
      gNa: isInhib ? 138 : HH_CONSTANTS.MAX_SODIUM_CONDUCTANCE,
      gK: isInhib ? 46 : HH_CONSTANTS.MAX_POTASSIUM_CONDUCTANCE,
      compartmentPositions: [],
      restingOffset: (random() - 0.5) * 0.8,
    };
    neuron.compartmentPositions = Array.from({ length: 4 }, (_, k) =>
      localToWorldPoint(neuron, localAxonPoint(k / 3)),
    );
    neurons.push(neuron);
  }

  return neurons;
}

/** High-performance real-time biophysical cortical slab simulator. */
export class LiveClusterEngine {
  params: LiveSimParams;
  neurons: ClusterNeuronMeta[] = [];
  neuronCount = 0;

  // Izhikevich parameters & state
  private paramA!: Float32Array;
  private paramB!: Float32Array;
  private paramC!: Float32Array;
  private paramD!: Float32Array;
  private isInhib!: Uint8Array;
  private posX!: Float32Array;
  private posY!: Float32Array;
  private posZ!: Float32Array;
  private v!: Float32Array;
  private vDisplay!: Float32Array;
  private u!: Float32Array;
  private gExc!: Float32Array;
  private gInh!: Float32Array;
  private lastSpikeMs!: Float32Array;
  private firedFlags!: Uint8Array;
  private zapTimerMs!: Float32Array;
  private zapCurrent!: Float32Array;

  // Sparse CSR synaptic connectivity (with STDP plasticity!)
  private outStart!: Int32Array;
  private outEnd!: Int32Array;
  private synTarget!: Int32Array;
  private synSource!: Int32Array;
  private synWeight!: Float32Array;
  private synBaseWeight!: Float32Array;
  private synIsInhib!: Uint8Array;
  private inStart!: Int32Array;
  private inEnd!: Int32Array;
  private inEdgeIdx!: Int32Array;
  synapseCount = 0;
  private baseWeightSum = 1;

  // Subsampled edge indices for super-fast 1-draw-call WebGL LineSegments
  private renderEdgeIdx!: Int32Array;
  renderEdgeCount = 0;
  private renderEdgeActivity!: Float32Array;
  private edgeFlash!: Float32Array;

  // Delayed spike queue (ring buffer of 20 ms slots -> exact integer ms delivery!)
  private delayRingSize = 12;
  private spikeQueue!: number[][];
  private queueSlot = 0;

  // Hero 24-compartment Hodgkin–Huxley cable (synchronized to focused neuron!)
  heroNeuron = 0;
  private heroV = new Float64Array(CLUSTER_COMPARTMENTS).fill(-65);
  private heroNextV = new Float64Array(CLUSTER_COMPARTMENTS);
  private heroM = new Float64Array(CLUSTER_COMPARTMENTS);
  private heroH = new Float64Array(CLUSTER_COMPARTMENTS);
  private heroN = new Float64Array(CLUSTER_COMPARTMENTS);
  private heroDisplayV = new Float32Array(CLUSTER_COMPARTMENTS).fill(-65);
  private heroLastINa = 0;
  private heroLastIK = 0;
  private heroLastISyn = 0;

  // Bayesian LFP field (32×32 grid + movable Neuropixels probe)
  private lfpPriorMean = new Float32Array(LFP_GRID_SIZE * LFP_GRID_SIZE);
  private lfpPriorVar = new Float32Array(LFP_GRID_SIZE * LFP_GRID_SIZE);
  private lfpMeanGrid = new Float32Array(LFP_GRID_SIZE * LFP_GRID_SIZE);
  private lfpStdGrid = new Float32Array(LFP_GRID_SIZE * LFP_GRID_SIZE);
  private probePriorMean = 0;
  private probePriorVar = 18 * 18;
  private probeSnapshot: BayesianProbeSnapshot = {
    priorMean: 0,
    priorStd: 18,
    likelihoodMean: 0,
    likelihoodStd: 12,
    posteriorMean: 0,
    posteriorStd: 10,
    log10BayesFactor: 0,
    trueLfp: 0,
  };

  // Rolling LFP buffer for real-time Hann-windowed DFT (brainwave PSD!)
  private lfpRing = new Float32Array(LFP_BUFFER_LEN);
  private lfpRingIdx = 0;
  private psdBins = new Float32Array(PSD_BINS);
  private bandPowers = { theta: 0, beta: 0, gamma: 0 };
  private hannWindow = new Float32Array(LFP_BUFFER_LEN);

  // Live metrics & spike buffers
  timeMs = 0;
  stepCount = 0;
  private random: () => number;
  private pendingSpikes: number[] = [];
  private recentRateCounts = new Int32Array(50); // 50 × 10 ms = 500 ms rolling rate window
  private rateSlot = 0;
  private lastBinSpikes = 0;
  private entropyBits = 0;
  private expectedActive = 0;
  private minLfp = 0;
  private maxLfp = 0;
  private spikeProbs!: Float32Array;

  // Live optogenetics laser state
  opto: LiveOptoState = {
    active: false,
    type: "chr2",
    x: 0,
    z: 0,
    radius: 11,
    remainingMs: 0,
  };

  constructor(initialParams?: Partial<LiveSimParams>) {
    this.params = { ...DEFAULT_LIVE_PARAMS, ...initialParams };
    this.random = makeRandom(this.params.seed);
    for (let i = 0; i < LFP_BUFFER_LEN; i += 1) {
      this.hannWindow[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (LFP_BUFFER_LEN - 1)));
    }
    this.rebuild(this.params);
  }

  rebuild(nextParams: Partial<LiveSimParams>): LiveTopologySnapshot {
    this.params = { ...this.params, ...nextParams };
    const count = Math.max(1, Math.min(512, Math.round(this.params.neuronCount)));
    this.params.neuronCount = count;
    this.random = makeRandom(this.params.seed);
    this.neuronCount = count;
    this.neurons = buildLiveLayout(count, this.params.topology, this.random);
    if (this.heroNeuron >= count) this.heroNeuron = 0;

    this.paramA = new Float32Array(count);
    this.paramB = new Float32Array(count);
    this.paramC = new Float32Array(count);
    this.paramD = new Float32Array(count);
    this.isInhib = new Uint8Array(count);
    this.posX = new Float32Array(count);
    this.posY = new Float32Array(count);
    this.posZ = new Float32Array(count);
    this.v = new Float32Array(count);
    this.vDisplay = new Float32Array(count);
    this.u = new Float32Array(count);
    this.gExc = new Float32Array(count);
    this.gInh = new Float32Array(count);
    this.lastSpikeMs = new Float32Array(count).fill(-1000);
    this.firedFlags = new Uint8Array(count);
    this.zapTimerMs = new Float32Array(count);
    this.zapCurrent = new Float32Array(count);
    this.spikeProbs = new Float32Array(count);

    for (let i = 0; i < count; i += 1) {
      const m = this.neurons[i];
      const inhib = m.cellType === "interneuron";
      this.isInhib[i] = inhib ? 1 : 0;
      this.posX[i] = m.position[0];
      this.posY[i] = m.position[1];
      this.posZ[i] = m.position[2];

      const r = this.random();
      if (inhib) {
        this.paramA[i] = 0.09 + 0.025 * r;
        this.paramB[i] = 0.22 + 0.03 * r;
        this.paramC[i] = -65;
        this.paramD[i] = 2;
      } else {
        this.paramA[i] = 0.02;
        this.paramB[i] = 0.2;
        this.paramC[i] = -65 + 15 * r * r;
        this.paramD[i] = 8 - 6 * r * r;
      }
      this.v[i] = -68 + (this.random() - 0.5) * 14;
      this.vDisplay[i] = this.v[i];
      this.u[i] = this.paramB[i] * this.v[i];
    }

    // Build biologically plausible distance-dependent sparse cortical connectivity
    const outLists: number[][] = Array.from({ length: count }, () => []);
    const outWeights: number[][] = Array.from({ length: count }, () => []);
    const inLists: number[][] = Array.from({ length: count }, () => []);
    const targetDegree = count <= 1 ? 0 : Math.min(count - 1, count <= 8 ? count - 1 : count <= 32 ? 6 : count <= 64 ? 8 : 12);
    const isRing = this.params.topology === "ring";
    const isCols = this.params.topology === "columns";

    for (let i = 0; i < count; i += 1) {
      if (targetDegree === 0) continue;
      const srcInh = this.isInhib[i] === 1;
      const sx = this.posX[i];
      const sy = this.posY[i];
      const sz = this.posZ[i];
      // Higher inhibition fan-out creates sharp gamma oscillations
      const desired = Math.min(count - 1, srcInh ? targetDegree + 2 : targetDegree);
      const maxAttempts = Math.min(count * 3, desired * 14);
      const seen = new Set<number>();

      for (let a = 0; a < maxAttempts && outLists[i].length < desired; a += 1) {
        let j: number;
        if (isRing && !srcInh && a < desired * 0.75) {
          // Strong forward bias around the ring produces breathtaking traveling waves!
          j = (i + 1 + Math.floor(this.random() * Math.max(4, Math.floor(count * 0.09)))) % count;
        } else {
          j = Math.floor(this.random() * count);
        }
        if (j === i || seen.has(j)) continue;
        const dx = this.posX[j] - sx;
        const dy = this.posY[j] - sy;
        const dz = this.posZ[j] - sz;
        const dist = Math.hypot(dx, dy, dz);

        let prob = Math.exp(-dist / (srcInh ? 13 : 16));
        if (isCols && Math.sign(sx) !== Math.sign(this.posX[j])) {
          prob *= srcInh ? 0.05 : 0.28; // Inter-column long-range excitatory bridges
        }
        if (this.random() < prob || a > maxAttempts * 0.8) {
          seen.add(j);
          outLists[i].push(j);
          // Normalize weights gently so firing rates stay healthy across 64..512 cells
          const scale = (10 / desired) * (srcInh ? 1.55 : 0.92);
          const w = scale * (0.65 + this.random() * 0.7);
          outWeights[i].push(w);
        }
      }
    }

    // Flatten into compact CSR typed arrays
    this.outStart = new Int32Array(count);
    this.outEnd = new Int32Array(count);
    let totalSyn = 0;
    for (let i = 0; i < count; i += 1) {
      this.outStart[i] = totalSyn;
      totalSyn += outLists[i].length;
      this.outEnd[i] = totalSyn;
    }
    this.synapseCount = totalSyn;
    this.synTarget = new Int32Array(totalSyn);
    this.synSource = new Int32Array(totalSyn);
    this.synWeight = new Float32Array(totalSyn);
    this.synBaseWeight = new Float32Array(totalSyn);
    this.synIsInhib = new Uint8Array(totalSyn);
    this.edgeFlash = new Float32Array(totalSyn);

    let cursor = 0;
    this.baseWeightSum = 0;
    for (let i = 0; i < count; i += 1) {
      const inhib = this.isInhib[i];
      for (let k = 0; k < outLists[i].length; k += 1) {
        const tgt = outLists[i][k];
        this.synSource[cursor] = i;
        this.synTarget[cursor] = tgt;
        this.synWeight[cursor] = outWeights[i][k];
        this.synBaseWeight[cursor] = outWeights[i][k];
        this.synIsInhib[cursor] = inhib;
        inLists[tgt].push(cursor);
        if (!inhib) this.baseWeightSum += outWeights[i][k];
        cursor += 1;
      }
    }
    this.baseWeightSum = Math.max(1, this.baseWeightSum);

    // Incoming CSR for fast LTP STDP
    this.inStart = new Int32Array(count);
    this.inEnd = new Int32Array(count);
    const inFlat: number[] = [];
    for (let i = 0; i < count; i += 1) {
      this.inStart[i] = inFlat.length;
      for (const e of inLists[i]) inFlat.push(e);
      this.inEnd[i] = inFlat.length;
    }
    this.inEdgeIdx = Int32Array.from(inFlat);

    // Subsample visual edges (up to MAX_RENDER_EDGES) evenly across all neurons
    const stride = Math.max(1, Math.floor(totalSyn / MAX_RENDER_EDGES));
    const renderEdges: number[] = [];
    for (let e = 0; e < totalSyn && renderEdges.length < MAX_RENDER_EDGES; e += stride) {
      renderEdges.push(e);
    }
    this.renderEdgeCount = renderEdges.length;
    this.renderEdgeIdx = Int32Array.from(renderEdges);
    this.renderEdgeActivity = new Float32Array(this.renderEdgeCount);

    // Reset state & queues
    this.spikeQueue = Array.from({ length: this.delayRingSize }, () => []);
    this.queueSlot = 0;
    this.timeMs = 0;
    this.stepCount = 0;
    this.pendingSpikes = [];
    this.recentRateCounts.fill(0);
    this.rateSlot = 0;
    this.lfpPriorMean.fill(0);
    this.lfpPriorVar.fill(this.params.priorUncertainty ** 2);
    this.lfpMeanGrid.fill(0);
    this.lfpStdGrid.fill(this.params.priorUncertainty);
    this.probePriorMean = 0;
    this.probePriorVar = this.params.priorUncertainty ** 2;
    this.lfpRing.fill(0);
    this.lfpRingIdx = 0;
    this.psdBins.fill(0);
    this.opto.active = false;
    this.opto.remainingMs = 0;

    this.resetHeroHh();

    // Seed an initial gentle wave so the slab is immediately alive on frame 1!
    for (let i = 0; i < Math.min(8, count); i += 1) {
      this.zapCell(i, 22, 6);
    }

    return this.getTopologySnapshot();
  }

  private resetHeroHh() {
    const rates = getHhGateRates(-65);
    const m0 = rates.m.alpha / (rates.m.alpha + rates.m.beta);
    const h0 = rates.h.alpha / (rates.h.alpha + rates.h.beta);
    const n0 = rates.n.alpha / (rates.n.alpha + rates.n.beta);
    this.heroV.fill(-65);
    this.heroM.fill(m0);
    this.heroH.fill(h0);
    this.heroN.fill(n0);
    this.heroDisplayV.fill(-65);
  }

  getTopologySnapshot(): LiveTopologySnapshot {
    const edgeSource = new Int32Array(this.renderEdgeCount);
    const edgeTarget = new Int32Array(this.renderEdgeCount);
    const edgeIsInhib = new Uint8Array(this.renderEdgeCount);
    for (let k = 0; k < this.renderEdgeCount; k += 1) {
      const e = this.renderEdgeIdx[k];
      edgeSource[k] = this.synSource[e];
      edgeTarget[k] = this.synTarget[e];
      edgeIsInhib[k] = this.synIsInhib[e];
    }
    return {
      neurons: this.neurons,
      edgeSource,
      edgeTarget,
      edgeIsInhib,
      synapseCount: this.synapseCount,
      renderEdgeCount: this.renderEdgeCount,
      halfExtentX: LFP_HALF_EXTENT_X,
      halfExtentZ: LFP_HALF_EXTENT_Z,
    };
  }

  setHeroNeuron(id: number) {
    if (id < 0 || id >= this.neuronCount) return;
    this.heroNeuron = id;
    this.resetHeroHh();
  }

  zapCell(id: number, current = 28, durationMs = 8) {
    if (id < 0 || id >= this.neuronCount) return;
    this.zapCurrent[id] = current;
    this.zapTimerMs[id] = Math.max(this.zapTimerMs[id], durationMs);
  }

  triggerOpto(type: "chr2" | "nphr", x: number, z: number, radius = 12, durationMs = 120) {
    this.opto = { active: true, type, x, z, radius, remainingMs: durationMs };
  }

  resetWeights() {
    this.synWeight.set(this.synBaseWeight);
  }

  /** Advance the entire cortical slab by `ms` milliseconds (typically 1–2 ms per animation tick). */
  advanceMs(ms: number): LiveFrameSnapshot {
    const wholeMs = Math.max(1, Math.min(8, Math.round(ms)));
    this.firedFlags.fill(0);
    this.pendingSpikes.length = 0;

    const excDecay = Math.exp(-DT / 3.5);
    const inhDecay = Math.exp(-DT / 6.5);
    const flashDecay = Math.exp(-wholeMs / 22);
    const gabaScale = Math.max(0, 1 - this.params.bicucullineBlock);
    const naExcitability = Math.max(0.08, 1 - this.params.ttxBlock * 0.92);
    const releaseScale = Math.max(0.05, 1 - this.params.ttxBlock * 0.85);
    const gain = this.params.synapticGain;
    const bgDrive = this.params.backgroundDrive;
    const eph = this.params.ephapticCoupling;
    const stdpOn = this.params.stdpEnabled;
    const stdpLr = this.params.stdpRate * 0.015;

    let spikesInStep = 0;

    for (let m = 0; m < wholeMs; m += 1) {
      // 1. Deliver delayed spikes arriving on this millisecond slot
      const arriving = this.spikeQueue[this.queueSlot];
      if (arriving.length > 0) {
        for (let k = 0; k < arriving.length; k += 1) {
          const src = arriving[k];
          const start = this.outStart[src];
          const end = this.outEnd[src];
          for (let e = start; e < end; e += 1) {
            const tgt = this.synTarget[e];
            const w = this.synWeight[e] * gain * releaseScale;
            if (this.synIsInhib[e] === 1) {
              this.gInh[tgt] += 0.24 * w;
            } else {
              this.gExc[tgt] += 0.16 * w;
            }
            this.edgeFlash[e] = Math.min(1, this.edgeFlash[e] + 0.85);
          }
        }
        arriving.length = 0;
      }

      // 2. Integrate all population neurons with conductance-based Izhikevich ODEs (dt = 0.25 ms)
      let heroDriveForHh = 0;
      for (let sub = 0; sub < SUBSTEPS_PER_MS; sub += 1) {
        const subTime = this.timeMs + sub * DT;
        const optoActive = this.opto.active && this.opto.remainingMs > 0;
        const optoR2 = this.opto.radius * this.opto.radius;

        for (let i = 0; i < this.neuronCount; i += 1) {
          let vi = this.v[i];
          let ui = this.u[i];
          const iExc = this.gExc[i] * (0 - vi);
          const iInh = this.gInh[i] * gabaScale * (-75 - vi);

          let iOpto = 0;
          if (optoActive) {
            const dx = this.posX[i] - this.opto.x;
            const dz = this.posZ[i] - this.opto.z;
            if (dx * dx + dz * dz <= optoR2) {
              iOpto = this.opto.type === "chr2" ? 13.5 : -14.0;
            }
          }

          const iZap = this.zapTimerMs[i] > 0 ? this.zapCurrent[i] : 0;
          const iNoise = sampleStandardNormal(this.random) * 2.15;
          const iEph = -this.probeSnapshot.posteriorMean * eph * 0.012;
          const totalI = (bgDrive + iExc + iInh + iOpto + iZap + iNoise + iEph) * naExcitability;

          if (i === this.heroNeuron) {
            heroDriveForHh = iExc + iInh + iOpto + iZap + bgDrive * 0.8;
          }

          const dv = 0.04 * vi * vi + 5 * vi + 140 - ui + totalI;
          const du = this.paramA[i] * (this.paramB[i] * vi - ui);
          vi += dv * DT;
          ui += du * DT;

          if (vi >= 30) {
            // Action potential!
            this.v[i] = this.paramC[i];
            this.vDisplay[i] = 30;
            this.u[i] = ui + this.paramD[i];
            this.firedFlags[i] = 1;
            this.lastSpikeMs[i] = subTime;
            spikesInStep += 1;
            this.pendingSpikes.push(i, subTime);

            // Schedule delayed delivery (1–3 ms axonal latency)
            const delaySlots = 1 + (i % 3);
            this.spikeQueue[(this.queueSlot + delaySlots) % this.delayRingSize].push(i);

            // Kick hero HH axon trigger zone when the focused neuron fires!
            if (i === this.heroNeuron) {
              heroDriveForHh = 38;
            }

            // Online STDP plasticity on excitatory AMPA synapses
            if (stdpOn && stdpLr > 0) {
              // LTD: pre fired just after post
              if (this.isInhib[i] === 0) {
                const start = this.outStart[i];
                const end = this.outEnd[i];
                for (let e = start; e < end; e += 1) {
                  const post = this.synTarget[e];
                  const dt = subTime - this.lastSpikeMs[post];
                  if (dt > 0 && dt < 55) {
                    const dw = -stdpLr * 0.82 * Math.exp(-dt / 22);
                    const minW = this.synBaseWeight[e] * 0.2;
                    this.synWeight[e] = Math.max(minW, this.synWeight[e] + dw);
                  }
                }
              }
              // LTP: post fired just after pre
              const inS = this.inStart[i];
              const inE = this.inEnd[i];
              for (let k = inS; k < inE; k += 1) {
                const e = this.inEdgeIdx[k];
                if (this.synIsInhib[e] === 1) continue;
                const pre = this.synSource[e];
                const dt = subTime - this.lastSpikeMs[pre];
                if (dt > 0 && dt < 55) {
                  const dw = stdpLr * Math.exp(-dt / 18);
                  const maxW = this.synBaseWeight[e] * 2.2;
                  this.synWeight[e] = Math.min(maxW, this.synWeight[e] + dw);
                }
              }
            }
          } else {
            this.v[i] = Math.max(-95, vi);
            if (this.firedFlags[i] === 0) this.vDisplay[i] = this.v[i];
            this.u[i] = ui;
          }

          this.gExc[i] *= excDecay;
          this.gInh[i] *= inhDecay;
          if (this.zapTimerMs[i] > 0) this.zapTimerMs[i] = Math.max(0, this.zapTimerMs[i] - DT);
        }

        // 3. Synchronized 24-compartment Hodgkin–Huxley cable on the Hero neuron!
        this.stepHeroHh(heroDriveForHh * naExcitability, 5);

        if (this.opto.active) {
          this.opto.remainingMs -= DT;
          if (this.opto.remainingMs <= 0) {
            this.opto.active = false;
            this.opto.remainingMs = 0;
          }
        }
      }

      this.queueSlot = (this.queueSlot + 1) % this.delayRingSize;
      this.timeMs += 1;
      this.stepCount += 1;

      if (this.stepCount % 10 === 0) {
        this.recentRateCounts[this.rateSlot] = spikesInStep;
        this.lastBinSpikes = spikesInStep;
        this.rateSlot = (this.rateSlot + 1) % this.recentRateCounts.length;
        spikesInStep = 0;
      }
    }

    // Decay edge flashes smoothly
    for (let e = 0; e < this.synapseCount; e += 1) {
      this.edgeFlash[e] *= flashDecay;
    }
    for (let k = 0; k < this.renderEdgeCount; k += 1) {
      this.renderEdgeActivity[k] = this.edgeFlash[this.renderEdgeIdx[k]];
    }

    // 4. Update real-time Bayesian extracellular LFP slice (32×32) & Neuropixels probe
    this.updateBayesianField(wholeMs);

    // Compute live mean excitatory weight ratio (for STDP tracking)
    let wSum = 0;
    for (let e = 0; e < this.synapseCount; e += 1) {
      if (this.synIsInhib[e] === 0) wSum += this.synWeight[e];
    }
    const meanWeightRatio = wSum / this.baseWeightSum;

    // Rolling firing rate (Hz) across last 500 ms
    let totalRecentSpikes = 0;
    for (let b = 0; b < this.recentRateCounts.length; b += 1) totalRecentSpikes += this.recentRateCounts[b];
    const meanFiringRateHz = (totalRecentSpikes / this.neuronCount) / 0.5;
    const synchronyIndex = Math.min(1, this.lastBinSpikes / Math.max(1, this.neuronCount * 0.25));

    // Hero incoming/outgoing summary
    const h = this.heroNeuron;
    const incomingHero: Array<{ source: number; isInhib: boolean; weight: number }> = [];
    for (let k = this.inStart[h]; k < this.inEnd[h] && incomingHero.length < 8; k += 1) {
      const e = this.inEdgeIdx[k];
      incomingHero.push({ source: this.synSource[e], isInhib: this.synIsInhib[e] === 1, weight: this.synWeight[e] });
    }
    const outgoingHero: Array<{ target: number; isInhib: boolean; weight: number }> = [];
    for (let e = this.outStart[h]; e < this.outEnd[h] && outgoingHero.length < 8; e += 1) {
      outgoingHero.push({ target: this.synTarget[e], isInhib: this.synIsInhib[e] === 1, weight: this.synWeight[e] });
    }

    let activeSpikeCount = 0;
    for (let i = 0; i < this.neuronCount; i += 1) {
      if (this.firedFlags[i] === 1) activeSpikeCount += 1;
    }

    return {
      timeMs: this.timeMs,
      stepCount: this.stepCount,
      neuronCount: this.neuronCount,
      heroNeuron: this.heroNeuron,
      voltages: new Float32Array(this.vDisplay),
      adaptation: new Float32Array(this.u),
      firedFlags: new Uint8Array(this.firedFlags),
      heroAxonVoltages: new Float32Array(this.heroDisplayV),
      heroM: this.heroM[0],
      heroH: this.heroH[0],
      heroN: this.heroN[0],
      heroINa: this.heroLastINa,
      heroIK: this.heroLastIK,
      heroISyn: this.heroLastISyn,
      lfpMeanGrid: new Float32Array(this.lfpMeanGrid),
      lfpStdGrid: new Float32Array(this.lfpStdGrid),
      minLfp: this.minLfp,
      maxLfp: this.maxLfp,
      probe: { ...this.probeSnapshot },
      entropyBits: this.entropyBits,
      expectedActive: this.expectedActive,
      meanFiringRateHz,
      synchronyIndex,
      meanWeightRatio,
      activeSpikeCount,
      recentSpikes: Float32Array.from(this.pendingSpikes),
      renderEdgeActivity: new Float32Array(this.renderEdgeActivity),
      psdBins: new Float32Array(this.psdBins),
      bandPowers: { ...this.bandPowers },
      opto: { ...this.opto },
      incomingHero,
      outgoingHero,
    };
  }

  private stepHeroHh(stimDrive: number, substeps: number) {
    const dt = DT / substeps;
    const gNa = this.isInhib[this.heroNeuron] ? 138 : HH_CONSTANTS.MAX_SODIUM_CONDUCTANCE;
    const gK = this.isInhib[this.heroNeuron] ? 46 : HH_CONSTANTS.MAX_POTASSIUM_CONDUCTANCE;
    const axial = 3.2;

    for (let s = 0; s < substeps; s += 1) {
      for (let c = 0; c < CLUSTER_COMPARTMENTS; c += 1) {
        const v = this.heroV[c];
        const rates = getHhGateRates(v);
        const iNa = gNa * this.heroM[c] ** 3 * this.heroH[c] * (v - HH_CONSTANTS.SODIUM_REVERSAL);
        const iK = gK * this.heroN[c] ** 4 * (v - HH_CONSTANTS.POTASSIUM_REVERSAL);
        const iL = HH_CONSTANTS.LEAK_CONDUCTANCE * (v - HH_CONSTANTS.LEAK_REVERSAL);
        const left = c > 0 ? this.heroV[c - 1] : v;
        const right = c < CLUSTER_COMPARTMENTS - 1 ? this.heroV[c + 1] : v;
        const iAx = axial * (left - 2 * v + right);
        const iStim = c === 0 ? Math.max(-20, Math.min(42, stimDrive)) : 0;

        if (c === 0) {
          this.heroLastINa = iNa;
          this.heroLastIK = iK;
          this.heroLastISyn = iStim;
        }

        const next = v + (dt / HH_CONSTANTS.CAPACITANCE) * (iStim - iNa - iK - iL + iAx);
        this.heroNextV[c] = Math.max(-100, Math.min(60, next));
        this.heroM[c] = rushLarsenStep(this.heroM[c], rates.m.alpha, rates.m.beta, dt);
        this.heroH[c] = rushLarsenStep(this.heroH[c], rates.h.alpha, rates.h.beta, dt);
        this.heroN[c] = rushLarsenStep(this.heroN[c], rates.n.alpha, rates.n.beta, dt);
      }
      this.heroV.set(this.heroNextV);
    }
    for (let c = 0; c < CLUSTER_COMPARTMENTS; c += 1) {
      this.heroDisplayV[c] = this.heroV[c];
    }
  }

  private updateBayesianField(dtMs: number) {
    const priorStd = this.params.priorUncertainty;
    const obsStd = this.params.observationNoise;
    const alphaOu = Math.exp(-dtMs / 5.5);
    const processVar = priorStd * priorStd * (1 - alphaOu * alphaOu);
    const obsVar = obsStd * obsStd;
    const tauObs = 1 / Math.max(obsVar, 1e-6);

    // Collect active dipole currents (Kirchhoff balanced: negative sink when firing/depolarizing)
    const activeIdx: number[] = [];
    const activeCur: number[] = [];
    for (let i = 0; i < this.neuronCount; i += 1) {
      const iSyn = this.gExc[i] * (-this.v[i]) - this.gInh[i] * (this.v[i] + 75) * (1 - this.params.bicucullineBlock);
      const fireSink = this.firedFlags[i] === 1 ? -18.5 : 0;
      const cur = fireSink - iSyn * 0.48;
      if (Math.abs(cur) > 0.35) {
        activeIdx.push(i);
        activeCur.push(cur);
      }
    }

    // Update 32×32 grid using conjugate Normal–Normal Bayes update
    let minVal = Infinity;
    let maxVal = -Infinity;
    const invSigma = 1 / (4 * Math.PI * 0.3) * 32;
    const eps2 = 11.5;

    for (let gz = 0; gz < LFP_GRID_SIZE; gz += 1) {
      const z = -LFP_HALF_EXTENT_Z + (gz / (LFP_GRID_SIZE - 1)) * (2 * LFP_HALF_EXTENT_Z);
      for (let gx = 0; gx < LFP_GRID_SIZE; gx += 1) {
        const x = -LFP_HALF_EXTENT_X + (gx / (LFP_GRID_SIZE - 1)) * (2 * LFP_HALF_EXTENT_X);
        const cell = gz * LFP_GRID_SIZE + gx;

        let trueLfp = 0;
        for (let k = 0; k < activeIdx.length; k += 1) {
          const i = activeIdx[k];
          const dx = x - this.posX[i];
          const dy = LFP_SLICE_Y - this.posY[i];
          const dz = z - this.posZ[i];
          // Dipole pairing: slight source shift creates authentic sink/source balance
          const distSink = Math.sqrt(dx * dx + dy * dy + dz * dz + eps2);
          const distSrc = Math.sqrt((dx - 2.4) * (dx - 2.4) + (dy + 1.1) * (dy + 1.1) + dz * dz + eps2);
          trueLfp += activeCur[k] * invSigma * (1 / distSink - 0.85 / distSrc);
        }

        const pMean = alphaOu * this.lfpPriorMean[cell];
        const pVar = alphaOu * alphaOu * this.lfpPriorVar[cell] + processVar;
        const obs = trueLfp + sampleStandardNormal(this.random) * obsStd * 0.25;
        const tauPrior = 1 / Math.max(pVar, 1e-6);
        const postVar = 1 / (tauPrior + tauObs);
        const postMean = (tauPrior * pMean + tauObs * obs) * postVar;

        this.lfpPriorMean[cell] = postMean;
        this.lfpPriorVar[cell] = postVar;
        this.lfpMeanGrid[cell] = postMean;
        this.lfpStdGrid[cell] = Math.sqrt(postVar);
        if (postMean < minVal) minVal = postMean;
        if (postMean > maxVal) maxVal = postMean;
      }
    }
    this.minLfp = Number.isFinite(minVal) ? minVal : 0;
    this.maxLfp = Number.isFinite(maxVal) ? maxVal : 0;

    // Virtual movable Neuropixels probe exact Bayesian update
    let probeTrue = 0;
    const px = this.params.probeX;
    const pz = this.params.probeZ;
    for (let k = 0; k < activeIdx.length; k += 1) {
      const i = activeIdx[k];
      const dx = px - this.posX[i];
      const dy = -this.posY[i];
      const dz = pz - this.posZ[i];
      const distSink = Math.sqrt(dx * dx + dy * dy + dz * dz + eps2);
      const distSrc = Math.sqrt((dx - 2.4) * (dx - 2.4) + (dy + 1.1) * (dy + 1.1) + dz * dz + eps2);
      probeTrue += activeCur[k] * invSigma * (1 / distSink - 0.85 / distSrc);
    }
    const pMean = alphaOu * this.probePriorMean;
    const pStd = Math.sqrt(alphaOu * alphaOu * this.probePriorVar + processVar);
    const pObs = probeTrue + sampleStandardNormal(this.random) * obsStd * 0.22;
    const updated = conjugateNormalUpdate(pMean, pStd, pObs, obsStd);
    this.probePriorMean = updated.posteriorMean;
    this.probePriorVar = updated.posteriorStd * updated.posteriorStd;
    this.probeSnapshot = {
      priorMean: pMean,
      priorStd: pStd,
      likelihoodMean: pObs,
      likelihoodStd: obsStd,
      posteriorMean: updated.posteriorMean,
      posteriorStd: updated.posteriorStd,
      log10BayesFactor: updated.log10BayesFactor,
      trueLfp: probeTrue,
    };

    // Posterior predictive firing probabilities & cluster Shannon entropy
    let expAct = 0;
    for (let i = 0; i < this.neuronCount; i += 1) {
      const p = posteriorSpikeProbability(
        this.vDisplay[i],
        updated.posteriorMean,
        updated.posteriorStd,
        this.params.ephapticCoupling,
        -46,
        7.5,
      );
      this.spikeProbs[i] = p;
      expAct += p;
    }
    this.expectedActive = expAct;
    this.entropyBits = clusterEntropyBits(this.spikeProbs);

    // Push probe LFP to rolling buffer & update Hann-windowed DFT PSD
    this.lfpRing[this.lfpRingIdx] = updated.posteriorMean;
    this.lfpRingIdx = (this.lfpRingIdx + 1) % LFP_BUFFER_LEN;
    if (this.stepCount % 16 === 0) {
      this.computePsd();
    }
  }

  private computePsd() {
    // Sampling interval ≈ 2 ms => f_s = 500 Hz. Bins at 2.5 Hz spacing from 2.5..120 Hz.
    const N = LFP_BUFFER_LEN;
    const fs = 500;
    let theta = 0;
    let beta = 0;
    let gamma = 0;
    let maxP = 1e-4;

    for (let k = 0; k < PSD_BINS; k += 1) {
      const freq = (k + 1) * 2.5;
      const omega = (2 * Math.PI * freq) / fs;
      let re = 0;
      let im = 0;
      for (let n = 0; n < N; n += 1) {
        const sample = this.lfpRing[(this.lfpRingIdx + n) % N] * this.hannWindow[n];
        const ang = omega * n;
        re += sample * Math.cos(ang);
        im -= sample * Math.sin(ang);
      }
      const power = (re * re + im * im) / (N * N);
      this.psdBins[k] = power;
      if (power > maxP) maxP = power;
      if (freq <= 10) theta += power;
      else if (freq <= 30) beta += power;
      else if (freq <= 95) gamma += power;
    }

    for (let k = 0; k < PSD_BINS; k += 1) {
      this.psdBins[k] = Math.min(1, this.psdBins[k] / maxP);
    }
    const bandTotal = Math.max(1e-6, theta + beta + gamma);
    this.bandPowers = {
      theta: theta / bandTotal,
      beta: beta / bandTotal,
      gamma: gamma / bandTotal,
    };
  }
}
