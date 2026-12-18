/**
 * Biophysical extracellular Local Field Potential (LFP) forward model
 * and conjugate Normal–Normal Bayesian posterior estimator.
 *
 * Physics:
 *   Φ(r, t) = (1 / 4πσ) · Σ_j I_m,j(t) / √(|r - r_j|² + ε²)
 * where transmembrane currents I_m,j satisfy Kirchhoff's Current Law (Σ_j I_m,j = 0)
 * per neuron via axial current divergence: I_m,k = κ (V_{k-1} - 2V_k + V_{k+1}).
 *
 * Bayesian inference:
 *   Prior:      Φ ~ N(μ_pred, σ_pred²)       (OU mean-reverting dynamics)
 *   Likelihood: y | Φ ~ N(Φ, σ_obs²)          (noisy extracellular observation)
 *   Posterior:  Φ | y ~ N(μ_post, σ_post²)    (closed-form precision-weighted update)
 */

export type Vec3 = [number, number, number];

export type BayesianFieldConfig = {
  /** Prior process uncertainty σ_0 (µV) */
  priorUncertainty: number;
  /** Observation / electrode + background synaptic noise σ_obs (µV) */
  observationNoise: number;
  /** Field mean-reversion time constant τ_field (ms) */
  fieldTimeConstant: number;
  /** Grid resolution along X and Z axes */
  gridSize: number;
  /** Physical half-extent of the field slice in scene units */
  halfExtentX: number;
  halfExtentZ: number;
  /** Vertical slice elevation (y coordinate) */
  sliceY: number;
  /** Tissue conductivity σ (S/m); cortex grey matter ≈ 0.3 S/m */
  conductivity: number;
  /** Softening length ε to prevent point-source singularities (scene units) */
  softening: number;
};

export type BayesianProbeSnapshot = {
  /** Prior mean before current observation (µV) */
  priorMean: number;
  /** Prior std dev before current observation (µV) */
  priorStd: number;
  /** Observed noisy forward LFP measurement (µV) */
  likelihoodMean: number;
  /** Observation noise std dev (µV) */
  likelihoodStd: number;
  /** Posterior mean after Bayes update (µV) */
  posteriorMean: number;
  /** Posterior std dev after Bayes update (µV) */
  posteriorStd: number;
  /** Exact analytical log10 Bayes factor (H1: active dipole vs H0: resting null) */
  log10BayesFactor: number;
  /** True noise-free dipole LFP at probe (µV) */
  trueLfp: number;
};

export type BayesianFieldFrame = {
  /** Posterior mean extracellular potential on grid [gridSize * gridSize] (µV) */
  meanGrid: Float32Array;
  /** Posterior std dev on grid [gridSize * gridSize] (µV) */
  stdGrid: Float32Array;
  /** Per-neuron posterior firing probability P(spike | V, Φ, σ_post) */
  spikeProbabilities: Float32Array;
  /** Per-neuron local posterior LFP mean (µV) */
  neuronFieldMean: Float32Array;
  /** Per-neuron local posterior LFP std dev (µV) */
  neuronFieldStd: Float32Array;
  /** Per-neuron probe inference snapshot (prior, likelihood, posterior, BF10) */
  probes: BayesianProbeSnapshot[];
  /** Total cluster Bernoulli Shannon entropy H(t) in bits */
  entropyBits: number;
  /** Expected number of active/spiking neurons E[#spikes] = Σ p_i */
  expectedActiveNeurons: number;
  /** Min / max posterior mean across the slice grid (µV) */
  minPotential: number;
  maxPotential: number;
};

export const DEFAULT_BAYESIAN_CONFIG: BayesianFieldConfig = {
  priorUncertainty: 18,
  observationNoise: 12,
  fieldTimeConstant: 4.5,
  gridSize: 24,
  halfExtentX: 18,
  halfExtentZ: 15,
  sliceY: -1.4,
  conductivity: 0.3,
  softening: 1.4,
};

/** Fast approximation to the standard normal CDF Φ(x) (Abramowitz & Stegun 26.2.17). */
export function normalCdf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const z = Math.abs(x) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * z);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-z * z);
  return 0.5 * (1 + sign * y);
}

/** Exact Gaussian PDF N(x; mean, std²). */
export function normalPdf(x: number, mean: number, std: number): number {
  const safeStd = Math.max(std, 1e-4);
  const z = (x - mean) / safeStd;
  return Math.exp(-0.5 * z * z) / (safeStd * Math.sqrt(2 * Math.PI));
}

/**
 * Exact conjugate Normal–Normal Bayesian update.
 * Combines prior N(μ_0, σ_0²) and likelihood y | Φ ~ N(Φ, σ_obs²).
 */
export function conjugateNormalUpdate(
  priorMean: number,
  priorStd: number,
  observation: number,
  observationStd: number,
): { posteriorMean: number; posteriorStd: number; log10BayesFactor: number } {
  const vPrior = Math.max(priorStd * priorStd, 1e-6);
  const vObs = Math.max(observationStd * observationStd, 1e-6);
  const tauPrior = 1 / vPrior;
  const tauObs = 1 / vObs;
  const tauPost = tauPrior + tauObs;
  const vPost = 1 / tauPost;
  const posteriorMean = (tauPrior * priorMean + tauObs * observation) * vPost;
  const posteriorStd = Math.sqrt(vPost);

  // Analytical log Bayes Factor comparing H1: Φ ~ N(0, σ_prior²) vs H0: Φ = 0
  const vTotal = vObs + vPrior;
  const lnBf =
    0.5 * Math.log(vObs / vTotal) +
    0.5 * observation * observation * (1 / vObs - 1 / vTotal);

  return {
    posteriorMean,
    posteriorStd,
    log10BayesFactor: lnBf / Math.LN10,
  };
}

/**
 * Compute probit-integrated Bayesian posterior predictive firing probability:
 *   P(spike | V, μ_Φ, σ_Φ) = ∫ Φ((V + c·φ - V_th) / σ_mem) · N(φ; μ_Φ, σ_Φ²) dφ
 *                         = Φ((V + c·μ_Φ - V_th) / √(σ_mem² + c²·σ_Φ²))
 */
export function posteriorSpikeProbability(
  membraneVoltage: number,
  fieldMeanUv: number,
  fieldStdUv: number,
  ephapticCoupling: number,
  thresholdMv = -42,
  membraneNoiseMv = 6.5,
): number {
  const fieldDriveMv = fieldMeanUv * ephapticCoupling * 0.04;
  const fieldNoiseMv = fieldStdUv * ephapticCoupling * 0.04;
  const totalStd = Math.sqrt(membraneNoiseMv * membraneNoiseMv + fieldNoiseMv * fieldNoiseMv);
  return normalCdf((membraneVoltage + fieldDriveMv - thresholdMv) / Math.max(totalStd, 1e-3));
}

/** Binary Shannon entropy of independent Bernoulli probabilities (in bits). */
export function clusterEntropyBits(probabilities: ArrayLike<number>): number {
  let entropy = 0;
  for (let i = 0; i < probabilities.length; i += 1) {
    const p = Math.min(1 - 1e-7, Math.max(1e-7, probabilities[i]));
    entropy -= p * Math.log2(p) + (1 - p) * Math.log2(1 - p);
  }
  return entropy;
}

/**
 * Compute exact Kirchhoff-conserved transmembrane dipole currents (I_m,k) along a cable.
 * Because Neumann boundary conditions apply, Σ_k I_m,k = 0 identically.
 */
export function computeTransmembraneCurrents(
  voltages: ArrayLike<number>,
  axialCoupling: number,
  out: Float64Array,
  offset = 0,
): void {
  const len = voltages.length;
  for (let k = 0; k < len; k += 1) {
    const v = voltages[k];
    const left = k > 0 ? voltages[k - 1] : v;
    const right = k < len - 1 ? voltages[k + 1] : v;
    out[offset + k] = axialCoupling * (left - 2 * v + right);
  }
}

/** Precomputed geometry transfer matrix for ultra-fast real-time LFP calculation. */
export type FieldTransferCache = {
  gridSize: number;
  cellCount: number;
  sourceCount: number;
  neuronCount: number;
  /** Grid transfer matrix [cellCount * sourceCount]: units µV per (µA/cm² axial unit) */
  gridTransfer: Float32Array;
  /** Neuron-to-neuron transfer matrix [neuronCount * sourceCount] */
  neuronTransfer: Float32Array;
  /** Grid cell world coordinates (x, z) for rendering probes & cursor readout */
  gridCoordsX: Float32Array;
  gridCoordsZ: Float32Array;
};

/**
 * Build the static volume-conduction Green's function matrix G_{ij} = k / √(|r_i - r_j|² + ε²).
 * Computing this once per topology makes every simulation frame an instant matrix-vector multiply.
 */
export function buildFieldTransferCache(
  sourcePositions: Vec3[],
  neuronPositions: Vec3[],
  config: BayesianFieldConfig,
): FieldTransferCache {
  const { gridSize, halfExtentX, halfExtentZ, sliceY, conductivity, softening } = config;
  const cellCount = gridSize * gridSize;
  const sourceCount = sourcePositions.length;
  const neuronCount = neuronPositions.length;

  // Scaling factor converting normalized axial current density into realistic cortical LFP (µV scale)
  const scaleFactor = (1 / (4 * Math.PI * conductivity)) * 42;
  const eps2 = softening * softening;

  const gridTransfer = new Float32Array(cellCount * sourceCount);
  const gridCoordsX = new Float32Array(cellCount);
  const gridCoordsZ = new Float32Array(cellCount);

  for (let gz = 0; gz < gridSize; gz += 1) {
    const z = -halfExtentZ + (gz / (gridSize - 1)) * (2 * halfExtentZ);
    for (let gx = 0; gx < gridSize; gx += 1) {
      const x = -halfExtentX + (gx / (gridSize - 1)) * (2 * halfExtentX);
      const cellIdx = gz * gridSize + gx;
      gridCoordsX[cellIdx] = x;
      gridCoordsZ[cellIdx] = z;
      const rowOffset = cellIdx * sourceCount;
      for (let s = 0; s < sourceCount; s += 1) {
        const [sx, sy, sz] = sourcePositions[s];
        const dx = x - sx;
        const dy = sliceY - sy;
        const dz = z - sz;
        gridTransfer[rowOffset + s] = scaleFactor / Math.sqrt(dx * dx + dy * dy + dz * dz + eps2);
      }
    }
  }

  const neuronTransfer = new Float32Array(neuronCount * sourceCount);
  for (let n = 0; n < neuronCount; n += 1) {
    const [nx, ny, nz] = neuronPositions[n];
    const rowOffset = n * sourceCount;
    for (let s = 0; s < sourceCount; s += 1) {
      const [sx, sy, sz] = sourcePositions[s];
      const dx = nx - sx;
      const dy = ny - sy;
      const dz = nz - sz;
      const dist2 = dx * dx + dy * dy + dz * dz;
      // Slightly larger softening for self-soma probe to reflect extracellular cuff distance
      neuronTransfer[rowOffset + s] = scaleFactor / Math.sqrt(dist2 + eps2 * 1.4);
    }
  }

  return {
    gridSize,
    cellCount,
    sourceCount,
    neuronCount,
    gridTransfer,
    neuronTransfer,
    gridCoordsX,
    gridCoordsZ,
  };
}
