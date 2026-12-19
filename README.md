# NeuronSim

NeuronSim is an interactive, real-time 3D biophysical cortical lab built with React, TypeScript, Web Workers, and Three.js. It streams **1–64 coupled E/I neurons off-thread in the UI (engine tested up to 512 neurons) with zero buffering**, combining **hybrid conductance-based Izhikevich + 24-compartment Hodgkin–Huxley LOD**, **live STDP plasticity**, **virtual optogenetics & pharmacology**, **conjugate Bayesian LFP estimation**, and **seamless macro-to-organelle 3D zoom**.

## Key Features

- **Live Zero-Buffer 1–64 Neuron Cortical Slab (engine tested to 512)** (`src/simulation/liveEngine.ts`, `src/simulation/clusterWorker.ts`)
  - Runs continuously off the main thread in a dedicated **Web Worker** using transferable `Float32Array` snapshots.
  - Four selectable topologies: **Cortical Slab** (L2/3, L4, L5/6), **Dual Columns**, **Traveling Ring**, and **E/I Balance**.
  - Hybrid LOD: every cell runs conductance-based Izhikevich RS/FS differential equations (`AMPA` / `GABA_A`, Dale's law) while the focused hero cell simultaneously drives a live **24-compartment Hodgkin–Huxley cable** (`Rush–Larsen` gating).
  - **Online STDP plasticity** (LTP/LTD on excitatory synapses with live weight ratio readout and reset).
  - **Virtual perturbation lab**: `ChR2` blue excitation laser, `NpHR` amber silencing laser, `TTX` Na⁺ blocker, `Bicuculline` GABAₐ blocker, background thalamic drive, and movable virtual Neuropixels LFP probe.
  - **Live Bayesian LFP (`32×32` heatmap + probe)** with Prior/Likelihood/Posterior density curves, `log₁₀ BF₁₀`, Shannon entropy, and rolling **DFT Power Spectral Density (θ / β / γ bands)**.

- **GPU-Instanced 3D Renderer & Organelle Zoom** (`src/viewer/MassiveClusterScene.tsx`, `src/viewer/neuronGeometry.ts`)
  - Renders up to **512 somas, dendritic tufts, axon stalks, and 1,200 glowing synaptic edges** in just **4 draw calls** via `InstancedMesh` and `LineSegments`.
  - Clicking any neuron and entering **Focus** seamlessly swaps in the ultra-detailed **8-part hero neuron** (Cutaway Soma organelles, Dendritic Spines, AIS, Axon Core, Paranodal Myelin, Nodes of Ranvier, Vesicular Boutons).

- **60 FPS Streaming Telemetry** (`src/components/LiveCharts.tsx`)
  - Dedicated HTML5 `<canvas>` live scrolling **spike raster**, dual **`V_m` + Bayesian `Φ ± 95% CI` oscilloscope**, and **brainwave PSD spectrum** (zero React/SVG DOM churn per frame).

- **Exact Stochastic Single-Patch Markov Reference** (`src/simulation/hodgkinHuxley.ts`, `src/components/PatchLab.tsx`)
  - Exact **8-state Na⁺ (`m³h`) / 5-state K⁺ (`n⁴`) Markov channel population** with live gate transition rates, ODEs, and Bayesian equations.

## Run Locally

```sh
npm install
npm run dev
```

## Verify & Build

```sh
npm test       # Vitest unit tests (HH, cable, Bayesian field, cluster & 512-neuron live engine)
npm run build  # TypeScript check + production Vite bundle
```

## Project Structure

```text
src/
  anatomy.ts                     # 8 explorable neuron structures & camera focus specs
  App.tsx                        # Live Web Worker UI, perturbation controls & 4-tab inspector
  styles.css                     # Responsive dark scientific UI styles
  components/
    AnatomySchematics.tsx        # 2D overview & detailed sub-cellular SVG schematics
    ClusterCharts.tsx            # Prior/Likelihood/Posterior Bayesian PDF chart
    LiveCharts.tsx               # 60 FPS canvas raster, oscilloscope & brainwave PSD
    PatchLab.tsx                 # Exact stochastic Markov patch & live ODE reference
  simulation/
    hodgkinHuxley.ts             # HH constants, Rush–Larsen, exact Markov patch solver
    axonCable.ts                 # 3-neuron deterministic cable reference model
    bayesianField.ts             # Kirchhoff LFP forward model & conjugate Bayes updates
    neuronCluster.ts             # Shared neuron metadata, spline & batch 10–16 cell solver
    liveEngine.ts                # Live Izhikevich + STDP + Hero HH + PSD engine (1–512 cells)
    clusterWorker.ts             # Dedicated Web Worker streaming transferable snapshots
    *.test.ts                    # Validation & performance unit tests
  viewer/
    neuronGeometry.ts            # Shared organelle/spine/myelin/bouton hero rig builder
    MassiveClusterScene.tsx      # GPU-instanced 512-neuron slab + hero LOD + laser + probe
```
