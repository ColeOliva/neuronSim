# NeuronSim

NeuronSim is an interactive 3D biophysical neuron cluster simulator and anatomy explorer built with React, TypeScript, and Three.js. It combines **multi-compartment Hodgkin–Huxley differential equations**, **Dale's-law synaptic circuits (10, 12, or 16 neurons)**, **conjugate Bayesian extracellular field estimation**, and **seamless macro-to-micro zooming** into sub-cellular neuron structures.

## Key Features

- **10–16 Neuron 3D Biophysical Cluster** (`src/simulation/neuronCluster.ts`)
  - Four selectable topologies: **Cortical Column**, **Recurrent Ring**, **Feedforward Chain**, and **E/I Balance**.
  - Diverse cell classes: excitatory pyramidal neurons (`AMPA`, `E = 0 mV`, `τ_rise = 0.35 ms`, `τ_decay = 2.4 ms`) and fast-spiking GABAergic interneurons (`GABA_A`, `E = −75 mV`, `τ_rise = 0.55 ms`, `τ_decay = 5.2 ms`, elevated `g_K`).
  - Each neuron is modeled as a **24-compartment Hodgkin–Huxley cable** integrated with **Rush–Larsen exponential gating** (`m, h, n` strictly bounded in `[0, 1]`) and integer-step delayed synaptic scheduling.
  - Probabilistic quantal vesicle release (`p_rel`) and configurable background synaptic bombardment.

- **Bayesian Extracellular Potential Field Engine** (`src/simulation/bayesianField.ts`)
  - Forward volume-conduction LFP model from **Kirchhoff-conserved transmembrane dipole currents** (`I_m,k = κ(V_{k−1} − 2V_k + V_{k+1})`, guaranteeing `Σ I_m,k = 0`).
  - Closed-form **conjugate Normal–Normal Bayesian posterior update** on a 2D slice plane beneath the cluster (`24×24` linearly interpolated heatmap texture) and at every neuron probe, using Ornstein–Uhlenbeck mean-reverting priors.
  - Real-time **Prior vs. Likelihood vs. Posterior** density visualization, **95% credible intervals**, analytical **log₁₀ Bayes Factor (`BF₁₀`)**, **probit-integrated posterior firing probability**, **cluster Shannon entropy (bits)**, and configurable **ephaptic feedback** into `V_m`.

- **Zoomable 3D Cluster & Sub-Cellular Anatomy Viewer** (`src/viewer/ClusterScene.tsx`, `src/viewer/neuronGeometry.ts`)
  - Shared procedural geometry atlas and merged dendrite/spine meshes for smooth interactive rendering across 10–16 neurons.
  - Seamless zoom from full cluster (`maxDistance = 68`) down to organelle close-up (`minDistance = 0.55`) with smooth eased fly-to transitions that yield immediately on drag/scroll.
  - **8 explorable anatomical structures**: Dendrites & Spines, Soma & Organelles (toggle **Cutaway** to inspect nucleus, nucleolus, mitochondria & rough ER), Axon Hillock & AIS, Axon Core, Paranodal-Tapered Myelin Sheath, Nodes of Ranvier, Axon Terminals & Vesicular Boutons, and Bayesian LFP Field.
  - Curved axon-to-dendrite synaptic pathways with traveling pulse particles driven by live synaptic conductances.

- **Exact Stochastic Single-Patch Markov Reference** (`src/simulation/hodgkinHuxley.ts`, `src/components/PatchLab.tsx`)
  - Simulates an exact **8-state Na⁺ (`m³h`) / 5-state K⁺ (`n⁴`) Markov channel population** using discrete-time Binomial/Multinomial subunit transitions — statistically identical to simulating every individual gate while ~10× faster.

## Run Locally

```sh
npm install
npm run dev
```

## Verify & Build

```sh
npm test       # Vitest unit tests (HH, cable, Bayesian field, 10-16 neuron cluster)
npm run build  # TypeScript check + production Vite bundle
```

## Project Structure

```text
src/
  anatomy.ts                     # 8 explorable neuron structures & camera focus specs
  App.tsx                        # Main cluster explorer, HUD, tabbed inspector & controls
  styles.css                     # Responsive dark scientific UI styles
  components/
    AnatomySchematics.tsx        # 2D overview & detailed sub-cellular SVG schematics
    ClusterCharts.tsx            # Interactive spike raster, Vm + LFP CI trace & Bayes PDFs
    PatchLab.tsx                 # Exact stochastic Markov patch & live ODE reference
  simulation/
    hodgkinHuxley.ts             # HH constants, Rush–Larsen, exact Markov patch solver
    axonCable.ts                 # 3-neuron deterministic cable reference model
    bayesianField.ts             # Kirchhoff LFP forward model & conjugate Bayes updates
    neuronCluster.ts             # 10/12/16-neuron multi-compartment cluster simulator
    *.test.ts                    # Validation & convergence unit tests
  viewer/
    neuronGeometry.ts            # Shared geometry atlas, organelles, spines, myelin & boutons
    ClusterScene.tsx             # Three.js cluster scene, LFP heatmap & deep-zoom controls
```

## Scientific Note

NeuronSim is an interactive educational and exploratory simulator. Morphology is illustrative and not to scale; extracellular conductivity (`σ = 0.3 S/m`), axial coupling, and synaptic strengths are chosen to clearly demonstrate biophysical propagation, Dale's law E/I balance, and Bayesian inference over noisy extracellular measurements.
