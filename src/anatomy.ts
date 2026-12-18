export type PartId =
  | "dendrites"
  | "soma"
  | "hillock"
  | "axon"
  | "myelin"
  | "nodes"
  | "terminals"
  | "field";

export type NeuronPart = {
  id: PartId;
  name: string;
  shortName: string;
  description: string;
  role: string;
  color: string;
  location: string;
  scaleLabel: string;
  localFocus: [number, number, number];
  zoomDistance: number;
};

export const neuronParts: NeuronPart[] = [
  {
    id: "dendrites",
    name: "Dendrites & spines",
    shortName: "Dendrites",
    description:
      "Branching receivers lined with tiny dendritic spines where excitatory AMPA synapses land. Each spine compartmentalizes Ca²⁺ and shapes synaptic integration.",
    role: "Receive & integrate synaptic input",
    color: "#64d7c5",
    location: "Radiating arbor & spines around the soma",
    scaleLabel: "spines ~1–2 µm",
    localFocus: [-2.4, 0.55, 0.25],
    zoomDistance: 2.35,
  },
  {
    id: "soma",
    name: "Soma & organelles",
    shortName: "Soma",
    description:
      "The cell body houses the nucleus, nucleolus, mitochondria, and Nissl bodies (rough ER). Enable Cutaway mode to inspect organelles inside the translucent membrane.",
    role: "Metabolic center & summation hub",
    color: "#f5b96e",
    location: "Central cell body · cutaway reveals organelles",
    scaleLabel: "diameter ~15–25 µm",
    localFocus: [0, 0.05, 0],
    zoomDistance: 1.85,
  },
  {
    id: "hillock",
    name: "Axon hillock & AIS",
    shortName: "Hillock / AIS",
    description:
      "The cone-shaped axon initial segment (AIS) packs the highest density of voltage-gated Na⁺ channels on the neuron, lowering threshold so action potentials ignite here first.",
    role: "Spike initiation / trigger zone",
    color: "#ffd166",
    location: "Tapered junction where soma meets axon",
    scaleLabel: "length ~20–40 µm",
    localFocus: [1.05, -0.25, 0.02],
    zoomDistance: 1.45,
  },
  {
    id: "axon",
    name: "Axon core",
    shortName: "Axon",
    description:
      "A cylindrical fiber conducting regenerating Hodgkin–Huxley action potentials via axial ionic current and voltage-dependent Na⁺/K⁺ conductances.",
    role: "Conduct action potentials downrange",
    color: "#a99bff",
    location: "24 coupled cable compartments along fiber",
    scaleLabel: "diameter ~1–5 µm",
    localFocus: [4.2, -0.28, 0.02],
    zoomDistance: 2.2,
  },
  {
    id: "myelin",
    name: "Myelin sheath",
    shortName: "Myelin",
    description:
      "Compact lipid lamellae wrapped around pyramidal axons with tapered paranodal loops. Insulation raises membrane resistance and lowers capacitance for rapid conduction.",
    role: "Insulate & speed propagation",
    color: "#82aaff",
    location: "Translucent tapered sheaths around axon",
    scaleLabel: "internode ~50–200 µm",
    localFocus: [4.4, -0.32, 0.02],
    zoomDistance: 1.6,
  },
  {
    id: "nodes",
    name: "Nodes of Ranvier",
    shortName: "Ranvier nodes",
    description:
      "Exposed unmyelinated gaps ringed by dense Nav1.6 sodium channel clusters. Here inward Na⁺ current recharges the propagating spike between insulated segments.",
    role: "Regenerate the action potential",
    color: "#ffe18a",
    location: "Bright ringed gaps between myelin wraps",
    scaleLabel: "gap ~1 µm wide",
    localFocus: [3.68, -0.35, 0.02],
    zoomDistance: 1.05,
  },
  {
    id: "terminals",
    name: "Axon terminals & boutons",
    shortName: "Terminals",
    description:
      "Swollen presynaptic boutons packed with neurotransmitter vesicles. Depolarization opens Ca²⁺ channels, driving probabilistic quantal release across the synaptic cleft.",
    role: "Release glutamate / GABA vesicles",
    color: "#ff8ba7",
    location: "Branched output boutons & vesicles",
    scaleLabel: "bouton ~1–3 µm",
    localFocus: [8.45, -0.24, 0.06],
    zoomDistance: 1.45,
  },
  {
    id: "field",
    name: "Bayesian LFP & synapses",
    shortName: "LFP field",
    description:
      "The extracellular potential slice around the cluster computed from Kirchhoff-conserved transmembrane dipole currents and refined through conjugate Normal–Normal Bayes updates.",
    role: "Extracellular potential & uncertainty",
    color: "#63d8e6",
    location: "Volume-conducted field plane beneath cluster",
    scaleLabel: "probe scale µV",
    localFocus: [0, 0, 0],
    zoomDistance: 14,
  },
];
