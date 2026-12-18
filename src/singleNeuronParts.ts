export type HeroPartId =
  | "overview"
  | "spines"
  | "membrane"
  | "nucleus"
  | "er_golgi"
  | "mitochondria"
  | "ais"
  | "myelin"
  | "node"
  | "cytoskeleton"
  | "synapse";

export type HeroPartSpec = {
  id: HeroPartId;
  name: string;
  shortName: string;
  scaleLabel: string;
  color: string;
  role: string;
  description: string;
  focusPoint: [number, number, number];
  cameraOffset: [number, number, number];
};

export const HERO_PARTS: HeroPartSpec[] = [
  {
    id: "overview",
    name: "Complete pyramidal neuron",
    shortName: "Full cell",
    scaleLabel: "~150 µm span",
    color: "#7ae2d2",
    role: "Macro morphology & signal flow",
    description:
      "A cortical pyramidal neuron integrating excitatory input across its dendritic spines, firing an all-or-none Hodgkin–Huxley action potential at the AIS, and transmitting across a chemical synapse.",
    focusPoint: [3.2, 0.0, 0.0],
    cameraOffset: [-0.8, 3.8, 17.5],
  },
  {
    id: "spines",
    name: "Dendritic spines & PSD-95",
    shortName: "Dendritic spines",
    scaleLabel: "spine ~1–2 µm",
    color: "#64d7c5",
    role: "Excitatory synaptic receivers",
    description:
      "Mushroom-shaped protrusions along dendritic branches. Each spine head carries a golden postsynaptic density (PSD-95) packed with AMPA and NMDA receptors that gate Ca²⁺ and Na⁺ influx.",
    focusPoint: [-2.65, 1.35, 0.35],
    cameraOffset: [-0.8, 0.7, 2.0],
  },
  {
    id: "membrane",
    name: "Plasma membrane & ion channels",
    shortName: "Membrane & Nav/Kv",
    scaleLabel: "bilayer ~8 nm",
    color: "#f5b96e",
    role: "Maintain −65 mV & conduct spikes",
    description:
      "Phospholipid bilayer studded with voltage-gated Na⁺ (cyan-gold) and K⁺ (violet) channel pores. Use the Cutaway slider to transition from solid membrane to full interior X-ray.",
    focusPoint: [0.05, 0.12, 0.0],
    cameraOffset: [1.3, 0.85, 3.1],
  },
  {
    id: "nucleus",
    name: "Nucleus, pores & nucleolus",
    shortName: "Nucleus & NPCs",
    scaleLabel: "diameter ~8–10 µm",
    color: "#e07a5f",
    role: "Gene expression & chromatin hub",
    description:
      "Double-membrane nuclear envelope perforated by nuclear pore complexes (NPCs) regulating mRNA export, housing chromatin wisps and a dense glowing nucleolus where ribosomes assemble.",
    focusPoint: [-0.14, 0.06, 0.0],
    cameraOffset: [0.6, 0.45, 1.75],
  },
  {
    id: "er_golgi",
    name: "Rough ER (Nissl) & Golgi",
    shortName: "ER & Golgi",
    scaleLabel: "cisternae ~0.1–2 µm",
    color: "#c5a3ff",
    role: "Synthesize & sort membrane proteins",
    description:
      "Stacked rough endoplasmic reticulum folds studded with ribosome spheres synthesize ion channels and receptors; the curved Golgi apparatus sorts them into vesicles bound for the axon and dendrites.",
    focusPoint: [0.35, -0.35, 0.35],
    cameraOffset: [1.2, 0.15, 1.65],
  },
  {
    id: "mitochondria",
    name: "Mitochondria & inner cristae",
    shortName: "Mitochondria",
    scaleLabel: "length ~1–3 µm",
    color: "#57d9a3",
    role: "ATP power for Na⁺/K⁺ pumps",
    description:
      "Outer membrane encloses folded zig-zag inner cristae where oxidative phosphorylation produces ATP to continuously run Na⁺/K⁺-ATPase pumps that restore resting ionic gradients after spikes.",
    focusPoint: [0.62, 0.42, 0.38],
    cameraOffset: [0.72, 0.42, 1.1],
  },
  {
    id: "ais",
    name: "Axon hillock & AIS",
    shortName: "Hillock / AIS",
    scaleLabel: "length ~25–40 µm",
    color: "#ffd166",
    role: "Action potential trigger zone",
    description:
      "The tapered initial segment packs an extreme density of voltage-gated Nav1.6 sodium channels (ring arrays), making this the lowest-threshold site where every action potential initiates.",
    focusPoint: [1.55, -0.22, 0.02],
    cameraOffset: [0.25, 0.55, 1.85],
  },
  {
    id: "myelin",
    name: "Myelin lamellae (cutaway)",
    shortName: "Myelin wrap",
    scaleLabel: "sheath ~50–200 µm",
    color: "#82aaff",
    role: "Multilayer lipid insulation",
    description:
      "Concentric spiral wrappings of glial membrane (oligodendrocyte / Schwann cell). The cutaway end rings reveal multiple insulating lipid layers that slash capacitance and boost conduction speed.",
    focusPoint: [4.25, -0.36, 0.04],
    cameraOffset: [0.55, 0.55, 1.75],
  },
  {
    id: "node",
    name: "Node of Ranvier & Nav1.6",
    shortName: "Ranvier node",
    scaleLabel: "gap ~1 µm wide",
    color: "#ffe18a",
    role: "Saltatory spike regeneration",
    description:
      "Exposed unmyelinated axonal membrane between myelin sheaths crowded with Nav1.6 (gold-cyan) and Kv7.2 (violet) channels. Watch it ignite brightly as the action potential jumps along the fiber.",
    focusPoint: [3.26, -0.36, 0.04],
    cameraOffset: [0.22, 0.38, 1.15],
  },
  {
    id: "cytoskeleton",
    name: "Microtubules & axonal transport",
    shortName: "Transport tracks",
    scaleLabel: "tube ~25 nm",
    color: "#4fd6e8",
    role: "Kinesin cargo highway",
    description:
      "Luminous microtubule filaments span dendrites, soma, and axon. Tiny golden cargo vesicles glide anterogradely along these tracks carrying fresh mitochondria, proteins, and synaptic precursors.",
    focusPoint: [5.5, -0.25, 0.02],
    cameraOffset: [0.35, 0.48, 2.0],
  },
  {
    id: "synapse",
    name: "Synaptic cleft & vesicles",
    shortName: "Synaptic cleft",
    scaleLabel: "cleft ~20 nm",
    color: "#ff8ba7",
    role: "Quantal chemical transmission",
    description:
      "Presynaptic active zone filled with docked glutamate vesicles, flanking Ca²⁺ channels, and a local mitochondrion. During every spike, neurotransmitter crosses the cleft to bind opposing AMPA/NMDA receptors.",
    focusPoint: [9.55, -0.24, 0.0],
    cameraOffset: [0.3, 0.35, 2.25],
  },
];
