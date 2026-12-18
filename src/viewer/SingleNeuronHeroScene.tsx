import { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { CSS2DObject, CSS2DRenderer } from "three/examples/jsm/renderers/CSS2DRenderer.js";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { HERO_PARTS, type HeroPartId } from "../singleNeuronParts";
import { getHhGateRates, HH_CONSTANTS, rushLarsenStep } from "../simulation/hodgkinHuxley";

export type HeroLayers = {
  organelles: boolean;
  channels: boolean;
  myelin: boolean;
  cytoskeleton: boolean;
  labels: boolean;
};

export type HeroTelemetry = {
  voltage: number;
  terminalVoltage: number;
  m: number;
  h: number;
  n: number;
  iNa: number;
  iK: number;
  iLeak: number;
  timeMs: number;
  compartmentVoltages: Float32Array;
};

type Props = {
  selectedPart: HeroPartId;
  membraneOpacity: number;
  layers: HeroLayers;
  playing: boolean;
  zapSeq: number;
  stimCurrent: number;
  cameraCmd: { type: "zoom"; amount: number; seq: number } | { type: "reset"; seq: number } | null;
  onSelectPart: (part: HeroPartId) => void;
  onTelemetry: (data: HeroTelemetry) => void;
};

const COMPARTMENTS = 40;
const REST_AXON = new THREE.Color("#365070");
const DEPOL_AXON = new THREE.Color("#ffe385");
const PEAK_AXON = new THREE.Color("#ff6b96");
const HYP_AXON = new THREE.Color("#3b71ff");
const TEMP = new THREE.Color();

function makeRng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeLabel(text: string, color: string, pos: THREE.Vector3) {
  const el = document.createElement("div");
  el.className = "hero-micro-label";
  el.textContent = text;
  el.style.setProperty("--label-color", color);
  const obj = new CSS2DObject(el);
  obj.position.copy(pos);
  return obj;
}

/** Build detailed curved tapered myelin sheath with visible concentric spiral lamellae end caps! */
function buildLayeredMyelinSheath(
  axonCurve: THREE.CatmullRomCurve3,
  startT: number,
  endT: number,
  sheathGroup: THREE.Group,
  outerMat: THREE.Material,
  lamellaMat: THREE.Material,
  tag: (o: THREE.Object3D) => void,
) {
  const pts: THREE.Vector3[] = [];
  const segs = 12;
  for (let i = 0; i <= segs; i += 1) {
    pts.push(axonCurve.getPointAt(startT + (i / segs) * (endT - startT)));
  }
  const sub = new THREE.CatmullRomCurve3(pts);
  const frames = sub.computeFrenetFrames(segs, false);
  const radial = 18;
  const positions: number[] = [];
  const indices: number[] = [];

  for (let i = 0; i <= segs; i += 1) {
    const u = i / segs;
    const edge = Math.min(u, 1 - u);
    const bulge = Math.min(1, edge / 0.14);
    const r = 0.14 + 0.115 * Math.sin(bulge * Math.PI * 0.5);
    const c = sub.getPointAt(u);
    for (let j = 0; j <= radial; j += 1) {
      const ang = (j / radial) * Math.PI * 2;
      const nx = frames.normals[i].x * Math.cos(ang) + frames.binormals[i].x * Math.sin(ang);
      const ny = frames.normals[i].y * Math.cos(ang) + frames.binormals[i].y * Math.sin(ang);
      const nz = frames.normals[i].z * Math.cos(ang) + frames.binormals[i].z * Math.sin(ang);
      positions.push(c.x + nx * r, c.y + ny * r, c.z + nz * r);
      if (i < segs && j < radial) {
        const a = i * (radial + 1) + j;
        const b = a + radial + 1;
        indices.push(a, b, a + 1, b, b + 1, a + 1);
      }
    }
  }
  const outerGeo = new THREE.BufferGeometry();
  outerGeo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  outerGeo.setIndex(indices);
  outerGeo.computeVertexNormals();
  const outerMesh = new THREE.Mesh(outerGeo, outerMat);
  tag(outerMesh);
  sheathGroup.add(outerMesh);

  // Add visible concentric inner lamellae rings at both cutaway ends!
  const endTs = [0.06, 0.94];
  const lamellaRadii = [0.145, 0.18, 0.215];
  for (const et of endTs) {
    const pos = sub.getPointAt(et);
    const tan = sub.getTangentAt(et);
    for (const lr of lamellaRadii) {
      const ringGeo = new THREE.TorusGeometry(lr, 0.0085, 8, 22);
      const ring = new THREE.Mesh(ringGeo, lamellaMat);
      ring.position.copy(pos);
      ring.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), tan);
      tag(ring);
      sheathGroup.add(ring);
    }
  }
}

export default function SingleNeuronHeroScene({
  selectedPart,
  membraneOpacity,
  layers,
  playing,
  zapSeq,
  stimCurrent,
  cameraCmd,
  onSelectPart,
  onTelemetry,
}: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const onSelectRef = useRef(onSelectPart);
  const onTelemRef = useRef(onTelemetry);
  onSelectRef.current = onSelectPart;
  onTelemRef.current = onTelemetry;

  const optsRef = useRef({ membraneOpacity, layers, playing, stimCurrent });
  optsRef.current = { membraneOpacity, layers, playing, stimCurrent };

  // Live 40-compartment Hodgkin–Huxley state right inside the single neuron!
  const hhRef = useRef({
    v: new Float64Array(COMPARTMENTS).fill(-65),
    nextV: new Float64Array(COMPARTMENTS),
    m: new Float64Array(COMPARTMENTS),
    h: new Float64Array(COMPARTMENTS),
    n: new Float64Array(COMPARTMENTS),
    disp: new Float32Array(COMPARTMENTS).fill(-65),
    timeMs: 0,
    zapRemainingMs: 10, // fire an introductory action potential on load!
    stimVal: 26,
    lastINa: 0,
    lastIK: 0,
    lastILeak: 0,
  });

  const handleRef = useRef<{
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    flyTo: { target: THREE.Vector3; position: THREE.Vector3 } | null;
    flyToPart: (part: HeroPartId) => void;
    somaMat: THREE.MeshPhysicalMaterial;
    organelleGroup: THREE.Group;
    channelGroup: THREE.Group;
    myelinGroup: THREE.Group;
    cytoskeletonGroup: THREE.Group;
    labelGroup: CSS2DObject[];
  } | null>(null);

  useEffect(() => {
    const rates = getHhGateRates(-65);
    const hh = hhRef.current;
    hh.m.fill(rates.m.alpha / (rates.m.alpha + rates.m.beta));
    hh.h.fill(rates.h.alpha / (rates.h.alpha + rates.h.beta));
    hh.n.fill(rates.n.alpha / (rates.n.alpha + rates.n.beta));
  }, []);

  useEffect(() => {
    if (zapSeq === 0) return;
    hhRef.current.zapRemainingMs = 3.2;
    hhRef.current.stimVal = stimCurrent;
  }, [zapSeq, stimCurrent]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(40, 1, 0.04, 120);
    camera.position.set(2.4, 3.8, 17.5);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.24;
    renderer.setClearColor(0x000000, 0);
    renderer.domElement.className = "neuron-canvas";
    container.appendChild(renderer.domElement);

    const labelRenderer = new CSS2DRenderer();
    labelRenderer.domElement.className = "label-layer";
    container.appendChild(labelRenderer.domElement);

    // Museum-grade studio lighting
    scene.add(new THREE.AmbientLight("#b2c6e2", 1.15));
    const key = new THREE.DirectionalLight("#fff2de", 3.1);
    key.position.set(-8, 12, 14);
    scene.add(key);
    const rim1 = new THREE.PointLight("#4ce5cf", 42, 40);
    rim1.position.set(-6, 4, -5);
    scene.add(rim1);
    const rim2 = new THREE.PointLight("#a88eff", 36, 40);
    rim2.position.set(8, -3, -4);
    scene.add(rim2);
    const cleftLight = new THREE.PointLight("#ff8ba7", 18, 12);
    cleftLight.position.set(9.6, 0.4, 1.8);
    scene.add(cleftLight);

    const root = new THREE.Group();
    scene.add(root);

    const rng = makeRng(1337);
    const ownedGeos: THREE.BufferGeometry[] = [];
    const ownedMats: THREE.Material[] = [];
    const trackGeo = <T extends THREE.BufferGeometry>(g: T): T => { ownedGeos.push(g); return g; };
    const trackMat = <T extends THREE.Material>(m: T): T => { ownedMats.push(m); return m; };
    const tagPart = (obj: THREE.Object3D, part: HeroPartId) => {
      obj.userData.heroPart = part;
      return obj;
    };

    // =========================================================================
    // 1. SOMA PLASMA MEMBRANE (Glassmorphic translucent shell + cutaway!)
    // =========================================================================
    const somaGeo = trackGeo(new THREE.IcosahedronGeometry(1.18, 5));
    somaGeo.scale(1.06, 0.94, 0.92);
    const somaMat = trackMat(
      new THREE.MeshPhysicalMaterial({
        color: "#f5b96e",
        roughness: 0.24,
        metalness: 0.04,
        clearcoat: 0.85,
        clearcoatRoughness: 0.16,
        transparent: true,
        opacity: optsRef.current.membraneOpacity,
        depthWrite: false,
        emissive: "#f5b96e",
        emissiveIntensity: 0.08,
      }),
    );
    const somaMesh = new THREE.Mesh(somaGeo, somaMat);
    tagPart(somaMesh, "membrane");
    somaMesh.renderOrder = 2;
    root.add(somaMesh);

    // Subtle membrane wireframe shimmer when zoomed in
    const memWireMat = trackMat(
      new THREE.MeshBasicMaterial({
        color: "#ffd99a",
        wireframe: true,
        transparent: true,
        opacity: 0.045,
        depthWrite: false,
      }),
    );
    const memWire = new THREE.Mesh(somaGeo, memWireMat);
    memWire.scale.setScalar(1.004);
    root.add(memWire);

    // =========================================================================
    // 2. VOLTAGE-GATED Na⁺ / K⁺ CHANNELS EMBEDDED ON SOMA MEMBRANE
    // =========================================================================
    const channelGroup = new THREE.Group();
    root.add(channelGroup);
    const navMat = trackMat(new THREE.MeshStandardMaterial({ color: "#64f0e0", emissive: "#3bd6c6", emissiveIntensity: 0.35, roughness: 0.25 }));
    const kvMat = trackMat(new THREE.MeshStandardMaterial({ color: "#c29dff", emissive: "#9366ff", emissiveIntensity: 0.32, roughness: 0.25 }));
    const chGeo = trackGeo(new THREE.TorusGeometry(0.055, 0.022, 8, 14));
    for (let i = 0; i < 34; i += 1) {
      const phi = Math.acos(1 - 2 * ((i + 0.5) / 34));
      const theta = Math.PI * (1 + Math.sqrt(5)) * i;
      const nx = Math.sin(phi) * Math.cos(theta) * 1.24;
      const ny = Math.cos(phi) * 1.1;
      const nz = Math.sin(phi) * Math.sin(theta) * 1.08;
      // Avoid crowding axon hillock exit
      if (nx > 0.92 && Math.abs(ny + 0.18) < 0.45) continue;
      const isNa = i % 3 !== 0;
      const mat = isNa ? navMat : kvMat;
      const pore = new THREE.Mesh(chGeo, mat);
      pore.position.set(nx, ny, nz);
      pore.lookAt(nx * 2, ny * 2, nz * 2);
      tagPart(pore, "membrane");
      channelGroup.add(pore);
    }

    // =========================================================================
    // 3. INTERNAL SOMA ORGANELLES (Nucleus + NPCs, Rough ER + Ribosomes, Golgi, Mitochondria + Cristae!)
    // =========================================================================
    const organelleGroup = new THREE.Group();
    root.add(organelleGroup);

    // Nucleus envelope + Nuclear Pore Complexes (NPCs)
    const nucGeo = trackGeo(new THREE.SphereGeometry(0.46, 36, 28));
    const nucMat = trackMat(
      new THREE.MeshPhysicalMaterial({
        color: "#d97b59",
        roughness: 0.36,
        clearcoat: 0.5,
        transparent: true,
        opacity: 0.68,
        emissive: "#8a3622",
        emissiveIntensity: 0.25,
        depthWrite: false,
      }),
    );
    const nucleus = new THREE.Mesh(nucGeo, nucMat);
    nucleus.position.set(-0.14, 0.06, 0);
    tagPart(nucleus, "nucleus");
    organelleGroup.add(nucleus);

    // Nucleolus inside nucleus
    const nclGeo = trackGeo(new THREE.SphereGeometry(0.155, 22, 18));
    const nclMat = trackMat(new THREE.MeshStandardMaterial({ color: "#ffc28f", emissive: "#ff8c52", emissiveIntensity: 0.68, roughness: 0.25 }));
    const nucleolus = new THREE.Mesh(nclGeo, nclMat);
    nucleolus.position.set(-0.08, 0.09, 0.05);
    tagPart(nucleolus, "nucleus");
    organelleGroup.add(nucleolus);

    // Chromatin wisps inside nucleus
    const chromMat = trackMat(new THREE.MeshBasicMaterial({ color: "#ffb08a", transparent: true, opacity: 0.35 }));
    for (let i = 0; i < 6; i += 1) {
      const pts: THREE.Vector3[] = [];
      for (let p = 0; p < 5; p += 1) {
        pts.push(new THREE.Vector3((rng() - 0.5) * 0.58, (rng() - 0.5) * 0.58, (rng() - 0.5) * 0.58));
      }
      const cGeo = trackGeo(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 16, 0.012, 5, false));
      const wisp = new THREE.Mesh(cGeo, chromMat);
      wisp.position.copy(nucleus.position);
      organelleGroup.add(wisp);
    }

    // 26 Nuclear Pore Complexes (NPCs) scattered symmetrically on nuclear envelope
    const npcGeo = trackGeo(new THREE.TorusGeometry(0.036, 0.011, 7, 12));
    const npcMat = trackMat(new THREE.MeshStandardMaterial({ color: "#ffda99", emissive: "#e88a4a", emissiveIntensity: 0.5, roughness: 0.3 }));
    for (let i = 0; i < 26; i += 1) {
      const phi = Math.acos(1 - 2 * ((i + 0.5) / 26));
      const theta = Math.PI * (1 + Math.sqrt(5)) * i;
      const dx = Math.sin(phi) * Math.cos(theta) * 0.465;
      const dy = Math.cos(phi) * 0.465;
      const dz = Math.sin(phi) * Math.sin(theta) * 0.465;
      const npc = new THREE.Mesh(npcGeo, npcMat);
      npc.position.set(nucleus.position.x + dx, nucleus.position.y + dy, nucleus.position.z + dz);
      npc.lookAt(nucleus.position.x + dx * 2, nucleus.position.y + dy * 2, nucleus.position.z + dz * 2);
      tagPart(npc, "nucleus");
      organelleGroup.add(npc);
    }

    // Rough Endoplasmic Reticulum (Nissl bodies) + studded Ribosome spheres!
    const erMat = trackMat(new THREE.MeshStandardMaterial({ color: "#c5a3ff", emissive: "#6b47a8", emissiveIntensity: 0.36, roughness: 0.45 }));
    const riboMat = trackMat(new THREE.MeshStandardMaterial({ color: "#ffe39c", emissive: "#ffb347", emissiveIntensity: 0.55, roughness: 0.25 }));
    const riboGeo = trackGeo(new THREE.SphereGeometry(0.019, 6, 5));
    const erSpecs = [
      { r: 0.58, arc: 1.5, rx: 0.3, ry: 0.2, rz: -0.4 },
      { r: 0.65, arc: 1.35, rx: -0.5, ry: 1.2, rz: 0.6 },
      { r: 0.62, arc: 1.6, rx: 1.0, ry: -0.8, rz: 0.2 },
      { r: 0.7, arc: 1.2, rx: -0.9, ry: 0.4, rz: 1.3 },
      { r: 0.56, arc: 1.3, rx: 0.2, ry: -1.6, rz: -0.7 },
    ];
    for (const sp of erSpecs) {
      const geo = trackGeo(new THREE.TorusGeometry(sp.r, 0.036, 9, 28, Math.PI * sp.arc));
      const cisterna = new THREE.Mesh(geo, erMat);
      cisterna.position.copy(nucleus.position);
      cisterna.rotation.set(sp.rx, sp.ry, sp.rz);
      tagPart(cisterna, "er_golgi");
      organelleGroup.add(cisterna);

      // Stud ribosomes along each ER fold!
      for (let b = 0; b < 9; b += 1) {
        const ang = (b / 8) * Math.PI * sp.arc;
        const rib = new THREE.Mesh(riboGeo, riboMat);
        rib.position.set(
          Math.cos(ang) * (sp.r + 0.045),
          Math.sin(ang) * (sp.r + 0.045),
          (b % 2 === 0 ? 1 : -1) * 0.028,
        );
        tagPart(rib, "er_golgi");
        cisterna.add(rib);
      }
    }

    // Golgi Apparatus (stacked curved pancake cisternae near hillock base!)
    const golgiMat = trackMat(new THREE.MeshStandardMaterial({ color: "#76d7ff", emissive: "#2889b8", emissiveIntensity: 0.4, roughness: 0.35 }));
    const golgiGroup = new THREE.Group();
    golgiGroup.position.set(0.35, -0.35, 0.35);
    golgiGroup.rotation.set(0.4, 0.65, -0.5);
    for (let s = 0; s < 5; s += 1) {
      const gGeo = trackGeo(new THREE.TorusGeometry(0.14 + s * 0.028, 0.022, 8, 18, Math.PI * 0.85));
      const stack = new THREE.Mesh(gGeo, golgiMat);
      stack.position.z = s * 0.038;
      tagPart(stack, "er_golgi");
      golgiGroup.add(stack);
    }
    organelleGroup.add(golgiGroup);

    // 8 Ultra-Detailed Mitochondria (translucent outer capsule + zig-zagging glowing inner cristae!)
    const mitoOuterGeo = trackGeo(new THREE.CapsuleGeometry(0.085, 0.21, 7, 14));
    const mitoOuterMat = trackMat(
      new THREE.MeshPhysicalMaterial({
        color: "#4de0a6",
        roughness: 0.28,
        transparent: true,
        opacity: 0.56,
        emissive: "#1b9c6e",
        emissiveIntensity: 0.34,
        depthWrite: false,
      }),
    );
    const cristaePts: THREE.Vector3[] = [];
    for (let k = 0; k <= 8; k += 1) {
      cristaePts.push(new THREE.Vector3((k % 2 === 0 ? -1 : 1) * 0.044, -0.115 + (k / 8) * 0.23, 0));
    }
    const cristaeGeo = trackGeo(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(cristaePts), 24, 0.011, 5, false));
    const cristaeMat = trackMat(new THREE.MeshStandardMaterial({ color: "#b0ffdf", emissive: "#57f2b5", emissiveIntensity: 0.72, roughness: 0.2 }));

    const addMito = (pos: THREE.Vector3, rot: THREE.Euler, scale = 1) => {
      const mg = new THREE.Group();
      mg.position.copy(pos);
      mg.rotation.copy(rot);
      mg.scale.setScalar(scale);
      const outer = new THREE.Mesh(mitoOuterGeo, mitoOuterMat);
      tagPart(outer, "mitochondria");
      mg.add(outer);
      const inner = new THREE.Mesh(cristaeGeo, cristaeMat);
      tagPart(inner, "mitochondria");
      mg.add(inner);
      organelleGroup.add(mg);
    };

    const mitoSpecs: Array<[number, number, number, number, number, number]> = [
      [0.62, 0.42, 0.38, 0.6, 0.3, 0.8],
      [-0.72, -0.32, 0.36, -0.7, 0.9, 0.2],
      [0.32, -0.56, -0.44, 1.1, 0.4, -0.5],
      [-0.45, 0.62, -0.35, 0.3, -0.7, 0.9],
      [0.74, -0.12, -0.38, -0.3, 0.5, 1.1],
      [-0.82, 0.28, -0.25, 0.8, -0.4, -0.6],
      [0.08, 0.72, 0.25, 1.4, 0.2, 0.4],
      [-0.18, -0.72, 0.28, -0.4, 1.2, 0.5],
    ];
    for (const [mx, my, mz, rx, ry, rz] of mitoSpecs) {
      addMito(new THREE.Vector3(mx, my, mz), new THREE.Euler(rx, ry, rz), 0.92);
    }

    // =========================================================================
    // 4. DENDRITIC ARBOR + 70+ MUSHROOM SPINES WITH AMPA PSD-95 CAPS
    // =========================================================================
    const branchGeos: THREE.BufferGeometry[] = [];
    const spineNeckGeos: THREE.BufferGeometry[] = [];
    const spinePsdGeos: THREE.BufferGeometry[] = [];
    const neckBase = trackGeo(new THREE.CylinderGeometry(0.014, 0.02, 0.09, 6));
    const headBase = trackGeo(new THREE.SphereGeometry(0.042, 8, 6));
    const capBase = trackGeo(new THREE.CylinderGeometry(0.038, 0.038, 0.016, 8));
    const up = new THREE.Vector3(0, 1, 0);
    const tMat4 = new THREE.Matrix4();
    const tQuat = new THREE.Quaternion();
    const tScale = new THREE.Vector3(1, 1, 1);

    const growDend = (start: THREE.Vector3, dir: THREE.Vector3, len: number, rad: number, depth: number) => {
      const axis = dir.clone().normalize();
      const end = start.clone().addScaledVector(axis, len);
      const bend = new THREE.Vector3((rng() - 0.5) * len * 0.22, (rng() - 0.5) * len * 0.18, (rng() - 0.5) * len * 0.18);
      const mid = start.clone().lerp(end, 0.5).add(bend);
      const curve = new THREE.CatmullRomCurve3([start, mid, end]);
      const segs = depth >= 2 ? 10 : 7;
      const radial = depth >= 2 ? 8 : 6;
      const frames = curve.computeFrenetFrames(segs, false);
      const pos: number[] = [];
      const idx: number[] = [];
      for (let i = 0; i <= segs; i += 1) {
        const u = i / segs;
        const p = curve.getPointAt(u);
        const rr = rad * Math.max(0.22, 1 - u * 0.68);
        for (let j = 0; j <= radial; j += 1) {
          const ang = (j / radial) * Math.PI * 2;
          pos.push(
            p.x + (frames.normals[i].x * Math.cos(ang) + frames.binormals[i].x * Math.sin(ang)) * rr,
            p.y + (frames.normals[i].y * Math.cos(ang) + frames.binormals[i].y * Math.sin(ang)) * rr,
            p.z + (frames.normals[i].z * Math.cos(ang) + frames.binormals[i].z * Math.sin(ang)) * rr,
          );
          if (i < segs && j < radial) {
            const a = i * (radial + 1) + j;
            const b = a + radial + 1;
            idx.push(a, b, a + 1, b, b + 1, a + 1);
          }
        }
      }
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
      g.setIndex(idx);
      g.computeVertexNormals();
      branchGeos.push(g);

      if (depth <= 1) {
        const count = depth === 0 ? 5 : 4;
        const ref = Math.abs(axis.y) < 0.85 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(0, 0, 1);
        const side = new THREE.Vector3().crossVectors(axis, ref).normalize();
        for (let s = 0; s < count; s += 1) {
          const u = 0.2 + (s / count) * 0.7;
          const pt = curve.getPointAt(u);
          const ang = rng() * Math.PI * 2;
          const out = side.clone().multiplyScalar(Math.cos(ang)).addScaledVector(ref, Math.sin(ang)).normalize();
          tQuat.setFromUnitVectors(up, out);
          const neckPos = pt.clone().addScaledVector(out, rad * (1 - u * 0.5) + 0.038);
          tMat4.compose(neckPos, tQuat, tScale);
          const ng = neckBase.clone(); ng.applyMatrix4(tMat4); spineNeckGeos.push(ng);
          const headPos = neckPos.clone().addScaledVector(out, 0.055);
          tMat4.compose(headPos, tQuat, tScale);
          const hg = headBase.clone(); hg.applyMatrix4(tMat4); spineNeckGeos.push(hg);
          const capPos = headPos.clone().addScaledVector(out, 0.038);
          tMat4.compose(capPos, tQuat, tScale);
          const cg = capBase.clone(); cg.applyMatrix4(tMat4); spinePsdGeos.push(cg);
        }
      }

      if (depth <= 0) return;
      const ref = Math.abs(axis.y) < 0.88 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(0, 0, 1);
      const side = new THREE.Vector3().crossVectors(axis, ref).normalize();
      for (let c = 0; c < 2; c += 1) {
        const sp = c === 0 ? -1 : 1;
        const nextDir = axis.clone().addScaledVector(side, sp * (0.4 + rng() * 0.22)).addScaledVector(ref, (rng() - 0.5) * 0.4).normalize();
        growDend(end, nextDir, len * (0.64 + rng() * 0.1), rad * 0.62, depth - 1);
      }
    };

    const trunks = [
      { dir: new THREE.Vector3(-0.88, 0.46, 0.12), len: 2.1, rad: 0.21, d: 2 }, // Prominent apical trunk
      { dir: new THREE.Vector3(-0.78, -0.45, 0.25), len: 1.55, rad: 0.16, d: 2 },
      { dir: new THREE.Vector3(-0.45, 0.78, -0.35), len: 1.5, rad: 0.15, d: 2 },
      { dir: new THREE.Vector3(-0.35, -0.78, -0.3), len: 1.45, rad: 0.15, d: 2 },
      { dir: new THREE.Vector3(-0.55, 0.1, 0.78), len: 1.4, rad: 0.14, d: 2 },
      { dir: new THREE.Vector3(-0.52, -0.05, -0.82), len: 1.4, rad: 0.14, d: 2 },
    ];
    for (const tr of trunks) {
      const start = tr.dir.clone().normalize().multiplyScalar(0.95);
      growDend(start, tr.dir, tr.len, tr.rad, tr.d);
    }

    const dendMat = trackMat(new THREE.MeshStandardMaterial({ color: "#64d7c5", roughness: 0.4, emissive: "#238a7a", emissiveIntensity: 0.14 }));
    const mergedBranches = mergeGeometries(branchGeos, false);
    if (mergedBranches) { trackGeo(mergedBranches); root.add(tagPart(new THREE.Mesh(mergedBranches, dendMat), "spines")); }
    branchGeos.forEach((g) => g.dispose());

    const spineMat = trackMat(new THREE.MeshStandardMaterial({ color: "#8df7e4", roughness: 0.3, emissive: "#3dcab4", emissiveIntensity: 0.26 }));
    const mergedSpines = mergeGeometries(spineNeckGeos, false);
    if (mergedSpines) { trackGeo(mergedSpines); root.add(tagPart(new THREE.Mesh(mergedSpines, spineMat), "spines")); }
    spineNeckGeos.forEach((g) => g.dispose());

    const psdMat = trackMat(new THREE.MeshStandardMaterial({ color: "#ffda7d", roughness: 0.22, emissive: "#ffb340", emissiveIntensity: 0.6 }));
    const mergedPsd = mergeGeometries(spinePsdGeos, false);
    if (mergedPsd) { trackGeo(mergedPsd); root.add(tagPart(new THREE.Mesh(mergedPsd, psdMat), "spines")); }
    spinePsdGeos.forEach((g) => g.dispose());

    // =========================================================================
    // 5. AXON HILLOCK, AIS (DENSE Nav1.6 RINGS) & 40-COMPARTMENT HH AXON
    // =========================================================================
    const axonCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(1.12, -0.2, 0),
      new THREE.Vector3(2.4, -0.32, 0.04),
      new THREE.Vector3(4.2, -0.38, 0.06),
      new THREE.Vector3(6.2, -0.22, -0.02),
      new THREE.Vector3(8.0, -0.26, 0.02),
      new THREE.Vector3(9.0, -0.24, 0),
    ]);

    const hillockGeo = trackGeo(new THREE.ConeGeometry(0.42, 0.96, 22, 1, false));
    hillockGeo.rotateZ(-Math.PI / 2);
    const hillockMat = trackMat(new THREE.MeshStandardMaterial({ color: "#ffd166", emissive: "#ffb830", emissiveIntensity: 0.2, roughness: 0.3 }));
    const hillock = new THREE.Mesh(hillockGeo, hillockMat);
    hillock.position.set(1.38, -0.21, 0);
    hillock.rotation.z = -0.1;
    tagPart(hillock, "ais");
    root.add(hillock);

    // Dense AIS Nav1.6 ion-channel ring bands!
    const aisRingGeo = trackGeo(new THREE.TorusGeometry(0.145, 0.018, 8, 18));
    const aisMats: THREE.MeshStandardMaterial[] = [];
    for (let i = 0; i < 6; i += 1) {
      const t = 0.04 + i * 0.018;
      const p = axonCurve.getPointAt(t);
      const tan = axonCurve.getTangentAt(t);
      const m = trackMat(new THREE.MeshStandardMaterial({ color: "#ffe18a", emissive: "#ffbe40", emissiveIntensity: 0.35, roughness: 0.2 }));
      const ring = new THREE.Mesh(aisRingGeo, m);
      ring.position.copy(p);
      ring.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), tan);
      tagPart(ring, "ais");
      root.add(ring);
      aisMats.push(m);
    }

    // 40-compartment live HH axon core
    const axonMats: THREE.MeshStandardMaterial[] = [];
    for (let c = 0; c < COMPARTMENTS; c += 1) {
      const t0 = c / COMPARTMENTS;
      const t1 = (c + 1) / COMPARTMENTS;
      const segCurve = new THREE.CatmullRomCurve3([
        axonCurve.getPointAt(t0),
        axonCurve.getPointAt((t0 + t1) * 0.5),
        axonCurve.getPointAt(t1),
      ]);
      const g = trackGeo(new THREE.TubeGeometry(segCurve, 5, 0.105, 11, false));
      const m = trackMat(new THREE.MeshStandardMaterial({ color: REST_AXON, emissive: REST_AXON, emissiveIntensity: 0.12, roughness: 0.32 }));
      const mesh = new THREE.Mesh(g, m);
      tagPart(mesh, "myelin");
      root.add(mesh);
      axonMats.push(m);
    }

    // =========================================================================
    // 6. LAYERED MYELIN LAMELLAE + EXPOSED NODES OF RANVIER (Nav1.6 & Kv7.2)
    // =========================================================================
    const myelinGroup = new THREE.Group();
    root.add(myelinGroup);
    const myelinOuterMat = trackMat(
      new THREE.MeshPhysicalMaterial({
        color: "#6ea0ff",
        roughness: 0.22,
        clearcoat: 0.9,
        clearcoatRoughness: 0.14,
        transparent: true,
        opacity: 0.48,
        depthWrite: false,
        emissive: "#3b6fd9",
        emissiveIntensity: 0.14,
      }),
    );
    const lamellaMat = trackMat(
      new THREE.MeshStandardMaterial({
        color: "#a8c7ff",
        emissive: "#5b8eff",
        emissiveIntensity: 0.38,
        roughness: 0.3,
      }),
    );

    const sheathRanges: Array<[number, number]> = [
      [0.14, 0.27],
      [0.31, 0.45],
      [0.49, 0.63],
      [0.67, 0.81],
      [0.85, 0.96],
    ];
    for (const [s0, s1] of sheathRanges) {
      buildLayeredMyelinSheath(axonCurve, s0, s1, myelinGroup, myelinOuterMat, lamellaMat, (o) => tagPart(o, "myelin"));
    }

    // Nodes of Ranvier between myelin sheaths studded with Nav1.6 & Kv7.2 rings
    const nodeGeo = trackGeo(new THREE.TorusGeometry(0.125, 0.028, 10, 20));
    const nodeKvGeo = trackGeo(new THREE.TorusGeometry(0.122, 0.018, 8, 18));
    const nodeMats: Array<{ mat: THREE.MeshStandardMaterial; comp: number }> = [];
    for (let i = 0; i < sheathRanges.length - 1; i += 1) {
      const nt = (sheathRanges[i][1] + sheathRanges[i + 1][0]) * 0.5;
      const pos = axonCurve.getPointAt(nt);
      const tan = axonCurve.getTangentAt(nt);
      const comp = Math.min(COMPARTMENTS - 1, Math.floor(nt * COMPARTMENTS));
      const nm = trackMat(new THREE.MeshStandardMaterial({ color: "#ffe18a", emissive: "#ffc94d", emissiveIntensity: 0.3, roughness: 0.2 }));
      const navRing = new THREE.Mesh(nodeGeo, nm);
      navRing.position.copy(pos);
      navRing.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), tan);
      tagPart(navRing, "node");
      root.add(navRing);
      nodeMats.push({ mat: nm, comp });

      const kvRing = new THREE.Mesh(nodeKvGeo, kvMat);
      kvRing.position.copy(axonCurve.getPointAt(nt + 0.011));
      kvRing.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), tan);
      tagPart(kvRing, "node");
      root.add(kvRing);
    }

    // =========================================================================
    // 7. MICROTUBULE CYTOSKELETON & ANIMATED KINESIN CARGO TRANSPORT
    // =========================================================================
    const cytoskeletonGroup = new THREE.Group();
    root.add(cytoskeletonGroup);
    const mtMat = trackMat(new THREE.MeshBasicMaterial({ color: "#4fd6e8", transparent: true, opacity: 0.42 }));
    for (let track = 0; track < 3; track += 1) {
      const ang = (track / 3) * Math.PI * 2;
      const pts: THREE.Vector3[] = [];
      for (let i = 0; i <= 16; i += 1) {
        const p = axonCurve.getPointAt(i / 16);
        pts.push(new THREE.Vector3(p.x, p.y + Math.cos(ang) * 0.055, p.z + Math.sin(ang) * 0.055));
      }
      const mtGeo = trackGeo(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 42, 0.012, 5, false));
      const mesh = new THREE.Mesh(mtGeo, mtMat);
      tagPart(mesh, "cytoskeleton");
      cytoskeletonGroup.add(mesh);
    }
    const cargoGeo = trackGeo(new THREE.SphereGeometry(0.036, 9, 7));
    const cargoMat = trackMat(new THREE.MeshStandardMaterial({ color: "#ffdf8c", emissive: "#ffb536", emissiveIntensity: 0.9, roughness: 0.2 }));
    const cargoItems: Array<{ mesh: THREE.Mesh; phase: number; speed: number; offsetAngle: number }> = [];
    for (let i = 0; i < 6; i += 1) {
      const m = new THREE.Mesh(cargoGeo, cargoMat);
      tagPart(m, "cytoskeleton");
      cytoskeletonGroup.add(m);
      cargoItems.push({ mesh: m, phase: i / 6, speed: 0.09 + rng() * 0.04, offsetAngle: (i % 3) * ((Math.PI * 2) / 3) });
    }

    // =========================================================================
    // 8. ULTRA-DETAILED SYNAPTIC TERMINAL, BOUTON, 20 nm CLEFT & POSTSYNAPTIC SPINE!
    // =========================================================================
    const synGroup = new THREE.Group();
    synGroup.position.set(9.0, -0.24, 0);
    root.add(synGroup);

    // Secondary collateral terminal branches for organic realism
    const secMat = trackMat(new THREE.MeshStandardMaterial({ color: "#ff8ba7", emissive: "#d14b6d", emissiveIntensity: 0.16, roughness: 0.35 }));
    for (const dir of [new THREE.Vector3(0.4, 0.85, 0.35), new THREE.Vector3(0.45, -0.82, -0.32)]) {
      const end = dir.clone().multiplyScalar(0.95);
      const c = new THREE.CatmullRomCurve3([new THREE.Vector3(0, 0, 0), end.clone().multiplyScalar(0.55), end]);
      const g = trackGeo(new THREE.TubeGeometry(c, 10, 0.048, 8, false));
      synGroup.add(tagPart(new THREE.Mesh(g, secMat), "synapse"));
      const b = new THREE.Mesh(trackGeo(new THREE.SphereGeometry(0.16, 14, 12)), secMat);
      b.position.copy(end);
      synGroup.add(tagPart(b, "synapse"));
    }

    // HERO Presynaptic Bouton (translucent so docked vesicles & mitochondrion shine inside!)
    const boutonGeo = trackGeo(new THREE.SphereGeometry(0.42, 32, 24));
    boutonGeo.scale(1.18, 0.92, 0.95);
    const boutonMat = trackMat(
      new THREE.MeshPhysicalMaterial({
        color: "#ff8ba7",
        roughness: 0.25,
        clearcoat: 0.75,
        transparent: true,
        opacity: 0.44,
        depthWrite: false,
        emissive: "#ff668e",
        emissiveIntensity: 0.18,
      }),
    );
    const heroBouton = new THREE.Mesh(boutonGeo, boutonMat);
    heroBouton.position.set(0.32, 0, 0);
    tagPart(heroBouton, "synapse");
    synGroup.add(heroBouton);

    // Local mitochondrion powering vesicle recycling inside the bouton!
    const bMito = new THREE.Mesh(trackGeo(new THREE.CapsuleGeometry(0.06, 0.15, 6, 10)), mitoOuterMat);
    bMito.position.set(0.16, 0.18, -0.05);
    bMito.rotation.set(0.4, 0.3, 1.1);
    tagPart(bMito, "synapse");
    synGroup.add(bMito);

    // 16 Synaptic Vesicles (some docked at active zone x ≈ 0.7!)
    const vesGeo = trackGeo(new THREE.SphereGeometry(0.048, 12, 10));
    const vesMat = trackMat(new THREE.MeshStandardMaterial({ color: "#ffe29c", emissive: "#ffaa33", emissiveIntensity: 0.65, roughness: 0.2 }));
    for (let i = 0; i < 16; i += 1) {
      const docked = i < 6;
      const vx = docked ? 0.66 + rng() * 0.06 : 0.25 + rng() * 0.34;
      const vy = (rng() - 0.5) * (docked ? 0.38 : 0.42);
      const vz = (rng() - 0.5) * (docked ? 0.38 : 0.42);
      const ves = new THREE.Mesh(vesGeo, vesMat);
      ves.position.set(vx, vy, vz);
      tagPart(ves, "synapse");
      synGroup.add(ves);
    }

    // Flanking voltage-gated Ca²⁺ channel rings at presynaptic active zone
    const caGeo = trackGeo(new THREE.TorusGeometry(0.032, 0.01, 7, 12));
    const caMat = trackMat(new THREE.MeshStandardMaterial({ color: "#72f5ff", emissive: "#22d3ee", emissiveIntensity: 0.7, roughness: 0.2 }));
    for (let i = 0; i < 6; i += 1) {
      const ang = (i / 6) * Math.PI * 2;
      const pore = new THREE.Mesh(caGeo, caMat);
      pore.position.set(0.79, Math.cos(ang) * 0.24, Math.sin(ang) * 0.24);
      pore.rotation.y = Math.PI / 2;
      synGroup.add(pore);
    }

    // Animated neurotransmitter molecules crossing the 20 nm synaptic cleft!
    const ntGeo = trackGeo(new THREE.SphereGeometry(0.022, 8, 6));
    const ntMat = trackMat(new THREE.MeshBasicMaterial({ color: "#fff09e", transparent: true, opacity: 0.85 }));
    const ntParticles: Array<{ mesh: THREE.Mesh; u: number; y: number; z: number; speed: number }> = [];
    for (let i = 0; i < 18; i += 1) {
      const m = new THREE.Mesh(ntGeo, ntMat);
      const y = (rng() - 0.5) * 0.34;
      const z = (rng() - 0.5) * 0.34;
      m.position.set(0.82, y, z);
      synGroup.add(m);
      ntParticles.push({ mesh: m, u: rng(), y, z, speed: 0.5 + rng() * 0.45 });
    }

    // Opposing Postsynaptic Dendritic Spine + AMPA/NMDA Receptor Tetramers!
    const postMat = trackMat(new THREE.MeshPhysicalMaterial({ color: "#64d7c5", roughness: 0.32, clearcoat: 0.55, emissive: "#229684", emissiveIntensity: 0.16 }));
    const postHeadGeo = trackGeo(new THREE.SphereGeometry(0.36, 26, 20));
    postHeadGeo.scale(0.82, 0.96, 0.96);
    const postHead = new THREE.Mesh(postHeadGeo, postMat);
    postHead.position.set(1.26, 0, 0);
    tagPart(postHead, "synapse");
    synGroup.add(postHead);

    const postNeck = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.11, 0.15, 0.65, 14)), postMat);
    postNeck.rotation.z = Math.PI / 2;
    postNeck.position.set(1.66, 0, 0);
    synGroup.add(postNeck);

    // Glowing AMPA/NMDA receptor complexes studded on PSD
    const recGeo = trackGeo(new THREE.BoxGeometry(0.05, 0.055, 0.055));
    const recMat = trackMat(new THREE.MeshStandardMaterial({ color: "#80e5ff", emissive: "#38bdf8", emissiveIntensity: 0.55, roughness: 0.25 }));
    for (let i = 0; i < 9; i += 1) {
      const ang = (i / 9) * Math.PI * 2;
      const rad = i === 0 ? 0 : 0.16;
      const rMesh = new THREE.Mesh(recGeo, recMat);
      rMesh.position.set(0.96, Math.cos(ang) * rad, Math.sin(ang) * rad);
      synGroup.add(rMesh);
    }

    // Floating crisp CSS2D micro-labels
    const labelSpecs: Array<{ text: string; color: string; at: THREE.Vector3 }> = [
      { text: "DENDRITIC SPINES", color: "#64d7c5", at: new THREE.Vector3(-2.65, 1.9, 0.35) },
      { text: "NUCLEUS · NPCs", color: "#e07a5f", at: new THREE.Vector3(-0.14, 0.72, 0) },
      { text: "MITOCHONDRIA", color: "#57d9a3", at: new THREE.Vector3(0.62, 0.75, 0.42) },
      { text: "AIS / Nav1.6", color: "#ffd166", at: new THREE.Vector3(1.55, 0.48, 0) },
      { text: "MYELIN LAMELLAE", color: "#82aaff", at: new THREE.Vector3(4.25, 0.45, 0.05) },
      { text: "NODE OF RANVIER", color: "#ffe18a", at: new THREE.Vector3(3.26, -0.82, 0.05) },
      { text: "SYNAPTIC CLEFT · 20 nm", color: "#ff8ba7", at: new THREE.Vector3(9.85, 0.78, 0) },
    ];
    const labelGroup = labelSpecs.map((ls) => {
      const obj = makeLabel(ls.text, ls.color, ls.at);
      root.add(obj);
      return obj;
    });

    // Seamless ultra-close zoom OrbitControls!
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.minDistance = 0.28; // Zoom straight into the 20 nm cleft or inside the nucleus!
    controls.maxDistance = 30;
    controls.target.set(3.2, 0, 0);
    controls.update();

    const flyToPart = (part: HeroPartId) => {
      const spec = HERO_PARTS.find((p) => p.id === part) ?? HERO_PARTS[0];
      const target = new THREE.Vector3(...spec.focusPoint);
      const position = target.clone().add(new THREE.Vector3(...spec.cameraOffset));
      if (handleRef.current) handleRef.current.flyTo = { target, position };
    };
    const cancelFly = () => { if (handleRef.current) handleRef.current.flyTo = null; };
    controls.addEventListener("start", cancelFly);

    handleRef.current = {
      camera,
      controls,
      flyTo: null,
      flyToPart,
      somaMat,
      organelleGroup,
      channelGroup,
      myelinGroup,
      cytoskeletonGroup,
      labelGroup,
    };

    // Click any organelle or region to smoothly fly straight to it!
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let downPos: { x: number; y: number } | null = null;
    const onDown = (e: PointerEvent) => { downPos = { x: e.clientX, y: e.clientY }; };
    const onUp = (e: PointerEvent) => {
      if (!downPos || Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y) > 5) {
        downPos = null;
        return;
      }
      downPos = null;
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.set(
        ((e.clientX - rect.left) / rect.width) * 2 - 1,
        -((e.clientY - rect.top) / rect.height) * 2 + 1,
      );
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(root.children, true);
      for (const hit of hits) {
        if (hit.object.userData.heroPart) {
          onSelectRef.current(hit.object.userData.heroPart as HeroPartId);
          break;
        }
      }
    };
    renderer.domElement.addEventListener("pointerdown", onDown);
    renderer.domElement.addEventListener("pointerup", onUp);

    const ro = new ResizeObserver(() => {
      const w = Math.max(container.clientWidth, 1);
      const h = Math.max(container.clientHeight, 1);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
      labelRenderer.setSize(w, h);
    });
    ro.observe(container);

    let rafId = 0;
    let lastTelem = 0;
    let lastTime = performance.now();

    const animate = () => {
      rafId = window.requestAnimationFrame(animate);
      const now = performance.now();
      const dtSec = Math.min(0.05, (now - lastTime) / 1000);
      lastTime = now;

      const opts = optsRef.current;
      const h = handleRef.current;
      if (h) {
        h.somaMat.opacity = opts.membraneOpacity;
        h.organelleGroup.visible = opts.layers.organelles;
        h.channelGroup.visible = opts.layers.channels;
        h.myelinGroup.visible = opts.layers.myelin;
        h.cytoskeletonGroup.visible = opts.layers.cytoskeleton;
        h.labelGroup.forEach((lbl) => { lbl.element.style.display = opts.layers.labels ? "inline-flex" : "none"; });
        if (h.flyTo) {
          controls.target.lerp(h.flyTo.target, 0.1);
          camera.position.lerp(h.flyTo.position, 0.1);
          if (controls.target.distanceTo(h.flyTo.target) < 0.015 && camera.position.distanceTo(h.flyTo.position) < 0.025) {
            controls.target.copy(h.flyTo.target);
            camera.position.copy(h.flyTo.position);
            h.flyTo = null;
          }
        }
      }

      // Advance live 40-compartment Hodgkin–Huxley cable (slow-mo crisp viewing: 0.4 ms per frame!)
      const hh = hhRef.current;
      if (opts.playing) {
        const substeps = 20;
        const dtMs = 0.016;
        for (let s = 0; s < substeps; s += 1) {
          for (let c = 0; c < COMPARTMENTS; c += 1) {
            const v = hh.v[c];
            const rates = getHhGateRates(v);
            const iNa = HH_CONSTANTS.MAX_SODIUM_CONDUCTANCE * hh.m[c] ** 3 * hh.h[c] * (v - HH_CONSTANTS.SODIUM_REVERSAL);
            const iK = HH_CONSTANTS.MAX_POTASSIUM_CONDUCTANCE * hh.n[c] ** 4 * (v - HH_CONSTANTS.POTASSIUM_REVERSAL);
            const iL = HH_CONSTANTS.LEAK_CONDUCTANCE * (v - HH_CONSTANTS.LEAK_REVERSAL);
            const left = c > 0 ? hh.v[c - 1] : v;
            const right = c < COMPARTMENTS - 1 ? hh.v[c + 1] : v;
            const iAx = 5.0 * (left - 2 * v + right);
            const iStim = c === 0 && hh.zapRemainingMs > 0 ? hh.stimVal : 0;
            if (c === 0) {
              hh.lastINa = iNa;
              hh.lastIK = iK;
              hh.lastILeak = iL;
            }
            hh.nextV[c] = Math.max(-95, Math.min(58, v + (dtMs / HH_CONSTANTS.CAPACITANCE) * (iStim - iNa - iK - iL + iAx)));
            hh.m[c] = rushLarsenStep(hh.m[c], rates.m.alpha, rates.m.beta, dtMs);
            hh.h[c] = rushLarsenStep(hh.h[c], rates.h.alpha, rates.h.beta, dtMs);
            hh.n[c] = rushLarsenStep(hh.n[c], rates.n.alpha, rates.n.beta, dtMs);
          }
          hh.v.set(hh.nextV);
          hh.timeMs += dtMs;
          if (hh.zapRemainingMs > 0) hh.zapRemainingMs = Math.max(0, hh.zapRemainingMs - dtMs);
        }
        for (let c = 0; c < COMPARTMENTS; c += 1) hh.disp[c] = hh.v[c];

        // Animate kinesin cargo vesicles gliding along microtubules!
        for (const item of cargoItems) {
          item.phase = (item.phase + dtSec * item.speed) % 1;
          const p = axonCurve.getPointAt(item.phase);
          item.mesh.position.set(p.x, p.y + Math.cos(item.offsetAngle) * 0.06, p.z + Math.sin(item.offsetAngle) * 0.06);
        }
      }

      // Color soma, channels, AIS, 40 axon segments, Ranvier nodes & synaptic cleft!
      const somaV = hh.v[0];
      const somaAct = THREE.MathUtils.clamp((somaV + 65) / 95, 0, 1);
      somaMat.emissiveIntensity = 0.08 + somaAct * 1.15;
      navMat.emissiveIntensity = 0.32 + THREE.MathUtils.clamp(hh.m[0] ** 3 * hh.h[0] * 3.5, 0, 2.2);
      kvMat.emissiveIntensity = 0.25 + THREE.MathUtils.clamp(hh.n[0] ** 4 * 2.8, 0, 1.9);

      const aisAct = THREE.MathUtils.clamp((hh.v[2] + 62) / 92, 0, 1);
      hillockMat.emissiveIntensity = 0.18 + aisAct * 2.0;
      aisMats.forEach((m) => { m.emissiveIntensity = 0.3 + aisAct * 2.4; });

      for (let c = 0; c < COMPARTMENTS; c += 1) {
        const v = hh.v[c];
        const m = axonMats[c];
        if (v >= -65) {
          const t = THREE.MathUtils.clamp((v + 65) / 94, 0, 1);
          if (t > 0.78) TEMP.copy(DEPOL_AXON).lerp(PEAK_AXON, (t - 0.78) / 0.22);
          else TEMP.copy(REST_AXON).lerp(DEPOL_AXON, t / 0.78);
          m.color.copy(TEMP);
          m.emissive.copy(TEMP);
          m.emissiveIntensity = 0.14 + t * 2.2;
        } else {
          const hyp = THREE.MathUtils.clamp((-65 - v) / 14, 0, 1);
          TEMP.copy(REST_AXON).lerp(HYP_AXON, hyp * 0.75);
          m.color.copy(TEMP);
          m.emissive.copy(TEMP);
          m.emissiveIntensity = 0.12 + hyp * 0.5;
        }
      }
      for (const nm of nodeMats) {
        const act = THREE.MathUtils.clamp((hh.v[nm.comp] + 62) / 92, 0, 1);
        nm.mat.emissiveIntensity = 0.3 + act * 2.8;
      }

      // Synaptic transmission burst when action potential hits terminal bouton!
      const termV = hh.v[COMPARTMENTS - 1];
      const termAct = THREE.MathUtils.clamp((termV + 60) / 88, 0, 1);
      boutonMat.emissiveIntensity = 0.16 + termAct * 1.4;
      recMat.emissiveIntensity = 0.45 + termAct * 2.2;
      caMat.emissiveIntensity = 0.5 + termAct * 2.5;
      ntMat.opacity = 0.2 + termAct * 0.8;
      for (const p of ntParticles) {
        if (opts.playing) p.u = (p.u + dtSec * p.speed * (0.25 + termAct * 2.4)) % 1;
        p.mesh.position.set(0.79 + p.u * 0.16, p.y, p.z);
        p.mesh.scale.setScalar(0.7 + termAct * 0.75);
      }

      if (now - lastTelem > 110) {
        lastTelem = now;
        onTelemRef.current({
          voltage: somaV,
          terminalVoltage: termV,
          m: hh.m[0],
          h: hh.h[0],
          n: hh.n[0],
          iNa: hh.lastINa,
          iK: hh.lastIK,
          iLeak: hh.lastILeak,
          timeMs: hh.timeMs,
          compartmentVoltages: new Float32Array(hh.disp),
        });
      }

      controls.update();
      renderer.render(scene, camera);
      labelRenderer.render(scene, camera);
    };
    animate();

    return () => {
      window.cancelAnimationFrame(rafId);
      ro.disconnect();
      controls.removeEventListener("start", cancelFly);
      controls.dispose();
      renderer.domElement.removeEventListener("pointerdown", onDown);
      renderer.domElement.removeEventListener("pointerup", onUp);
      labelGroup.forEach((l) => l.element.remove());
      ownedGeos.forEach((g) => g.dispose());
      ownedMats.forEach((m) => m.dispose());
      renderer.dispose();
      labelRenderer.domElement.remove();
      renderer.domElement.remove();
      handleRef.current = null;
    };
  }, []);

  useEffect(() => {
    handleRef.current?.flyToPart(selectedPart);
  }, [selectedPart]);

  useEffect(() => {
    const h = handleRef.current;
    if (!h || !cameraCmd) return;
    if (cameraCmd.type === "reset") {
      h.flyToPart("overview");
    } else {
      h.flyTo = null;
      const offset = h.camera.position.clone().sub(h.controls.target);
      const next = THREE.MathUtils.clamp(
        offset.length() * (cameraCmd.amount > 0 ? 0.72 : 1.38),
        h.controls.minDistance,
        h.controls.maxDistance,
      );
      h.camera.position.copy(h.controls.target).add(offset.normalize().multiplyScalar(next));
      h.controls.update();
    }
  }, [cameraCmd]);

  return <div className="scene-host" ref={containerRef} />;
}
