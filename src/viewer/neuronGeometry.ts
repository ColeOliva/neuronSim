import * as THREE from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import type { PartId } from "../anatomy";
import {
  CLUSTER_COMPARTMENTS,
  localAxonPoint,
  type ClusterNeuronMeta,
} from "../simulation/neuronCluster";

export const PART_COLORS: Record<PartId, string> = {
  dendrites: "#64d7c5",
  soma: "#f5b96e",
  hillock: "#ffd166",
  axon: "#a99bff",
  myelin: "#82aaff",
  nodes: "#ffe18a",
  terminals: "#ff8ba7",
  field: "#63d8e6",
};

export const RESTING_AXON_COLOR = new THREE.Color("#3b5272");
export const HYPERPOL_AXON_COLOR = new THREE.Color("#3b6fff");
export const ACTIVE_AXON_COLOR = new THREE.Color("#ffe58f");
export const SPIKE_PEAK_COLOR = new THREE.Color("#ff7b9e");

export type NeuronRig = {
  group: THREE.Group;
  somaMaterial: THREE.MeshPhysicalMaterial;
  membraneHighlightParts: Map<PartId, THREE.MeshStandardMaterial[]>;
  axonSegmentMaterials: THREE.MeshStandardMaterial[];
  nodeRingMaterials: THREE.MeshStandardMaterial[];
  hillockMaterial: THREE.MeshStandardMaterial;
  terminalMaterials: THREE.MeshStandardMaterial[];
  organelleGroup: THREE.Group;
  probeRing: THREE.Mesh;
  dispose: () => void;
};

function makeSeededRandom(seed: number) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Build tapered tube geometry along a curve (no allocation overhead per mesh). */
function buildTaperedBranchGeometry(
  start: THREE.Vector3,
  direction: THREE.Vector3,
  length: number,
  radius: number,
  radialSegments = 6,
  tubularSegments = 8,
  bend = new THREE.Vector3(),
): THREE.BufferGeometry {
  const axis = direction.clone().normalize();
  const end = start.clone().addScaledVector(axis, length);
  const middle = start.clone().lerp(end, 0.52).add(bend);
  const curve = new THREE.CatmullRomCurve3([start, middle, end]);
  const frames = curve.computeFrenetFrames(tubularSegments, false);
  const positions: number[] = [];
  const indices: number[] = [];

  for (let i = 0; i <= tubularSegments; i += 1) {
    const t = i / tubularSegments;
    const center = curve.getPointAt(t);
    const taper = Math.max(0.16, 1 - t * 0.78);
    const ringRadius = radius * taper;
    for (let j = 0; j <= radialSegments; j += 1) {
      const angle = (j / radialSegments) * Math.PI * 2;
      const nx = frames.normals[i].x * Math.cos(angle) + frames.binormals[i].x * Math.sin(angle);
      const ny = frames.normals[i].y * Math.cos(angle) + frames.binormals[i].y * Math.sin(angle);
      const nz = frames.normals[i].z * Math.cos(angle) + frames.binormals[i].z * Math.sin(angle);
      positions.push(center.x + nx * ringRadius, center.y + ny * ringRadius, center.z + nz * ringRadius);
      if (i < tubularSegments && j < radialSegments) {
        const a = i * (radialSegments + 1) + j;
        const b = a + radialSegments + 1;
        indices.push(a, b, a + 1, b, b + 1, a + 1);
      }
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/** Collect merged dendritic arbor + mushroom dendritic spines for super fast rendering. */
function buildDendriteGeometries(
  cellType: "pyramidal" | "interneuron",
  seed: number,
): { branchesGeo: THREE.BufferGeometry; spinesGeo: THREE.BufferGeometry } {
  const random = makeSeededRandom(seed * 7919 + 41);
  const branchGeos: THREE.BufferGeometry[] = [];
  const spineGeos: THREE.BufferGeometry[] = [];

  const spineBaseGeo = new THREE.SphereGeometry(0.055, 7, 5);
  const tempMatrix = new THREE.Matrix4();
  const tempQuat = new THREE.Quaternion();
  const tempScale = new THREE.Vector3();
  const up = new THREE.Vector3(0, 1, 0);

  const grow = (
    start: THREE.Vector3,
    direction: THREE.Vector3,
    length: number,
    radius: number,
    depth: number,
  ) => {
    const bend = new THREE.Vector3(
      (random() - 0.5) * length * 0.24,
      (random() - 0.5) * length * 0.2,
      (random() - 0.5) * length * 0.2,
    );
    const axis = direction.clone().normalize();
    const end = start.clone().addScaledVector(axis, length);
    const geo = buildTaperedBranchGeometry(
      start,
      axis,
      length,
      radius,
      depth >= 2 ? 7 : 5,
      depth >= 2 ? 8 : 5,
      bend,
    );
    branchGeos.push(geo);

    // Add mushroom-shaped dendritic spines on distal branches (visible when zoomed in!)
    if (depth <= 1) {
      const spineCount = depth === 0 ? 4 : 3;
      const ref = Math.abs(axis.y) < 0.85 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(0, 0, 1);
      const side = new THREE.Vector3().crossVectors(axis, ref).normalize();
      for (let s = 0; s < spineCount; s += 1) {
        const t = 0.22 + (s / spineCount) * 0.68;
        const point = start.clone().lerp(end, t).addScaledVector(bend, Math.sin(t * Math.PI) * 0.7);
        const angle = random() * Math.PI * 2;
        const outDir = side
          .clone()
          .multiplyScalar(Math.cos(angle))
          .addScaledVector(ref, Math.sin(angle))
          .normalize();
        const spinePos = point.addScaledVector(outDir, radius * (1 - t * 0.55) + 0.055);
        tempQuat.setFromUnitVectors(up, outDir);
        const sc = 0.8 + random() * 0.6;
        tempScale.set(sc * 0.9, sc * 1.45, sc * 0.9);
        tempMatrix.compose(spinePos, tempQuat, tempScale);
        const sg = spineBaseGeo.clone();
        sg.applyMatrix4(tempMatrix);
        spineGeos.push(sg);
      }
    }

    if (depth <= 0) return;

    const ref = Math.abs(axis.y) < 0.88 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(0, 0, 1);
    const side = new THREE.Vector3().crossVectors(axis, ref).normalize();
    const childCount = depth === 2 ? 2 : 2;
    for (let c = 0; c < childCount; c += 1) {
      const spread = c === 0 ? -1 : 1;
      const nextDir = axis
        .clone()
        .addScaledVector(side, spread * (0.38 + random() * 0.24))
        .addScaledVector(ref, (random() - 0.5) * 0.44)
        .normalize();
      grow(end, nextDir, length * (0.63 + random() * 0.12), radius * 0.62, depth - 1);
    }
  };

  const trunkCount = cellType === "pyramidal" ? 6 : 7;
  for (let i = 0; i < trunkCount; i += 1) {
    const angle = (i / trunkCount) * Math.PI * 2 + 0.22;
    // Pyramidal cells have a prominent left-ward / apical main trunk; interneurons are multipolar
    const isApical = cellType === "pyramidal" && i === 3;
    const dir = isApical
      ? new THREE.Vector3(-0.94, 0.3, 0.12).normalize()
      : new THREE.Vector3(
        -0.35 + Math.cos(angle) * 0.68,
        Math.sin(angle) * 0.72,
        (random() - 0.5) * 0.82,
      ).normalize();
    const start = dir.clone().multiplyScalar(0.68);
    grow(
      start,
      dir,
      isApical ? 1.85 : (cellType === "pyramidal" ? 1.25 : 1.1) + random() * 0.25,
      isApical ? 0.18 : 0.145,
      cellType === "pyramidal" ? 2 : 2,
    );
  }

  const mergedBranches = mergeGeometries(branchGeos, false);
  const mergedSpines = mergeGeometries(spineGeos, false);
  branchGeos.forEach((g) => g.dispose());
  spineGeos.forEach((g) => g.dispose());
  spineBaseGeo.dispose();

  return {
    branchesGeo: mergedBranches ?? new THREE.BufferGeometry(),
    spinesGeo: mergedSpines ?? new THREE.BufferGeometry(),
  };
}

/** Build a smooth paranodal-tapered myelin sheath curving along the exact axon spline. */
function buildCurvedMyelinGeometry(
  axonCurve: THREE.CatmullRomCurve3,
  startT: number,
  endT: number,
): THREE.BufferGeometry {
  const tubularSegments = 10;
  const radialSegments = 14;
  const points: THREE.Vector3[] = [];
  for (let i = 0; i <= tubularSegments; i += 1) {
    const t = startT + (i / tubularSegments) * (endT - startT);
    points.push(axonCurve.getPointAt(t));
  }
  const subCurve = new THREE.CatmullRomCurve3(points);
  const frames = subCurve.computeFrenetFrames(tubularSegments, false);
  const positions: number[] = [];
  const indices: number[] = [];

  for (let i = 0; i <= tubularSegments; i += 1) {
    const u = i / tubularSegments;
    // Paranodal tapering (smooth rounded cuff around axon core, thickest along internode)
    const edge = Math.min(u, 1 - u);
    const bulge = Math.min(1, edge / 0.16);
    const radius = 0.115 + 0.088 * Math.sin(bulge * Math.PI * 0.5);
    const center = subCurve.getPointAt(u);
    for (let j = 0; j <= radialSegments; j += 1) {
      const angle = (j / radialSegments) * Math.PI * 2;
      const nx = frames.normals[i].x * Math.cos(angle) + frames.binormals[i].x * Math.sin(angle);
      const ny = frames.normals[i].y * Math.cos(angle) + frames.binormals[i].y * Math.sin(angle);
      const nz = frames.normals[i].z * Math.cos(angle) + frames.binormals[i].z * Math.sin(angle);
      positions.push(center.x + nx * radius, center.y + ny * radius, center.z + nz * radius);
      if (i < tubularSegments && j < radialSegments) {
        const a = i * (radialSegments + 1) + j;
        const b = a + radialSegments + 1;
        indices.push(a, b, a + 1, b, b + 1, a + 1);
      }
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/** Shared static geometries built once per scene (drastically reduces VRAM & draw calls). */
export type SharedGeometryAtlas = {
  somaGeo: THREE.BufferGeometry;
  nucleusGeo: THREE.BufferGeometry;
  nucleolusGeo: THREE.BufferGeometry;
  mitochondriaGeo: THREE.BufferGeometry;
  erGeo: THREE.BufferGeometry;
  hillockGeo: THREE.BufferGeometry;
  axonCurve: THREE.CatmullRomCurve3;
  axonSegmentGeos: THREE.BufferGeometry[];
  myelinGeos: THREE.BufferGeometry[];
  nodeTValues: number[];
  nodeRingGeo: THREE.BufferGeometry;
  boutonGeo: THREE.BufferGeometry;
  vesicleGeo: THREE.BufferGeometry;
  probeRingGeo: THREE.BufferGeometry;
  dispose: () => void;
};

export function createSharedGeometryAtlas(): SharedGeometryAtlas {
  const somaGeo = new THREE.IcosahedronGeometry(0.82, 4);
  somaGeo.scale(1.02, 0.9, 0.84);

  const nucleusGeo = new THREE.SphereGeometry(0.33, 22, 16);
  const nucleolusGeo = new THREE.SphereGeometry(0.11, 14, 10);
  const mitochondriaGeo = new THREE.CapsuleGeometry(0.052, 0.14, 5, 10);
  const erGeo = new THREE.TorusGeometry(0.41, 0.025, 8, 22, Math.PI * 1.1);

  const hillockGeo = new THREE.ConeGeometry(0.34, 0.78, 16, 1, false);
  hillockGeo.rotateZ(-Math.PI / 2);

  // Build exact centerline spline matching neuronCluster.ts::localAxonPoint
  const curvePts: THREE.Vector3[] = [];
  for (let i = 0; i <= 24; i += 1) {
    const [x, y, z] = localAxonPoint(i / 24);
    curvePts.push(new THREE.Vector3(x, y, z));
  }
  const axonCurve = new THREE.CatmullRomCurve3(curvePts);

  const axonSegmentGeos: THREE.BufferGeometry[] = [];
  for (let c = 0; c < CLUSTER_COMPARTMENTS; c += 1) {
    const t0 = c / CLUSTER_COMPARTMENTS;
    const t1 = (c + 1) / CLUSTER_COMPARTMENTS;
    const segCurve = new THREE.CatmullRomCurve3([
      axonCurve.getPointAt(t0),
      axonCurve.getPointAt((t0 + t1) * 0.5),
      axonCurve.getPointAt(t1),
    ]);
    axonSegmentGeos.push(new THREE.TubeGeometry(segCurve, 4, 0.09, 9, false));
  }

  // 5 paranodal-tapered myelin sheaths with exposed Nodes of Ranvier between them
  const sheathCount = 5;
  const myelinGeos: THREE.BufferGeometry[] = [];
  const nodeTValues: number[] = [];
  for (let i = 0; i < sheathCount; i += 1) {
    const startT = 0.08 + i * 0.175;
    const endT = startT + 0.135;
    myelinGeos.push(buildCurvedMyelinGeometry(axonCurve, startT, endT));
    if (i < sheathCount - 1) {
      nodeTValues.push(endT + 0.02); // center of the exposed Node of Ranvier
    }
  }

  const nodeRingGeo = new THREE.TorusGeometry(0.115, 0.028, 10, 18);
  const boutonGeo = new THREE.SphereGeometry(0.13, 14, 12);
  const vesicleGeo = new THREE.SphereGeometry(0.028, 8, 6);
  const probeRingGeo = new THREE.RingGeometry(0.95, 1.07, 32);
  probeRingGeo.rotateX(-Math.PI / 2);

  const dispose = () => {
    somaGeo.dispose();
    nucleusGeo.dispose();
    nucleolusGeo.dispose();
    mitochondriaGeo.dispose();
    erGeo.dispose();
    hillockGeo.dispose();
    axonSegmentGeos.forEach((g) => g.dispose());
    myelinGeos.forEach((g) => g.dispose());
    nodeRingGeo.dispose();
    boutonGeo.dispose();
    vesicleGeo.dispose();
    probeRingGeo.dispose();
  };

  return {
    somaGeo,
    nucleusGeo,
    nucleolusGeo,
    mitochondriaGeo,
    erGeo,
    hillockGeo,
    axonCurve,
    axonSegmentGeos,
    myelinGeos,
    nodeTValues,
    nodeRingGeo,
    boutonGeo,
    vesicleGeo,
    probeRingGeo,
    dispose,
  };
}

/** Build a complete explorable 3D neuron rig with organelles, spines, AIS, myelin, Ranvier nodes, and boutons. */
export function createNeuronRig(
  meta: ClusterNeuronMeta,
  atlas: SharedGeometryAtlas,
): NeuronRig {
  const group = new THREE.Group();
  group.position.set(meta.position[0], meta.position[1], meta.position[2]);
  group.rotation.order = "YZX";
  group.rotation.set(0, meta.yaw, meta.pitch);
  group.scale.setScalar(meta.scale);
  group.userData.neuronId = meta.id;

  const isExcitatory = meta.cellType === "pyramidal";
  const baseDendColor = isExcitatory ? PART_COLORS.dendrites : "#b799ff";
  const baseMyelinColor = isExcitatory ? PART_COLORS.myelin : "#98b0e0";

  const membraneHighlightParts = new Map<PartId, THREE.MeshStandardMaterial[]>();
  const registerMat = (part: PartId, mat: THREE.MeshStandardMaterial) => {
    mat.userData.baseEmissiveIntensity = mat.emissiveIntensity;
    mat.userData.baseColor = mat.color.clone();
    const list = membraneHighlightParts.get(part) ?? [];
    list.push(mat);
    membraneHighlightParts.set(part, list);
  };

  const ownedGeos: THREE.BufferGeometry[] = [];
  const ownedMats: THREE.Material[] = [];
  const ownGeo = <T extends THREE.BufferGeometry>(g: T): T => {
    ownedGeos.push(g);
    return g;
  };
  const ownMat = <T extends THREE.Material>(m: T): T => {
    ownedMats.push(m);
    return m;
  };

  const tagMesh = (mesh: THREE.Object3D, partId: PartId) => {
    mesh.userData.neuronId = meta.id;
    mesh.userData.partId = partId;
  };

  // 1. Soma membrane (translucent physical shell so organelles glow subtly & fully appear in cutaway!)
  const somaMaterial = ownMat(
    new THREE.MeshPhysicalMaterial({
      color: isExcitatory ? PART_COLORS.soma : "#c49bff",
      roughness: 0.28,
      metalness: 0.04,
      clearcoat: 0.65,
      clearcoatRoughness: 0.22,
      transmission: 0,
      transparent: true,
      opacity: 0.88,
      emissive: isExcitatory ? PART_COLORS.soma : "#9c7aff",
      emissiveIntensity: 0.09,
    }),
  );
  const somaMesh = new THREE.Mesh(atlas.somaGeo, somaMaterial);
  tagMesh(somaMesh, "soma");
  group.add(somaMesh);
  registerMat("soma", somaMaterial);

  // 2. Internal soma organelles (visible when zoomed in or cutaway enabled!)
  const organelleGroup = new THREE.Group();
  const nucleusMat = ownMat(
    new THREE.MeshStandardMaterial({
      color: "#d97b59",
      roughness: 0.42,
      emissive: "#8a3622",
      emissiveIntensity: 0.26,
    }),
  );
  const nucleus = new THREE.Mesh(atlas.nucleusGeo, nucleusMat);
  nucleus.position.set(-0.04, 0.02, 0);
  tagMesh(nucleus, "soma");
  organelleGroup.add(nucleus);

  const nucleolusMat = ownMat(
    new THREE.MeshStandardMaterial({
      color: "#ffbb8a",
      roughness: 0.3,
      emissive: "#f28e5c",
      emissiveIntensity: 0.5,
    }),
  );
  const nucleolus = new THREE.Mesh(atlas.nucleolusGeo, nucleolusMat);
  nucleolus.position.set(0.06, 0.05, 0.05);
  tagMesh(nucleolus, "soma");
  organelleGroup.add(nucleolus);

  const mitoMat = ownMat(
    new THREE.MeshStandardMaterial({
      color: "#57d9a3",
      roughness: 0.35,
      emissive: "#26a678",
      emissiveIntensity: 0.45,
    }),
  );
  const mitoOffsets: Array<[number, number, number, number, number]> = [
    [0.42, 0.28, 0.22, 0.6, 0.4],
    [-0.45, -0.24, 0.26, -0.8, 1.1],
    [0.24, -0.36, -0.28, 1.2, 0.3],
    [-0.25, 0.38, -0.24, 0.2, -0.9],
    [0.52, -0.05, -0.22, -0.4, 0.8],
  ];
  for (const [mx, my, mz, rx, rz] of mitoOffsets) {
    const m = new THREE.Mesh(atlas.mitochondriaGeo, mitoMat);
    m.position.set(mx, my, mz);
    m.rotation.set(rx, 0, rz);
    tagMesh(m, "soma");
    organelleGroup.add(m);
  }

  const erMat = ownMat(
    new THREE.MeshStandardMaterial({
      color: "#e2b8ff",
      roughness: 0.5,
      emissive: "#7c52a8",
      emissiveIntensity: 0.35,
    }),
  );
  for (let i = 0; i < 2; i += 1) {
    const er = new THREE.Mesh(atlas.erGeo, erMat);
    er.rotation.set(i === 0 ? 0.5 : -0.9, i * 1.4, i * 0.7);
    tagMesh(er, "soma");
    organelleGroup.add(er);
  }
  group.add(organelleGroup);

  // 3. Dendritic arbor + spines (merged per neuron for awesome performance!)
  const { branchesGeo, spinesGeo } = buildDendriteGeometries(meta.cellType, meta.id + 3);
  ownGeo(branchesGeo);
  ownGeo(spinesGeo);
  const dendMat = ownMat(
    new THREE.MeshStandardMaterial({
      color: baseDendColor,
      roughness: 0.42,
      metalness: 0.04,
      emissive: baseDendColor,
      emissiveIntensity: 0.07,
    }),
  );
  const dendMesh = new THREE.Mesh(branchesGeo, dendMat);
  tagMesh(dendMesh, "dendrites");
  group.add(dendMesh);
  registerMat("dendrites", dendMat);

  const spineMat = ownMat(
    new THREE.MeshStandardMaterial({
      color: "#8ff2e1",
      roughness: 0.3,
      emissive: "#52d1bd",
      emissiveIntensity: 0.2,
    }),
  );
  const spinesMesh = new THREE.Mesh(spinesGeo, spineMat);
  tagMesh(spinesMesh, "dendrites");
  group.add(spinesMesh);
  registerMat("dendrites", spineMat);

  // 4. Axon Hillock & AIS (trigger zone)
  const hillockMaterial = ownMat(
    new THREE.MeshStandardMaterial({
      color: PART_COLORS.hillock,
      roughness: 0.32,
      metalness: 0.06,
      emissive: PART_COLORS.hillock,
      emissiveIntensity: 0.14,
    }),
  );
  const hillock = new THREE.Mesh(atlas.hillockGeo, hillockMaterial);
  hillock.position.set(0.86, -0.22, 0);
  hillock.rotation.z = -0.14;
  tagMesh(hillock, "hillock");
  group.add(hillock);
  registerMat("hillock", hillockMaterial);

  // 5. Segmented Axon Core (24 HH voltage-driven compartments)
  const axonSegmentMaterials: THREE.MeshStandardMaterial[] = [];
  for (let c = 0; c < CLUSTER_COMPARTMENTS; c += 1) {
    const segMat = ownMat(
      new THREE.MeshStandardMaterial({
        color: RESTING_AXON_COLOR,
        roughness: 0.35,
        metalness: 0.06,
        emissive: RESTING_AXON_COLOR,
        emissiveIntensity: 0.1,
      }),
    );
    const seg = new THREE.Mesh(atlas.axonSegmentGeos[c], segMat);
    tagMesh(seg, "axon");
    group.add(seg);
    axonSegmentMaterials.push(segMat);
  }

  // 6. Translucent Paranodal-Tapered Myelin Sheaths (full on pyramidal, lighter on interneurons)
  const myelinMat = ownMat(
    new THREE.MeshPhysicalMaterial({
      color: baseMyelinColor,
      roughness: 0.24,
      metalness: 0.05,
      clearcoat: 0.85,
      clearcoatRoughness: 0.18,
      transparent: true,
      opacity: isExcitatory ? 0.5 : 0.25,
      depthWrite: false,
      emissive: baseMyelinColor,
      emissiveIntensity: 0.08,
    }),
  );
  registerMat("myelin", myelinMat);
  for (let i = 0; i < atlas.myelinGeos.length; i += 1) {
    if (!isExcitatory && i % 2 === 1) continue;
    const sheath = new THREE.Mesh(atlas.myelinGeos[i], myelinMat);
    tagMesh(sheath, "myelin");
    group.add(sheath);
  }

  // 7. Nodes of Ranvier (exposed Nav1.6 sodium channel rings flashing during propagation!)
  const nodeRingMaterials: THREE.MeshStandardMaterial[] = [];
  for (const t of atlas.nodeTValues) {
    const pos = atlas.axonCurve.getPointAt(t);
    const tangent = atlas.axonCurve.getTangentAt(t);
    const nodeMat = ownMat(
      new THREE.MeshStandardMaterial({
        color: PART_COLORS.nodes,
        roughness: 0.25,
        metalness: 0.15,
        emissive: PART_COLORS.nodes,
        emissiveIntensity: 0.22,
      }),
    );
    const ring = new THREE.Mesh(atlas.nodeRingGeo, nodeMat);
    ring.position.copy(pos);
    ring.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), tangent);
    ring.userData.compartment = Math.min(CLUSTER_COMPARTMENTS - 1, Math.floor(t * CLUSTER_COMPARTMENTS));
    tagMesh(ring, "nodes");
    group.add(ring);
    nodeRingMaterials.push(nodeMat);
    registerMat("nodes", nodeMat);
  }

  // 8. Axon Terminals, Boutons & Synaptic Vesicles (visible when zoomed in!)
  const terminalRoot = atlas.axonCurve.getPointAt(1);
  const terminalDirs = [
    new THREE.Vector3(0.84, 0.55, 0.24),
    new THREE.Vector3(0.92, 0.08, -0.1),
    new THREE.Vector3(0.75, -0.48, 0.26),
    new THREE.Vector3(0.45, 0.72, -0.28),
  ];
  const terminalMaterials: THREE.MeshStandardMaterial[] = [];
  const vesicleMat = ownMat(
    new THREE.MeshStandardMaterial({
      color: isExcitatory ? "#ffe0a3" : "#d8c4ff",
      roughness: 0.2,
      emissive: isExcitatory ? "#ffb347" : "#9d7aff",
      emissiveIntensity: 0.45,
    }),
  );

  for (const dir of terminalDirs) {
    const end = terminalRoot.clone().addScaledVector(dir.clone().normalize(), 0.85);
    const mid = terminalRoot.clone().lerp(end, 0.52).add(new THREE.Vector3(0, 0, 0.08));
    const tCurve = new THREE.CatmullRomCurve3([terminalRoot, mid, end]);
    const tGeo = ownGeo(new THREE.TubeGeometry(tCurve, 8, 0.042, 7, false));
    const tMat = ownMat(
      new THREE.MeshStandardMaterial({
        color: isExcitatory ? PART_COLORS.terminals : "#c799ff",
        roughness: 0.35,
        emissive: isExcitatory ? PART_COLORS.terminals : "#b57aff",
        emissiveIntensity: 0.12,
      }),
    );
    const branchMesh = new THREE.Mesh(tGeo, tMat);
    tagMesh(branchMesh, "terminals");
    group.add(branchMesh);

    const bouton = new THREE.Mesh(atlas.boutonGeo, tMat);
    bouton.position.copy(end);
    tagMesh(bouton, "terminals");
    group.add(bouton);
    terminalMaterials.push(tMat);
    registerMat("terminals", tMat);

    // Pack 3 tiny synaptic vesicles inside/near each bouton
    for (let v = 0; v < 3; v += 1) {
      const ves = new THREE.Mesh(atlas.vesicleGeo, vesicleMat);
      ves.position.set(
        end.x + (v - 1) * 0.045,
        end.y + (v % 2 === 0 ? 0.035 : -0.032),
        end.z + (v === 1 ? 0.045 : -0.035),
      );
      tagMesh(ves, "terminals");
      group.add(ves);
    }
  }

  // Selection highlight ring around soma
  const probeRingMat = ownMat(
    new THREE.MeshBasicMaterial({
      color: isExcitatory ? "#64d7c5" : "#c799ff",
      transparent: true,
      opacity: 0,
      side: THREE.DoubleSide,
      depthWrite: false,
    }),
  );
  const probeRing = new THREE.Mesh(atlas.probeRingGeo, probeRingMat);
  probeRing.position.set(0, -0.78, 0);
  group.add(probeRing);

  const dispose = () => {
    ownedGeos.forEach((g) => g.dispose());
    ownedMats.forEach((m) => m.dispose());
  };

  return {
    group,
    somaMaterial,
    membraneHighlightParts,
    axonSegmentMaterials,
    nodeRingMaterials,
    hillockMaterial,
    terminalMaterials,
    organelleGroup,
    probeRing,
    dispose,
  };
}
