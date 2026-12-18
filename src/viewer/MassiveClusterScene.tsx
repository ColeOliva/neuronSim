import { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { CSS2DObject, CSS2DRenderer } from "three/examples/jsm/renderers/CSS2DRenderer.js";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { neuronParts, type PartId } from "../anatomy";
import {
  LFP_GRID_SIZE,
  LFP_HALF_EXTENT_X,
  LFP_HALF_EXTENT_Z,
  LFP_SLICE_Y,
  type LiveFrameSnapshot,
  type LiveTopologySnapshot,
} from "../simulation/liveEngine";
import {
  ACTIVE_AXON_COLOR,
  createNeuronRig,
  createSharedGeometryAtlas,
  HYPERPOL_AXON_COLOR,
  RESTING_AXON_COLOR,
  SPIKE_PEAK_COLOR,
  type NeuronRig,
  type SharedGeometryAtlas,
} from "./neuronGeometry";

export type FieldOverlayMode = "posterior" | "uncertainty" | "off";

export type MassiveClusterSceneProps = {
  topology: LiveTopologySnapshot | null;
  frameRef: React.MutableRefObject<LiveFrameSnapshot | null>;
  selectedNeuron: number;
  selectedPart: PartId;
  viewMode: "cluster" | "focus" | "schematic";
  fieldOverlay: FieldOverlayMode;
  cutaway: boolean;
  probeX: number;
  probeZ: number;
  cameraCommand:
    | { type: "zoom"; amount: number; seq: number }
    | { type: "reset"; seq: number }
    | { type: "focusPart"; part: PartId; seq: number }
    | null;
  onSelectNeuron: (neuronId: number) => void;
  onSelectPart: (part: PartId) => void;
};

const RESTING_EXC = new THREE.Color("#f0b56a");
const RESTING_INH = new THREE.Color("#b48eff");
const DEPOL_COLOR = new THREE.Color("#ffe07d");
const SPIKE_COLOR = new THREE.Color("#ff5c8a");
const HYP_COLOR = new THREE.Color("#4576ff");
const TEMP_COLOR = new THREE.Color();

const EDGE_EXC_BASE = new THREE.Color("#1f5a6b");
const EDGE_EXC_HOT = new THREE.Color("#7df6ff");
const EDGE_INH_BASE = new THREE.Color("#3c2d6e");
const EDGE_INH_HOT = new THREE.Color("#d5bfff");

/** Compact merged dendritic crown geometry for instancing across 512 neurons in 1 draw call. */
function buildInstancedDendriteGeo(): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  const up = new THREE.Vector3(0, 1, 0);
  const dirs = [
    new THREE.Vector3(-0.95, 0.25, 0.08),
    new THREE.Vector3(-0.65, 0.65, 0.35),
    new THREE.Vector3(-0.65, -0.58, -0.32),
    new THREE.Vector3(-0.42, 0.35, -0.78),
    new THREE.Vector3(-0.42, -0.35, 0.78),
  ];
  for (const d of dirs) {
    const dir = d.clone().normalize();
    const len = 1.95;
    const cyl = new THREE.CylinderGeometry(0.03, 0.11, len, 5, 1);
    cyl.translate(0, len * 0.5, 0);
    const q = new THREE.Quaternion().setFromUnitVectors(up, dir);
    const m = new THREE.Matrix4().compose(dir.clone().multiplyScalar(0.55), q, new THREE.Vector3(1, 1, 1));
    cyl.applyMatrix4(m);
    parts.push(cyl);
  }
  const merged = mergeGeometries(parts, false);
  parts.forEach((g) => g.dispose());
  return merged ?? new THREE.BufferGeometry();
}

/** Compact tapered axon stalk geometry for instancing across 512 neurons in 1 draw call. */
function buildInstancedAxonGeo(): THREE.BufferGeometry {
  const cyl = new THREE.CylinderGeometry(0.045, 0.11, 5.2, 6, 1);
  cyl.rotateZ(-Math.PI / 2);
  cyl.translate(3.2, -0.2, 0);
  return cyl;
}

function writeLfpPixel(
  data: Uint8Array,
  idx: number,
  valUv: number,
  stdUv: number,
  mode: FieldOverlayMode,
  scaleUv: number,
) {
  const p = idx * 4;
  if (mode === "uncertainty") {
    const u = Math.min(1, Math.max(0, stdUv / 24));
    data[p] = Math.round(16 + u * 165);
    data[p + 1] = Math.round(32 + u * 112);
    data[p + 2] = Math.round(62 + u * 182);
    data[p + 3] = Math.round(48 + u * 168);
    return;
  }
  const norm = Math.max(-1, Math.min(1, valUv / scaleUv));
  const mag = Math.abs(norm);
  const precision = Math.min(1, Math.max(0.45, 1 - stdUv / 32));
  if (norm < 0) {
    data[p] = Math.round(12 + mag * 38);
    data[p + 1] = Math.round(24 + mag * 200);
    data[p + 2] = Math.round(48 + mag * 207);
  } else {
    data[p] = Math.round(18 + mag * 237);
    data[p + 1] = Math.round(24 + mag * 158);
    data[p + 2] = Math.round(42 + mag * 62);
  }
  data[p + 3] = Math.round((20 + Math.pow(mag, 0.68) * 198) * precision);
}

function makeCssLabel(text: string, className: string, color?: string): CSS2DObject {
  const el = document.createElement("div");
  el.className = className;
  el.textContent = text;
  if (color) el.style.setProperty("--label-color", color);
  return new CSS2DObject(el);
}

function computeBasis(meta: LiveTopologySnapshot["neurons"][number]) {
  const d = new THREE.Object3D();
  d.position.set(meta.position[0], meta.position[1], meta.position[2]);
  d.rotation.order = "YZX";
  d.rotation.set(0, meta.yaw, meta.pitch);
  d.scale.setScalar(meta.scale);
  d.updateMatrixWorld(true);
  return d;
}

export default function MassiveClusterScene({
  topology,
  frameRef,
  selectedNeuron,
  selectedPart,
  viewMode,
  fieldOverlay,
  cutaway,
  probeX,
  probeZ,
  cameraCommand,
  onSelectNeuron,
  onSelectPart,
}: MassiveClusterSceneProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const selectNeuronRef = useRef(onSelectNeuron);
  const selectPartRef = useRef(onSelectPart);
  selectNeuronRef.current = onSelectNeuron;
  selectPartRef.current = onSelectPart;

  // Store latest prop values in refs so the 60 FPS RAF loop reads them with zero re-renders!
  const stateRef = useRef({
    selectedNeuron,
    selectedPart,
    viewMode,
    fieldOverlay,
    cutaway,
    probeX,
    probeZ,
  });
  stateRef.current = {
    selectedNeuron,
    selectedPart,
    viewMode,
    fieldOverlay,
    cutaway,
    probeX,
    probeZ,
  };

  const sceneHandleRef = useRef<{
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    scene: THREE.Scene;
    atlas: SharedGeometryAtlas;
    heroRig: NeuronRig | null;
    heroId: number;
    partLabels: CSS2DObject[];
    flyTo: { target: THREE.Vector3; position: THREE.Vector3 } | null;
    focusHeroPart: (neuronId: number, part: PartId) => void;
    resetSlabCamera: () => void;
    rebuildHero: (neuronId: number) => void;
  } | null>(null);

  // Build / rebuild GPU-instanced scene whenever topology changes (64/128/256/512 neurons!)
  useEffect(() => {
    const container = containerRef.current;
    if (!container || !topology) return;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(44, 1, 0.08, 260);
    camera.position.set(0, 26, 52);

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      powerPreference: "high-performance",
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.2;
    renderer.setClearColor(0x000000, 0);
    renderer.domElement.className = "neuron-canvas";
    container.appendChild(renderer.domElement);

    const labelRenderer = new CSS2DRenderer();
    labelRenderer.domElement.className = "label-layer";
    container.appendChild(labelRenderer.domElement);

    // Lighting
    scene.add(new THREE.AmbientLight("#a8bcd8", 1.25));
    const keyLight = new THREE.DirectionalLight("#fff2df", 2.6);
    keyLight.position.set(-16, 28, 24);
    scene.add(keyLight);
    const fillLight = new THREE.DirectionalLight("#6c8dff", 1.4);
    fillLight.position.set(24, -8, 18);
    scene.add(fillLight);
    const rimLight = new THREE.PointLight("#48dcc8", 55, 80);
    rimLight.position.set(-28, 8, -16);
    scene.add(rimLight);

    // Reference grid
    const gridMesh = new THREE.GridHelper(60, 24, "#24354d", "#152236");
    gridMesh.position.y = LFP_SLICE_Y - 0.14;
    const gridMats = Array.isArray(gridMesh.material) ? gridMesh.material : [gridMesh.material];
    gridMats.forEach((m) => {
      m.transparent = true;
      m.opacity = 0.42;
    });
    scene.add(gridMesh);

    // 32×32 Live Bayesian LFP Slice Heatmap
    const fieldData = new Uint8Array(LFP_GRID_SIZE * LFP_GRID_SIZE * 4);
    const fieldTexture = new THREE.DataTexture(fieldData, LFP_GRID_SIZE, LFP_GRID_SIZE, THREE.RGBAFormat);
    fieldTexture.magFilter = THREE.LinearFilter;
    fieldTexture.minFilter = THREE.LinearFilter;
    const fieldGeo = new THREE.PlaneGeometry(LFP_HALF_EXTENT_X * 2, LFP_HALF_EXTENT_Z * 2);
    fieldGeo.rotateX(-Math.PI / 2);
    const fieldMat = new THREE.MeshBasicMaterial({
      map: fieldTexture,
      transparent: true,
      opacity: 0.88,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const fieldMesh = new THREE.Mesh(fieldGeo, fieldMat);
    fieldMesh.position.y = LFP_SLICE_Y;
    fieldMesh.renderOrder = -2;
    scene.add(fieldMesh);

    // 3D Virtual Neuropixels Probe Shank
    const probeGroup = new THREE.Group();
    const probeGeo = new THREE.CylinderGeometry(0.06, 0.14, 14, 8);
    const probeMat = new THREE.MeshStandardMaterial({ color: "#b6c8e0", metalness: 0.8, roughness: 0.22 });
    const probeShaft = new THREE.Mesh(probeGeo, probeMat);
    probeShaft.position.y = 4.6;
    probeGroup.add(probeShaft);
    const tipGeo = new THREE.SphereGeometry(0.32, 12, 10);
    const tipMat = new THREE.MeshBasicMaterial({ color: "#63d8e6", transparent: true, opacity: 0.9 });
    const probeTip = new THREE.Mesh(tipGeo, tipMat);
    probeTip.position.y = LFP_SLICE_Y + 0.18;
    probeGroup.add(probeTip);
    const probeLabel = makeCssLabel("LFP PROBE", "cluster-probe-label", "#63d8e6");
    probeLabel.position.set(0, 12.2, 0);
    probeGroup.add(probeLabel);
    scene.add(probeGroup);

    // 3D Optogenetic Laser Cone (ChR2 blue / NpHR amber)
    const laserGeo = new THREE.ConeGeometry(12, 22, 28, 1, true);
    const laserMat = new THREE.MeshBasicMaterial({
      color: "#3bc4ff",
      transparent: true,
      opacity: 0,
      side: THREE.DoubleSide,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const laserMesh = new THREE.Mesh(laserGeo, laserMat);
    laserMesh.position.y = 8;
    laserMesh.visible = false;
    scene.add(laserMesh);

    // GPU-Instanced Population Meshes (up to 512 neurons in just 3 draw calls!)
    const count = topology.neurons.length;
    const somaGeo = new THREE.IcosahedronGeometry(0.84, 2);
    const somaMat = new THREE.MeshStandardMaterial({
      color: "#ffffff",
      roughness: 0.34,
      metalness: 0.08,
      transparent: true,
      opacity: 0.94,
    });
    const somaInst = new THREE.InstancedMesh(somaGeo, somaMat, count);

    const dendGeo = buildInstancedDendriteGeo();
    const dendMat = new THREE.MeshStandardMaterial({
      color: "#5ecbb9",
      roughness: 0.5,
      transparent: true,
      opacity: 0.55,
    });
    const dendInst = new THREE.InstancedMesh(dendGeo, dendMat, count);

    const axonGeo = buildInstancedAxonGeo();
    const axonMat = new THREE.MeshStandardMaterial({
      color: "#7f92b8",
      roughness: 0.45,
      transparent: true,
      opacity: 0.48,
    });
    const axonInst = new THREE.InstancedMesh(axonGeo, axonMat, count);

    const dummy = new THREE.Object3D();
    for (let i = 0; i < count; i += 1) {
      const m = topology.neurons[i];
      dummy.position.set(m.position[0], m.position[1], m.position[2]);
      dummy.rotation.order = "YZX";
      dummy.rotation.set(0, m.yaw, m.pitch);
      dummy.scale.setScalar(m.scale * 1.45);
      dummy.updateMatrix();
      somaInst.setMatrixAt(i, dummy.matrix);
      dendInst.setMatrixAt(i, dummy.matrix);
      axonInst.setMatrixAt(i, dummy.matrix);
      const baseColor = m.cellType === "pyramidal" ? RESTING_EXC : RESTING_INH;
      somaInst.setColorAt(i, baseColor);
      dendInst.setColorAt(i, m.cellType === "pyramidal" ? new THREE.Color("#52cbb8") : new THREE.Color("#9e7de0"));
    }
    somaInst.instanceMatrix.needsUpdate = true;
    dendInst.instanceMatrix.needsUpdate = true;
    axonInst.instanceMatrix.needsUpdate = true;
    if (somaInst.instanceColor) somaInst.instanceColor.needsUpdate = true;
    scene.add(somaInst);
    scene.add(dendInst);
    scene.add(axonInst);

    // Dynamic Synaptic Connections in ONE LineSegments draw call!
    const eCount = topology.renderEdgeCount;
    const linePositions = new Float32Array(eCount * 6);
    const lineColors = new Float32Array(eCount * 6);
    for (let k = 0; k < eCount; k += 1) {
      const src = topology.neurons[topology.edgeSource[k]].position;
      const tgt = topology.neurons[topology.edgeTarget[k]].position;
      const o = k * 6;
      linePositions[o] = src[0];
      linePositions[o + 1] = src[1];
      linePositions[o + 2] = src[2];
      linePositions[o + 3] = tgt[0];
      linePositions[o + 4] = tgt[1];
      linePositions[o + 5] = tgt[2];
      const base = topology.edgeIsInhib[k] === 1 ? EDGE_INH_BASE : EDGE_EXC_BASE;
      lineColors[o] = base.r;
      lineColors[o + 1] = base.g;
      lineColors[o + 2] = base.b;
      lineColors[o + 3] = base.r;
      lineColors[o + 4] = base.g;
      lineColors[o + 5] = base.b;
    }
    const lineGeo = new THREE.BufferGeometry();
    lineGeo.setAttribute("position", new THREE.BufferAttribute(linePositions, 3));
    lineGeo.setAttribute("color", new THREE.BufferAttribute(lineColors, 3));
    const lineMat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.42,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const edgeLines = new THREE.LineSegments(lineGeo, lineMat);
    scene.add(edgeLines);

    // Shared detailed organelle atlas for the HERO / focused neuron!
    const atlas = createSharedGeometryAtlas();
    const partLabels: CSS2DObject[] = neuronParts
      .filter((p) => p.id !== "field")
      .map((part) => {
        const lbl = makeCssLabel(part.shortName.toUpperCase(), "scene-label", part.color);
        lbl.position.set(part.localFocus[0], part.localFocus[1] + 0.62, part.localFocus[2]);
        lbl.element.style.display = "none";
        return lbl;
      });

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.minDistance = 0.55; // Zoom right inside organelles!
    controls.maxDistance = 120;
    controls.maxPolarAngle = Math.PI * 0.96;

    const defaultTarget = new THREE.Vector3(0, 0.5, 0);
    const defaultPos = new THREE.Vector3(-4, 24, 48);
    controls.target.copy(defaultTarget);
    camera.position.copy(defaultPos);
    controls.update();

    const rebuildHero = (neuronId: number) => {
      const h = sceneHandleRef.current;
      if (!h) return;
      if (h.heroRig) {
        h.scene.remove(h.heroRig.group);
        h.partLabels.forEach((lbl) => { if (lbl.parent) lbl.parent.remove(lbl); });
        h.heroRig.dispose();
        h.heroRig = null;
      }
      const meta = topology.neurons[neuronId];
      if (!meta) return;
      const rig = createNeuronRig(meta, h.atlas);
      // Scale up hero subtly so its detailed organelles read clearly
      rig.group.scale.setScalar(meta.scale * 1.45);
      h.scene.add(rig.group);
      h.heroRig = rig;
      h.heroId = neuronId;
      h.partLabels.forEach((lbl) => rig.group.add(lbl));
    };

    const focusHeroPart = (neuronId: number, part: PartId) => {
      const h = sceneHandleRef.current;
      if (!h) return;
      const meta = topology.neurons[neuronId];
      if (!meta) return;
      if (part === "field") {
        h.flyTo = { target: defaultTarget.clone(), position: defaultPos.clone() };
        return;
      }
      const pMeta = neuronParts.find((p) => p.id === part) ?? neuronParts[1];
      const basis = computeBasis(meta);
      basis.scale.setScalar(meta.scale * 1.45);
      basis.updateMatrixWorld(true);
      const worldPt = new THREE.Vector3(...pMeta.localFocus).applyMatrix4(basis.matrixWorld);
      const viewLocal = part === "soma"
        ? new THREE.Vector3(0.28, 0.34, 0.9)
        : part === "terminals"
          ? new THREE.Vector3(0.65, 0.35, 0.65)
          : new THREE.Vector3(0.15, 0.42, 0.88);
      viewLocal.normalize().applyQuaternion(new THREE.Quaternion().setFromEuler(basis.rotation));
      const dist = pMeta.zoomDistance * 1.4;
      h.flyTo = { target: worldPt, position: worldPt.clone().addScaledVector(viewLocal, dist) };
    };

    const resetSlabCamera = () => {
      const h = sceneHandleRef.current;
      if (h) h.flyTo = { target: defaultTarget.clone(), position: defaultPos.clone() };
    };

    const cancelFly = () => {
      if (sceneHandleRef.current) sceneHandleRef.current.flyTo = null;
    };
    controls.addEventListener("start", cancelFly);

    sceneHandleRef.current = {
      camera,
      controls,
      scene,
      atlas,
      heroRig: null,
      heroId: -1,
      partLabels,
      flyTo: null,
      focusHeroPart,
      resetSlabCamera,
      rebuildHero,
    };
    rebuildHero(Math.min(stateRef.current.selectedNeuron, count - 1));

    // Raycast click on ANY of the 512 neurons OR hero sub-part!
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

      const h = sceneHandleRef.current;
      if (stateRef.current.viewMode === "focus" && h?.heroRig) {
        const heroHits = raycaster.intersectObject(h.heroRig.group, true);
        if (heroHits.length > 0 && heroHits[0].object.userData.partId) {
          selectPartRef.current(heroHits[0].object.userData.partId as PartId);
          return;
        }
      }

      const instHits = raycaster.intersectObject(somaInst, false);
      if (instHits.length > 0 && instHits[0].instanceId !== undefined) {
        selectNeuronRef.current(instHits[0].instanceId);
      }
    };
    renderer.domElement.addEventListener("pointerdown", onDown);
    renderer.domElement.addEventListener("pointerup", onUp);

    const resizeObserver = new ResizeObserver(() => {
      const w = Math.max(container.clientWidth, 1);
      const h = Math.max(container.clientHeight, 1);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
      labelRenderer.setSize(w, h);
    });
    resizeObserver.observe(container);

    // 60 FPS live streaming animation loop (reads frameRef directly — zero React re-render overhead!)
    let rafId = 0;
    const hideMatrix = new THREE.Matrix4().makeScale(0, 0, 0);
    const animate = () => {
      rafId = window.requestAnimationFrame(animate);
      const h = sceneHandleRef.current;
      const st = stateRef.current;
      const live = frameRef.current;

      if (h?.flyTo) {
        controls.target.lerp(h.flyTo.target, 0.11);
        camera.position.lerp(h.flyTo.position, 0.11);
        if (controls.target.distanceTo(h.flyTo.target) < 0.04 && camera.position.distanceTo(h.flyTo.position) < 0.06) {
          controls.target.copy(h.flyTo.target);
          camera.position.copy(h.flyTo.position);
          h.flyTo = null;
        }
      }

      // Move Neuropixels virtual probe
      probeGroup.position.set(st.probeX, 0, st.probeZ);
      probeGroup.visible = st.viewMode !== "focus";

      if (live && live.neuronCount === count) {
        // 1. Update ALL 512 somas in 1 GPU buffer upload
        const dim = st.viewMode === "focus";
        somaMat.opacity = dim ? 0.16 : 0.94;
        dendMat.opacity = dim ? 0.08 : 0.56;
        axonMat.opacity = dim ? 0.07 : 0.48;
        lineMat.opacity = dim ? 0.08 : 0.45;

        for (let i = 0; i < count; i += 1) {
          const isHero = i === st.selectedNeuron;
          // Hide instanced copy where the ultra-detailed hero rig sits
          if (isHero && dim) {
            somaInst.setMatrixAt(i, hideMatrix);
            dendInst.setMatrixAt(i, hideMatrix);
            axonInst.setMatrixAt(i, hideMatrix);
            continue;
          }

          const v = live.voltages[i];
          const fired = live.firedFlags[i] === 1;
          const m = topology.neurons[i];
          const base = m.cellType === "pyramidal" ? RESTING_EXC : RESTING_INH;
          if (fired || v > 15) {
            TEMP_COLOR.copy(SPIKE_COLOR);
          } else if (v >= -64) {
            const t = Math.min(1, (v + 64) / 72);
            TEMP_COLOR.copy(base).lerp(DEPOL_COLOR, t);
          } else {
            const t = Math.min(1, (-64 - v) / 18);
            TEMP_COLOR.copy(base).lerp(HYP_COLOR, t * 0.72);
          }
          somaInst.setColorAt(i, TEMP_COLOR);

          // Subtle scale pulse when firing!
          const s = m.scale * 1.45 * (fired || v > 10 ? 1.38 : 1.0);
          dummy.position.set(m.position[0], m.position[1], m.position[2]);
          dummy.rotation.order = "YZX";
          dummy.rotation.set(0, m.yaw, m.pitch);
          dummy.scale.setScalar(s);
          dummy.updateMatrix();
          somaInst.setMatrixAt(i, dummy.matrix);
        }
        somaInst.instanceMatrix.needsUpdate = true;
        if (somaInst.instanceColor) somaInst.instanceColor.needsUpdate = true;

        // 2. Update 1,200 synaptic edges in 1 GPU color upload
        const colorAttr = lineGeo.getAttribute("color") as THREE.BufferAttribute;
        const arr = colorAttr.array as Float32Array;
        const actArr = live.renderEdgeActivity;
        for (let k = 0; k < eCount; k += 1) {
          const act = Math.min(1, actArr[k] ?? 0);
          const isInh = topology.edgeIsInhib[k] === 1;
          const base = isInh ? EDGE_INH_BASE : EDGE_EXC_BASE;
          const hot = isInh ? EDGE_INH_HOT : EDGE_EXC_HOT;
          TEMP_COLOR.copy(base).lerp(hot, act);
          const o = k * 6;
          arr[o] = TEMP_COLOR.r;
          arr[o + 1] = TEMP_COLOR.g;
          arr[o + 2] = TEMP_COLOR.b;
          arr[o + 3] = TEMP_COLOR.r * 0.55;
          arr[o + 4] = TEMP_COLOR.g * 0.55;
          arr[o + 5] = TEMP_COLOR.b * 0.55;
        }
        colorAttr.needsUpdate = true;

        // 3. Update Hero ultra-detailed HH axon + organelles!
        if (h?.heroRig) {
          const rig = h.heroRig;
          rig.somaMaterial.opacity = st.cutaway ? 0.24 : st.viewMode === "focus" ? 0.72 : 0.9;
          rig.organelleGroup.visible = st.viewMode === "focus" || st.cutaway;
          (rig.probeRing.material as THREE.MeshBasicMaterial).opacity = st.viewMode === "focus" ? 0.85 : 0.95;

          const heroProfile = live.heroAxonVoltages;
          const somaV = heroProfile[0] ?? -65;
          const restCol = topology.neurons[h.heroId]?.cellType === "interneuron" ? RESTING_INH : RESTING_EXC;
          const sAct = THREE.MathUtils.clamp((somaV + 65) / 92, 0, 1);
          rig.somaMaterial.emissive.copy(restCol).lerp(SPIKE_COLOR, sAct);
          rig.somaMaterial.emissiveIntensity = 0.1 + sAct * 1.65;

          for (let c = 0; c < rig.axonSegmentMaterials.length; c += 1) {
            const v = heroProfile[c] ?? -65;
            const mat = rig.axonSegmentMaterials[c];
            if (v >= -65) {
              const t = THREE.MathUtils.clamp((v + 65) / 92, 0, 1);
              if (t > 0.78) TEMP_COLOR.copy(ACTIVE_AXON_COLOR).lerp(SPIKE_PEAK_COLOR, (t - 0.78) / 0.22);
              else TEMP_COLOR.copy(RESTING_AXON_COLOR).lerp(ACTIVE_AXON_COLOR, t / 0.78);
              mat.color.copy(TEMP_COLOR);
              mat.emissive.copy(TEMP_COLOR);
              mat.emissiveIntensity = 0.12 + t * 2.15;
            } else {
              const hyp = THREE.MathUtils.clamp((-65 - v) / 14, 0, 1);
              TEMP_COLOR.copy(RESTING_AXON_COLOR).lerp(HYPERPOL_AXON_COLOR, hyp * 0.75);
              mat.color.copy(TEMP_COLOR);
              mat.emissive.copy(TEMP_COLOR);
              mat.emissiveIntensity = 0.1 + hyp * 0.45;
            }
          }
          for (let r = 0; r < rig.nodeRingMaterials.length; r += 1) {
            const idx = Math.min(heroProfile.length - 1, Math.round((r + 1) * (heroProfile.length / 5)));
            const act = THREE.MathUtils.clamp((heroProfile[idx] + 62) / 92, 0, 1);
            rig.nodeRingMaterials[r].emissiveIntensity = 0.24 + act * 2.6;
          }
          const hAct = THREE.MathUtils.clamp((heroProfile[1] + 62) / 92, 0, 1);
          rig.hillockMaterial.emissiveIntensity = 0.16 + hAct * 1.9;
          const tAct = THREE.MathUtils.clamp((heroProfile[heroProfile.length - 1] + 62) / 92, 0, 1);
          rig.terminalMaterials.forEach((tm) => { tm.emissiveIntensity = 0.14 + tAct * 2.1; });
        }

        // 4. Update Optogenetic Laser Beam
        if (live.opto.active) {
          laserMesh.visible = true;
          laserMesh.position.set(live.opto.x, 7.5, live.opto.z);
          laserMat.color.set(live.opto.type === "chr2" ? "#3bc4ff" : "#ffae42");
          laserMat.opacity = Math.min(0.28, (live.opto.remainingMs / 140) * 0.32);
        } else {
          laserMesh.visible = false;
        }

        // 5. Update 32×32 Bayesian LFP Slice Heatmap
        if (st.fieldOverlay === "off" || st.viewMode === "focus") {
          fieldMesh.visible = false;
        } else {
          fieldMesh.visible = true;
          const scaleUv = Math.max(12, Math.max(Math.abs(live.minLfp), Math.abs(live.maxLfp)) * 0.88);
          for (let i = 0; i < live.lfpMeanGrid.length; i += 1) {
            writeLfpPixel(fieldData, i, live.lfpMeanGrid[i], live.lfpStdGrid[i], st.fieldOverlay, scaleUv);
          }
          fieldTexture.needsUpdate = true;
        }

        // Pulse probe tip glow with local LFP magnitude
        const pMag = Math.min(1, Math.abs(live.probe.posteriorMean) / 18);
        tipMat.color.set(live.probe.posteriorMean < 0 ? "#42e3ff" : "#ffc56e");
        probeTip.scale.setScalar(0.85 + pMag * 0.65);
      }

      controls.update();
      renderer.render(scene, camera);
      labelRenderer.render(scene, camera);
    };
    animate();

    return () => {
      window.cancelAnimationFrame(rafId);
      resizeObserver.disconnect();
      controls.removeEventListener("start", cancelFly);
      controls.dispose();
      renderer.domElement.removeEventListener("pointerdown", onDown);
      renderer.domElement.removeEventListener("pointerup", onUp);

      probeLabel.element.remove();
      partLabels.forEach((l) => l.element.remove());

      const h = sceneHandleRef.current;
      if (h?.heroRig) h.heroRig.dispose();
      atlas.dispose();

      somaGeo.dispose(); somaMat.dispose();
      dendGeo.dispose(); dendMat.dispose();
      axonGeo.dispose(); axonMat.dispose();
      lineGeo.dispose(); lineMat.dispose();
      fieldGeo.dispose(); fieldMat.dispose(); fieldTexture.dispose();
      gridMesh.geometry.dispose(); gridMats.forEach((m) => m.dispose());
      probeGeo.dispose(); probeMat.dispose(); tipGeo.dispose(); tipMat.dispose();
      laserGeo.dispose(); laserMat.dispose();

      renderer.dispose();
      labelRenderer.domElement.remove();
      renderer.domElement.remove();
      sceneHandleRef.current = null;
    };
  }, [topology, frameRef]);

  // Rebuild hero rig & toggle part labels when selectedNeuron or viewMode changes
  useEffect(() => {
    const h = sceneHandleRef.current;
    if (!h || !topology) return;
    if (h.heroId !== selectedNeuron) {
      h.rebuildHero(selectedNeuron);
    }
    h.partLabels.forEach((lbl) => {
      lbl.element.style.display = viewMode === "focus" ? "inline-flex" : "none";
    });
    if (viewMode === "focus") h.focusHeroPart(selectedNeuron, selectedPart);
    else if (viewMode === "cluster") h.resetSlabCamera();
  }, [selectedNeuron, selectedPart, viewMode, topology]);

  // Handle explicit zoom / reset / focusPart commands
  useEffect(() => {
    const h = sceneHandleRef.current;
    if (!h || !cameraCommand) return;
    if (cameraCommand.type === "reset") {
      if (viewMode === "focus") h.focusHeroPart(selectedNeuron, selectedPart);
      else h.resetSlabCamera();
    } else if (cameraCommand.type === "focusPart") {
      h.focusHeroPart(selectedNeuron, cameraCommand.part);
    } else if (cameraCommand.type === "zoom") {
      h.flyTo = null;
      const offset = h.camera.position.clone().sub(h.controls.target);
      const next = THREE.MathUtils.clamp(
        offset.length() * (cameraCommand.amount > 0 ? 0.72 : 1.38),
        h.controls.minDistance,
        h.controls.maxDistance,
      );
      h.camera.position.copy(h.controls.target).add(offset.normalize().multiplyScalar(next));
      h.controls.update();
    }
  }, [cameraCommand, viewMode, selectedNeuron, selectedPart]);

  return <div className="scene-host" ref={containerRef} />;
}
