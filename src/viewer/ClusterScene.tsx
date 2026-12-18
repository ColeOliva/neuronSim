import { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { CSS2DObject, CSS2DRenderer } from "three/examples/jsm/renderers/CSS2DRenderer.js";
import { neuronParts, type PartId } from "../anatomy";
import {
  localAxonPoint,
  localToWorldPoint,
  type ClusterResult,
} from "../simulation/neuronCluster";
import {
  ACTIVE_AXON_COLOR,
  createNeuronRig,
  createSharedGeometryAtlas,
  HYPERPOL_AXON_COLOR,
  PART_COLORS,
  RESTING_AXON_COLOR,
  SPIKE_PEAK_COLOR,
  type NeuronRig,
} from "./neuronGeometry";

export type FieldOverlayMode = "posterior" | "uncertainty" | "off";

export type ClusterSceneProps = {
  result: ClusterResult;
  frame: number;
  selectedNeuron: number;
  selectedPart: PartId;
  viewMode: "cluster" | "focus" | "schematic";
  fieldOverlay: FieldOverlayMode;
  cutaway: boolean;
  cameraCommand: { type: "zoom"; amount: number; seq: number } | { type: "reset"; seq: number } | { type: "focusPart"; part: PartId; seq: number } | null;
  onSelectNeuron: (neuronId: number) => void;
  onSelectPart: (part: PartId) => void;
};

const RESTING_SOMA_EXC = new THREE.Color("#f5b96e");
const RESTING_SOMA_INH = new THREE.Color("#c49bff");
const ACTIVE_SOMA_COLOR = new THREE.Color("#ff7096");
const HYPERPOL_SOMA_COLOR = new THREE.Color("#4f7cff");
const TEMP_COLOR = new THREE.Color();

/** Scientific diverging colormap for posterior extracellular LFP (µV): blue sink ↔ navy ↔ amber source. */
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
    data[p] = Math.round(18 + u * 168);
    data[p + 1] = Math.round(38 + u * 115);
    data[p + 2] = Math.round(68 + u * 175);
    data[p + 3] = Math.round(55 + u * 175);
    return;
  }

  const norm = Math.max(-1, Math.min(1, valUv / scaleUv));
  const mag = Math.abs(norm);
  // Subtle uncertainty fade so high-precision regions shine crisply
  const precision = Math.min(1, Math.max(0.45, 1 - stdUv / 32));
  if (norm < 0) {
    // Extracellular negative sink (Na⁺ influx) -> luminous cyan-blue
    data[p] = Math.round(14 + mag * 38);
    data[p + 1] = Math.round(28 + mag * 195);
    data[p + 2] = Math.round(48 + mag * 207);
  } else {
    // Extracellular positive source (return current) -> warm gold-coral
    data[p] = Math.round(18 + mag * 237);
    data[p + 1] = Math.round(26 + mag * 156);
    data[p + 2] = Math.round(44 + mag * 62);
  }
  data[p + 3] = Math.round((24 + Math.pow(mag, 0.72) * 195) * precision);
}

function makeCssLabel(text: string, className: string, color?: string): CSS2DObject {
  const el = document.createElement("div");
  el.className = className;
  el.textContent = text;
  if (color) el.style.setProperty("--label-color", color);
  return new CSS2DObject(el);
}

function computeNeuronFrameBasis(meta: ClusterResult["neurons"][number]) {
  const dummy = new THREE.Object3D();
  dummy.position.set(meta.position[0], meta.position[1], meta.position[2]);
  dummy.rotation.order = "YZX";
  dummy.rotation.set(0, meta.yaw, meta.pitch);
  dummy.scale.setScalar(meta.scale);
  dummy.updateMatrixWorld(true);
  return dummy;
}

export default function ClusterScene({
  result,
  frame,
  selectedNeuron,
  selectedPart,
  viewMode,
  fieldOverlay,
  cutaway,
  cameraCommand,
  onSelectNeuron,
  onSelectPart,
}: ClusterSceneProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const selectNeuronRef = useRef(onSelectNeuron);
  const selectPartRef = useRef(onSelectPart);
  selectNeuronRef.current = onSelectNeuron;
  selectPartRef.current = onSelectPart;

  // Live scene handle shared across effects without rebuilding WebGL
  const handleRef = useRef<{
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    rigs: NeuronRig[];
    neuronLabels: CSS2DObject[];
    partLabels: CSS2DObject[];
    synapseCurves: THREE.CatmullRomCurve3[];
    synapseMaterials: THREE.MeshBasicMaterial[];
    pulseMeshes: THREE.Mesh[];
    pulseMaterials: THREE.MeshBasicMaterial[];
    fieldMesh: THREE.Mesh;
    fieldTexture: THREE.DataTexture;
    fieldData: Uint8Array;
    gridMesh: THREE.GridHelper;
    flyTo: { target: THREE.Vector3; position: THREE.Vector3 } | null;
    applyCameraGoal: (target: THREE.Vector3, position: THREE.Vector3) => void;
    focusNeuronPart: (neuronId: number, part: PartId) => void;
    resetClusterCamera: () => void;
  } | null>(null);

  // Build / rebuild 3D cluster whenever topology, neuron count, or seed changes
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(42, 1, 0.08, 160);
    camera.position.set(0, 14, 34);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.18;
    renderer.setClearColor(0x000000, 0);
    renderer.domElement.className = "neuron-canvas";
    renderer.domElement.setAttribute("aria-label", "Interactive 3D neuron cluster simulator");
    container.appendChild(renderer.domElement);

    const labelRenderer = new CSS2DRenderer();
    labelRenderer.domElement.className = "label-layer";
    container.appendChild(labelRenderer.domElement);

    // Rich scientific studio lighting
    scene.add(new THREE.AmbientLight("#a8bcd8", 1.3));
    const keyLight = new THREE.DirectionalLight("#fff2df", 2.9);
    keyLight.position.set(-10, 18, 16);
    scene.add(keyLight);
    const fillLight = new THREE.DirectionalLight("#6c8dff", 1.35);
    fillLight.position.set(14, -6, 12);
    scene.add(fillLight);
    const rimLight = new THREE.PointLight("#48dcc8", 40, 48);
    rimLight.position.set(-16, 4, -10);
    scene.add(rimLight);
    const warmRim = new THREE.PointLight("#ffb17a", 28, 42);
    warmRim.position.set(16, 6, -8);
    scene.add(warmRim);

    // Subtle spatial reference grid beneath the field plane
    const gridMesh = new THREE.GridHelper(38, 19, "#24354d", "#162336");
    gridMesh.position.y = result.fieldConfig.sliceY - 0.12;
    const gridMats = Array.isArray(gridMesh.material) ? gridMesh.material : [gridMesh.material];
    gridMats.forEach((m) => {
      m.transparent = true;
      m.opacity = 0.45;
    });
    scene.add(gridMesh);

    // Volumetric Bayesian LFP posterior field slice (DataTexture updated per frame)
    const { gridSize, halfExtentX, halfExtentZ, sliceY } = result.fieldConfig;
    const fieldData = new Uint8Array(gridSize * gridSize * 4);
    const fieldTexture = new THREE.DataTexture(fieldData, gridSize, gridSize, THREE.RGBAFormat);
    fieldTexture.magFilter = THREE.LinearFilter;
    fieldTexture.minFilter = THREE.LinearFilter;
    fieldTexture.needsUpdate = true;

    const fieldGeo = new THREE.PlaneGeometry(halfExtentX * 2, halfExtentZ * 2, 1, 1);
    fieldGeo.rotateX(-Math.PI / 2);
    const fieldMat = new THREE.MeshBasicMaterial({
      map: fieldTexture,
      transparent: true,
      opacity: 0.9,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const fieldMesh = new THREE.Mesh(fieldGeo, fieldMat);
    fieldMesh.position.y = sliceY;
    fieldMesh.renderOrder = -1;
    scene.add(fieldMesh);

    // Build shared neuron geometry atlas + all neuron rigs (10, 12, or 16 neurons!)
    const atlas = createSharedGeometryAtlas();
    const rigs: NeuronRig[] = [];
    const neuronLabels: CSS2DObject[] = [];
    const pickableRoots: THREE.Object3D[] = [];

    for (const meta of result.neurons) {
      const rig = createNeuronRig(meta, atlas);
      scene.add(rig.group);
      rigs.push(rig);
      pickableRoots.push(rig.group);

      const labelColor = meta.cellType === "pyramidal" ? "#f5b96e" : "#c49bff";
      const label = makeCssLabel(meta.label, "cluster-neuron-label", labelColor);
      label.position.set(0, 1.38, 0);
      rig.group.add(label);
      neuronLabels.push(label);
    }

    // Anatomical sub-part labels (shown only in focus view on the selected neuron!)
    const partLabels: CSS2DObject[] = neuronParts
      .filter((p) => p.id !== "field")
      .map((part) => {
        const lbl = makeCssLabel(part.shortName.toUpperCase(), "scene-label focus-part-label", part.color);
        lbl.position.set(part.localFocus[0], part.localFocus[1] + 0.65, part.localFocus[2]);
        lbl.element.style.display = "none";
        lbl.userData.partId = part.id;
        return lbl;
      });

    // Curved axon-to-dendrite synaptic pathways + animated pulse spheres
    const synapseCurves: THREE.CatmullRomCurve3[] = [];
    const synapseMaterials: THREE.MeshBasicMaterial[] = [];
    const synapseGeos: THREE.BufferGeometry[] = [];
    const pulseMeshes: THREE.Mesh[] = [];
    const pulseMaterials: THREE.MeshBasicMaterial[] = [];
    const sharedPulseGeo = new THREE.SphereGeometry(0.16, 10, 8);

    const terminalLocal = localAxonPoint(1);
    for (const syn of result.synapses) {
      const src = result.neurons[syn.source];
      const tgt = result.neurons[syn.target];
      if (!src || !tgt) continue;
      const startW = localToWorldPoint(src, terminalLocal);
      const endW = localToWorldPoint(tgt, syn.targetLocalOffset);
      const start = new THREE.Vector3(startW[0], startW[1], startW[2]);
      const end = new THREE.Vector3(endW[0], endW[1], endW[2]);
      const mid = start.clone().lerp(end, 0.5);
      const arcBoost = syn.type === "inhibitory" ? -0.9 : 0.75;
      mid.y += arcBoost;
      mid.z += (syn.id % 2 === 0 ? 0.35 : -0.35);

      const curve = new THREE.CatmullRomCurve3([start, mid, end]);
      synapseCurves.push(curve);

      const color = syn.type === "inhibitory" ? "#b59aff" : "#62d8e6";
      const sGeo = new THREE.TubeGeometry(curve, 16, 0.032, 5, false);
      synapseGeos.push(sGeo);
      const sMat = new THREE.MeshBasicMaterial({
        color,
        transparent: true,
        opacity: 0.17,
        depthWrite: false,
      });
      const link = new THREE.Mesh(sGeo, sMat);
      link.userData.synapseId = syn.id;
      scene.add(link);
      synapseMaterials.push(sMat);

      const pMat = new THREE.MeshBasicMaterial({
        color: syn.type === "inhibitory" ? "#e0d4ff" : "#b8f7ff",
        transparent: true,
        opacity: 0,
        depthWrite: false,
      });
      const pulse = new THREE.Mesh(sharedPulseGeo, pMat);
      pulse.visible = false;
      scene.add(pulse);
      pulseMeshes.push(pulse);
      pulseMaterials.push(pMat);
    }

    // OrbitControls tuned for seamless macro cluster -> micro organelle zooming!
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.minDistance = 0.55; // Zoom right into soma organelles, Ranvier nodes & spines!
    controls.maxDistance = 68;
    controls.maxPolarAngle = Math.PI * 0.96;

    // Compute clean centroid so any topology frames harmoniously
    const centroid = new THREE.Vector3();
    for (const n of result.neurons) {
      centroid.x += n.position[0];
      centroid.y += n.position[1];
      centroid.z += n.position[2];
    }
    centroid.divideScalar(result.neurons.length);
    const defaultPos = centroid.clone().add(new THREE.Vector3(-1.5, 13.5, 31));
    camera.position.copy(defaultPos);
    controls.target.copy(centroid);
    controls.update();

    const applyCameraGoal = (target: THREE.Vector3, position: THREE.Vector3) => {
      if (!handleRef.current) return;
      handleRef.current.flyTo = { target: target.clone(), position: position.clone() };
    };

    const resetClusterCamera = () => {
      applyCameraGoal(centroid, defaultPos);
    };

    const focusNeuronPart = (neuronId: number, part: PartId) => {
      const meta = result.neurons[neuronId];
      if (!meta) return;
      if (part === "field") {
        resetClusterCamera();
        return;
      }
      const partMeta = neuronParts.find((p) => p.id === part) ?? neuronParts[1];
      const basis = computeNeuronFrameBasis(meta);
      const localPt = new THREE.Vector3(...partMeta.localFocus);
      const worldPt = localPt.applyMatrix4(basis.matrixWorld);

      // Compute a dramatic 3/4 view angle offset in the neuron's local frame
      const viewDirLocal = part === "soma"
        ? new THREE.Vector3(0.25, 0.32, 0.92)
        : part === "nodes" || part === "myelin" || part === "axon"
          ? new THREE.Vector3(0.18, 0.42, 0.88)
          : part === "terminals"
            ? new THREE.Vector3(0.65, 0.38, 0.65)
            : new THREE.Vector3(-0.35, 0.36, 0.86);
      viewDirLocal.normalize();
      const quat = new THREE.Quaternion().setFromEuler(basis.rotation);
      viewDirLocal.applyQuaternion(quat);

      const dist = partMeta.zoomDistance * (meta.scale / 0.48);
      applyCameraGoal(worldPt, worldPt.clone().addScaledVector(viewDirLocal, dist));
    };

    // Cancel camera fly-to the instant the user interacts so controls never fight them
    const cancelFly = () => {
      if (handleRef.current) handleRef.current.flyTo = null;
    };
    controls.addEventListener("start", cancelFly);

    handleRef.current = {
      camera,
      controls,
      rigs,
      neuronLabels,
      partLabels,
      synapseCurves,
      synapseMaterials,
      pulseMeshes,
      pulseMaterials,
      fieldMesh,
      fieldTexture,
      fieldData,
      gridMesh,
      flyTo: null,
      applyCameraGoal,
      focusNeuronPart,
      resetClusterCamera,
    };

    // Raycast click-to-select neuron & anatomical sub-part
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let downPos: { x: number; y: number } | null = null;
    const onPointerDown = (e: PointerEvent) => {
      downPos = { x: e.clientX, y: e.clientY };
    };
    const onPointerUp = (e: PointerEvent) => {
      if (!downPos || Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y) > 5) {
        downPos = null;
        return;
      }
      downPos = null;
      const bounds = renderer.domElement.getBoundingClientRect();
      pointer.set(
        ((e.clientX - bounds.left) / bounds.width) * 2 - 1,
        -((e.clientY - bounds.top) / bounds.height) * 2 + 1,
      );
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(pickableRoots, true);
      if (hits.length === 0) return;
      let obj: THREE.Object3D | null = hits[0].object;
      while (obj && obj.userData.neuronId === undefined) obj = obj.parent;
      if (obj?.userData.neuronId !== undefined) {
        selectNeuronRef.current(obj.userData.neuronId as number);
      }
      if (hits[0].object.userData.partId) {
        selectPartRef.current(hits[0].object.userData.partId as PartId);
      }
    };
    renderer.domElement.addEventListener("pointerdown", onPointerDown);
    renderer.domElement.addEventListener("pointerup", onPointerUp);

    const resizeObserver = new ResizeObserver(() => {
      const width = Math.max(container.clientWidth, 1);
      const height = Math.max(container.clientHeight, 1);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      renderer.setSize(width, height);
      labelRenderer.setSize(width, height);
    });
    resizeObserver.observe(container);

    let rafId = 0;
    const animate = () => {
      rafId = window.requestAnimationFrame(animate);
      const h = handleRef.current;
      if (h?.flyTo) {
        controls.target.lerp(h.flyTo.target, 0.11);
        camera.position.lerp(h.flyTo.position, 0.11);
        if (
          controls.target.distanceTo(h.flyTo.target) < 0.03 &&
          camera.position.distanceTo(h.flyTo.position) < 0.05
        ) {
          controls.target.copy(h.flyTo.target);
          camera.position.copy(h.flyTo.position);
          h.flyTo = null;
        }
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
      renderer.domElement.removeEventListener("pointerdown", onPointerDown);
      renderer.domElement.removeEventListener("pointerup", onPointerUp);

      // Remove all CSS2D DOM elements cleanly
      neuronLabels.forEach((lbl) => lbl.element.remove());
      partLabels.forEach((lbl) => lbl.element.remove());

      rigs.forEach((r) => r.dispose());
      atlas.dispose();
      synapseGeos.forEach((g) => g.dispose());
      synapseMaterials.forEach((m) => m.dispose());
      sharedPulseGeo.dispose();
      pulseMaterials.forEach((m) => m.dispose());
      fieldGeo.dispose();
      fieldMat.dispose();
      fieldTexture.dispose();
      gridMesh.geometry.dispose();
      gridMats.forEach((m) => m.dispose());

      renderer.dispose();
      labelRenderer.domElement.remove();
      renderer.domElement.remove();
      handleRef.current = null;
    };
  }, [result]);

  // React to view mode, selected neuron, and cutaway state
  useEffect(() => {
    const h = handleRef.current;
    if (!h) return;

    // Attach part labels to selected neuron only in focus mode
    const activeRig = h.rigs[selectedNeuron];
    h.partLabels.forEach((lbl) => {
      if (lbl.parent) lbl.parent.remove(lbl);
      if (activeRig && viewMode === "focus") {
        activeRig.group.add(lbl);
        lbl.element.style.display = "inline-flex";
      } else {
        lbl.element.style.display = "none";
      }
    });

    h.rigs.forEach((rig, idx) => {
      const isSelected = idx === selectedNeuron;
      const dim = viewMode === "focus" && !isSelected;
      const ringMat = rig.probeRing.material as THREE.MeshBasicMaterial;
      ringMat.opacity = isSelected ? 0.85 : 0;

      // Soma opacity: cutaway lets you explore nucleus, nucleolus, mitochondria & ER!
      rig.somaMaterial.opacity = cutaway && isSelected
        ? 0.24
        : dim
          ? 0.22
          : isSelected
            ? 0.78
            : 0.86;
      rig.organelleGroup.visible = !dim;

      // Toggle neuron label clarity
      const lbl = h.neuronLabels[idx];
      if (lbl) {
        lbl.element.style.display = viewMode === "focus" ? (isSelected ? "none" : "none") : "inline-flex";
        lbl.element.classList.toggle("is-selected", isSelected);
      }

      // Highlight selected anatomical part softly
      rig.membraneHighlightParts.forEach((mats, part) => {
        const highlight = isSelected && part === selectedPart && viewMode === "focus";
        mats.forEach((mat) => {
          if (part === "myelin") {
            mat.opacity = dim ? 0.08 : highlight ? 0.72 : result.neurons[idx].cellType === "pyramidal" ? 0.48 : 0.24;
          }
          if (highlight && part !== "soma" && part !== "nodes" && part !== "terminals") {
            mat.emissiveIntensity = Math.max(mat.userData.baseEmissiveIntensity ?? 0.08, 0.36);
          } else if (part === "dendrites") {
            mat.emissiveIntensity = dim ? 0.02 : (mat.userData.baseEmissiveIntensity ?? 0.07);
          }
        });
      });
    });

    if (viewMode === "focus") {
      h.focusNeuronPart(selectedNeuron, selectedPart);
    } else if (viewMode === "cluster") {
      h.resetClusterCamera();
    }
  }, [viewMode, selectedNeuron, selectedPart, cutaway, result]);

  // Handle explicit zoom / reset / focusPart commands from UI buttons
  useEffect(() => {
    const h = handleRef.current;
    if (!h || !cameraCommand) return;
    if (cameraCommand.type === "reset") {
      if (viewMode === "focus") h.focusNeuronPart(selectedNeuron, selectedPart);
      else h.resetClusterCamera();
    } else if (cameraCommand.type === "focusPart") {
      h.focusNeuronPart(selectedNeuron, cameraCommand.part);
    } else if (cameraCommand.type === "zoom") {
      h.flyTo = null;
      const offset = h.camera.position.clone().sub(h.controls.target);
      const nextDist = THREE.MathUtils.clamp(
        offset.length() * (cameraCommand.amount > 0 ? 0.76 : 1.32),
        h.controls.minDistance,
        h.controls.maxDistance,
      );
      h.camera.position.copy(h.controls.target).add(offset.normalize().multiplyScalar(nextDist));
      h.controls.update();
    }
  }, [cameraCommand, viewMode, selectedNeuron, selectedPart]);

  // Per-frame live updates: HH voltages, Nodes of Ranvier, synaptic pulses & Bayesian LFP slice!
  useEffect(() => {
    const h = handleRef.current;
    if (!h) return;
    const sample = result.samples[frame] ?? result.samples[0];
    if (!sample) return;

    // 1. Update each neuron's soma, hillock, 24 axon compartments, Ranvier nodes & boutons
    for (let i = 0; i < h.rigs.length; i += 1) {
      const rig = h.rigs[i];
      const meta = result.neurons[i];
      const profile = sample.voltages[i];
      if (!profile) continue;

      const somaV = profile[0];
      const restBase = meta.cellType === "pyramidal" ? RESTING_SOMA_EXC : RESTING_SOMA_INH;
      if (somaV >= -65) {
        const t = THREE.MathUtils.clamp((somaV + 65) / 95, 0, 1);
        TEMP_COLOR.copy(restBase).lerp(ACTIVE_SOMA_COLOR, t);
        rig.somaMaterial.emissive.copy(TEMP_COLOR);
        rig.somaMaterial.emissiveIntensity = 0.08 + t * 1.45;
      } else {
        const t = THREE.MathUtils.clamp((-65 - somaV) / 14, 0, 1);
        TEMP_COLOR.copy(restBase).lerp(HYPERPOL_SOMA_COLOR, t * 0.75);
        rig.somaMaterial.emissive.copy(TEMP_COLOR);
        rig.somaMaterial.emissiveIntensity = 0.08 + t * 0.45;
      }

      // Hillock flashes first as trigger zone ignites
      const hillV = profile[1] ?? somaV;
      const hillAct = THREE.MathUtils.clamp((hillV + 62) / 92, 0, 1);
      rig.hillockMaterial.emissiveIntensity = 0.14 + hillAct * 1.9;

      // 24 axon segments colored by compartment membrane potential V_m(x, t)
      for (let c = 0; c < rig.axonSegmentMaterials.length; c += 1) {
        const v = profile[c] ?? -65;
        const mat = rig.axonSegmentMaterials[c];
        if (v >= -65) {
          const act = THREE.MathUtils.clamp((v + 65) / 92, 0, 1);
          if (act > 0.78) {
            TEMP_COLOR.copy(ACTIVE_AXON_COLOR).lerp(SPIKE_PEAK_COLOR, (act - 0.78) / 0.22);
          } else {
            TEMP_COLOR.copy(RESTING_AXON_COLOR).lerp(ACTIVE_AXON_COLOR, act / 0.78);
          }
          mat.color.copy(TEMP_COLOR);
          mat.emissive.copy(TEMP_COLOR);
          mat.emissiveIntensity = 0.08 + act * 2.1;
        } else {
          const hyp = THREE.MathUtils.clamp((-65 - v) / 14, 0, 1);
          TEMP_COLOR.copy(RESTING_AXON_COLOR).lerp(HYPERPOL_AXON_COLOR, hyp * 0.8);
          mat.color.copy(TEMP_COLOR);
          mat.emissive.copy(TEMP_COLOR);
          mat.emissiveIntensity = 0.08 + hyp * 0.45;
        }
      }

      // Exposed Nodes of Ranvier light up sharply during saltatory-style propagation
      for (let r = 0; r < rig.nodeRingMaterials.length; r += 1) {
        const nodeMat = rig.nodeRingMaterials[r];
        const compIdx = Math.min(profile.length - 1, Math.round((r + 1) * (profile.length / 5)));
        const act = THREE.MathUtils.clamp((profile[compIdx] + 62) / 92, 0, 1);
        nodeMat.emissiveIntensity = 0.22 + act * 2.6;
      }

      // Presynaptic boutons flash when spike hits terminal
      const termAct = THREE.MathUtils.clamp((profile[profile.length - 1] + 62) / 92, 0, 1);
      for (const tMat of rig.terminalMaterials) {
        tMat.emissiveIntensity = 0.12 + termAct * 2.1;
      }
    }

    // 2. Update synaptic pathway glow & traveling pulse particles
    for (let s = 0; s < result.synapses.length; s += 1) {
      const syn = result.synapses[s];
      const g = sample.synapticConductances[s] ?? 0;
      const norm = THREE.MathUtils.clamp(g / Math.max(0.2, syn.peakConductance * result.options.synapticGain), 0, 1);
      const sMat = h.synapseMaterials[s];
      if (sMat) {
        const isRelated = syn.source === selectedNeuron || syn.target === selectedNeuron;
        sMat.opacity = norm > 0.03
          ? 0.22 + norm * 0.72
          : viewMode === "focus"
            ? (isRelated ? 0.24 : 0.04)
            : isRelated
              ? 0.28
              : 0.11;
      }

      const pulse = h.pulseMeshes[s];
      const pMat = h.pulseMaterials[s];
      if (pulse && pMat) {
        if (norm > 0.05) {
          pulse.visible = true;
          const phase = THREE.MathUtils.clamp(1 - norm * 0.85, 0.08, 0.96);
          h.synapseCurves[s].getPointAt(phase, pulse.position);
          pulse.scale.setScalar(0.65 + norm * 0.8);
          pMat.opacity = 0.4 + norm * 0.6;
        } else {
          pulse.visible = false;
          pMat.opacity = 0;
        }
      }
    }

    // 3. Update Bayesian extracellular LFP posterior slice texture
    if (fieldOverlay === "off") {
      h.fieldMesh.visible = false;
    } else {
      h.fieldMesh.visible = true;
      const { meanGrid, stdGrid } = sample.field;
      const scaleUv = Math.max(12, result.peakLfpUv * 0.72);
      for (let i = 0; i < meanGrid.length; i += 1) {
        writeLfpPixel(h.fieldData, i, meanGrid[i], stdGrid[i], fieldOverlay, scaleUv);
      }
      h.fieldTexture.needsUpdate = true;
    }
  }, [result, frame, fieldOverlay, selectedNeuron, viewMode]);

  return <div className="scene-host" ref={containerRef} />;
}

export { PART_COLORS };
