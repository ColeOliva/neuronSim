import {
  LiveClusterEngine,
  type LiveFrameSnapshot,
  type LiveSimParams,
  type LiveTopologySnapshot,
} from "./liveEngine";

export type WorkerCommand =
  | { type: "init"; params: Partial<LiveSimParams> }
  | { type: "rebuild"; params: Partial<LiveSimParams> }
  | { type: "setParams"; params: Partial<LiveSimParams> }
  | { type: "setPaused"; paused: boolean }
  | { type: "setSpeed"; speed: number }
  | { type: "setHero"; neuronId: number }
  | { type: "zap"; neuronId: number; current?: number; durationMs?: number }
  | { type: "opto"; mode: "chr2" | "nphr"; x: number; z: number; radius?: number; durationMs?: number }
  | { type: "resetWeights" };

export type WorkerMessage =
  | { type: "topology"; topology: LiveTopologySnapshot }
  | { type: "frame"; frame: LiveFrameSnapshot };

let engine: LiveClusterEngine | null = null;
let paused = false;
let speed = 1; // 1 => 2 ms simulated per ~33ms tick (slow-mo crisp action potential viewing!)
let timerId: ReturnType<typeof setInterval> | null = null;

function postTopology(topology: LiveTopologySnapshot) {
  (self as unknown as Worker).postMessage(
    { type: "topology", topology } satisfies WorkerMessage,
    [
      topology.edgeSource.buffer,
      topology.edgeTarget.buffer,
      topology.edgeIsInhib.buffer,
    ],
  );
}

function postFrame(frame: LiveFrameSnapshot) {
  (self as unknown as Worker).postMessage(
    { type: "frame", frame } satisfies WorkerMessage,
    [
      frame.voltages.buffer,
      frame.adaptation.buffer,
      frame.firedFlags.buffer,
      frame.heroAxonVoltages.buffer,
      frame.lfpMeanGrid.buffer,
      frame.lfpStdGrid.buffer,
      frame.recentSpikes.buffer,
      frame.renderEdgeActivity.buffer,
      frame.psdBins.buffer,
    ],
  );
}

function startLoop() {
  if (timerId !== null) clearInterval(timerId);
  timerId = setInterval(() => {
    if (!engine || paused) return;
    // 2 ms/tick @ 30 Hz = crisp visible traveling waves without blur; 2x/4x speeds up!
    const msToAdvance = Math.max(1, Math.round(2 * speed));
    const snapshot = engine.advanceMs(msToAdvance);
    postFrame(snapshot);
  }, 32);
}

self.onmessage = (event: MessageEvent<WorkerCommand>) => {
  const msg = event.data;
  if (msg.type === "init") {
    engine = new LiveClusterEngine(msg.params);
    postTopology(engine.getTopologySnapshot());
    postFrame(engine.advanceMs(2));
    startLoop();
  } else if (msg.type === "rebuild") {
    if (!engine) engine = new LiveClusterEngine(msg.params);
    else {
      const topo = engine.rebuild(msg.params);
      postTopology(topo);
      postFrame(engine.advanceMs(2));
      return;
    }
    postTopology(engine.getTopologySnapshot());
    postFrame(engine.advanceMs(2));
  } else if (msg.type === "setParams" && engine) {
    engine.params = { ...engine.params, ...msg.params };
  } else if (msg.type === "setPaused") {
    paused = msg.paused;
  } else if (msg.type === "setSpeed") {
    speed = Math.max(0.5, Math.min(4, msg.speed));
  } else if (msg.type === "setHero" && engine) {
    engine.setHeroNeuron(msg.neuronId);
  } else if (msg.type === "zap" && engine) {
    engine.zapCell(msg.neuronId, msg.current ?? 28, msg.durationMs ?? 12);
    if (paused) postFrame(engine.advanceMs(2));
  } else if (msg.type === "opto" && engine) {
    engine.triggerOpto(msg.mode, msg.x, msg.z, msg.radius ?? 12, msg.durationMs ?? 140);
  } else if (msg.type === "resetWeights" && engine) {
    engine.resetWeights();
  }
};
