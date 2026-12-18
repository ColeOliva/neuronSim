import { useMemo, useState, type CSSProperties } from "react";
import { Activity, RotateCcw, Sigma } from "lucide-react";
import {
  getGateTransitions,
  simulateNeuron,
  type SimulationOptions,
} from "../simulation/hodgkinHuxley";

const INITIAL_PATCH: SimulationOptions = {
  seed: 2,
  inputCurrent: 18,
  sodiumChannels: 1200,
  potassiumChannels: 720,
};

export default function PatchLab() {
  const [patchArea, setPatchArea] = useState(20);
  const [inputCurrent, setInputCurrent] = useState(INITIAL_PATCH.inputCurrent);
  const [seed, setSeed] = useState(INITIAL_PATCH.seed);
  const [open, setOpen] = useState(true);
  const [cursorIndex, setCursorIndex] = useState(1100);

  const result = useMemo(
    () => simulateNeuron({
      seed,
      inputCurrent,
      sodiumChannels: patchArea * 60,
      potassiumChannels: patchArea * 36,
    }),
    [seed, inputCurrent, patchArea],
  );

  const sample = result.samples[Math.min(cursorIndex, result.samples.length - 1)] ?? result.samples[0];
  const transitions = useMemo(() => getGateTransitions(sample.voltage, result.dt), [sample.voltage, result.dt]);

  const path = useMemo(() => {
    const W = 520;
    const H = 132;
    const l = 34;
    const r = 10;
    const t = 10;
    const b = 18;
    const pw = W - l - r;
    const ph = H - t - b;
    const pts: string[] = [];
    for (let i = 0; i < result.samples.length; i += 8) {
      const s = result.samples[i];
      const x = l + (s.time / result.duration) * pw;
      const y = t + ((50 - s.voltage) / 140) * ph;
      pts.push(`${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`);
    }
    return pts.join(" ");
  }, [result]);

  const cursorX = 34 + (sample.time / result.duration) * (520 - 44);
  const cursorY = 10 + ((50 - sample.voltage) / 140) * (132 - 28);

  return (
    <section className="patch-lab" aria-labelledby="patch-lab-title">
      <header className="patch-lab-header">
        <div>
          <span className="lab-eyebrow"><span /> SINGLE-PATCH STOCHASTIC REFERENCE &amp; DIFFERENTIAL EQUATIONS</span>
          <h2 id="patch-lab-title">Under the hood: Ion channels &amp; Bayesian field math</h2>
        </div>
        <button className="math-toggle" onClick={() => setOpen((v) => !v)} aria-expanded={open}>
          {open ? "COLLAPSE" : "EXPAND"}
        </button>
      </header>

      {open && (
        <div className="patch-grid">
          <div className="patch-trace-card">
            <div className="patch-card-top">
              <div>
                <span className="plot-overline"><Activity size={12} /> EXACT 8-STATE Na⁺ / 5-STATE K⁺ MARKOV PATCH</span>
                <div className="patch-stats-inline">
                  <strong>{sample.voltage.toFixed(1)} mV</strong>
                  <span>Na⁺ open: <b>{sample.sodiumOpenChannels}</b>/{result.options.sodiumChannels}</span>
                  <span>K⁺ open: <b>{sample.potassiumOpenChannels}</b>/{result.options.potassiumChannels}</span>
                </div>
              </div>
              <button className="run-button patch-reroll" onClick={() => setSeed((s) => s + 1)}>
                <RotateCcw size={12} /> NEW SEED ({seed})
              </button>
            </div>

            <svg className="analytics-svg" viewBox="0 0 520 132" role="img" aria-label="Stochastic single-patch membrane voltage">
              {[-80, -40, 0, 40].map((v) => {
                const y = 10 + ((50 - v) / 140) * (132 - 28);
                return (
                  <g key={v}>
                    <line x1={34} x2={510} y1={y} y2={y} className="chart-gridline" />
                    <text x={29} y={y + 3} textAnchor="end" className="chart-axis-label">{v}</text>
                  </g>
                );
              })}
              <rect x={34 + (5 / 50) * 476} y={10} width={(2 / 50) * 476} height={104} className="stimulus-window" />
              <path d={path} fill="none" stroke="#f5b96e" strokeWidth="1.8" />
              <line x1={cursorX} x2={cursorX} y1={10} y2={114} className="chart-cursor" />
              <circle cx={cursorX} cy={cursorY} r="3.5" fill="#fff0d4" stroke="#f1b86d" strokeWidth="1.6" />
              <text x={510} y={128} textAnchor="end" className="chart-unit-label">ms (t = {sample.time.toFixed(1)})</text>
            </svg>

            <div className="patch-sliders">
              <label className="slider-control">
                <span>Inspect time <b>{sample.time.toFixed(1)} <small>ms</small></b></span>
                <input
                  type="range"
                  min={0}
                  max={result.samples.length - 1}
                  step={10}
                  value={cursorIndex}
                  onChange={(e) => setCursorIndex(Number(e.currentTarget.value))}
                  style={{ "--range-progress": `${(cursorIndex / (result.samples.length - 1)) * 100}%` } as CSSProperties}
                />
              </label>
              <label className="slider-control">
                <span>Patch area <b>{patchArea} <small>µm²</small></b></span>
                <input
                  type="range"
                  min={2}
                  max={40}
                  step={2}
                  value={patchArea}
                  onChange={(e) => setPatchArea(Number(e.currentTarget.value))}
                  style={{ "--range-progress": `${((patchArea - 2) / 38) * 100}%` } as CSSProperties}
                />
              </label>
              <label className="slider-control">
                <span>Pulse I<sub>stim</sub> <b>{inputCurrent} <small>µA/cm²</small></b></span>
                <input
                  type="range"
                  min={0}
                  max={30}
                  step={1}
                  value={inputCurrent}
                  onChange={(e) => setInputCurrent(Number(e.currentTarget.value))}
                  style={{ "--range-progress": `${(inputCurrent / 30) * 100}%` } as CSSProperties}
                />
              </label>
            </div>
          </div>

          <div className="equations-column">
            <div className="equation-card">
              <span><Sigma size={11} /> HODGKIN–HUXLEY CABLE ODE (RUSH–LARSEN)</span>
              <div className="equation">C<sub>m</sub> <span className="fraction"><i>dV<sub>k</sub></i><b>dt</b></span> = I<sub>stim</sub> + I<sub>eph</sub> − I<sub>Na</sub> − I<sub>K</sub> − I<sub>L</sub> − I<sub>syn</sub> + κ(V<sub>k−1</sub> − 2V<sub>k</sub> + V<sub>k+1</sub>)</div>
              <small>AMPA (E = 0 mV, τ<sub>r</sub>/τ<sub>d</sub> = 0.35/2.4 ms) · GABA<sub>A</sub> (E = −75 mV, τ<sub>r</sub>/τ<sub>d</sub> = 0.55/5.2 ms)</small>
            </div>

            <div className="equation-card">
              <span>VOLUME CONDUCTION &amp; CONJUGATE BAYESIAN UPDATE</span>
              <div className="equation">Φ(<b>r</b>, t) = <span className="fraction"><i>1</i><b>4πσ</b></span> Σ <span className="fraction"><i>I<sub>m,j</sub>(t)</i><b>√(|<b>r</b>−<b>r</b><sub>j</sub>|²+ε²)</b></span> &nbsp;·&nbsp; τ<sub>post</sub> = τ<sub>prior</sub> + τ<sub>obs</sub></div>
              <small>μ<sub>post</sub> = (τ<sub>prior</sub>μ<sub>pred</sub> + τ<sub>obs</sub>y) / τ<sub>post</sub> · Kirchhoff conserved (Σ I<sub>m</sub> = 0) · σ = 0.3 S/m</small>
            </div>

            <table className="gate-table">
              <thead>
                <tr><th>Gate</th><th>α ms⁻¹</th><th>β ms⁻¹</th><th>g<sub>∞</sub></th><th>τ ms</th><th>P(open)</th></tr>
              </thead>
              <tbody>
                {transitions.map((g) => (
                  <tr key={g.name}>
                    <th>{g.name}</th>
                    <td>{g.alpha.toFixed(3)}</td>
                    <td>{g.beta.toFixed(3)}</td>
                    <td>{g.steadyState.toFixed(3)}</td>
                    <td>{Number.isFinite(g.timeConstant) ? g.timeConstant.toFixed(2) : "∞"}</td>
                    <td>{g.openProbability.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
}
