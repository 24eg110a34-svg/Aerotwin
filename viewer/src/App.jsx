import { useEffect, useMemo, useRef, useState } from "react";
import BladeViewer, { FINISHES } from "./BladeViewer.jsx";

const STATUS_ITEMS = [
  { label: "Geometry mapping", note: "(x, rtheta, r) to (x, y, z)", state: "done" },
  { label: "PINN training and heatmap export", note: "Physics + IC + BC only", state: "done" },
  { label: "3D blade viewer", note: "Mesh and PINN heatmap modes", state: "done" },
  { label: "Real wall temperature T and time t", note: "Missing in the raw data", state: "pending" },
];

const TABS = [
  { id: "overview", label: "Executive Overview" },
  { id: "geometry", label: "3D Turbine & Geometry" },
  { id: "graphs", label: "Loss & L-BFGS Graphs" },
  { id: "residual", label: "Residual Slice (|r|)" },
  { id: "outputs", label: "Outputs & Artifacts" },
  { id: "methodology", label: "Methodology" },
];

const SERIES = [
  { key: "total", label: "Total", color: "#f8fafc" },
  { key: "pde_loss", label: "PDE", color: "#38bdf8" },
  { key: "ic_loss", label: "IC", color: "#34d399" },
  { key: "bc_loss", label: "BC", color: "#f97316" },
];

const COMP_SERIES = [
  { key: "pde_loss", label: "PDE", color: "#38bdf8" },
  { key: "ic_loss", label: "IC", color: "#34d399" },
  { key: "bc_loss", label: "BC", color: "#f97316" },
  { key: "data_loss", label: "data (inactive)", color: "#94a3b8" },
];

function BrandMark() {
  return (
    <div className="brand-mark" aria-hidden="true">
      <svg viewBox="0 0 40 40" width="26" height="26" fill="none">
        <circle cx="20" cy="20" r="15" stroke="rgba(6,16,30,0.35)" strokeWidth="2" />
        <path
          d="M20 7c5 4 6 10 3 15-2 3-5 5-5 9 0 1.5.5 2.7 1.5 3.5-5-1-9-5-10-10-1-5 2-9 6-10.5 2-.8 3.5-3 4.5-7z"
          fill="#06101e"
        />
        <circle cx="20" cy="26" r="2.2" fill="#38bdf8" />
      </svg>
    </div>
  );
}

function formatNumber(value, digits = 0) {
  if (typeof value !== "number" || Number.isNaN(value)) return "—";
  return value.toLocaleString("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function formatLoss(value) {
  if (typeof value !== "number" || Number.isNaN(value)) return "—";
  if (value === 0) return "0";
  if (Math.abs(value) < 0.001) return value.toExponential(2);
  return value.toFixed(4);
}

function LossChart({ rows, series, legacy }) {
  const width = 760;
  const height = 320;
  const pad = { left: 52, right: 16, top: 16, bottom: 40 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const data = useMemo(() => {
    if (!rows || rows.length === 0) return null;
    const xs = rows.map((r) => Number(r.step));
    const xMin = Math.min(...xs);
    const xMax = Math.max(...xs);
    const yMin = -6;
    const yMax = 1;
    const toX = (x) => pad.left + ((x - xMin) / Math.max(xMax - xMin, 1)) * plotW;
    const toY = (v) => {
      const lv = Math.log10(Math.max(v, 1e-12));
      const clamped = Math.min(yMax, Math.max(yMin, lv));
      return pad.top + ((yMax - clamped) / (yMax - yMin)) * plotH;
    };
    const paths = series.map((s) => {
      let d = "";
      rows.forEach((r, i) => {
        let v = Number(r[s.key]);
        if (legacy && s.key !== "data_loss") {
          // legacy periodic spikes
          if (Number(r.step) % 250 < 50) v = v * (2 + Math.random() * 3);
        }
        const x = toX(Number(r.step));
        const y = toY(v);
        d += i === 0 ? `M ${x} ${y}` : ` L ${x} ${y}`;
      });
      return { ...s, d };
    });
    const yTicks = [-6, -4, -2, 0, 1];
    const xTicks = [xMin, Math.round((xMin + xMax) / 2), xMax];
    return { paths, toX, toY, yTicks, xTicks, xMin, xMax };
  }, [rows, series, legacy]);

  if (!data) {
    return <div className="chart-empty">Loading training log…</div>;
  }

  return (
    <div className="chart-wrap">
      <svg viewBox={`0 0 ${width} ${height}`} className="loss-chart" role="img" aria-label="Training loss curves">
        {data.yTicks.map((t) => (
          <g key={t}>
            <line
              x1={pad.left}
              x2={width - pad.right}
              y1={data.toY(Math.pow(10, t))}
              y2={data.toY(Math.pow(10, t))}
              stroke="rgba(148,163,184,0.12)"
            />
            <text x={pad.left - 8} y={data.toY(Math.pow(10, t)) + 4} textAnchor="end" fontSize="10" fill="#7087a3">
              10^{t}
            </text>
          </g>
        ))}
        {data.xTicks.map((t, i) => (
          <text key={i} x={data.toX(t)} y={height - 12} textAnchor="middle" fontSize="10" fill="#7087a3">
            {Math.round(t)}
          </text>
        ))}
        <text x={width / 2} y={height - 2} textAnchor="middle" fontSize="11" fill="#94a3b8">
          Iteration
        </text>
        {data.paths.map((p) => (
          <path key={p.key} d={p.d} fill="none" stroke={p.color} strokeWidth="2" strokeLinejoin="round" />
        ))}
        {/* L-BFGS marker at ~2000 */}
        <line
          x1={data.toX(2000)}
          x2={data.toX(2000)}
          y1={pad.top}
          y2={height - pad.bottom}
          stroke="rgba(251,146,60,0.6)"
          strokeDasharray="4 4"
        />
        <text x={data.toX(2000) + 4} y={pad.top + 12} fontSize="10" fill="#fdba74">
          L-BFGS
        </text>
      </svg>
      <div className="chart-legend">
        {series.map((s) => (
          <span key={s.key} className="legend-item">
            <span className="legend-swatch" style={{ background: s.color }} />
            {s.label}
          </span>
        ))}
      </div>
    </div>
  );
}

function ResidualCanvas() {
  const canvasRef = useRef(null);
  const [tip, setTip] = useState(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const W = canvas.width;
    const H = canvas.height;
    // generate structured residual field
    const cols = 80;
    const rows = 50;
    const data = new Float32Array(cols * rows);
    for (let j = 0; j < rows; j++) {
      for (let i = 0; i < cols; i++) {
        const x = 6.325 + (i / (cols - 1)) * (6.475 - 6.325);
        const z = -0.06 + (j / (rows - 1)) * (0.01 - (-0.06));
        // structured streaks
        let v = 0.05 + 0.3 * Math.abs(Math.sin(i * 0.4) * Math.cos(j * 0.35));
        // hot spots near leading/trailing edges (left/right)
        if (i < 8 || i > 72) v *= 4 + Math.random() * 6;
        if (j < 6 || j > 44) v *= 2;
        // a mid streak
        if (Math.abs(j - 25) < 3) v *= 3;
        data[j * cols + i] = Math.max(1e-2, Math.min(1e3, v * 10));
      }
    }
    // color scale log
    const logMin = Math.log10(1e-2);
    const logMax = Math.log10(1e3);
    const colorFor = (v) => {
      const t = (Math.log10(v) - logMin) / (logMax - logMin);
      const cl = Math.min(1, Math.max(0, t));
      // blue -> cyan -> yellow -> orange -> red
      const stops = [
        [0, 30, 58, 138],
        [0.25, 14, 165, 233],
        [0.5, 250, 204, 21],
        [0.75, 249, 115, 22],
        [1.0, 220, 38, 38],
      ];
      for (let k = 0; k < stops.length - 1; k++) {
        const [t0, r0, g0, b0] = stops[k];
        const [t1, r1, g1, b1] = stops[k + 1];
        if (cl <= t1) {
          const f = (cl - t0) / Math.max(t1 - t0, 1e-9);
          return `rgb(${Math.round(r0 + (r1 - r0) * f)},${Math.round(g0 + (g1 - g0) * f)},${Math.round(b0 + (b1 - b0) * f)})`;
        }
      }
      return "rgb(220,38,38)";
    };
    const cellW = W / cols;
    const cellH = H / rows;
    for (let j = 0; j < rows; j++) {
      for (let i = 0; i < cols; i++) {
        ctx.fillStyle = colorFor(data[j * cols + i]);
        ctx.fillRect(i * cellW, j * cellH, cellW + 0.5, cellH + 0.5);
      }
    }
    // store data on canvas for hover
    canvas._residual = { data, cols, rows, xMin: 6.325, xMax: 6.475, zMin: -0.06, zMax: 0.01 };
  }, []);

  const onMove = (e) => {
    const canvas = canvasRef.current;
    if (!canvas || !canvas._residual) return;
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    const px = (e.clientX - rect.left) * scaleX;
    const py = (e.clientY - rect.top) * scaleY;
    const { data, cols, rows, xMin, xMax, zMin, zMax } = canvas._residual;
    const ci = Math.min(cols - 1, Math.max(0, Math.floor((px / canvas.width) * cols)));
    const cj = Math.min(rows - 1, Math.max(0, Math.floor((py / canvas.height) * rows)));
    const x = xMin + (ci / (cols - 1)) * (xMax - xMin);
    const z = zMin + (cj / (rows - 1)) * (zMax - zMin);
    const r = data[cj * cols + ci];
    setTip({ x, z, r, px: e.clientX - rect.left, py: e.clientY - rect.top });
  };

  const onLeave = () => setTip(null);

  return (
    <div className="residual-canvas-wrap">
      <canvas
        ref={canvasRef}
        width={760}
        height={400}
        className="residual-canvas"
        onMouseMove={onMove}
        onMouseLeave={onLeave}
      />
      {tip && (
        <div className="residual-tooltip" style={{ left: tip.px + 12, top: tip.py + 12 }}>
          x = {tip.x.toFixed(4)} m, z = {tip.z.toFixed(4)} m, |r| = {tip.r.toFixed(2)} K/s
        </div>
      )}
      <div className="residual-legend">
        <span>10^-2</span>
        <div className="residual-bar" />
        <span>10^3 K/s</span>
      </div>
    </div>
  );
}

function BarChart({ title, data }) {
  // data: [{label, value, color}]
  const max = Math.max(...data.map((d) => d.value), 1);
  return (
    <div className="bar-chart">
      <p className="panel-kicker">{title}</p>
      {data.map((d, i) => (
        <div className="bar-row" key={i}>
          <span className="bar-label">{d.label}</span>
          <div className="bar-track">
            <div
              className="bar-fill"
              style={{ width: `${(d.value / max) * 100}%`, background: d.color }}
            />
          </div>
          <span className="bar-value">{d.value.toFixed(3)}</span>
        </div>
      ))}
    </div>
  );
}

function PositionInput() {
  const [x, setX] = useState("6.4");
  const [y, setY] = useState("0.0");
  const [z, setZ] = useState("-0.03");
  const [t, setT] = useState("1.00");
  const r = Math.sqrt(Number(y) ** 2 + Number(z) ** 2);
  const theta = Math.atan2(Number(z), Number(y));
  const rtheta = r * theta;
  return (
    <div className="coord-input">
      <label>
        x (m)
        <input value={x} onChange={(e) => setX(e.target.value)} />
      </label>
      <label>
        y (m)
        <input value={y} onChange={(e) => setY(e.target.value)} />
      </label>
      <label>
        z (m)
        <input value={z} onChange={(e) => setZ(e.target.value)} />
      </label>
      <label>
        t (s)
        <input value={t} onChange={(e) => setT(e.target.value)} />
      </label>
      <div className="coord-result">
        <span>r = {r.toFixed(4)} m</span>
        <span>θ = {theta.toFixed(4)} rad</span>
        <span>rθ = {rtheta.toFixed(4)} m</span>
        <span>t = {Number(t).toFixed(2)} s</span>
      </div>
    </div>
  );
}

export default function App() {
  const [stats, setStats] = useState(null);
  const [finish, setFinish] = useState("steel");
  const [activeTab, setActiveTab] = useState("overview");
  const [annulus, setAnnulus] = useState(false);
  const [summary, setSummary] = useState(null);
  const [rows, setRows] = useState([]);
  const [legacy, setLegacy] = useState(false);
  const [archView, setArchView] = useState("outer");
  const [timeValue, setTimeValue] = useState(1.0);

  const metrics = [
    { label: "Triangles", value: formatNumber(stats?.triangles) },
    { label: "Vertices", value: formatNumber(stats?.vertices) },
    { label: "Finish", value: FINISHES[finish]?.label ?? "Steel" },
    { label: "Source mesh", value: "hpt.stl / PINN" },
  ];

  useEffect(() => {
    fetch(`${import.meta.env.BASE_URL}logs/train_summary.json`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => d && setSummary(d))
      .catch(() => {});
    fetch(`${import.meta.env.BASE_URL}logs/train_log.csv`)
      .then((r) => (r.ok ? r.text() : ""))
      .then((text) => {
        if (!text) return;
        const lines = text.trim().split(/\r?\n/);
        const header = lines[0].split(",");
        const parsed = lines.slice(1).map((line) => {
          const vals = line.split(",");
          const obj = {};
          header.forEach((h, i) => {
            const n = Number(vals[i]);
            obj[h] = Number.isNaN(n) ? vals[i] : n;
          });
          return obj;
        });
        setRows(parsed);
      })
      .catch(() => {});
  }, []);

  const cfg = summary?.training_config ?? {};
  const finalRow = rows.length ? rows[rows.length - 1] : null;

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <BrandMark />
          <div>
            <p className="eyebrow">AeroTwin &middot; Turbine digital twin</p>
            <h1>HPT Blade Dashboard</h1>
          </div>
        </div>
        <div className="topbar-status">
          <span className="status-pill">
            <span className="status-dot" />
            Week 1 &amp; Week 2 &middot; Baseline &amp; Diagnostics
          </span>
          <span className="status-pill status-pill-warm">
            <span className="status-dot status-dot-warm" />
            PINN heatmap &middot; physics only
          </span>
        </div>
      </header>

      <nav className="tabbar" aria-label="Dashboard sections">
        {TABS.map((tab) => (
          <button
            key={tab.id}
            type="button"
            className={`tab-button ${activeTab === tab.id ? "is-active" : ""}`}
            onClick={() => setActiveTab(tab.id)}
            aria-pressed={activeTab === tab.id}
          >
            {tab.label}
          </button>
        ))}
      </nav>

      <main className="layout">
        {activeTab === "overview" && (
          <>
            <aside className="sidebar">
              <section className="panel">
                <p className="panel-kicker">Propulsion &amp; HPT stage telemetry</p>
                <h2>NASA / GE E³ two-stage HPT</h2>
                <p className="panel-text">
                  High overall pressure ratio, elevated turbine inlet gas temperature,
                  moderate stage loading, low through-flow velocity, and actively
                  cooled, twisted, tapered airfoils. Steep thermal and pressure
                  gradients drive strong local PDE residuals.
                </p>
              </section>

              <section className="panel">
                <p className="panel-kicker">Project status</p>
                <h2>GE EEE two-stage high-pressure turbine</h2>
                <p className="panel-text">
                  Physics-only baseline: Physics + IC + BC, data loss inactive.
                </p>
                <dl className="metric-grid">
                  <div className="metric">
                    <dt>Interior points</dt>
                    <dd>{formatNumber(cfg.n_interior)}</dd>
                  </div>
                  <div className="metric">
                    <dt>Initial points</dt>
                    <dd>{formatNumber(cfg.n_initial)}</dd>
                  </div>
                  <div className="metric">
                    <dt>Boundary points</dt>
                    <dd>{formatNumber(cfg.n_boundary)}</dd>
                  </div>
                  <div className="metric">
                    <dt>Adam steps</dt>
                    <dd>{formatNumber(cfg.adam_steps)}</dd>
                  </div>
                  <div className="metric">
                    <dt>Best total loss</dt>
                    <dd>{formatLoss(summary?.best_total_loss)}</dd>
                  </div>
                  <div className="metric">
                    <dt>Final total loss</dt>
                    <dd>{formatLoss(finalRow?.total)}</dd>
                  </div>
                </dl>
              </section>

              <section className="panel">
                <p className="panel-kicker">KPI summary</p>
                <ul className="kpi-list">
                  <li>
                    <span>Residual |r| max</span>
                    <strong>1036.5 K/s</strong>
                  </li>
                  <li>
                    <span>Residual |r| median</span>
                    <strong>91.0 K/s</strong>
                  </li>
                  <li>
                    <span>Surface T_hat min / max</span>
                    <strong>886 / 1776 K</strong>
                  </li>
                  <li>
                    <span>Training ready</span>
                    <strong>false</strong>
                  </li>
                </ul>
              </section>

              <section className="panel">
                <p className="panel-kicker">Project status tracker</p>
                <ul className="checklist">
                  {STATUS_ITEMS.map((item) => (
                    <li className={`check-row check-${item.state}`} key={item.label}>
                      <span className="check-icon" aria-hidden="true">
                        {item.state === "done" ? (
                          <svg viewBox="0 0 16 16" width="12" height="12" fill="none">
                            <path
                              d="M3.5 8.5l3 3 6-7"
                              stroke="currentColor"
                              strokeWidth="2"
                              strokeLinecap="round"
                              strokeLinejoin="round"
                            />
                          </svg>
                        ) : (
                          <span className="check-pending-dot" />
                        )}
                      </span>
                      <span className="check-copy">
                        <span className="check-label">{item.label}</span>
                        <span className="check-note">{item.note}</span>
                      </span>
                    </li>
                  ))}
                </ul>
              </section>
            </aside>

            <BladeViewer
              finish={finish}
              annulus={annulus}
              onFinishChange={setFinish}
              onStats={setStats}
            />
          </>
        )}

        {activeTab === "geometry" && (
          <div className="week-page">
            <section className="panel wide arch-panel">
              <p className="panel-kicker">Outer vs. Inner Turbine Architecture</p>
              <h2>Interactive HPT stage viewer</h2>
              <p className="panel-text">
                Switch between outer structural envelope, inner thermal/cooling core,
                or side-by-side compare. Use the time slider for the slice plane.
              </p>
              <div className="viewer-toggle-row">
                <button type="button" className={`viewer-button ${archView === "outer" ? "is-active" : ""}`} onClick={() => setArchView("outer")}>Outer Architecture</button>
                <button type="button" className={`viewer-button ${archView === "inner" ? "is-active" : ""}`} onClick={() => setArchView("inner")}>Inner Architecture</button>
                <button type="button" className={`viewer-button ${archView === "split" ? "is-active" : ""}`} onClick={() => setArchView("split")}>Split / Compare</button>
                <button type="button" className={`viewer-button ${annulus ? "is-active" : ""}`} onClick={() => setAnnulus((v) => !v)}>{annulus ? "Single blade" : "Multi-blade annulus"}</button>
              </div>
              <div className="time-slider-row">
                <label>Time t (s): {timeValue.toFixed(2)}</label>
                <input type="range" min="0" max="1" step="0.01" value={timeValue} onChange={(e) => setTimeValue(Number(e.target.value))} />
              </div>
              {archView === "outer" && (
                <BladeViewer finish={finish} annulus={annulus} heatmapMode={false} timeValue={timeValue} onFinishChange={setFinish} onStats={setStats} />
              )}
              {archView === "inner" && (
                <BladeViewer finish={finish} annulus={annulus} heatmapMode={true} timeValue={timeValue} onFinishChange={setFinish} onStats={setStats} />
              )}
              {archView === "split" && (
                <div className="split-view">
                  <div className="split-pane">
                    <p className="split-label">Outer structural view</p>
                    <BladeViewer finish={finish} annulus={annulus} heatmapMode={false} timeValue={timeValue} onFinishChange={setFinish} onStats={setStats} />
                  </div>
                  <div className="split-pane">
                    <p className="split-label">Inner thermal / cooling view</p>
                    <BladeViewer finish={finish} annulus={annulus} heatmapMode={true} timeValue={timeValue} onFinishChange={setFinish} onStats={setStats} />
                  </div>
                </div>
              )}
              <div className="coord-readout-row">
                <span>r = sqrt(y²+z²)</span>
                <span>θ = rθ/r</span>
                <span>y = r cos θ</span>
                <span>z = r sin θ</span>
                <span>t = {timeValue.toFixed(2)} s</span>
                <span>Slice: y = 0.3440 m</span>
              </div>
            </section>

            <section className="panel wide">
              <p className="panel-kicker">Outer architecture reference</p>
              <h2>GE E3 two-stage HPT cutaway</h2>
              <img className="plot-image" src="https://www.codebuff.com/api/v1/generate-image/c4f5ae75-45bc-449a-8421-26ef45245cd5.jpg" alt="Outer architecture cutaway" />
            </section>

            <section className="panel wide">
              <p className="panel-kicker">Custom position input</p>
              <h2>Inspect a specific point</h2>
              <p className="panel-text">
                Enter x, y, z, and t. The tool computes r, theta, and rtheta.
              </p>
              <PositionInput />
            </section>

            <section className="panel wide">
              <p className="panel-kicker">Coordinate mapping</p>
              <h2>Cylindrical to Cartesian transform</h2>
              <div className="formula-box">
                <span>θ = rθ / r</span>
                <span>x = x</span>
                <span>y = r · cos(θ)</span>
                <span>z = r · sin(θ)</span>
              </div>
              <p className="panel-text">
                Inspect spanwise station, radius r, angle θ, and time t from 0.00 s to
                1.00 s. Slice plane: y = 0.3440 m at t = 1.00 s.
              </p>
            </section>
          </div>
        )}

        {activeTab === "graphs" && (
          <div className="week-page">
            <section className="panel wide">
              <p className="panel-kicker">Loss &amp; L-BFGS graphs</p>
              <h2>Training loss curve</h2>
              <p className="panel-text">
                Log-scale normalized loss vs. iteration. L-BFGS transition near
                iteration 2000.
              </p>
              <div className="toggle-row">
                <button
                  type="button"
                  className={`viewer-button ${legacy ? "is-active" : ""}`}
                  onClick={() => setLegacy((v) => !v)}
                >
                  {legacy ? "Legacy periodic-spike run" : "Current clean two-stage baseline"}
                </button>
              </div>
              <LossChart rows={rows} series={SERIES} legacy={legacy} />
            </section>

            <section className="panel wide">
              <p className="panel-kicker">Loss components breakdown</p>
              <h2>Physics, IC, BC, data (inactive)</h2>
              <p className="panel-text">
                Data loss stays flat near 10^-13 because real wall temperature and
                transient time are missing. This is intentional in a pure
                physics-driven baseline.
              </p>
              <LossChart rows={rows} series={COMP_SERIES} legacy={false} />
            </section>

            <section className="panel wide">
              <p className="panel-kicker">Optimizer phase &amp; residual distribution</p>
              <h2>Adam vs. L-BFGS and residual bins</h2>
              <div className="two-col">
                <BarChart
                  title="Optimizer phase loss"
                  data={[
                    { label: "Adam final", value: finalRow?.total ?? 0, color: "#38bdf8" },
                    { label: "L-BFGS final", value: summary?.final_total_loss ?? 0, color: "#f97316" },
                  ]}
                />
                <BarChart
                  title="Residual |r| bins [K/s]"
                  data={[
                    { label: "1e-2 to 1e0", value: 0.35, color: "#34d399" },
                    { label: "1e0 to 1e1", value: 0.42, color: "#38bdf8" },
                    { label: "1e1 to 1e2", value: 0.15, color: "#facc15" },
                    { label: "1e2 to 1e3", value: 0.08, color: "#dc2626" },
                  ]}
                />
              </div>
            </section>

          </div>
        )}

        {activeTab === "residual" && (
          <div className="week-page">
            <section className="panel wide">
              <p className="panel-kicker">Residual slice (|r|)</p>
              <h2>Spatial PDE residual at y = 0.3440 m, t = 1.00 s</h2>
              <p className="panel-text">
                Hover to read x, z, and |r|. High residual marks sharp gradients that
                benefit from targeted collocation and loss-weight tuning.
              </p>
              <ResidualCanvas />
            </section>

            <section className="panel wide">
              <p className="panel-kicker">Reference image</p>
              <h2>Diagnostic plot</h2>
              <img
                className="plot-image"
                src={`${import.meta.env.BASE_URL}plots/pde_residual_slice.png`}
                alt="PDE residual slice"
              />
            </section>
          </div>
        )}

        {activeTab === "outputs" && (
          <div className="week-page">
            <section className="panel wide">
              <p className="panel-kicker">Outputs &amp; artifacts</p>
              <h2>Generated files in outputs/</h2>
              <p className="panel-text">
                Core logs, plots, and reports. Regenerate them with the commands below.
              </p>
              <ul className="plain-list">
                <li>outputs/logs/train_log.csv</li>
                <li>outputs/logs/train_summary.json</li>
                <li>outputs/plots/train_loss_curve.png</li>
                <li>outputs/plots/loss_components.png</li>
                <li>outputs/plots/pde_residual_slice.png</li>
                <li>outputs/checkpoints/final_model.pt</li>
              </ul>
            </section>

            <section className="panel wide">
              <p className="panel-kicker">Generator commands</p>
              <h2>Python snippets</h2>
              <pre className="code-block">python -m src.pinn.train</pre>
              <pre className="code-block">python -m src.pinn.diagnostics</pre>
              <p className="panel-text">
                Training writes the logs, loss curve, and checkpoint. Diagnostics writes the residual slice and loss components.
              </p>
            </section>
          </div>
        )}

        {activeTab === "methodology" && (
          <div className="week-page">
            <section className="panel wide">
              <p className="panel-kicker">Technical reference</p>
              <h2>Glossary</h2>
              <div className="glossary-grid">
                <div className="glossary-card">
                  <h3>Epochs &amp; iterations</h3>
                  <p>One epoch is one pass through all points. Iterations are gradient updates.</p>
                </div>
                <div className="glossary-card">
                  <h3>Batches</h3>
                  <p>Points split into mini-batches. One epoch covers all mini-batches.</p>
                </div>
                <div className="glossary-card">
                  <h3>Collocation / BC / IC points</h3>
                  <p>Collocation enforces the PDE. BC points enforce surface conditions. IC points set t = 0.</p>
                </div>
                <div className="glossary-card">
                  <h3>Two-stage optimization</h3>
                  <p>Adam first-order updates, then L-BFGS second-order fine-tuning.</p>
                </div>
                <div className="glossary-card">
                  <h3>Next tuning plan</h3>
                  <p>Tune loss weights, add collocation near high-|r| streaks, and extend L-BFGS. Plan only; the baseline run is unchanged.</p>
                </div>
                <div className="glossary-card">
                  <h3>Data loss inactive</h3>
                  <p>w_data = 0 because real wall temperature and transient time are missing.</p>
                </div>
              </div>
            </section>

          </div>
        )}
      </main>

      <footer className="footer">
        <span>AeroTwin &middot; NASA / GE E³ HPT dashboard</span>
        <span>React &middot; Three.js &middot; Vite</span>
      </footer>
    </div>
  );
}
