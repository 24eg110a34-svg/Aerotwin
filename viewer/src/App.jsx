import { useState } from "react";
import BladeViewer, { FINISHES } from "./BladeViewer.jsx";

const STATUS_ITEMS = [
  { label: "Geometry mapping", note: "(x, rtheta, r) to (x, y, z)", state: "done" },
  { label: "PINN training and heatmap export", note: "Physics + IC + BC only", state: "done" },
  { label: "3D blade viewer", note: "Mesh and PINN heatmap modes", state: "done" },
  { label: "Real wall temperature T and time t", note: "Missing in the raw data", state: "pending" },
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

function formatNumber(value) {
  if (typeof value !== "number" || Number.isNaN(value)) return "—";
  return value.toLocaleString("en-US");
}

export default function App() {
  const [stats, setStats] = useState(null);
  const [finish, setFinish] = useState("steel");

  const metrics = [
    { label: "Triangles", value: formatNumber(stats?.triangles) },
    { label: "Vertices", value: formatNumber(stats?.vertices) },
    { label: "Finish", value: FINISHES[finish]?.label ?? "Steel" },
    { label: "Source mesh", value: "hpt.stl / PINN" },
  ];

  return (
    <div className="app">
      <div className="aura aura-one" aria-hidden="true" />
      <div className="aura aura-two" aria-hidden="true" />

      <header className="topbar">
        <div className="brand">
          <BrandMark />
          <div>
            <p className="eyebrow">AeroTwin &middot; Turbine digital twin</p>
            <h1>HPT Blade Explorer</h1>
          </div>
        </div>
        <div className="topbar-status">
          <span className="status-pill">
            <span className="status-dot" />
            Week 2 &middot; Geometry + PINN
          </span>
          <span className="status-pill status-pill-warm">
            <span className="status-dot status-dot-warm" />
            PINN heatmap &middot; physics only
          </span>
        </div>
      </header>

      <main className="layout">
        <aside className="sidebar">
          <section className="panel">
            <p className="panel-kicker">Model overview</p>
            <h2>GE EEE two-stage high-pressure turbine</h2>
            <p className="panel-text">
              Inspect the high-pressure turbine blade mesh in 3D. Drag to orbit
              around the blade and scroll to zoom.
            </p>
            <dl className="metric-grid">
              {metrics.map((metric) => (
                <div className="metric" key={metric.label}>
                  <dt>{metric.label}</dt>
                  <dd>{metric.value}</dd>
                </div>
              ))}
            </dl>
          </section>

          <section className="panel">
            <p className="panel-kicker">Coordinate mapping</p>
            <div className="formula-box">
              <span>theta = rtheta / r</span>
              <span>x = x</span>
              <span>y = r &middot; cos(theta)</span>
              <span>z = r &middot; sin(theta)</span>
            </div>
            <p className="panel-text">
              Unwrapped cylindrical geometry in inches. <code>theta</code> is in
              radians.
            </p>
          </section>

          <section className="panel">
            <p className="panel-kicker">Project status</p>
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
            <p className="panel-footnote">
              The Heatmap button shows a PINN prediction from physics, initial
              condition, and surface convection only. Real wall temperature{" "}
              <code>T</code> and time <code>t</code> are still missing, so this is
              not measured blade data.
            </p>
          </section>
        </aside>

        <BladeViewer finish={finish} onFinishChange={setFinish} onStats={setStats} />
      </main>

      <footer className="footer">
        <span>AeroTwin &middot; Week 2 viewer</span>
        <span>React &middot; Three.js &middot; OrbitControls</span>
      </footer>
    </div>
  );
}
