import BladeViewer from "./BladeViewer.jsx";

const FACTS = [
  { label: "Source mesh", value: "hpt.stl (CAD)" },
  { label: "Mapping", value: "(x, rtheta, r) to (x, y, z)" },
  { label: "Next step", value: "Temperature heatmap (Week 2)" },
];

export default function App() {
  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            <span />
          </div>
          <div>
            <p className="eyebrow">AeroTwin &middot; Turbine digital twin</p>
            <h1>HPT Blade Explorer</h1>
          </div>
        </div>
        <span className="status-pill">
          <span className="status-dot" />
          Week 1 &middot; Geometry
        </span>
      </header>

      <main className="layout">
        <aside className="sidebar">
          <section className="panel">
            <p className="panel-kicker">Model overview</p>
            <h2>GE EEE high-pressure turbine</h2>
            <p className="panel-text">
              Inspect the high-pressure turbine blade mesh in 3D. Drag to orbit
              around the blade and scroll to zoom.
            </p>
          </section>

          <section className="panel">
            <p className="panel-kicker">Dataset</p>
            <dl className="fact-list">
              {FACTS.map((fact) => (
                <div className="fact-row" key={fact.label}>
                  <dt>{fact.label}</dt>
                  <dd>{fact.value}</dd>
                </div>
              ))}
            </dl>
          </section>

          <section className="panel panel-note">
            <p className="panel-kicker">Coloring</p>
            <p className="panel-text">
              This is a metallic preview. A temperature heatmap will be added in
              Week 2 after real <code>T</code> labels are extracted from the CFD
              data.
            </p>
          </section>
        </aside>

        <BladeViewer />
      </main>

      <footer className="footer">
        <span>AeroTwin &middot; Week 1 viewer</span>
        <span>React &middot; Three.js &middot; OrbitControls</span>
      </footer>
    </div>
  );
}
