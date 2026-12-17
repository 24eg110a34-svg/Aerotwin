import BladeViewer from "./BladeViewer.jsx";

export default function App() {
  return (
    <main className="app">
      <header className="app-header">
        <h1>AeroTwin HPT Blade Viewer</h1>
        <p>Week 1 3D scaffold. Week 2 will add temperature heatmap coloring.</p>
      </header>
      <BladeViewer />
    </main>
  );
}
