import { useState } from 'react'
import { Canvas } from '@react-three/fiber'
import { OrbitControls } from '@react-three/drei'
import TurbineBlade from './components/TurbineBlade'
import TurbineHeatmap from './components/TurbineHeatmap'
import './App.css'

function TemperatureLegend() {
  return (
    <div
      style={{
        position: 'absolute',
        right: '25px',
        bottom: '25px',
        width: '230px',
        padding: '16px',
        borderRadius: '12px',
        background: 'rgba(30, 35, 48, 0.92)',
        color: 'white',
        fontFamily: 'Arial, sans-serif',
        boxShadow: '0 4px 16px rgba(0,0,0,0.3)',
        zIndex: 2,
      }}
    >
      <div style={{ fontSize: '14px', fontWeight: 'bold', marginBottom: '12px' }}>
        Temperature (K)
      </div>

      <div
        style={{
          height: '14px',
          width: '100%',
          borderRadius: '8px',
          background:
            'linear-gradient(to right, #1e3a8a, #0ea5e9, #facc15, #f97316, #dc2626)',
        }}
      />

      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          marginTop: '7px',
          fontSize: '12px',
          color: '#d1d5db',
        }}
      >
        <span>397.8 K</span>
        <span>2033.4 K</span>
      </div>

      <div
        style={{
          marginTop: '12px',
          fontSize: '11px',
          color: '#fbbf24',
          lineHeight: '1.5',
        }}
      >
        PINN prediction — unvalidated.
        Not measured blade temperatures.
      </div>
    </div>
  )
}

function App() {
  const [showHeatmap, setShowHeatmap] = useState(false)

  return (
    <div
      style={{
        width: '100%',
        height: '100vh',
        background: '#171923',
        position: 'relative',
      }}
    >
      <div
        style={{
          position: 'absolute',
          top: 20,
          left: 20,
          zIndex: 2,
          color: 'white',
          fontFamily: 'Arial, sans-serif',
        }}
      >
        <button
          onClick={() => setShowHeatmap((current) => !current)}
          style={{
            padding: '10px 16px',
            borderRadius: '8px',
            border: 'none',
            cursor: 'pointer',
            background: '#64748b',
            color: 'white',
            fontSize: '14px',
          }}
        >
          {showHeatmap ? 'Show original blade' : 'Show temperature heatmap'}
        </button>

        <p style={{ fontSize: '13px', marginTop: '10px' }}>
          {showHeatmap
            ? 'PINN temperature prediction — unvalidated'
            : 'Original turbine blade geometry'}
        </p>
      </div>

      {showHeatmap && <TemperatureLegend />}

      <Canvas camera={{ position: [4, 3, 5], fov: 50 }}>
        <ambientLight intensity={1} />
        <directionalLight position={[5, 5, 5]} intensity={2} />

        {showHeatmap ? <TurbineHeatmap /> : <TurbineBlade />}

        <OrbitControls />
      </Canvas>
    </div>
  )
}

export default App
