import { Canvas } from '@react-three/fiber'
import { OrbitControls } from '@react-three/drei'
import TurbineBlade from './components/TurbineBlade'
import './App.css'

function App() {
  return (
    <div style={{ width: '100%', height: '100vh', background: '#171923' }}>
      <Canvas camera={{ position: [4, 3, 5], fov: 50 }}>
        <ambientLight intensity={1} />
        <directionalLight position={[5, 5, 5]} intensity={2} />
        <TurbineBlade />
        <OrbitControls />
      </Canvas>
    </div>
  )
}

export default App
