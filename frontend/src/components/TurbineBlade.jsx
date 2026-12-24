
import { useMemo } from 'react'
import { useLoader } from '@react-three/fiber'
import { STLLoader } from 'three/addons/loaders/STLLoader.js'
import * as THREE from 'three'

function TurbineBlade() {
  const originalGeometry = useLoader(
    STLLoader,
    '/models/hpt.stl'
  )

  const geometry = useMemo(() => {
    const geo = originalGeometry.clone()

    // Find the centre and dimensions of the STL.
    geo.computeBoundingBox()

    const center = new THREE.Vector3()
    const size = new THREE.Vector3()

    geo.boundingBox.getCenter(center)
    geo.boundingBox.getSize(size)

    // Move the geometry itself to the origin.
    geo.translate(-center.x, -center.y, -center.z)

    // Scale it to fit comfortably in the viewer.
    const largestDimension = Math.max(size.x, size.y, size.z)

    if (largestDimension > 0) {
      const scale = 3 / largestDimension
      geo.scale(scale, scale, scale)
    }

    geo.computeVertexNormals()

    return geo
  }, [originalGeometry])

  return (
    <mesh geometry={geometry}>
      <meshStandardMaterial
        color="#b8c7d9"
        metalness={0.55}
        roughness={0.35}
        side={THREE.DoubleSide}
      />
    </mesh>
  )
}

export default TurbineBlade
