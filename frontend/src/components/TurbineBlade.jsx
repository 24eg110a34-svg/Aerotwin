import { useMemo } from 'react'
import { useLoader } from '@react-three/fiber'
import { STLLoader } from 'three/addons/loaders/STLLoader.js'
import * as THREE from 'three'

function TurbineBlade() {
  const originalGeometry = useLoader(
    STLLoader,
    '/models/hpt.stl'
  )

  const { geometry, verticalPosition } = useMemo(() => {
    const geo = originalGeometry.clone()

    geo.center()
    geo.computeBoundingBox()
    geo.computeVertexNormals()

    const size = new THREE.Vector3()
    geo.boundingBox.getSize(size)

    const maxDimension = Math.max(size.x, size.y, size.z) || 1

    geo.scale(
      3.2 / maxDimension,
      3.2 / maxDimension,
      3.2 / maxDimension
    )

    geo.computeBoundingBox()

    const scaledSize = new THREE.Vector3()
    geo.boundingBox.getSize(scaledSize)

    return {
      geometry: geo,
      verticalPosition: scaledSize.y * 0.5 + 0.04
    }
  }, [originalGeometry])

  return (
    <mesh
      geometry={geometry}
      position={[0, verticalPosition, 0]}
      scale={0.88}
    >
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
