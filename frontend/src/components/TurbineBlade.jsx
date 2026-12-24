import { Shape } from 'three'

const bladeShape = new Shape()

bladeShape.moveTo(-0.25, 0)

bladeShape.bezierCurveTo(
  -0.18, 0.8,
  -0.08, 2.2,
  0.18, 3
)

bladeShape.bezierCurveTo(
  0.38, 2.2,
  0.3, 0.8,
  0.25, 0
)

bladeShape.closePath()

function TurbineBlade() {
  return (
    <mesh>
      <extrudeGeometry
        args={[
          bladeShape,
          {
            depth: 0.18,
            bevelEnabled: true,
            bevelSegments: 3,
            bevelSize: 0.04,
            bevelThickness: 0.04
          }
        ]}
      />
      <meshStandardMaterial
        color="#b8c7d9"
        metalness={0.7}
        roughness={0.3}
      />
    </mesh>
  )
}

export default TurbineBlade
