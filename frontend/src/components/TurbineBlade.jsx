
import { useMemo } from 'react'
import * as THREE from 'three'

function createBladeGeometry() {
  const geometry = new THREE.BufferGeometry()

  // Blade cross-sections from the root to the tip.
  const sections = [
    { y: 0, chord: 0.85, thickness: 0.22, twist: 0, offset: 0 },
    { y: 0.6, chord: 0.78, thickness: 0.19, twist: 10, offset: 0.03 },
    { y: 1.2, chord: 0.68, thickness: 0.16, twist: 22, offset: 0.08 },
    { y: 1.8, chord: 0.57, thickness: 0.13, twist: 35, offset: 0.14 },
    { y: 2.4, chord: 0.46, thickness: 0.10, twist: 48, offset: 0.20 },
    { y: 3, chord: 0.34, thickness: 0.07, twist: 60, offset: 0.26 }
  ]

  const pointsPerSection = 32
  const positions = []
  const indices = []

  // Generate vertices for each cross-section.
  sections.forEach((section) => {
    const angle = THREE.MathUtils.degToRad(section.twist)

    for (let j = 0; j < pointsPerSection; j++) {
      const t = (j / pointsPerSection) * Math.PI * 2

      const localX = Math.cos(t) * section.chord / 2
      const localZ = Math.sin(t) * section.thickness / 2

      const x = localX * Math.cos(angle) + localZ * Math.sin(angle)
      const z = -localX * Math.sin(angle) + localZ * Math.cos(angle)

      positions.push(
        x + section.offset,
        section.y,
        z
      )
    }
  })

  // Connect the sections using triangles.
  for (let i = 0; i < sections.length - 1; i++) {
    for (let j = 0; j < pointsPerSection; j++) {
      const next = (j + 1) % pointsPerSection

      const a = i * pointsPerSection + j
      const b = i * pointsPerSection + next
      const c = (i + 1) * pointsPerSection + next
      const d = (i + 1) * pointsPerSection + j

      indices.push(a, b, d)
      indices.push(b, c, d)
    }
  }

  // Close the bottom and top surfaces.
  const bottomCenter = positions.length / 3
  positions.push(0, sections[0].y, 0)

  const topCenter = positions.length / 3
  positions.push(
    sections[sections.length - 1].offset,
    sections[sections.length - 1].y,
    0
  )

  for (let j = 0; j < pointsPerSection; j++) {
    const next = (j + 1) % pointsPerSection

    indices.push(bottomCenter, next, j)

    const lastRing = (sections.length - 1) * pointsPerSection
    indices.push(topCenter, lastRing + j, lastRing + next)
  }

  geometry.setAttribute(
    'position',
    new THREE.Float32BufferAttribute(positions, 3)
  )

  geometry.setIndex(indices)
  geometry.computeVertexNormals()

  return geometry
}

function TurbineBlade() {
  const geometry = useMemo(() => createBladeGeometry(), [])

  return (
    <mesh geometry={geometry}>
      <meshStandardMaterial
        color="#b8c7d9"
        metalness={0.7}
        roughness={0.3}
        side={THREE.DoubleSide}
      />
    </mesh>
  )
}

export default TurbineBlade
