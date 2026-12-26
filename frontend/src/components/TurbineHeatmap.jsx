
import { useEffect, useMemo, useState } from 'react'
import { Html } from '@react-three/drei'
import * as THREE from 'three'

function Metric({ label, value, unit = '' }) {
  return (
    <div style={{
      background: 'rgba(255,255,255,0.045)',
      border: '1px solid rgba(148,163,184,0.16)',
      borderRadius: '8px',
      padding: '11px',
    }}>
      <div style={{
        color: '#94a3b8',
        fontSize: '10px',
        letterSpacing: '1px',
        marginBottom: '7px',
      }}>
        {label}
      </div>
      <div style={{
        color: '#f8fafc',
        fontSize: '18px',
        fontWeight: '600',
      }}>
        {value}
        <span style={{ fontSize: '11px', color: '#94a3b8', marginLeft: '4px' }}>
          {unit}
        </span>
      </div>
    </div>
  )
}

function TurbineHeatmap() {
  const [heatmapData, setHeatmapData] = useState(null)
  const [selectedGroup, setSelectedGroup] = useState('all')

  useEffect(() => {
    fetch('/pinn_surface_heatmap.json')
      .then((response) => {
        if (!response.ok) throw new Error('Could not load heatmap data')
        return response.json()
      })
      .then(setHeatmapData)
      .catch((error) => console.error('Heatmap loading error:', error))
  }, [])

  const result = useMemo(() => {
    if (!heatmapData) return null

    const groups = heatmapData.surface_groups || []
    const selected = groups.find((g) => g.id === selectedGroup)

    const vertexStart = selected ? selected.vertex_start : 0
    const vertexCount = selected
      ? selected.vertex_count
      : heatmapData.temperatures_k.length

    const triangleStart = selected ? selected.triangle_start : 0
    const triangleCount = selected
      ? selected.triangle_count
      : heatmapData.triangles.length / 3

    const positions = heatmapData.positions.slice(
      vertexStart * 3,
      (vertexStart + vertexCount) * 3
    )

    const temperatures = heatmapData.temperatures_k.slice(
      vertexStart,
      vertexStart + vertexCount
    )

    const rawIndices = heatmapData.triangles.slice(
      triangleStart * 3,
      (triangleStart + triangleCount) * 3
    )

    const indices = selected
      ? rawIndices.map((index) => index - vertexStart)
      : rawIndices

    // Calculate statistics from the currently selected temperature values.
    const minTemp = Math.min(...temperatures)
    const maxTemp = Math.max(...temperatures)
    const avgTemp =
      temperatures.reduce((sum, value) => sum + value, 0) /
      temperatures.length

    const globalMin = heatmapData.metadata.min_temperature_k
    const globalMax = heatmapData.metadata.max_temperature_k
    const tempRange = globalMax - globalMin || 1

    const colors = new Float32Array(temperatures.length * 3)

    const colorStops = [
      { position: 0, color: new THREE.Color('#1e3a8a') },
      { position: 0.25, color: new THREE.Color('#0ea5e9') },
      { position: 0.5, color: new THREE.Color('#facc15') },
      { position: 0.75, color: new THREE.Color('#f97316') },
      { position: 1, color: new THREE.Color('#dc2626') },
    ]

    temperatures.forEach((temperature, index) => {
      const normalized = THREE.MathUtils.clamp(
        (temperature - globalMin) / tempRange,
        0,
        1
      )

      let lower = colorStops[0]
      let upper = colorStops[colorStops.length - 1]

      for (let i = 0; i < colorStops.length - 1; i++) {
        if (
          normalized >= colorStops[i].position &&
          normalized <= colorStops[i + 1].position
        ) {
          lower = colorStops[i]
          upper = colorStops[i + 1]
          break
        }
      }

      const amount =
        (normalized - lower.position) /
        (upper.position - lower.position || 1)

      const color = lower.color.clone().lerp(upper.color, amount)

      colors[index * 3] = color.r
      colors[index * 3 + 1] = color.g
      colors[index * 3 + 2] = color.b
    })

    const geometry = new THREE.BufferGeometry()

    geometry.setAttribute(
      'position',
      new THREE.BufferAttribute(new Float32Array(positions), 3)
    )

    geometry.setAttribute(
      'color',
      new THREE.BufferAttribute(colors, 3)
    )

    geometry.setIndex(indices)
    geometry.computeVertexNormals()
    geometry.computeBoundingBox()

    const size = new THREE.Vector3()
    geometry.boundingBox.getSize(size)

    const profileCount = selected
      ? selected.profile_count
      : groups.reduce((sum, group) => sum + group.profile_count, 0)

    return {
      geometry,
      verticalPosition: size.y * 0.5 + 0.04,
      selected,
      vertexCount,
      triangleCount,
      profileCount,
      minTemp,
      maxTemp,
      avgTemp,
    }
  }, [heatmapData, selectedGroup])

  useEffect(() => {
    return () => result?.geometry.dispose()
  }, [result])

  if (!result) return null

  const groups = heatmapData.surface_groups || []

  const componentName = result.selected
    ? result.selected.label
    : 'All turbine sections'

  const componentType = result.selected
    ? result.selected.component.toUpperCase()
    : 'COMPLETE ASSEMBLY'

  const stageName = result.selected
    ? `STAGE ${String(result.selected.stage).padStart(2, '0')}`
    : 'ALL STAGES'

  const formatNumber = (value) =>
    Math.round(value).toLocaleString('en-US')

  return (
    <>
      <mesh
        geometry={result.geometry}
        position={[0, result.verticalPosition, 0]}
        scale={Number(heatmapData.metadata.viewer_base_scale ?? 0.88)}
      >
        <meshStandardMaterial
          vertexColors
          side={THREE.DoubleSide}
          metalness={0.12}
          roughness={0.55}
        />
      </mesh>

      <Html fullscreen pointerEvents="none">
        <div style={{
          position: 'absolute',
          inset: 0,
          pointerEvents: 'none',
          fontFamily: 'Arial, sans-serif',
        }}>

          {/* Component selection */}
          <div style={{
            position: 'absolute',
            top: '20px',
            right: '20px',
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'flex-end',
            gap: '8px',
          }}>
            <div style={{
              color: 'white',
              fontSize: '11px',
              letterSpacing: '1.2px',
              background: 'rgba(15,23,42,0.94)',
              padding: '10px 13px',
              borderRadius: '7px',
              border: '1px solid #334155',
            }}>
              SURFACE SELECTION
            </div>

            <div style={{
              display: 'flex',
              flexWrap: 'wrap',
              justifyContent: 'flex-end',
              gap: '6px',
              maxWidth: '300px',
              pointerEvents: 'auto',
            }}>
              {[
                { id: 'all', label: 'All sections' },
                ...groups.map((group) => ({
                  id: group.id,
                  label: group.label,
                })),
              ].map((option) => (
                <button
                  key={option.id}
                  onClick={() => setSelectedGroup(option.id)}
                  style={{
                    padding: '9px 12px',
                    borderRadius: '6px',
                    border: selectedGroup === option.id
                      ? '1px solid #38bdf8'
                      : '1px solid #475569',
                    cursor: 'pointer',
                    background: selectedGroup === option.id
                      ? '#075985'
                      : 'rgba(30,41,59,0.96)',
                    color: 'white',
                    fontSize: '11px',
                    fontWeight: selectedGroup === option.id ? 'bold' : 'normal',
                  }}
                >
                  {option.label}
                </button>
              ))}
            </div>
          </div>

          {/* Component inspection panel */}
          <div style={{
            position: 'absolute',
            left: '20px',
            bottom: '20px',
            width: '285px',
            padding: '17px',
            borderRadius: '12px',
            background: 'rgba(15,23,42,0.95)',
            border: '1px solid #334155',
            boxShadow: '0 8px 28px rgba(0,0,0,0.35)',
            color: 'white',
          }}>
            <div style={{
              fontSize: '10px',
              letterSpacing: '1.5px',
              color: '#38bdf8',
              marginBottom: '10px',
            }}>
              COMPONENT INSPECTOR
            </div>

            <div style={{
              fontSize: '21px',
              fontWeight: 'bold',
              marginBottom: '5px',
            }}>
              {componentName}
            </div>

            <div style={{
              fontSize: '10px',
              color: '#94a3b8',
              letterSpacing: '1px',
              marginBottom: '16px',
            }}>
              {componentType} · {stageName}
            </div>

            <div style={{
              display: 'grid',
              gridTemplateColumns: '1fr 1fr',
              gap: '8px',
              marginBottom: '15px',
            }}>
              <Metric
                label="VERTICES"
                value={formatNumber(result.vertexCount)}
              />
              <Metric
                label="TRIANGLES"
                value={formatNumber(result.triangleCount)}
              />
              <Metric
                label="PROFILES"
                value={result.profileCount}
              />
              <Metric
                label="AVG. TEMPERATURE"
                value={result.avgTemp.toFixed(1)}
                unit="K"
              />
            </div>

            <div style={{
              borderTop: '1px solid #334155',
              paddingTop: '12px',
            }}>
              <div style={{
                fontSize: '10px',
                color: '#94a3b8',
                letterSpacing: '1px',
                marginBottom: '8px',
              }}>
                TEMPERATURE STATISTICS
              </div>

              <div style={{
                display: 'flex',
                justifyContent: 'space-between',
                fontSize: '12px',
                marginBottom: '6px',
              }}>
                <span style={{ color: '#94a3b8' }}>Minimum</span>
                <strong>{result.minTemp.toFixed(2)} K</strong>
              </div>

              <div style={{
                display: 'flex',
                justifyContent: 'space-between',
                fontSize: '12px',
              }}>
                <span style={{ color: '#94a3b8' }}>Maximum</span>
                <strong>{result.maxTemp.toFixed(2)} K</strong>
              </div>
            </div>

            <div style={{
              marginTop: '14px',
              padding: '9px',
              borderRadius: '6px',
              background: 'rgba(245,158,11,0.09)',
              border: '1px solid rgba(245,158,11,0.25)',
              color: '#fbbf24',
              fontSize: '10px',
              lineHeight: '1.5',
            }}>
              PREDICTION STATUS: UNVALIDATED
              <br />
              Values represent PINN predictions, not measured temperatures.
            </div>
          </div>
        </div>
      </Html>
    </>
  )
}

export default TurbineHeatmap
