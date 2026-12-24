function TurbineBlade() {
  return (
    <mesh>
      <boxGeometry args={[0.5, 3, 0.15]} />
      <meshStandardMaterial color="#b8c7d9" metalness={0.7} roughness={0.3} />
    </mesh>
  )
}

export default TurbineBlade
