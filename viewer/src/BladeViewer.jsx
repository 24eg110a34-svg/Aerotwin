import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { STLLoader } from "three/examples/jsm/loaders/STLLoader.js";

const MESH_URL = `${import.meta.env.BASE_URL}hpt.stl`;

export default function BladeViewer({ meshUrl = MESH_URL }) {
  const mountRef = useRef(null);
  const [status, setStatus] = useState("Loading blade mesh...");

  useEffect(() => {
    const mount = mountRef.current;
    if (!mount) return undefined;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0f172a);

    const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 1000);
    camera.position.set(3.2, 2.2, 3.2);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(mount.clientWidth || 1, mount.clientHeight || 1);
    mount.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.minDistance = 1.2;
    controls.maxDistance = 12;
    controls.target.set(0, 0, 0);

    const hemiLight = new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 1.1);
    scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight(0xffffff, 2.2);
    keyLight.position.set(4, 6, 5);
    scene.add(keyLight);

    const fillLight = new THREE.DirectionalLight(0x93c5fd, 1.0);
    fillLight.position.set(-5, -2, -4);
    scene.add(fillLight);

    let mesh = null;
    let disposed = false;

    const loader = new STLLoader();
    loader.load(
      meshUrl,
      (geometry) => {
        if (disposed) return;
        geometry.center();
        geometry.computeBoundingBox();
        geometry.computeVertexNormals();

        const size = new THREE.Vector3();
        geometry.boundingBox.getSize(size);
        const maxDim = Math.max(size.x, size.y, size.z) || 1;
        geometry.scale(3 / maxDim, 3 / maxDim, 3 / maxDim);

        const material = new THREE.MeshStandardMaterial({
          color: 0xb8c4d4,
          metalness: 0.65,
          roughness: 0.35,
          side: THREE.DoubleSide,
        });
        mesh = new THREE.Mesh(geometry, material);
        scene.add(mesh);
        controls.update();
        setStatus("Drag to orbit. Scroll to zoom.");
      },
      undefined,
      () => setStatus("Could not load blade mesh.")
    );

    const resize = () => {
      const width = mount.clientWidth || 1;
      const height = mount.clientHeight || 1;
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      renderer.setSize(width, height);
    };
    const observer = new ResizeObserver(resize);
    observer.observe(mount);
    resize();

    let frameId = 0;
    const animate = () => {
      frameId = requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      disposed = true;
      cancelAnimationFrame(frameId);
      observer.disconnect();
      controls.dispose();
      if (mesh) {
        mesh.geometry.dispose();
        mesh.material.dispose();
      }
      renderer.dispose();
      if (renderer.domElement.parentNode === mount) {
        mount.removeChild(renderer.domElement);
      }
    };
  }, [meshUrl]);

  return (
    <section className="viewer">
      <div className="viewer-canvas" ref={mountRef} />
      <p className="viewer-status">{status}</p>
    </section>
  );
}
