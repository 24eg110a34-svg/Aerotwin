import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { STLLoader } from "three/examples/jsm/loaders/STLLoader.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";

const MESH_URL = `${import.meta.env.BASE_URL}hpt.stl`;

export default function BladeViewer({ meshUrl = MESH_URL }) {
  const mountRef = useRef(null);
  const controlsRef = useRef(null);
  const meshRef = useRef(null);
  const resetViewRef = useRef(null);
  const autoRotateRef = useRef(true);
  const wireframeRef = useRef(false);

  const [status, setStatus] = useState("loading");
  const [stats, setStats] = useState(null);
  const [autoRotate, setAutoRotate] = useState(true);
  const [wireframe, setWireframe] = useState(false);

  useEffect(() => {
    autoRotateRef.current = autoRotate;
    if (controlsRef.current) {
      controlsRef.current.autoRotate = autoRotate;
    }
  }, [autoRotate]);

  useEffect(() => {
    wireframeRef.current = wireframe;
    if (meshRef.current) {
      meshRef.current.material.wireframe = wireframe;
    }
  }, [wireframe]);

  useEffect(() => {
    const mount = mountRef.current;
    if (!mount) return undefined;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(38, 1, 0.05, 200);
    const homePosition = new THREE.Vector3(3.2, 2.2, 4.0);
    const homeTarget = new THREE.Vector3(0, 0.4, 0);
    camera.position.copy(homePosition);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(mount.clientWidth || 1, mount.clientHeight || 1);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    mount.appendChild(renderer.domElement);

    const pmrem = new THREE.PMREMGenerator(renderer);
    const roomEnvironment = new RoomEnvironment();
    const environmentTexture = pmrem.fromScene(roomEnvironment, 0.04).texture;
    scene.environment = environmentTexture;
    scene.environmentIntensity = 0.75;
    pmrem.dispose();
    roomEnvironment.dispose?.();

    const hemiLight = new THREE.HemisphereLight(0xbfdbfe, 0x0b1220, 0.55);
    scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight(0xffffff, 2.6);
    keyLight.position.set(4, 6, 4);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(2048, 2048);
    keyLight.shadow.camera.near = 1;
    keyLight.shadow.camera.far = 20;
    keyLight.shadow.camera.left = -4;
    keyLight.shadow.camera.right = 4;
    keyLight.shadow.camera.top = 4;
    keyLight.shadow.camera.bottom = -4;
    keyLight.shadow.bias = -0.0005;
    keyLight.shadow.radius = 4;
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x38bdf8, 2.0);
    rimLight.position.set(-5, 3, -5);
    scene.add(rimLight);

    const warmLight = new THREE.DirectionalLight(0xffb07c, 1.0);
    warmLight.position.set(5, -1, -3);
    scene.add(warmLight);

    const ground = new THREE.Mesh(
      new THREE.PlaneGeometry(20, 20),
      new THREE.ShadowMaterial({ opacity: 0.32 })
    );
    ground.rotation.x = -Math.PI / 2;
    ground.receiveShadow = true;
    scene.add(ground);

    const grid = new THREE.GridHelper(18, 36, 0x38bdf8, 0x1e293b);
    grid.material.transparent = true;
    grid.material.opacity = 0.28;
    grid.position.y = 0.002;
    scene.add(grid);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.minDistance = 2.2;
    controls.maxDistance = 12;
    controls.maxPolarAngle = Math.PI * 0.52;
    controls.autoRotate = autoRotateRef.current;
    controls.autoRotateSpeed = 0.8;
    controls.target.copy(homeTarget);
    controls.update();
    controlsRef.current = controls;

    resetViewRef.current = () => {
      camera.position.copy(homePosition);
      controls.target.copy(homeTarget);
      controls.update();
    };

    let mesh = null;
    let disposed = false;
    let frameId = 0;

    const loader = new STLLoader();
    loader.load(
      meshUrl,
      (geometry) => {
        if (disposed) {
          geometry.dispose();
          return;
        }

        geometry.center();
        geometry.computeBoundingBox();
        geometry.computeVertexNormals();

        const rawSize = new THREE.Vector3();
        geometry.boundingBox.getSize(rawSize);
        const maxDim = Math.max(rawSize.x, rawSize.y, rawSize.z) || 1;
        geometry.scale(3.2 / maxDim, 3.2 / maxDim, 3.2 / maxDim);
        geometry.computeBoundingBox();

        const size = new THREE.Vector3();
        geometry.boundingBox.getSize(size);

        const material = new THREE.MeshPhysicalMaterial({
          color: 0x9db2c8,
          metalness: 0.88,
          roughness: 0.28,
          clearcoat: 0.55,
          clearcoatRoughness: 0.25,
          envMapIntensity: 1.1,
          side: THREE.DoubleSide,
          wireframe: wireframeRef.current,
        });

        mesh = new THREE.Mesh(geometry, material);
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        mesh.position.y = size.y * 0.5 + 0.06;
        scene.add(mesh);
        meshRef.current = mesh;

        homeTarget.set(0, size.y * 0.5, 0);
        const radius = Math.max(size.x, size.y, size.z) * 0.62;
        const distance =
          (radius / Math.sin(THREE.MathUtils.degToRad(camera.fov) / 2)) * 0.95;
        const viewDirection = new THREE.Vector3(0.62, 0.42, 0.66).normalize();
        homePosition.copy(homeTarget).addScaledVector(viewDirection, distance);
        camera.position.copy(homePosition);
        controls.target.copy(homeTarget);
        controls.autoRotate = autoRotateRef.current;
        controls.update();

        const positionCount = geometry.attributes.position.count;
        setStats({
          triangles: positionCount / 3,
          vertices: positionCount,
        });
        setStatus("ready");
      },
      undefined,
      () => {
        if (!disposed) setStatus("error");
      }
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
      if (mesh) {
        scene.remove(mesh);
        mesh.geometry.dispose();
        mesh.material.dispose();
      }
      ground.geometry.dispose();
      ground.material.dispose();
      grid.geometry.dispose();
      grid.material.dispose();
      environmentTexture.dispose();
      controls.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === mount) {
        mount.removeChild(renderer.domElement);
      }
      controlsRef.current = null;
      meshRef.current = null;
      resetViewRef.current = null;
    };
  }, [meshUrl]);

  return (
    <section className="viewer-card" aria-label="3D blade viewer">
      <div className="viewer-canvas" ref={mountRef} />

      <div className="viewer-overlay viewer-overlay-top">
        <span className="viewer-chip">HPT blade mesh</span>
        <span className="viewer-chip viewer-chip-muted">hpt.stl</span>
      </div>

      <div className="viewer-actions">
        <button
          type="button"
          className="viewer-button"
          onClick={() => resetViewRef.current?.()}
        >
          Reset view
        </button>
        <button
          type="button"
          className={`viewer-button ${autoRotate ? "is-active" : ""}`}
          onClick={() => setAutoRotate((value) => !value)}
          aria-pressed={autoRotate}
        >
          Auto-rotate
        </button>
        <button
          type="button"
          className={`viewer-button ${wireframe ? "is-active" : ""}`}
          onClick={() => setWireframe((value) => !value)}
          aria-pressed={wireframe}
        >
          Wireframe
        </button>
      </div>

      {status === "loading" && (
        <div className="viewer-state" role="status">
          <span className="spinner" aria-hidden="true" />
          Loading blade mesh...
        </div>
      )}

      {status === "error" && (
        <div className="viewer-state viewer-state-error" role="alert">
          Could not load blade mesh.
        </div>
      )}

      <div className="viewer-overlay viewer-overlay-bottom">
        <span className="viewer-hint">
          Drag to orbit &middot; Scroll to zoom &middot; Right-drag to pan
        </span>
        {stats && (
          <span className="viewer-stats">
            {stats.triangles.toLocaleString("en-US")} triangles &middot;{" "}
            {stats.vertices.toLocaleString("en-US")} vertices
          </span>
        )}
      </div>
    </section>
  );
}
