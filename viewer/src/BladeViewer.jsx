import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { STLLoader } from "three/examples/jsm/loaders/STLLoader.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";

const MESH_URL = `${import.meta.env.BASE_URL}hpt.stl`;
const HEATMAP_URL = `${import.meta.env.BASE_URL}pinn_surface_heatmap.json`;

const THERMAL_STOPS = [
  [0.0, 30, 58, 138],
  [0.25, 14, 165, 233],
  [0.5, 250, 204, 21],
  [0.75, 249, 115, 22],
  [1.0, 220, 38, 38],
];

function thermalColor(value) {
  const t = Math.min(1, Math.max(0, Number.isFinite(value) ? value : 0));
  for (let index = 0; index < THERMAL_STOPS.length - 1; index += 1) {
    const [t0, r0, g0, b0] = THERMAL_STOPS[index];
    const [t1, r1, g1, b1] = THERMAL_STOPS[index + 1];
    if (t <= t1) {
      const f = (t - t0) / Math.max(t1 - t0, 1e-9);
      return [
        (r0 + (r1 - r0) * f) / 255,
        (g0 + (g1 - g0) * f) / 255,
        (b0 + (b1 - b0) * f) / 255,
      ];
    }
  }
  const last = THERMAL_STOPS[THERMAL_STOPS.length - 1];
  return [last[1] / 255, last[2] / 255, last[3] / 255];
}

function srgbToLinear(value) {
  return value <= 0.04045 ? value / 12.92 : Math.pow((value + 0.055) / 1.055, 2.4);
}

export const FINISHES = {
  steel: { label: "Steel", color: 0x9db2c8, metalness: 0.88, roughness: 0.28 },
  titanium: { label: "Titanium", color: 0x7c8f9c, metalness: 0.8, roughness: 0.42 },
  chrome: { label: "Chrome", color: 0xe8eff7, metalness: 1, roughness: 0.07, clearcoat: 0.9 },
  gold: { label: "Gold", color: 0xd9a441, metalness: 1, roughness: 0.2, clearcoat: 0.6 },
};

export const FINISH_ORDER = ["steel", "titanium", "chrome", "gold"];

function makeGlowTexture() {
  const size = 256;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  const gradient = ctx.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  gradient.addColorStop(0, "rgba(56, 189, 248, 0.55)");
  gradient.addColorStop(0.42, "rgba(56, 189, 248, 0.16)");
  gradient.addColorStop(1, "rgba(56, 189, 248, 0)");
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, size, size);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

function makeLabelSprite(text, color) {
  const canvas = document.createElement("canvas");
  canvas.width = 64;
  canvas.height = 64;
  const ctx = canvas.getContext("2d");
  ctx.font = "700 40px 'Segoe UI', system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillStyle = color;
  ctx.fillText(text, 32, 34);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  const material = new THREE.SpriteMaterial({ map: texture, transparent: true, depthTest: false });
  const sprite = new THREE.Sprite(material);
  sprite.scale.set(0.44, 0.44, 1);
  return sprite;
}

export default function BladeViewer({
  meshUrl = MESH_URL,
  heatmapUrl = HEATMAP_URL,
  finish = "steel",
  annulus = false,
  heatmapMode = null,
  timeValue = null,
  onFinishChange,
  onStats,
}) {
  const mountRef = useRef(null);
  const controlsRef = useRef(null);
  const meshRef = useRef(null);
  const heatmapMeshRef = useRef(null);
  const sceneRef = useRef(null);
  const geometryRef = useRef(null);
  const clonesRef = useRef([]);
  const annulusRef = useRef(annulus);
  const resetViewRef = useRef(null);
  const autoRotateRef = useRef(true);
  const wireframeRef = useRef(false);
  const heatmapVisibleRef = useRef(false);
  const heatmapTimeRef = useRef(null);
  const slicePlaneRef = useRef(null);
  const finishRef = useRef(finish);
  const onStatsRef = useRef(onStats);

  const [status, setStatus] = useState("loading");
  const [stats, setStats] = useState(null);
  const [autoRotate, setAutoRotate] = useState(true);
  const [wireframe, setWireframe] = useState(false);
  const [heatmap, setHeatmap] = useState(false);
  const [heatmapInfo, setHeatmapInfo] = useState(null);
  const [currentTime, setCurrentTime] = useState(null);

  useEffect(() => {
    if (heatmapMode === null) return;
    setHeatmap(Boolean(heatmapMode));
  }, [heatmapMode]);

  useEffect(() => {
    const plane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
    const apply = (m) => {
      if (!m) return;
      if (heatmapMode) {
        m.clippingPlanes = [plane];
        m.clipShadows = true;
      } else {
        m.clippingPlanes = null;
      }
      m.needsUpdate = true;
    };
    apply(meshRef.current?.material);
    apply(heatmapMeshRef.current?.material);
    clonesRef.current.forEach((c) => apply(c.material));
    if (slicePlaneRef.current) slicePlaneRef.current.visible = Boolean(heatmapMode);
  }, [heatmapMode]);

  useEffect(() => {
    if (timeValue === null || !heatmapTimeRef.current) return;
    heatmapTimeRef.current(Number(timeValue));
    setCurrentTime(Number(timeValue));
  }, [timeValue]);

  const publishStats = (payload) => {
    if (!payload) return;
    setStats(payload);
    onStatsRef.current?.(payload);
  };

  useEffect(() => {
    heatmapVisibleRef.current = heatmap;
    if (meshRef.current) meshRef.current.visible = !heatmap;
    if (heatmapMeshRef.current) {
      heatmapMeshRef.current.visible = heatmap;
      heatmapMeshRef.current.material.wireframe = wireframeRef.current;
      if (heatmap) publishStats(heatmapMeshRef.current.userData.stats);
    }
    if (!heatmap && meshRef.current) {
      publishStats(meshRef.current.userData.stats);
    }
    resetViewRef.current?.();
  }, [heatmap]);

  onStatsRef.current = onStats;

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
    if (heatmapMeshRef.current) {
      heatmapMeshRef.current.material.wireframe = wireframe;
    }
    clonesRef.current.forEach((clone) => {
      if (clone.material) clone.material.wireframe = wireframe;
    });
  }, [wireframe]);

  useEffect(() => {
    annulusRef.current = annulus;
    if (sceneRef.current && meshRef.current && geometryRef.current) {
      rebuildClones(
        sceneRef.current,
        meshRef.current,
        geometryRef.current,
        wireframeRef.current
      );
      resetViewRef.current?.();
    }
  }, [annulus]);

  useEffect(() => {
    finishRef.current = finish;
    const material = meshRef.current?.material;
    if (!material) return;
    const preset = FINISHES[finish] ?? FINISHES.steel;
    material.color.setHex(preset.color);
    material.metalness = preset.metalness;
    material.roughness = preset.roughness;
    material.clearcoat = preset.clearcoat ?? 0.55;
    material.needsUpdate = true;
  }, [finish]);

  useEffect(() => {
    const onKeyDown = (event) => {
      if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.altKey) return;
      const target = event.target;
      if (
        target instanceof HTMLElement &&
        (target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.isContentEditable)
      ) {
        return;
      }
      const key = event.key.toLowerCase();
      if (key === "r") {
        resetViewRef.current?.();
      } else if (key === "a") {
        setAutoRotate((value) => !value);
      } else if (key === "w") {
        setWireframe((value) => !value);
      } else if (key === "h") {
        setHeatmap((value) => !value);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  useEffect(() => {
    const mount = mountRef.current;
    if (!mount) return undefined;

    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x070d17, 0.045);
    sceneRef.current = scene;

    const camera = new THREE.PerspectiveCamera(38, 1, 0.05, 200);
    const homePosition = new THREE.Vector3(3.2, 2.2, 4.0);
    const homeTarget = new THREE.Vector3(0, 0.4, 0);
    const viewDirection = new THREE.Vector3(0.62, 0.42, 0.66).normalize();
    let fitRadius = 1.8;
    let userMoved = false;
    const frameView = () => {
      const vFov = THREE.MathUtils.degToRad(camera.fov);
      const hFov = 2 * Math.atan(Math.tan(vFov / 2) * Math.max(camera.aspect, 0.01));
      const fitFov = Math.min(vFov, hFov);
      const distance = (fitRadius / Math.sin(fitFov / 2)) * 0.98;
      homePosition.copy(homeTarget).addScaledVector(viewDirection, distance);
      camera.position.copy(homePosition);
      controls.target.copy(homeTarget);
      controls.update();
    };
    camera.position.copy(homePosition);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(mount.clientWidth || 1, mount.clientHeight || 1);
    renderer.setClearColor(0x000000, 0);
    renderer.autoClear = false;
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
    grid.material.opacity = 0.24;
    grid.position.y = 0.002;
    scene.add(grid);

    const slicePlane = new THREE.Mesh(
      new THREE.PlaneGeometry(8, 8),
      new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.18, side: THREE.DoubleSide, depthWrite: false })
    );
    slicePlane.rotation.x = -Math.PI / 2;
    slicePlane.position.y = 0;
    slicePlane.visible = false;
    scene.add(slicePlane);
    slicePlaneRef.current = slicePlane;

    const glowTexture = makeGlowTexture();
    const glowPlane = new THREE.Mesh(
      new THREE.PlaneGeometry(7, 7),
      new THREE.MeshBasicMaterial({
        map: glowTexture,
        transparent: true,
        opacity: 0.55,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        fog: false,
      })
    );
    glowPlane.rotation.x = -Math.PI / 2;
    glowPlane.position.y = 0.004;
    scene.add(glowPlane);

    const ringMaterial = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.5,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      fog: false,
    });
    const ring1 = new THREE.Mesh(new THREE.TorusGeometry(1.85, 0.01, 8, 180), ringMaterial);
    ring1.rotation.x = -Math.PI / 2;
    ring1.position.y = 0.014;
    scene.add(ring1);

    const dialGroup = new THREE.Group();
    const ringMaterial2 = ringMaterial.clone();
    ringMaterial2.color.setHex(0x7dd3fc);
    ringMaterial2.opacity = 0.26;
    const ring2 = new THREE.Mesh(new THREE.TorusGeometry(2.3, 0.006, 8, 180), ringMaterial2);
    ring2.rotation.x = -Math.PI / 2;
    ring2.position.y = 0.012;
    dialGroup.add(ring2);

    const tickGeometry = new THREE.BoxGeometry(0.011, 0.004, 0.08);
    const tickMaterial = new THREE.MeshBasicMaterial({
      color: 0x7dd3fc,
      transparent: true,
      opacity: 0.42,
      fog: false,
    });
    const tickCount = 48;
    for (let index = 0; index < tickCount; index += 1) {
      const angle = (index / tickCount) * Math.PI * 2;
      const tick = new THREE.Mesh(tickGeometry, tickMaterial);
      const radius = index % 4 === 0 ? 2.04 : 2.14;
      tick.position.set(Math.sin(angle) * radius, 0.014, Math.cos(angle) * radius);
      tick.rotation.y = angle;
      if (index % 4 !== 0) tick.scale.z = 0.55;
      dialGroup.add(tick);
    }
    scene.add(dialGroup);

    const dustCount = 420;
    const dustPositions = new Float32Array(dustCount * 3);
    for (let index = 0; index < dustCount; index += 1) {
      const radius = 2.6 + Math.random() * 4.6;
      const angle = Math.random() * Math.PI * 2;
      dustPositions[index * 3] = Math.cos(angle) * radius;
      dustPositions[index * 3 + 1] = 0.15 + Math.random() * 4.2;
      dustPositions[index * 3 + 2] = Math.sin(angle) * radius;
    }
    const dustGeometry = new THREE.BufferGeometry();
    dustGeometry.setAttribute("position", new THREE.BufferAttribute(dustPositions, 3));
    const dustMaterial = new THREE.PointsMaterial({
      color: 0x7dd3fc,
      size: 0.028,
      transparent: true,
      opacity: 0.55,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      sizeAttenuation: true,
      fog: false,
    });
    const dust = new THREE.Points(dustGeometry, dustMaterial);
    scene.add(dust);

    const gizmoScene = new THREE.Scene();
    const gizmoCamera = new THREE.OrthographicCamera(-1.5, 1.5, 1.5, -1.5, 0.1, 20);
    const gizmoDisposables = [];
    const axisDefs = [
      { dir: new THREE.Vector3(1, 0, 0), color: 0xfb7185, hex: "#fb7185", label: "X" },
      { dir: new THREE.Vector3(0, 1, 0), color: 0x34d399, hex: "#34d399", label: "Y" },
      { dir: new THREE.Vector3(0, 0, 1), color: 0x38bdf8, hex: "#38bdf8", label: "Z" },
    ];
    axisDefs.forEach(({ dir, color, hex, label }) => {
      const lineGeometry = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(0, 0, 0),
        dir.clone().multiplyScalar(0.8),
      ]);
      const lineMaterial = new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.95 });
      gizmoScene.add(new THREE.Line(lineGeometry, lineMaterial));

      const tipGeometry = new THREE.SphereGeometry(0.06, 12, 12);
      const tipMaterial = new THREE.MeshBasicMaterial({ color });
      const tip = new THREE.Mesh(tipGeometry, tipMaterial);
      tip.position.copy(dir).multiplyScalar(0.8);
      gizmoScene.add(tip);

      const labelSprite = makeLabelSprite(label, hex);
      labelSprite.position.copy(dir).multiplyScalar(1.2);
      gizmoScene.add(labelSprite);

      gizmoDisposables.push(
        lineGeometry,
        lineMaterial,
        tipGeometry,
        tipMaterial,
        labelSprite.material.map,
        labelSprite.material
      );
    });
    const originGeometry = new THREE.SphereGeometry(0.055, 12, 12);
    const originMaterial = new THREE.MeshBasicMaterial({ color: 0xe2e8f0 });
    gizmoScene.add(new THREE.Mesh(originGeometry, originMaterial));
    gizmoDisposables.push(originGeometry, originMaterial);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.minDistance = 2.2;
    controls.maxDistance = 12;
    controls.maxPolarAngle = Math.PI * 0.52;
    controls.autoRotate = autoRotateRef.current;
    controls.autoRotateSpeed = 0.85;
    controls.target.copy(homeTarget);
    controls.update();
    controlsRef.current = controls;
    controls.addEventListener("start", () => {
      userMoved = true;
    });

    resetViewRef.current = () => {
      frameView();
    };

    const rebuildClones = (targetScene, baseMesh, baseGeometry, wire) => {
      clonesRef.current.forEach((clone) => {
        targetScene.remove(clone);
        clone.geometry.dispose();
        clone.material.dispose();
      });
      clonesRef.current = [];
      if (!annulusRef.current) {
        fitRadius = 1.8;
        return;
      }
      const count = 12;
      const radius = 4.0;
      for (let i = 0; i < count; i += 1) {
        const angle = (i / count) * Math.PI * 2;
        const clone = new THREE.Mesh(baseGeometry.clone(), baseMesh.material.clone());
        clone.position.set(
          Math.sin(angle) * radius,
          baseMesh.position.y,
          Math.cos(angle) * radius
        );
        clone.rotation.y = -angle;
        clone.scale.copy(baseMesh.scale);
        clone.castShadow = true;
        clone.receiveShadow = true;
        clone.material.wireframe = wire;
        targetScene.add(clone);
        clonesRef.current.push(clone);
      }
      fitRadius = annulusRef.current ? 5.6 : 1.8;
    };

    let mesh = null;
    let heatmapMesh = null;
    let disposed = false;
    let frameId = 0;
    const view = { width: 1, height: 1 };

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
        geometryRef.current = geometry;

        const rawSize = new THREE.Vector3();
        geometry.boundingBox.getSize(rawSize);
        const maxDim = Math.max(rawSize.x, rawSize.y, rawSize.z) || 1;
        geometry.scale(3.2 / maxDim, 3.2 / maxDim, 3.2 / maxDim);
        geometry.computeBoundingBox();

        const size = new THREE.Vector3();
        geometry.boundingBox.getSize(size);

        const preset = FINISHES[finishRef.current] ?? FINISHES.steel;
        const material = new THREE.MeshPhysicalMaterial({
          color: preset.color,
          color: 0xfbbf24,
          metalness: 0.92,
          roughness: 0.2,
          clearcoat: 0.7,
          clearcoatRoughness: 0.18,
          envMapIntensity: 1.25,
          side: THREE.DoubleSide,
          wireframe: wireframeRef.current,
        });

        mesh = new THREE.Mesh(geometry, material);
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        mesh.position.y = size.y * 0.5 + 0.04;
        mesh.scale.setScalar(0.88);
        mesh.visible = !heatmapVisibleRef.current;
        if (annulusRef.current) {
          rebuildClones(scene, mesh, geometry, wireframeRef.current);
        }
        const positionCount = geometry.attributes.position.count;
        const statsPayload = {
          triangles: positionCount / 3,
          vertices: positionCount,
        };
        mesh.userData.stats = statsPayload;
        scene.add(mesh);
        meshRef.current = mesh;

        // Stage assembly (outer architecture)
        const stageGroup = new THREE.Group();
        const casing = new THREE.Mesh(
          new THREE.CylinderGeometry(5.4, 5.4, 4.6, 64, 1, true),
          new THREE.MeshBasicMaterial({ color: 0x334155, transparent: true, opacity: 0.18, wireframe: true })
        );
        casing.position.y = mesh.position.y;
        stageGroup.add(casing);
        for (let i = 0; i < 24; i += 1) {
          const angle = (i / 24) * Math.PI * 2;
          const vane = new THREE.Mesh(
            new THREE.BoxGeometry(0.06, 2.6, 0.35),
            new THREE.MeshStandardMaterial({ color: 0x94a3b8, metalness: 0.85, roughness: 0.25 })
          );
          vane.position.set(Math.sin(angle) * 4.8, mesh.position.y, Math.cos(angle) * 4.8);
          vane.rotation.y = -angle;
          stageGroup.add(vane);
        }
        const disk = new THREE.Mesh(
          new THREE.CylinderGeometry(2.4, 2.4, 0.35, 48),
          new THREE.MeshStandardMaterial({ color: 0x64748b, metalness: 0.9, roughness: 0.2 })
        );
        disk.position.y = mesh.position.y - 2.0;
        stageGroup.add(disk);

        // Stage 2 blades
        for (let i = 0; i < 8; i += 1) {
          const clone = mesh.clone();
          clone.scale.setScalar(0.85);
          const angle = (i / 8) * Math.PI * 2;
          clone.position.set(Math.sin(angle) * 2.2, mesh.position.y - 0.6, Math.cos(angle) * 2.2 - 1.8);
          clone.rotation.y = -angle;
          clone.material = mesh.material.clone();
          clone.material.color.setHex(0xf97316);
          stageGroup.add(clone);
        }

        // Cooling manifolds
        for (let i = 0; i < 4; i += 1) {
          const angle = (i / 4) * Math.PI * 2;
          const pipe = new THREE.Mesh(
            new THREE.TorusGeometry(3.6, 0.12, 12, 48),
            new THREE.MeshStandardMaterial({ color: 0x38bdf8, metalness: 0.7, roughness: 0.3 })
          );
          pipe.position.set(0, mesh.position.y + (i - 1.5) * 0.9, 0);
          pipe.rotation.x = Math.PI / 2;
          pipe.rotation.z = angle;
          stageGroup.add(pipe);
        }

        scene.add(stageGroup);

        fitRadius = 6.2;

        homeTarget.set(0, mesh.position.y, 0);
        fitRadius = Math.max(size.x, size.y, size.z) * 0.56;
        userMoved = false;
        controls.autoRotate = autoRotateRef.current;
        frameView();

        publishStats(statsPayload);
        setStatus("ready");
      },
      undefined,
      () => {
        if (!disposed) setStatus("error");
      }
    );

    fetch(heatmapUrl)
      .then((response) => {
        if (!response.ok) throw new Error(`Heatmap request failed: ${response.status}`);
        return response.json();
      })
      .then((data) => {
        if (disposed) return;
        const metadata = data.metadata ?? {};
        const minT = Number(metadata.min_temperature_k ?? 0);
        const maxT = Number(metadata.max_temperature_k ?? 1);
        const span = Math.max(maxT - minT, 1e-6);

        const rawFrames = Array.isArray(data.frames) && data.frames.length > 1 ? data.frames : null;
        const frames = rawFrames
          ? rawFrames.map((frame) => ({
              time: Number(frame.time_s ?? 0),
              temps: Float32Array.from(frame.temperatures_k ?? []),
            }))
          : [
              {
                time: Number(metadata.time_s ?? 0),
                temps: Float32Array.from(data.temperatures_k ?? []),
              },
            ];
        const timeStart = frames[0].time;
        const timeEnd = frames[frames.length - 1].time;
        const defaultTime = Number(metadata.time_s ?? timeEnd);

        const positions = new Float32Array(data.positions ?? []);
        const vertexCount = Math.floor(positions.length / 3);
        const colors = new Float32Array(vertexCount * 3);

        const refreshColors = (requestedTime) => {
          if (vertexCount === 0) return;
          const clamped = Math.min(timeEnd, Math.max(timeStart, requestedTime));
          let lowerIndex = 0;
          if (frames.length > 1) {
            const fraction =
              ((clamped - timeStart) / Math.max(timeEnd - timeStart, 1e-9)) * (frames.length - 1);
            lowerIndex = Math.min(frames.length - 2, Math.max(0, Math.floor(fraction)));
          }
          const lower = frames[lowerIndex];
          const upper = frames[Math.min(frames.length - 1, lowerIndex + 1)];
          const blend =
            frames.length > 1
              ? Math.min(1, Math.max(0, (clamped - lower.time) / Math.max(upper.time - lower.time, 1e-9)))
              : 0;
          for (let index = 0; index < vertexCount; index += 1) {
            const tLower = lower.temps[index] ?? 0;
            const tUpper = upper.temps[index] ?? tLower;
            const temperature = tLower + (tUpper - tLower) * blend;
            const color = thermalColor((temperature - minT) / span);
            colors[index * 3] = srgbToLinear(color[0]);
            colors[index * 3 + 1] = srgbToLinear(color[1]);
            colors[index * 3 + 2] = srgbToLinear(color[2]);
          }
        };

        const heatGeometry = new THREE.BufferGeometry();
        heatGeometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
        const colorAttribute = new THREE.BufferAttribute(colors, 3);
        colorAttribute.setUsage(THREE.DynamicDrawUsage);
        heatGeometry.setAttribute("color", colorAttribute);
        heatGeometry.setIndex(data.triangles ?? []);
        heatGeometry.computeVertexNormals();
        heatGeometry.computeBoundingBox();
        const heatSize = new THREE.Vector3();
        heatGeometry.boundingBox.getSize(heatSize);

        refreshColors(defaultTime);
        heatmapTimeRef.current = refreshColors;
        setCurrentTime(defaultTime);

        const heatMaterial = new THREE.MeshStandardMaterial({
          vertexColors: true,
          metalness: 0.05,
          roughness: 0.5,
          envMapIntensity: 0.6,
          side: THREE.DoubleSide,
          wireframe: wireframeRef.current,
          toneMapped: false,
        });
        heatmapMesh = new THREE.Mesh(heatGeometry, heatMaterial);
        heatmapMesh.castShadow = true;
        heatmapMesh.receiveShadow = true;
        heatmapMesh.position.y = heatSize.y * 0.5 + 0.04;
        heatmapMesh.scale.setScalar(Number(metadata.viewer_base_scale ?? 0.88));
        heatmapMesh.visible = heatmapVisibleRef.current;
        heatmapMesh.userData.stats = {
          triangles: Math.floor((data.triangles?.length ?? 0) / 3),
          vertices: vertexCount,
        };
        scene.add(heatmapMesh);
        heatmapMeshRef.current = heatmapMesh;
        setHeatmapInfo({
          minTemperature: minT,
          maxTemperature: maxT,
          timeS: defaultTime,
          timeStart,
          timeEnd,
          timeFrames: frames.length,
        });
        if (heatmapVisibleRef.current) publishStats(heatmapMesh.userData.stats);
      })
      .catch(() => {
        if (!disposed) setHeatmapInfo(null);
      });

    const resize = () => {
      const width = mount.clientWidth || 1;
      const height = mount.clientHeight || 1;
      view.width = width;
      view.height = height;
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      renderer.setSize(width, height);
      if (mesh && !userMoved) {
        frameView();
      }
    };
    const observer = new ResizeObserver(resize);
    observer.observe(mount);
    resize();

    let lastTime = performance.now();
    const animate = (now) => {
      frameId = requestAnimationFrame(animate);
      const delta = Math.min((now - lastTime) / 1000, 0.05);
      lastTime = now;

      controls.update();
      dialGroup.rotation.y += delta * 0.12;
      dust.rotation.y += delta * 0.012;

      if (mesh && mesh.scale.x < 1) {
        const next = Math.min(1, mesh.scale.x + (1 - mesh.scale.x) * Math.min(1, delta * 6));
        mesh.scale.setScalar(next);
      }
      if (heatmapMesh && heatmapMesh.scale.x < 1) {
        const next = Math.min(1, heatmapMesh.scale.x + (1 - heatmapMesh.scale.x) * Math.min(1, delta * 6));
        heatmapMesh.scale.setScalar(next);
      }

      renderer.clear();
      renderer.setViewport(0, 0, view.width, view.height);
      renderer.setScissorTest(false);
      renderer.render(scene, camera);

      if (view.width >= 520) {
        const size = 88;
        renderer.setViewport(16, 54, size, size);
        renderer.setScissor(16, 54, size, size);
        renderer.setScissorTest(true);
        renderer.clearDepth();
        gizmoCamera.position
          .copy(camera.position)
          .sub(controls.target)
          .normalize()
          .multiplyScalar(4);
        gizmoCamera.up.copy(camera.up);
        gizmoCamera.lookAt(0, 0, 0);
        renderer.render(gizmoScene, gizmoCamera);
        renderer.setScissorTest(false);
      }
    };
    frameId = requestAnimationFrame(animate);

    return () => {
      disposed = true;
      cancelAnimationFrame(frameId);
      observer.disconnect();
      if (mesh) {
        scene.remove(mesh);
        mesh.geometry.dispose();
        mesh.material.dispose();
      }
      if (heatmapMesh) {
        scene.remove(heatmapMesh);
        heatmapMesh.geometry.dispose();
        heatmapMesh.material.dispose();
      }
      clonesRef.current.forEach((clone) => {
        scene.remove(clone);
        clone.geometry.dispose();
        clone.material.dispose();
      });
      clonesRef.current = [];
      ground.geometry.dispose();
      ground.material.dispose();
      grid.geometry.dispose();
      grid.material.dispose();
      glowPlane.geometry.dispose();
      glowPlane.material.dispose();
      glowTexture.dispose();
      ring1.geometry.dispose();
      ringMaterial.dispose();
      ring2.geometry.dispose();
      ringMaterial2.dispose();
      tickGeometry.dispose();
      tickMaterial.dispose();
      dustGeometry.dispose();
      dustMaterial.dispose();
      gizmoDisposables.forEach((item) => item.dispose?.());
      environmentTexture.dispose();
      controls.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === mount) {
        mount.removeChild(renderer.domElement);
      }
      controlsRef.current = null;
      meshRef.current = null;
      heatmapMeshRef.current = null;
      heatmapTimeRef.current = null;
      resetViewRef.current = null;
    };
  }, [meshUrl, heatmapUrl]);

  return (
    <section className="viewer-card" aria-label="3D blade viewer">
      <div className="viewer-canvas" ref={mountRef} />

      <div className="viewer-toolbar">
        <div className="viewer-overlay viewer-overlay-top">
          <span className="viewer-chip">
            {heatmap ? "PINN surface heatmap" : "HPT blade mesh"}
          </span>
          <span className="viewer-chip viewer-chip-muted">
            {heatmap
              ? heatmapInfo
                ? `t = ${(currentTime ?? heatmapInfo.timeS).toFixed(2)} s`
                : "loading heatmap"
              : "hpt.stl"}
          </span>
        </div>

        <div className="viewer-controls">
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
            <button
              type="button"
              className={`viewer-button ${heatmap ? "is-active" : ""}`}
              onClick={() => setHeatmap((value) => !value)}
              aria-pressed={heatmap}
            >
              Heatmap
            </button>
          </div>

          {!heatmap && (
            <div className="finish-group" role="group" aria-label="Surface finish">
              {FINISH_ORDER.map((key) => {
                const preset = FINISHES[key];
                return (
                  <button
                    key={key}
                    type="button"
                    className={`finish-button ${finish === key ? "is-active" : ""}`}
                    onClick={() => onFinishChange?.(key)}
                    aria-pressed={finish === key}
                  >
                    <span className="finish-dot" data-finish={key} aria-hidden="true" />
                    {preset.label}
                  </button>
                );
              })}
            </div>
          )}
        </div>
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

      {heatmap && heatmapInfo && (
        <div className="heatmap-legend" aria-label="Temperature color scale">
          <div className="heatmap-legend-head">
            <span>PINN prediction T_hat [K]</span>
            <span className="heatmap-legend-note">
              physics + initial + surface BC only · not measured data
            </span>
          </div>
          <div className="heatmap-legend-bar" aria-hidden="true" />
          <div className="heatmap-legend-scale">
            <span>
              <span className="heatmap-legend-tag">min K</span>{" "}
              {heatmapInfo.minTemperature.toFixed(1)} K
            </span>
            <span>
              <span className="heatmap-legend-tag">max K</span>{" "}
              {heatmapInfo.maxTemperature.toFixed(1)} K
            </span>
          </div>
          {heatmapInfo.timeFrames > 1 && (
            <div className="heatmap-time">
              <label className="heatmap-time-label" htmlFor="heatmap-time-slider">
                Time
              </label>
              <input
                id="heatmap-time-slider"
                className="heatmap-time-slider"
                type="range"
                min={heatmapInfo.timeStart}
                max={heatmapInfo.timeEnd}
                step={
                  (heatmapInfo.timeEnd - heatmapInfo.timeStart) /
                  Math.max(1, (heatmapInfo.timeFrames - 1) * 8)
                }
                value={currentTime ?? heatmapInfo.timeS}
                onChange={(event) => {
                  const value = Number(event.target.value);
                  setCurrentTime(value);
                  heatmapTimeRef.current?.(value);
                }}
                aria-label="Transient time"
              />
              <span className="heatmap-time-value">
                {(currentTime ?? heatmapInfo.timeS).toFixed(2)} s
              </span>
            </div>
          )}
        </div>
      )}

      <div className="viewer-overlay viewer-overlay-bottom">
        <span className="viewer-hint">
          Drag to orbit &middot; Scroll to zoom &middot; Right-drag to pan
          <span className="viewer-keys">
            <kbd>R</kbd> reset <kbd>A</kbd> rotate <kbd>W</kbd> wire <kbd>H</kbd> heatmap
          </span>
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
