import { useEffect, useMemo } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import type { SliceState } from "../../store/useAppStore";
import { slicePlaneVector } from "../../scene/sceneMath";
import {
  MEMBRANE_FRAGMENT,
  MEMBRANE_VERTEX,
  NUCLEUS_FRAGMENT,
  NUCLEUS_VERTEX,
} from "../../scene/shaders";

/**
 * Schematic cell shell: Fresnel membrane icosphere (detail 5), nucleus with chromatin
 * noise, and illustrative organelles. Every element here is a schematic illustration —
 * the geometry is not to scale and carries no biological localization claim.
 */

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function applyClip(uniforms: Record<string, THREE.IUniform>, slice: SliceState): void {
  const vec = slicePlaneVector(slice);
  if (vec) {
    (uniforms.uClipPlane.value as THREE.Vector4).set(vec[0], vec[1], vec[2], vec[3]);
    uniforms.uClipEnabled.value = 1;
  } else {
    uniforms.uClipEnabled.value = 0;
  }
}

function Membrane({ slice }: { slice: SliceState }) {
  const { mesh, uniforms, dispose } = useMemo(() => {
    const geometry = new THREE.IcosahedronGeometry(1.0, 5);
    const u = {
      uTime: { value: 0 },
      uColor: { value: new THREE.Color("#16294a") },
      uRimColor: { value: new THREE.Color("#4f9dff") },
      uOpacity: { value: 0.62 },
      uClipPlane: { value: new THREE.Vector4(1, 0, 0, 0) },
      uClipEnabled: { value: 0 },
    };
    const material = new THREE.ShaderMaterial({
      vertexShader: MEMBRANE_VERTEX,
      fragmentShader: MEMBRANE_FRAGMENT,
      uniforms: u,
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
    });
    const m = new THREE.Mesh(geometry, material);
    m.renderOrder = 3;
    m.frustumCulled = false;
    return {
      mesh: m,
      uniforms: u,
      dispose: () => {
        geometry.dispose();
        material.dispose();
      },
    };
  }, []);

  useEffect(() => {
    applyClip(uniforms as unknown as Record<string, THREE.IUniform>, slice);
  }, [slice, uniforms]);
  useEffect(() => () => dispose(), [dispose]);
  useFrame((state) => {
    uniforms.uTime.value = state.clock.elapsedTime;
  });
  return <primitive object={mesh} />;
}

function Nucleus({ slice }: { slice: SliceState }) {
  const { mesh, uniforms, dispose } = useMemo(() => {
    const geometry = new THREE.IcosahedronGeometry(0.22, 4);
    const u = {
      uTime: { value: 0 },
      uColorA: { value: new THREE.Color("#2b1a4d") },
      uColorB: { value: new THREE.Color("#7b4bd6") },
      uRimColor: { value: new THREE.Color("#c4a6ff") },
      uClipPlane: { value: new THREE.Vector4(1, 0, 0, 0) },
      uClipEnabled: { value: 0 },
    };
    const material = new THREE.ShaderMaterial({
      vertexShader: NUCLEUS_VERTEX,
      fragmentShader: NUCLEUS_FRAGMENT,
      uniforms: u,
      transparent: true,
      depthWrite: true,
    });
    const m = new THREE.Mesh(geometry, material);
    m.renderOrder = 1;
    return {
      mesh: m,
      uniforms: u,
      dispose: () => {
        geometry.dispose();
        material.dispose();
      },
    };
  }, []);

  useEffect(() => {
    applyClip(uniforms as unknown as Record<string, THREE.IUniform>, slice);
  }, [slice, uniforms]);
  useEffect(() => () => dispose(), [dispose]);
  useFrame((state) => {
    uniforms.uTime.value = state.clock.elapsedTime;
  });
  return <primitive object={mesh} />;
}

function buildOrganelles(): { group: THREE.Group; materials: THREE.Material[]; dispose: () => void } {
  const group = new THREE.Group();
  group.name = "schematic-organelles";
  const materials: THREE.Material[] = [];
  const geometries: THREE.BufferGeometry[] = [];
  const rng = mulberry32(1337);

  // ---- mitochondria: instanced capsules on the cytoplasmic shell ----
  const mitoGeom = new THREE.CapsuleGeometry(0.02, 0.1, 4, 10);
  geometries.push(mitoGeom);
  const mitoMat = new THREE.MeshStandardMaterial({
    color: "#c2620f",
    emissive: "#7a2e05",
    emissiveIntensity: 0.55,
    roughness: 0.55,
    metalness: 0.15,
    transparent: true,
    opacity: 0.88,
  });
  materials.push(mitoMat);
  const mitoCount = 16;
  const mito = new THREE.InstancedMesh(mitoGeom, mitoMat, mitoCount);
  const dummy = new THREE.Object3D();
  for (let i = 0; i < mitoCount; i += 1) {
    const theta = rng() * Math.PI * 2;
    const phi = Math.acos(2 * rng() - 1);
    const r = 0.36 + rng() * 0.32;
    dummy.position.set(
      r * Math.sin(phi) * Math.cos(theta),
      r * Math.cos(phi) * 0.85,
      r * Math.sin(phi) * Math.sin(theta),
    );
    dummy.quaternion.setFromEuler(new THREE.Euler(rng() * Math.PI, rng() * Math.PI, rng() * Math.PI));
    const s = 0.8 + rng() * 0.6;
    dummy.scale.set(s, s, s);
    dummy.updateMatrix();
    mito.setMatrixAt(i, dummy.matrix);
  }
  mito.instanceMatrix.needsUpdate = true;
  group.add(mito);

  // ---- ER tubules: partial tori around the nucleus ----
  const erMat = new THREE.MeshStandardMaterial({
    color: "#2a7da8",
    emissive: "#0e3550",
    emissiveIntensity: 0.5,
    roughness: 0.45,
    metalness: 0.2,
    transparent: true,
    opacity: 0.7,
  });
  materials.push(erMat);
  for (let i = 0; i < 3; i += 1) {
    const torus = new THREE.TorusGeometry(0.31 + i * 0.045, 0.0085, 8, 72, Math.PI * (1.25 + i * 0.22));
    geometries.push(torus);
    const mesh = new THREE.Mesh(torus, erMat);
    mesh.rotation.set(Math.PI * (0.38 + i * 0.16), Math.PI * (0.15 * i), Math.PI * (0.1 + 0.3 * i));
    group.add(mesh);
  }

  // ---- Golgi stack: flattened discs offset from the nucleus ----
  const golgiMat = new THREE.MeshStandardMaterial({
    color: "#c25d8a",
    emissive: "#5f2038",
    emissiveIntensity: 0.4,
    roughness: 0.5,
    metalness: 0.15,
    transparent: true,
    opacity: 0.82,
  });
  materials.push(golgiMat);
  const golgiBase = new THREE.Vector3(0.42, 0.18, 0.22);
  for (let i = 0; i < 4; i += 1) {
    const disc = new THREE.SphereGeometry(0.1 - i * 0.012, 18, 12);
    geometries.push(disc);
    const mesh = new THREE.Mesh(disc, golgiMat);
    mesh.position.copy(golgiBase).add(new THREE.Vector3(i * 0.012, i * 0.024, -i * 0.01));
    mesh.scale.set(1.35, 0.22, 0.95);
    mesh.rotation.set(0.3, 0.6, 0.25);
    group.add(mesh);
  }

  // ---- lysosomes: a few small spheres ----
  const lysoGeom = new THREE.IcosahedronGeometry(0.03, 2);
  geometries.push(lysoGeom);
  const lysoMat = new THREE.MeshStandardMaterial({
    color: "#3fb59a",
    emissive: "#155e4d",
    emissiveIntensity: 0.45,
    roughness: 0.4,
    metalness: 0.1,
    transparent: true,
    opacity: 0.75,
  });
  materials.push(lysoMat);
  const lyso = new THREE.InstancedMesh(lysoGeom, lysoMat, 7);
  for (let i = 0; i < 7; i += 1) {
    const theta = rng() * Math.PI * 2;
    const phi = Math.acos(2 * rng() - 1);
    const r = 0.45 + rng() * 0.25;
    dummy.position.set(
      r * Math.sin(phi) * Math.cos(theta),
      r * Math.cos(phi) * 0.9,
      r * Math.sin(phi) * Math.sin(theta),
    );
    dummy.quaternion.identity();
    const s = 0.7 + rng() * 0.6;
    dummy.scale.setScalar(s);
    dummy.updateMatrix();
    lyso.setMatrixAt(i, dummy.matrix);
  }
  lyso.instanceMatrix.needsUpdate = true;
  group.add(lyso);

  // ---- ribosome specks: point cloud ----
  const speckCount = 140;
  const speckPos = new Float32Array(speckCount * 3);
  for (let i = 0; i < speckCount; i += 1) {
    const theta = rng() * Math.PI * 2;
    const phi = Math.acos(2 * rng() - 1);
    const r = 0.3 + rng() * 0.58;
    speckPos[i * 3] = r * Math.sin(phi) * Math.cos(theta);
    speckPos[i * 3 + 1] = r * Math.cos(phi) * 0.9;
    speckPos[i * 3 + 2] = r * Math.sin(phi) * Math.sin(theta);
  }
  const speckGeom = new THREE.BufferGeometry();
  speckGeom.setAttribute("position", new THREE.BufferAttribute(speckPos, 3));
  geometries.push(speckGeom);
  const speckMat = new THREE.PointsMaterial({
    color: "#7aa7d9",
    size: 0.011,
    sizeAttenuation: true,
    transparent: true,
    opacity: 0.5,
    depthWrite: false,
  });
  materials.push(speckMat);
  const specks = new THREE.Points(speckGeom, speckMat);
  group.add(specks);

  const dispose = () => {
    geometries.forEach((g) => g.dispose());
    materials.forEach((m) => m.dispose());
    mito.dispose();
    lyso.dispose();
  };
  return { group, materials, dispose };
}

function Organelles({ slice }: { slice: SliceState }) {
  const built = useMemo(() => buildOrganelles(), []);
  useEffect(() => {
    const vec = slicePlaneVector(slice);
    const plane = vec ? new THREE.Plane(new THREE.Vector3(vec[0], vec[1], vec[2]), vec[3]) : null;
    for (const mat of built.materials) {
      const m = mat as THREE.Material & { clippingPlanes: THREE.Plane[] | null };
      m.clippingPlanes = plane ? [plane] : null;
      m.needsUpdate = true;
    }
  }, [slice, built]);
  useEffect(() => () => built.dispose(), [built]);
  return <primitive object={built.group} />;
}

function SlicePlaneVisual({ slice }: { slice: SliceState }) {
  if (!slice.enabled) return null;
  let position: [number, number, number];
  let rotation: [number, number, number];
  if (slice.axis === "x") {
    position = [slice.offset, 0, 0];
    rotation = [0, Math.PI / 2, 0];
  } else if (slice.axis === "y") {
    position = [0, slice.offset, 0];
    rotation = [Math.PI / 2, 0, 0];
  } else {
    position = [0, 0, slice.offset];
    rotation = [0, 0, 0];
  }
  return (
    <mesh position={position} rotation={rotation} renderOrder={4}>
      <planeGeometry args={[2.2, 2.2]} />
      <meshBasicMaterial
        color="#9fb2cc"
        transparent
        opacity={0.07}
        side={THREE.DoubleSide}
        depthWrite={false}
        toneMapped={false}
      />
    </mesh>
  );
}

export function CellShell({ slice }: { slice: SliceState }) {
  return (
    <>
      <Membrane slice={slice} />
      <Nucleus slice={slice} />
      <Organelles slice={slice} />
      <SlicePlaneVisual slice={slice} />
    </>
  );
}
