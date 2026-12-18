import * as THREE from "three";
import {
  GENE_INSTANCED_FRAGMENT,
  GENE_INSTANCED_VERTEX,
  GENE_POINTS_FRAGMENT,
  GENE_POINTS_VERTEX,
  PICK_POINTS_FRAGMENT,
  PICK_POINTS_VERTEX,
} from "./shaders";
import { encodePickColor, encodePickRgb } from "./picking";
import type { ClusterVisuals, GeneVisualBuffers } from "./sceneMath";

/**
 * Imperative builders for the gene field:
 *  - n <= 20k : THREE.InstancedMesh + custom ShaderMaterial (per-instance attributes)
 *  - n >  20k : THREE.Points GPU sprites (spherical impostors)
 *  - LOD      : InstancedMesh cluster glyphs at layout cluster centroids
 * Each visible layer has a paired ID-buffer pick object (24-bit index encoded as RGB).
 * All per-instance data lives in typed arrays updated only when data/mode/selection change.
 */

export type GeneObjectKind = "instanced" | "points";

export interface GeneObjects {
  kind: GeneObjectKind;
  n: number;
  nClusters: number;
  visible: THREE.Object3D;
  clusters: THREE.InstancedMesh;
  pickGenes: THREE.Object3D;
  pickClusters: THREE.InstancedMesh;
  applyVisuals(v: GeneVisualBuffers, positions: Float32Array): void;
  applyClusters(cv: ClusterVisuals, centroids: Float32Array): void;
  applySlice(plane: [number, number, number, number] | null): void;
  updateTime(time: number, propagation: number): void;
  setPixelRatio(ratio: number): void;
  dispose(): void;
}

export function buildGeneObjects(
  n: number,
  nClusters: number,
  positions: Float32Array,
  kind: GeneObjectKind,
): GeneObjects {
  const dummy = new THREE.Object3D();
  const pickColor = new THREE.Color();
  const disposables: { dispose(): void }[] = [];
  const clipMaterials: THREE.Material[] = [];

  const geneUniforms = {
    uTime: { value: 0 },
    uPropagation: { value: 2.0 },
    uClipPlane: { value: new THREE.Vector4(1, 0, 0, 0) },
    uClipEnabled: { value: 0 },
    uPixelRatio: { value: 1 },
  };
  const clusterUniforms = {
    uTime: { value: 0 },
    uPropagation: { value: 2.0 },
    uClipPlane: { value: new THREE.Vector4(1, 0, 0, 0) },
    uClipEnabled: { value: 0 },
  };
  const pickPointUniforms = { uPixelRatio: { value: 1 } };

  // ------------------------------------------------------------ cluster glyphs
  const clusterGeom = new THREE.IcosahedronGeometry(1, 1);
  const clusterColor = new THREE.InstancedBufferAttribute(new Float32Array(nClusters * 3), 3);
  const clusterHalo = new THREE.InstancedBufferAttribute(new Float32Array(nClusters), 1);
  const clusterState = new THREE.InstancedBufferAttribute(new Float32Array(nClusters), 1);
  const clusterProp = new THREE.InstancedBufferAttribute(new Float32Array(nClusters).fill(1), 1);
  clusterGeom.setAttribute("aColor", clusterColor);
  clusterGeom.setAttribute("aHalo", clusterHalo);
  clusterGeom.setAttribute("aState", clusterState);
  clusterGeom.setAttribute("aProp", clusterProp);
  const clusterMat = new THREE.ShaderMaterial({
    vertexShader: GENE_INSTANCED_VERTEX,
    fragmentShader: GENE_INSTANCED_FRAGMENT,
    uniforms: clusterUniforms,
  });
  const clusterMesh = new THREE.InstancedMesh(clusterGeom, clusterMat, nClusters);
  clusterMesh.frustumCulled = false;
  clusterMesh.visible = false;
  disposables.push(clusterGeom, clusterMat, clusterMesh);

  const clusterPickGeom = new THREE.IcosahedronGeometry(1, 1);
  const clusterPickMat = new THREE.MeshBasicMaterial({ toneMapped: false });
  const clusterPick = new THREE.InstancedMesh(clusterPickGeom, clusterPickMat, nClusters);
  clusterPick.frustumCulled = false;
  clusterPick.visible = false;
  clipMaterials.push(clusterPickMat);
  disposables.push(clusterPickGeom, clusterPickMat, clusterPick);
  // initialize pick colors & zero-scale matrices
  dummy.position.set(0, 0, 0);
  dummy.quaternion.identity();
  dummy.scale.setScalar(0);
  dummy.updateMatrix();
  for (let c = 0; c < nClusters; c += 1) {
    clusterMesh.setMatrixAt(c, dummy.matrix);
    clusterPick.setMatrixAt(c, dummy.matrix);
    clusterPick.setColorAt(c, encodePickColor(c, pickColor));
  }
  clusterMesh.instanceMatrix.needsUpdate = true;
  clusterPick.instanceMatrix.needsUpdate = true;

  // --------------------------------------------------------------- gene layers
  let visible: THREE.Object3D;
  let pickGenes: THREE.Object3D;
  let applyVisuals: GeneObjects["applyVisuals"];

  if (kind === "instanced") {
    const geom = new THREE.IcosahedronGeometry(1, 0);
    const aColor = new THREE.InstancedBufferAttribute(new Float32Array(n * 3), 3);
    const aHalo = new THREE.InstancedBufferAttribute(new Float32Array(n), 1);
    const aState = new THREE.InstancedBufferAttribute(new Float32Array(n), 1);
    const aProp = new THREE.InstancedBufferAttribute(new Float32Array(n), 1);
    geom.setAttribute("aColor", aColor);
    geom.setAttribute("aHalo", aHalo);
    geom.setAttribute("aState", aState);
    geom.setAttribute("aProp", aProp);
    const mat = new THREE.ShaderMaterial({
      vertexShader: GENE_INSTANCED_VERTEX,
      fragmentShader: GENE_INSTANCED_FRAGMENT,
      uniforms: geneUniforms,
    });
    const mesh = new THREE.InstancedMesh(geom, mat, n);
    mesh.frustumCulled = false;
    disposables.push(geom, mat, mesh);

    const pickGeom = new THREE.IcosahedronGeometry(1, 0);
    const pickMat = new THREE.MeshBasicMaterial({ toneMapped: false });
    const pickMesh = new THREE.InstancedMesh(pickGeom, pickMat, n);
    pickMesh.frustumCulled = false;
    clipMaterials.push(pickMat);
    disposables.push(pickGeom, pickMat, pickMesh);

    visible = mesh;
    pickGenes = pickMesh;
    applyVisuals = (v, pos) => {
      for (let i = 0; i < n; i += 1) {
        dummy.position.set(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]);
        dummy.quaternion.identity();
        dummy.scale.setScalar(Math.max(v.radii[i], 1e-4));
        dummy.updateMatrix();
        mesh.setMatrixAt(i, dummy.matrix);
        dummy.scale.setScalar(Math.max(v.radii[i] * 1.55, 1e-4));
        dummy.updateMatrix();
        pickMesh.setMatrixAt(i, dummy.matrix);
        pickMesh.setColorAt(i, encodePickColor(i, pickColor));
      }
      mesh.instanceMatrix.needsUpdate = true;
      pickMesh.instanceMatrix.needsUpdate = true;
      if (pickMesh.instanceColor) pickMesh.instanceColor.needsUpdate = true;
      (aColor.array as Float32Array).set(v.colors);
      (aHalo.array as Float32Array).set(v.halo);
      (aState.array as Float32Array).set(v.state);
      (aProp.array as Float32Array).set(v.prop);
      aColor.needsUpdate = true;
      aHalo.needsUpdate = true;
      aState.needsUpdate = true;
      aProp.needsUpdate = true;
      mesh.computeBoundingSphere();
    };
  } else {
    const geom = new THREE.BufferGeometry();
    const posCopy = new Float32Array(positions.subarray(0, n * 3));
    geom.setAttribute("position", new THREE.BufferAttribute(posCopy, 3));
    const aColor = new THREE.BufferAttribute(new Float32Array(n * 3), 3);
    const aHalo = new THREE.BufferAttribute(new Float32Array(n), 1);
    const aState = new THREE.BufferAttribute(new Float32Array(n), 1);
    const aProp = new THREE.BufferAttribute(new Float32Array(n), 1);
    const aSize = new THREE.BufferAttribute(new Float32Array(n), 1);
    geom.setAttribute("aColor", aColor);
    geom.setAttribute("aHalo", aHalo);
    geom.setAttribute("aState", aState);
    geom.setAttribute("aProp", aProp);
    geom.setAttribute("aSize", aSize);
    const mat = new THREE.ShaderMaterial({
      vertexShader: GENE_POINTS_VERTEX,
      fragmentShader: GENE_POINTS_FRAGMENT,
      uniforms: geneUniforms,
      transparent: true,
      depthWrite: false,
    });
    const points = new THREE.Points(geom, mat);
    points.frustumCulled = false;
    disposables.push(geom, mat);

    const pickGeom = new THREE.BufferGeometry();
    pickGeom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(posCopy), 3));
    const aPick = new THREE.BufferAttribute(new Float32Array(n * 3), 3);
    const aPickSize = new THREE.BufferAttribute(new Float32Array(n), 1);
    const pickArr = aPick.array as Float32Array;
    for (let i = 0; i < n; i += 1) {
      const rgb = encodePickRgb(i);
      pickArr[i * 3] = rgb[0];
      pickArr[i * 3 + 1] = rgb[1];
      pickArr[i * 3 + 2] = rgb[2];
    }
    pickGeom.setAttribute("aPick", aPick);
    pickGeom.setAttribute("aSize", aPickSize);
    const pickMat = new THREE.ShaderMaterial({
      vertexShader: PICK_POINTS_VERTEX,
      fragmentShader: PICK_POINTS_FRAGMENT,
      uniforms: pickPointUniforms,
      depthWrite: true,
      depthTest: true,
    });
    const pickPoints = new THREE.Points(pickGeom, pickMat);
    pickPoints.frustumCulled = false;
    disposables.push(pickGeom, pickMat);

    visible = points;
    pickGenes = pickPoints;
    applyVisuals = (v, _pos) => {
      (aColor.array as Float32Array).set(v.colors);
      (aHalo.array as Float32Array).set(v.halo);
      (aState.array as Float32Array).set(v.state);
      (aProp.array as Float32Array).set(v.prop);
      (aSize.array as Float32Array).set(v.sizes);
      const pickSizes = aPickSize.array as Float32Array;
      for (let i = 0; i < n; i += 1) {
        pickSizes[i] = v.sizes[i] * 1.3;
      }
      aColor.needsUpdate = true;
      aHalo.needsUpdate = true;
      aState.needsUpdate = true;
      aProp.needsUpdate = true;
      aSize.needsUpdate = true;
      aPickSize.needsUpdate = true;
    };
  }

  const applyClusters: GeneObjects["applyClusters"] = (cv, centroids) => {
    const nc = Math.min(nClusters, cv.nClusters);
    for (let c = 0; c < nc; c += 1) {
      dummy.position.set(centroids[c * 3], centroids[c * 3 + 1], centroids[c * 3 + 2]);
      dummy.quaternion.identity();
      dummy.scale.setScalar(Math.max(cv.radii[c], 1e-4));
      dummy.updateMatrix();
      clusterMesh.setMatrixAt(c, dummy.matrix);
      dummy.scale.setScalar(Math.max(cv.radii[c] * 1.25, 1e-4));
      dummy.updateMatrix();
      clusterPick.setMatrixAt(c, dummy.matrix);
      clusterPick.setColorAt(c, encodePickColor(c, pickColor));
    }
    if (nc > 0) {
      (clusterColor.array as Float32Array).set(cv.colors.subarray(0, nc * 3));
      clusterColor.needsUpdate = true;
    }
    clusterMesh.instanceMatrix.needsUpdate = true;
    clusterPick.instanceMatrix.needsUpdate = true;
    if (clusterPick.instanceColor) clusterPick.instanceColor.needsUpdate = true;
    clusterMesh.computeBoundingSphere();
  };

  const applySlice: GeneObjects["applySlice"] = (plane) => {
    for (const u of [geneUniforms, clusterUniforms]) {
      if (plane) {
        u.uClipPlane.value.set(plane[0], plane[1], plane[2], plane[3]);
        u.uClipEnabled.value = 1;
      } else {
        u.uClipEnabled.value = 0;
      }
    }
    const planes = plane ? [new THREE.Plane(new THREE.Vector3(plane[0], plane[1], plane[2]), plane[3])] : null;
    for (const m of clipMaterials) {
      m.clippingPlanes = planes ? [...planes] : null;
      m.needsUpdate = true;
    }
  };

  const updateTime: GeneObjects["updateTime"] = (time, propagation) => {
    geneUniforms.uTime.value = time;
    geneUniforms.uPropagation.value = propagation;
    clusterUniforms.uTime.value = time;
  };

  const setPixelRatio: GeneObjects["setPixelRatio"] = (ratio) => {
    geneUniforms.uPixelRatio.value = ratio;
    pickPointUniforms.uPixelRatio.value = ratio;
  };

  const dispose = () => {
    for (const d of disposables) {
      try {
        d.dispose();
      } catch {
        // ignore double-dispose from three internals
      }
    }
  };

  return {
    kind,
    n,
    nClusters,
    visible,
    clusters: clusterMesh,
    pickGenes,
    pickClusters: clusterPick,
    applyVisuals,
    applyClusters,
    applySlice,
    updateTime,
    setPixelRatio,
    dispose,
  };
}
