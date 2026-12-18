import { useEffect, useMemo, useRef } from "react";
import type { MutableRefObject } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import * as THREE from "three";
import type { Mode } from "@vcell/contracts";
import type { DecodedLayout, DecodedPrediction } from "../../api/queries";
import type { SliceState } from "../../store/useAppStore";
import { useAppStore } from "../../store/useAppStore";
import { buildGeneObjects, type GeneObjectKind } from "../../scene/geneObjects";
import { removePickLayer, setPickLayer, type PickContext } from "../../scene/picking";
import {
  GENE_BASE_RADIUS,
  POINTS_THRESHOLD,
  computeClusterVisuals,
  computeGeneVisuals,
  computeNeutralVisuals,
  slicePlaneVector,
} from "../../scene/sceneMath";

export interface GeneFieldProps {
  layout: DecodedLayout;
  prediction: DecodedPrediction | null;
  mode: Mode;
  targetGeneId: number;
  targetGeneIndex: number;
  geneIds: Int32Array;
  geneIndexById: Map<number, number>;
  exprNorm: Float32Array | null;
  searchMatch: Uint8Array | null;
  slice: SliceState;
  pickCtx: PickContext;
  lodStateRef: MutableRefObject<boolean>;
  propagationVersion: number;
}

const GLYPH_BASE = GENE_BASE_RADIUS * 3.2;

/**
 * Gene node field. Per-instance typed arrays (colors, halo, state, propagation phase,
 * radii) are rewritten only inside effects when data/mode/selection changes. Animation
 * (propagation wave, halo pulse, selection pulse) runs purely on shader uniforms through
 * refs inside useFrame — no React state updates per frame.
 */
export function GeneField(props: GeneFieldProps) {
  const {
    layout,
    prediction,
    mode,
    targetGeneId,
    targetGeneIndex,
    geneIds,
    geneIndexById,
    exprNorm,
    searchMatch,
    slice,
    pickCtx,
    lodStateRef,
    propagationVersion,
  } = props;

  const selectedGeneId = useAppStore((s) => s.selectedGeneId);
  const hoveredGeneId = useAppStore((s) => s.hoveredGeneId);
  const lodMode = useAppStore((s) => s.lodMode);
  const gl = useThree((s) => s.gl);
  const camera = useThree((s) => s.camera);

  const positions = layout.positions;
  const n = Math.floor(positions.length / 3);
  const nClusters = Math.max(1, layout.header.n_clusters | 0);
  const kind: GeneObjectKind = n > POINTS_THRESHOLD ? "points" : "instanced";

  const selectedGeneIndex = selectedGeneId !== null ? (geneIndexById.get(selectedGeneId) ?? null) : null;
  const hoveredGeneIndex = hoveredGeneId !== null ? (geneIndexById.get(hoveredGeneId) ?? null) : null;

  const objects = useMemo(
    () => buildGeneObjects(n, nClusters, positions, kind),
    [n, nClusters, positions, kind],
  );

  // register pick layers + dispose on change/unmount
  useEffect(() => {
    setPickLayer(pickCtx, "genes", objects.pickGenes);
    setPickLayer(pickCtx, "clusters", objects.pickClusters);
    return () => {
      removePickLayer(pickCtx, "genes", objects.pickGenes);
      removePickLayer(pickCtx, "clusters", objects.pickClusters);
    };
  }, [objects, pickCtx]);

  useEffect(() => () => objects.dispose(), [objects]);

  const visuals = useMemo(() => {
    if (prediction) {
      return computeGeneVisuals({
        prediction,
        mode,
        positions,
        geneIds,
        targetGeneId,
        targetGeneIndex,
        selectedGeneIndex,
        hoveredGeneIndex,
        searchMatch,
        exprNorm,
      });
    }
    return computeNeutralVisuals({
      n,
      positions,
      clusters: layout.clusters,
      geneIds,
      exprNorm,
      selectedGeneIndex,
      hoveredGeneIndex,
      searchMatch,
    });
  }, [
    prediction,
    mode,
    positions,
    geneIds,
    targetGeneId,
    targetGeneIndex,
    selectedGeneIndex,
    hoveredGeneIndex,
    searchMatch,
    exprNorm,
    n,
    layout.clusters,
  ]);

  const clusterVisuals = useMemo(
    () => computeClusterVisuals(layout, prediction, mode),
    [layout, prediction, mode],
  );

  useEffect(() => {
    objects.applyVisuals(visuals.buffers, positions);
  }, [objects, visuals, positions]);

  useEffect(() => {
    objects.applyClusters(clusterVisuals, layout.centroids);
  }, [objects, clusterVisuals, layout.centroids]);

  useEffect(() => {
    objects.applySlice(slicePlaneVector(slice));
  }, [objects, slice]);

  useEffect(() => {
    objects.setPixelRatio(Math.min(gl.getPixelRatio(), 2));
  }, [objects, gl]);

  // Propagation wave restarts whenever a new perturbation is selected.
  const waveStartRef = useRef(performance.now() / 1000);
  useEffect(() => {
    waveStartRef.current = performance.now() / 1000;
  }, [propagationVersion]);

  const glyphRef = useRef<THREE.Mesh>(null);
  const ringRef = useRef<THREE.Mesh>(null);

  useFrame(() => {
    const now = performance.now() / 1000;
    const elapsed = now - waveStartRef.current;
    const propagation = !prediction || elapsed >= 2.4 ? 2.0 : elapsed * 0.85;
    objects.updateTime(now, propagation);

    // LOD: automatic cluster glyphs when zoomed out on large gene sets, or manual toggle.
    const dist = camera.position.length();
    const clustersActive = lodMode === "clusters" || (lodMode === "auto" && n > 600 && dist > 3.05);
    if (objects.visible.visible === clustersActive) {
      objects.visible.visible = !clustersActive;
      objects.pickGenes.visible = !clustersActive;
    }
    if (objects.clusters.visible !== clustersActive) {
      objects.clusters.visible = clustersActive;
      objects.pickClusters.visible = clustersActive;
    }
    if (lodStateRef.current !== clustersActive) {
      lodStateRef.current = clustersActive;
    }

    if (glyphRef.current) {
      glyphRef.current.scale.setScalar(GLYPH_BASE * (1 + 0.16 * Math.sin(now * 3.4)));
    }
    if (ringRef.current) {
      ringRef.current.rotation.z = now * 0.6;
    }
  });

  const hasTarget = targetGeneIndex >= 0 && targetGeneIndex < n;
  const tx = hasTarget ? positions[targetGeneIndex * 3] : 0;
  const ty = hasTarget ? positions[targetGeneIndex * 3 + 1] : 0;
  const tz = hasTarget ? positions[targetGeneIndex * 3 + 2] : 0;

  return (
    <>
      <primitive object={objects.visible} />
      <primitive object={objects.clusters} />
      {hasTarget && prediction ? (
        <group position={[tx, ty, tz]}>
          <mesh ref={glyphRef} scale={GLYPH_BASE} renderOrder={6}>
            <octahedronGeometry args={[1, 0]} />
            <meshBasicMaterial
              color="#ffcc4d"
              wireframe
              transparent
              opacity={0.95}
              toneMapped={false}
              depthTest={false}
            />
          </mesh>
          <mesh ref={ringRef} rotation={[Math.PI / 2, 0, 0]} scale={GLYPH_BASE * 1.55} renderOrder={6}>
            <torusGeometry args={[1, 0.07, 6, 40]} />
            <meshBasicMaterial color="#ffcc4d" transparent opacity={0.55} toneMapped={false} depthTest={false} />
          </mesh>
        </group>
      ) : null}
    </>
  );
}
