import { useEffect, useRef } from "react";
import type { MutableRefObject } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import type { Mode } from "@vcell/contracts";
import type { DecodedLayout, DecodedPrediction } from "../../api/queries";
import type { SliceState } from "../../store/useAppStore";
import { useAppStore } from "../../store/useAppStore";
import { pickAtClientPoint, type PickContext } from "../../scene/picking";
import { CellShell } from "./CellShell";
import { GeneField } from "./GeneField";

export interface CellSceneProps {
  layout: DecodedLayout;
  prediction: DecodedPrediction | null;
  mode: Mode;
  slice: SliceState;
  pickCtx: PickContext;
  controlsRef: MutableRefObject<any>;
  lodStateRef: MutableRefObject<boolean>;
  clusterFocusRef: MutableRefObject<{ cluster: number; version: number }>;
  geneIds: Int32Array;
  geneIndexById: Map<number, number>;
  exprNorm: Float32Array | null;
  searchMatch: Uint8Array | null;
  propagationVersion: number;
  /** When false, pointer picking is disabled (e.g. benchmark harness). */
  interactive?: boolean;
}

/** Smoothly re-targets the orbit controls when a gene is selected or a perturbation changes. */
function CameraRig({
  controlsRef,
  layout,
  geneIndexById,
  clusterFocusRef,
}: {
  controlsRef: MutableRefObject<any>;
  layout: DecodedLayout;
  geneIndexById: Map<number, number>;
  clusterFocusRef: MutableRefObject<{ cluster: number; version: number }>;
}) {
  const camera = useThree((s) => s.camera);
  const selectedGeneId = useAppStore((s) => s.selectedGeneId);
  const focusVersion = useAppStore((s) => s.focusVersion);
  const propagationVersion = useAppStore((s) => s.propagationVersion);
  const desiredTarget = useRef(new THREE.Vector3(0, 0, 0));
  const desiredDistance = useRef<number | null>(null);
  const animating = useRef(false);
  const clusterVersion = useRef(0);

  useEffect(() => {
    if (selectedGeneId === null) return;
    const idx = geneIndexById.get(selectedGeneId);
    if (idx === undefined) return;
    const p = layout.positions;
    desiredTarget.current.set(p[idx * 3], p[idx * 3 + 1], p[idx * 3 + 2]);
    desiredDistance.current = 2.1;
    animating.current = true;
  }, [selectedGeneId, focusVersion, layout, geneIndexById]);

  useEffect(() => {
    // New perturbation selected (or dataset loaded): return the camera to the cell centre.
    desiredTarget.current.set(0, 0, 0);
    desiredDistance.current = 2.85;
    animating.current = true;
  }, [propagationVersion, layout]);

  useEffect(() => {
    const controls = controlsRef.current;
    if (!controls) return;
    const cancel = () => {
      animating.current = false;
    };
    controls.addEventListener("start", cancel);
    return () => controls.removeEventListener("start", cancel);
  }, [controlsRef]);

  useFrame((_, delta) => {
    const controls = controlsRef.current;
    if (!controls) return;
    const cf = clusterFocusRef.current;
    if (cf.version !== clusterVersion.current) {
      clusterVersion.current = cf.version;
      const c = cf.cluster;
      const centroids = layout.centroids;
      if (c >= 0 && (c + 1) * 3 <= centroids.length) {
        desiredTarget.current.set(centroids[c * 3], centroids[c * 3 + 1], centroids[c * 3 + 2]);
        desiredDistance.current = 2.05;
        animating.current = true;
      }
    }
    if (!animating.current) return;
    const k = 1 - Math.pow(0.0015, Math.min(delta, 0.05));
    controls.target.lerp(desiredTarget.current, k);
    if (desiredDistance.current !== null) {
      const offset = camera.position.clone().sub(controls.target);
      const len = offset.length();
      if (len < 1e-6) offset.set(0, 0, 1);
      const next = len + (desiredDistance.current - len) * k;
      camera.position.copy(controls.target).add(offset.normalize().multiplyScalar(next));
    }
    controls.update();
    if (controls.target.distanceTo(desiredTarget.current) < 0.003) {
      const d = camera.position.distanceTo(controls.target);
      if (desiredDistance.current === null || Math.abs(d - desiredDistance.current) < 0.008) {
        animating.current = false;
      }
    }
  });
  return null;
}

/** GPU ID-buffer picking on pointer events only (never per frame while orbiting). */
function PickingController({
  pickCtx,
  lodStateRef,
  clusterFocusRef,
  geneIds,
  layout,
}: {
  pickCtx: PickContext;
  lodStateRef: MutableRefObject<boolean>;
  clusterFocusRef: MutableRefObject<{ cluster: number; version: number }>;
  geneIds: Int32Array;
  layout: DecodedLayout;
}) {
  const gl = useThree((s) => s.gl);
  const camera = useThree((s) => s.camera);
  const selectGene = useAppStore((s) => s.selectGene);
  const focusGene = useAppStore((s) => s.focusGene);
  const setHoveredGene = useAppStore((s) => s.setHoveredGene);
  const geneIdsRef = useRef(geneIds);
  geneIdsRef.current = geneIds;
  const nGenesRef = useRef(geneIds.length);
  nGenesRef.current = geneIds.length;

  useEffect(() => {
    const el = gl.domElement;
    let downX = 0;
    let downY = 0;
    let buttonDown = false;
    let dragging = false;
    let raf = 0;
    const pending = { x: 0, y: 0, active: false };

    const resolve = (clientX: number, clientY: number): { kind: "gene" | "cluster"; index: number } | null => {
      const idx = pickAtClientPoint(gl, pickCtx, camera, clientX, clientY);
      if (idx < 0) return null;
      const kind = lodStateRef.current ? "cluster" : "gene";
      if (kind === "gene" && idx >= nGenesRef.current) return null;
      if (kind === "cluster" && idx >= Math.max(1, layout.header.n_clusters)) return null;
      return { kind, index: idx };
    };

    const flush = () => {
      raf = 0;
      if (!pending.active) return;
      pending.active = false;
      if (dragging) return;
      const hit = resolve(pending.x, pending.y);
      if (!hit) {
        setHoveredGene(null);
        el.style.cursor = "grab";
        return;
      }
      if (hit.kind === "gene") {
        const gid = geneIdsRef.current[hit.index];
        setHoveredGene(typeof gid === "number" ? gid : null);
      } else {
        setHoveredGene(null);
      }
      el.style.cursor = "pointer";
    };

    const onPointerDown = (e: PointerEvent) => {
      if (e.button !== 0) return;
      downX = e.clientX;
      downY = e.clientY;
      buttonDown = true;
      dragging = false;
    };
    const onPointerMove = (e: PointerEvent) => {
      if (buttonDown && Math.hypot(e.clientX - downX, e.clientY - downY) > 4) {
        dragging = true;
      }
      pending.x = e.clientX;
      pending.y = e.clientY;
      pending.active = true;
      if (!raf) raf = requestAnimationFrame(flush);
    };
    const onPointerUp = (e: PointerEvent) => {
      if (e.button !== 0) return;
      const moved = Math.hypot(e.clientX - downX, e.clientY - downY);
      buttonDown = false;
      dragging = false;
      if (moved > 4) return; // orbit drag — not a click
      const hit = resolve(e.clientX, e.clientY);
      if (!hit) {
        selectGene(null);
        return;
      }
      if (hit.kind === "gene") {
        const gid = geneIdsRef.current[hit.index];
        if (typeof gid === "number") selectGene(gid);
      } else {
        clusterFocusRef.current = { cluster: hit.index, version: clusterFocusRef.current.version + 1 };
      }
    };
    const onPointerLeave = () => {
      pending.active = false;
      setHoveredGene(null);
    };
    const onDblClick = (e: MouseEvent) => {
      const hit = resolve(e.clientX, e.clientY);
      if (hit && hit.kind === "gene") {
        const gid = geneIdsRef.current[hit.index];
        if (typeof gid === "number") focusGene(gid);
      }
    };

    el.addEventListener("pointerdown", onPointerDown);
    el.addEventListener("pointermove", onPointerMove);
    el.addEventListener("pointerup", onPointerUp);
    el.addEventListener("pointerleave", onPointerLeave);
    el.addEventListener("dblclick", onDblClick);
    return () => {
      if (raf) cancelAnimationFrame(raf);
      el.removeEventListener("pointerdown", onPointerDown);
      el.removeEventListener("pointermove", onPointerMove);
      el.removeEventListener("pointerup", onPointerUp);
      el.removeEventListener("pointerleave", onPointerLeave);
      el.removeEventListener("dblclick", onDblClick);
    };
  }, [gl, camera, pickCtx, lodStateRef, clusterFocusRef, layout, selectGene, focusGene, setHoveredGene]);

  return null;
}

export function CellSceneContents(props: CellSceneProps) {
  const {
    layout,
    prediction,
    mode,
    slice,
    pickCtx,
    controlsRef,
    lodStateRef,
    clusterFocusRef,
    geneIds,
    geneIndexById,
    exprNorm,
    searchMatch,
    propagationVersion,
    interactive = true,
  } = props;
  const gl = useThree((s) => s.gl);

  useEffect(() => {
    gl.localClippingEnabled = true;
  }, [gl]);

  const targetGeneId = prediction ? prediction.header.target_gene_id : -1;
  const targetGeneIndex = prediction
    ? (geneIndexById.get(prediction.header.target_gene_id) ?? prediction.header.target_gene_id)
    : -1;

  return (
    <>
      <color attach="background" args={["#05080f"]} />
      <ambientLight intensity={0.55} />
      <directionalLight position={[2.5, 3.5, 2.5]} intensity={1.1} />
      <pointLight position={[-2.5, -1.5, -2]} intensity={0.55} color="#7c5cff" />

      <CellShell slice={slice} />
      <GeneField
        layout={layout}
        prediction={prediction}
        mode={mode}
        targetGeneId={targetGeneId}
        targetGeneIndex={targetGeneIndex}
        geneIds={geneIds}
        geneIndexById={geneIndexById}
        exprNorm={exprNorm}
        searchMatch={searchMatch}
        slice={slice}
        pickCtx={pickCtx}
        lodStateRef={lodStateRef}
        propagationVersion={propagationVersion}
      />

      <OrbitControls
        ref={controlsRef}
        enableDamping
        dampingFactor={0.08}
        minDistance={1.35}
        maxDistance={4.6}
        rotateSpeed={0.78}
        zoomSpeed={0.85}
        panSpeed={0.7}
        makeDefault
      />
      <CameraRig controlsRef={controlsRef} layout={layout} geneIndexById={geneIndexById} clusterFocusRef={clusterFocusRef} />
      {interactive ? (
        <PickingController
          pickCtx={pickCtx}
          lodStateRef={lodStateRef}
          clusterFocusRef={clusterFocusRef}
          geneIds={geneIds}
          layout={layout}
        />
      ) : null}
    </>
  );
}
