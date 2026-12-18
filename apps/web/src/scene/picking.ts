import * as THREE from "three";

/**
 * GPU ID-buffer picking.
 *
 * Each pickable gene is drawn into an offscreen pick scene with a unique 24-bit color
 * (index + 1; 0 is background). On a pointer event we render that scene through the main
 * camera's frustum offset to the single pixel under the cursor into a 1×1 render target and
 * read the pixel back. Picking runs only on pointer events — never per frame.
 */

export interface PickContext {
  scene: THREE.Scene;
  target: THREE.WebGLRenderTarget;
  camera: THREE.PerspectiveCamera;
  buffer: Uint8Array;
  /** Pickable objects keyed by path ("instanced" | "points" | "clusters") so visibility can follow LOD. */
  layers: Map<string, THREE.Object3D>;
}

export function createPickContext(): PickContext {
  const target = new THREE.WebGLRenderTarget(1, 1, {
    minFilter: THREE.NearestFilter,
    magFilter: THREE.NearestFilter,
    format: THREE.RGBAFormat,
    type: THREE.UnsignedByteType,
    depthBuffer: true,
    stencilBuffer: false,
  });
  target.texture.generateMipmaps = false;
  return {
    scene: new THREE.Scene(),
    target,
    camera: new THREE.PerspectiveCamera(),
    buffer: new Uint8Array(4),
    layers: new Map(),
  };
}

/** Raw linear working-space color encoding gene index + 1 as 24-bit RGB. */
export function encodePickColor(index: number, out?: THREE.Color): THREE.Color {
  const id = index + 1;
  const color = out ?? new THREE.Color();
  color.setRGB((id & 0xff) / 255, ((id >> 8) & 0xff) / 255, ((id >> 16) & 0xff) / 255, THREE.LinearSRGBColorSpace);
  return color;
}

export function encodePickRgb(index: number): [number, number, number] {
  const id = index + 1;
  return [(id & 0xff) / 255, ((id >> 8) & 0xff) / 255, ((id >> 16) & 0xff) / 255];
}

export function decodePickBytes(buffer: Uint8Array): number {
  const id = buffer[0] + (buffer[1] << 8) + (buffer[2] << 16);
  return id > 0 ? id - 1 : -1;
}

export function disposePickContext(ctx: PickContext): void {
  ctx.scene.clear();
  ctx.layers.clear();
  ctx.target.dispose();
}

/** Read the gene index under the given client coordinates, or -1. */
export function pickAtClientPoint(
  gl: THREE.WebGLRenderer,
  ctx: PickContext,
  camera: THREE.Camera,
  clientX: number,
  clientY: number,
): number {
  if (!(camera as THREE.PerspectiveCamera).isPerspectiveCamera) return -1;
  const rect = gl.domElement.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return -1;
  const x = clientX - rect.left;
  const y = clientY - rect.top;
  if (x < 0 || y < 0 || x >= rect.width || y >= rect.height) return -1;

  const src = camera as THREE.PerspectiveCamera;
  const cam = ctx.camera;
  cam.fov = src.fov;
  cam.aspect = src.aspect;
  cam.near = src.near;
  cam.far = src.far;
  cam.zoom = src.zoom;
  cam.position.copy(src.position);
  cam.quaternion.copy(src.quaternion);
  cam.updateProjectionMatrix();
  // Tilt the full frustum so that only the 1×1 viewport around (x, y) is rendered.
  cam.setViewOffset(rect.width, rect.height, Math.floor(x), Math.floor(y), 1, 1);

  const prevTarget = gl.getRenderTarget();
  const prevAutoClear = gl.autoClear;
  const prevColor = new THREE.Color();
  gl.getClearColor(prevColor);
  const prevAlpha = gl.getClearAlpha();
  const prevLocalClipping = gl.localClippingEnabled;

  try {
    gl.localClippingEnabled = true;
    gl.autoClear = true;
    gl.setRenderTarget(ctx.target);
    gl.setClearColor(0x000000, 0);
    gl.clear(true, true, true);
    gl.render(ctx.scene, cam);
    gl.readRenderTargetPixels(ctx.target, 0, 0, 1, 1, ctx.buffer);
  } finally {
    gl.setRenderTarget(prevTarget);
    gl.setClearColor(prevColor, prevAlpha);
    gl.autoClear = prevAutoClear;
    gl.localClippingEnabled = prevLocalClipping;
  }
  return decodePickBytes(ctx.buffer);
}

/** Convenience for the pick scene: clear and re-register a named layer. */
export function setPickLayer(ctx: PickContext, name: string, object: THREE.Object3D): void {
  const existing = ctx.layers.get(name);
  if (existing && existing !== object) {
    ctx.scene.remove(existing);
  }
  ctx.layers.set(name, object);
  if (!object.parent) {
    ctx.scene.add(object);
  }
}

export function removePickLayer(ctx: PickContext, name: string, object: THREE.Object3D): void {
  if (ctx.layers.get(name) === object) {
    ctx.layers.delete(name);
  }
  if (object.parent === ctx.scene) {
    ctx.scene.remove(object);
  }
}
