/** GLSL shader sources for the schematic cell and the gene field (WebGL2 / three r169). */

export const MEMBRANE_VERTEX = /* glsl */ `
uniform float uTime;
varying vec3 vNormalW;
varying vec3 vViewDir;
varying vec3 vWorldPos;

float wobble(vec3 p) {
  return sin(p.x * 3.0 + uTime * 0.25) * sin(p.y * 2.6 - uTime * 0.2) * sin(p.z * 3.1 + uTime * 0.18);
}

void main() {
  vec3 dir = normalize(position);
  float w = wobble(dir * 2.2);
  vec3 displaced = position + normal * w * 0.012;
  vec4 world = modelMatrix * vec4(displaced, 1.0);
  vWorldPos = world.xyz;
  vNormalW = normalize(mat3(modelMatrix) * normal);
  vec4 mv = viewMatrix * world;
  vViewDir = normalize(-mv.xyz);
  gl_Position = projectionMatrix * mv;
}
`;

export const MEMBRANE_FRAGMENT = /* glsl */ `
uniform vec3 uColor;
uniform vec3 uRimColor;
uniform float uOpacity;
uniform float uTime;
uniform vec4 uClipPlane;
uniform float uClipEnabled;
varying vec3 vNormalW;
varying vec3 vViewDir;
varying vec3 vWorldPos;

void main() {
  if (uClipEnabled > 0.5 && dot(vWorldPos, uClipPlane.xyz) + uClipPlane.w > 0.0) discard;
  float fres = pow(1.0 - abs(dot(normalize(vNormalW), normalize(vViewDir))), 2.4);
  float band = 0.5 + 0.5 * sin(vWorldPos.y * 28.0 - uTime * 0.8);
  vec3 col = mix(uColor, uRimColor, fres) + uRimColor * fres * 0.9 + uRimColor * band * 0.04;
  float alpha = clamp(uOpacity * (0.16 + fres * 1.15), 0.0, 1.0);
  gl_FragColor = vec4(col, alpha);
}
`;

export const NUCLEUS_VERTEX = /* glsl */ `
uniform float uTime;
varying vec3 vNormalW;
varying vec3 vViewDir;
varying vec3 vWorldPos;
varying float vNoise;

float hash(vec3 p) {
  return fract(sin(dot(p, vec3(12.9898, 78.233, 37.719))) * 43758.5453);
}

float noise3(vec3 p) {
  vec3 i = floor(p);
  vec3 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float n000 = hash(i);
  float n100 = hash(i + vec3(1.0, 0.0, 0.0));
  float n010 = hash(i + vec3(0.0, 1.0, 0.0));
  float n110 = hash(i + vec3(1.0, 1.0, 0.0));
  float n001 = hash(i + vec3(0.0, 0.0, 1.0));
  float n101 = hash(i + vec3(1.0, 0.0, 1.0));
  float n011 = hash(i + vec3(0.0, 1.0, 1.0));
  float n111 = hash(i + vec3(1.0, 1.0, 1.0));
  float nx00 = mix(n000, n100, f.x);
  float nx10 = mix(n010, n110, f.x);
  float nx01 = mix(n001, n101, f.x);
  float nx11 = mix(n011, n111, f.x);
  return mix(mix(nx00, nx10, f.y), mix(nx01, nx11, f.y), f.z);
}

void main() {
  vec3 dir = normalize(position);
  float n = noise3(dir * 4.0 + vec3(0.0, 0.0, uTime * 0.05));
  vNoise = n;
  vec3 displaced = position + normal * (n - 0.5) * 0.02;
  vec4 world = modelMatrix * vec4(displaced, 1.0);
  vWorldPos = world.xyz;
  vNormalW = normalize(mat3(modelMatrix) * normal);
  vec4 mv = viewMatrix * world;
  vViewDir = normalize(-mv.xyz);
  gl_Position = projectionMatrix * mv;
}
`;

export const NUCLEUS_FRAGMENT = /* glsl */ `
uniform vec3 uColorA;
uniform vec3 uColorB;
uniform vec3 uRimColor;
uniform vec4 uClipPlane;
uniform float uClipEnabled;
varying vec3 vNormalW;
varying vec3 vViewDir;
varying vec3 vWorldPos;
varying float vNoise;

void main() {
  if (uClipEnabled > 0.5 && dot(vWorldPos, uClipPlane.xyz) + uClipPlane.w > 0.0) discard;
  float fres = pow(1.0 - abs(dot(normalize(vNormalW), normalize(vViewDir))), 2.0);
  vec3 base = mix(uColorA, uColorB, clamp(vNoise * 1.35, 0.0, 1.0));
  vec3 col = base + uRimColor * fres * 0.85;
  gl_FragColor = vec4(col, 0.94);
}
`;

/**
 * InstancedMesh gene shader. `instanceMatrix` is injected by three for instanced draws;
 * per-instance attributes (aColor, aHalo, aState, aProp) are typed arrays updated from CPU
 * only when mode/data/selection changes — never per frame.
 */
export const GENE_INSTANCED_VERTEX = /* glsl */ `
attribute vec3 aColor;
attribute float aHalo;
attribute float aState;
attribute float aProp;

uniform float uTime;
uniform float uPropagation;

varying vec3 vColor;
varying float vHalo;
varying float vState;
varying float vGlow;
varying vec3 vWorldPos;
varying vec3 vNormalW;
varying vec3 vViewDir;

void main() {
  vec4 world = modelMatrix * instanceMatrix * vec4(position, 1.0);
  vWorldPos = world.xyz;
  vNormalW = normalize(mat3(modelMatrix) * mat3(instanceMatrix) * normal);
  vec4 mv = viewMatrix * world;
  vViewDir = normalize(-mv.xyz);
  vColor = aColor;
  vHalo = aHalo;
  vState = aState;
  float glow = 0.0;
  if (uPropagation < 1.35) {
    float d = uPropagation - aProp;
    glow = smoothstep(0.0, 0.22, d) * (1.0 - smoothstep(0.22, 0.55, d));
  }
  vGlow = glow;
  gl_Position = projectionMatrix * mv;
}
`;

export const GENE_INSTANCED_FRAGMENT = /* glsl */ `
uniform float uTime;
uniform vec4 uClipPlane;
uniform float uClipEnabled;

varying vec3 vColor;
varying float vHalo;
varying float vState;
varying float vGlow;
varying vec3 vWorldPos;
varying vec3 vNormalW;
varying vec3 vViewDir;

void main() {
  if (uClipEnabled > 0.5 && dot(vWorldPos, uClipPlane.xyz) + uClipPlane.w > 0.0) discard;
  vec3 N = normalize(vNormalW);
  vec3 V = normalize(vViewDir);
  float rim = pow(1.0 - max(dot(N, V), 0.0), 2.0);
  float lambert = max(dot(N, normalize(vec3(0.35, 0.75, 0.55))), 0.0);
  vec3 col = vColor * (0.45 + 0.55 * lambert) + vColor * rim * 0.55;
  col += vColor * vGlow * 2.4;
  float haloPulse = 0.5 + 0.5 * sin(uTime * 2.2 + vHalo * 6.0);
  vec3 haloCol = mix(vec3(0.60, 0.78, 1.0), vColor, 0.45);
  col += haloCol * vHalo * (rim * 1.8 + 0.18 + 0.12 * haloPulse);
  float sel = step(0.5, vState) * step(vState, 1.5);
  col = mix(col, vec3(1.0, 0.98, 0.9) + vColor * 0.5, sel * (0.45 + 0.2 * haloPulse));
  float hov = step(1.5, vState) * step(vState, 2.5);
  col += vec3(0.25) * hov;
  float tgt = step(2.5, vState) * step(vState, 3.5);
  col = mix(col, vec3(1.0, 0.85, 0.4), tgt * 0.55);
  float dim = step(3.5, vState) * step(vState, 4.5);
  col = mix(col, vec3(0.16, 0.20, 0.28), dim * 0.78);
  gl_FragColor = vec4(col, 1.0);
}
`;

/** GPU-sprite path used when the gene count exceeds 20k (THREE.Points). */
export const GENE_POINTS_VERTEX = /* glsl */ `
attribute vec3 aColor;
attribute float aHalo;
attribute float aState;
attribute float aProp;
attribute float aSize;

uniform float uPropagation;
uniform float uPixelRatio;

varying vec3 vColor;
varying float vHalo;
varying float vState;
varying float vGlow;
varying vec3 vWorldPos;

void main() {
  vec4 world = modelMatrix * vec4(position, 1.0);
  vWorldPos = world.xyz;
  vec4 mv = viewMatrix * world;
  gl_Position = projectionMatrix * mv;
  float dist = max(-mv.z, 0.1);
  gl_PointSize = clamp(aSize * uPixelRatio * (2.2 / dist), 1.5, 64.0);
  vColor = aColor;
  vHalo = aHalo;
  vState = aState;
  float glow = 0.0;
  if (uPropagation < 1.35) {
    float d = uPropagation - aProp;
    glow = smoothstep(0.0, 0.22, d) * (1.0 - smoothstep(0.22, 0.55, d));
  }
  vGlow = glow;
}
`;

export const GENE_POINTS_FRAGMENT = /* glsl */ `
uniform float uTime;
uniform vec4 uClipPlane;
uniform float uClipEnabled;

varying vec3 vColor;
varying float vHalo;
varying float vState;
varying float vGlow;
varying vec3 vWorldPos;

void main() {
  if (uClipEnabled > 0.5 && dot(vWorldPos, uClipPlane.xyz) + uClipPlane.w > 0.0) discard;
  vec2 c = (gl_PointCoord - 0.5) * 2.0;
  float r = length(c);
  if (r > 1.0) discard;
  float z = sqrt(max(1.0 - r * r, 0.0));
  vec3 n = normalize(vec3(c.x, -c.y, z));
  float lambert = max(dot(n, normalize(vec3(0.35, 0.75, 0.55))), 0.0);
  float rim = pow(1.0 - z, 2.0);
  vec3 col = vColor * (0.4 + 0.6 * lambert) + vColor * rim * 0.5;
  col += vColor * vGlow * 2.4;
  float haloPulse = 0.5 + 0.5 * sin(uTime * 2.2 + vHalo * 6.0);
  col += mix(vec3(0.60, 0.78, 1.0), vColor, 0.45) * vHalo * (rim * 1.6 + 0.2 + 0.15 * haloPulse);
  float sel = step(0.5, vState) * step(vState, 1.5);
  col = mix(col, vec3(1.0, 0.98, 0.9) + vColor * 0.5, sel * (0.45 + 0.2 * haloPulse));
  float hov = step(1.5, vState) * step(vState, 2.5);
  col += vec3(0.25) * hov;
  float tgt = step(2.5, vState) * step(vState, 3.5);
  col = mix(col, vec3(1.0, 0.85, 0.4), tgt * 0.55);
  float dim = step(3.5, vState) * step(vState, 4.5);
  col = mix(col, vec3(0.16, 0.20, 0.28), dim * 0.78);
  float edge = smoothstep(1.0, 0.86, r);
  gl_FragColor = vec4(col, edge);
}
`;

/** ID-buffer picking shader for the GPU-sprite path: outputs the raw 24-bit gene index. */
export const PICK_POINTS_VERTEX = /* glsl */ `
attribute vec3 aPick;
attribute float aSize;

uniform float uPixelRatio;
varying vec3 vPick;

void main() {
  vec4 world = modelMatrix * vec4(position, 1.0);
  vec4 mv = viewMatrix * world;
  gl_Position = projectionMatrix * mv;
  float dist = max(-mv.z, 0.1);
  gl_PointSize = clamp(aSize * uPixelRatio * (2.2 / dist), 1.5, 64.0);
  vPick = aPick;
}
`;

export const PICK_POINTS_FRAGMENT = /* glsl */ `
varying vec3 vPick;

void main() {
  vec2 c = (gl_PointCoord - 0.5) * 2.0;
  if (dot(c, c) > 1.0) discard;
  gl_FragColor = vec4(vPick, 1.0);
}
`;
