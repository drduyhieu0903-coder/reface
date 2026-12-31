import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { Maximize2, Minimize2, RotateCw, Wrench } from "lucide-react";
import type { DicomClipAxis, DicomRender3dMode } from "@/features/collab";
import type { FovMmXyz, VolumeShapeYzx } from "@/features/studio/dicom-rendering";
import { useLocale } from "@/shared/i18n/locale";

const RENDER_MODE_LIST: { id: DicomRender3dMode; labelEn: string; labelVi: string; modeIdx: number; defaultThresh: number }[] = [
  { id: "bone", labelEn: "Bone", labelVi: "Xương trắng", modeIdx: 0, defaultThresh: 460 },
  { id: "ivory", labelEn: "Ivory", labelVi: "Ngà xương", modeIdx: 1, defaultThresh: 440 },
  { id: "teeth", labelEn: "Teeth", labelVi: "Răng", modeIdx: 2, defaultThresh: 980 },
  { id: "soft_bone", labelEn: "Soft+Bone", labelVi: "Mô mềm+Xương", modeIdx: 3, defaultThresh: 460 },
  { id: "xray", labelEn: "X-Ray", labelVi: "X-Quang", modeIdx: 4, defaultThresh: 350 },
  { id: "airway", labelEn: "Airway", labelVi: "Đường thở", modeIdx: 5, defaultThresh: -480 },
];

const MODE_INDEX: Record<DicomRender3dMode, number> = {
  bone: 0,
  ivory: 1,
  teeth: 2,
  soft_bone: 3,
  xray: 4,
  airway: 5,
};

function buildHalfFloatLut(): Uint16Array {
  const lut = new Uint16Array(4096);
  for (let i = 0; i < 4096; i++) {
    lut[i] = THREE.DataUtils.toHalfFloat(i / 4095);
  }
  return lut;
}

const HALF_LUT = buildHalfFloatLut();

function huToNorm(hu: number): number {
  return Math.max(0, Math.min(1, (hu + 1024) / 4095));
}

function buildVolumeTexture3D(vol: Int16Array, shape: VolumeShapeYzx): THREE.Data3DTexture {
  const [nY, nZ, nX] = shape;
  const total = nY * nZ * nX;
  const halfData = new Uint16Array(total);
  const len = Math.min(vol.length, total);
  for (let i = 0; i < len; i++) {
    let idx = vol[i] + 1024;
    if (idx < 0) idx = 0;
    else if (idx > 4095) idx = 4095;
    halfData[i] = HALF_LUT[idx];
  }
  // C-order [nY, nZ, nX] maps directly to Data3DTexture(width=nX, height=nZ, depth=nY)
  const tex = new THREE.Data3DTexture(halfData, nX, nZ, nY);
  tex.format = THREE.RedFormat;
  tex.type = THREE.HalfFloatType;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.wrapR = THREE.ClampToEdgeWrapping;
  tex.unpackAlignment = 1;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return tex;
}

function buildSliceWireGrid(
  width: number,
  depth: number,
  divisions: number,
  color: number,
  opacity: number,
): THREE.LineSegments {
  const positions: number[] = [];
  const hw = width * 0.5;
  const hd = depth * 0.5;
  for (let i = 0; i <= divisions; i++) {
    const t = i / divisions - 0.5;
    const x = t * width;
    const z = t * depth;
    positions.push(x, 0, -hd, x, 0, hd);
    positions.push(-hw, 0, z, hw, 0, z);
  }
  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  const mat = new THREE.LineBasicMaterial({
    color,
    transparent: true,
    opacity,
    depthTest: true,
    depthWrite: false,
  });
  return new THREE.LineSegments(geom, mat);
}

const VERT_SHADER = /* glsl */ `
precision highp float;
in vec3 position;
uniform mat4 modelViewMatrix;
uniform mat4 projectionMatrix;
out vec3 vLocalPos;
void main() {
  vLocalPos = position;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const FRAG_SHADER = /* glsl */ `
precision highp float;
precision highp sampler3D;

in vec3 vLocalPos;
out vec4 fragColor;

uniform sampler3D uVolume;
uniform vec3 uFov;
uniform vec3 uTexel;
uniform vec3 uCamPos;
uniform mat4 uViewProj;
uniform float uThreshNorm;
uniform float uSoftOpacity;
uniform int uMode;
uniform float uQuality;
uniform vec3 uClipMin;
uniform vec3 uClipMax;
uniform float uBrightness;

vec2 intersectBox(vec3 ro, vec3 rd, vec3 bmin, vec3 bmax) {
  vec3 invR = 1.0 / (rd + vec3(1e-7));
  vec3 t0 = (bmin - ro) * invR;
  vec3 t1 = (bmax - ro) * invR;
  vec3 tmin = min(t0, t1);
  vec3 tmax = max(t0, t1);
  float enter = max(max(tmin.x, tmin.y), tmin.z);
  float exit = min(min(tmax.x, tmax.y), tmax.z);
  return vec2(max(enter, 0.0), exit);
}

// Local physical mm (+X Left, +Y Superior, +Z Anterior) -> 3D texture (u=X, v=Z, w=Y)
vec3 pToUvw(vec3 p) {
  return vec3(p.x / uFov.x + 0.5, p.z / uFov.z + 0.5, p.y / uFov.y + 0.5);
}

float sampleNorm(vec3 p) {
  vec3 uvw = pToUvw(p);
  return texture(uVolume, uvw).r;
}

vec3 calcGradient(vec3 p) {
  vec3 uvw = pToUvw(p);
  float dx = texture(uVolume, uvw + vec3(uTexel.x, 0.0, 0.0)).r - texture(uVolume, uvw - vec3(uTexel.x, 0.0, 0.0)).r;
  float dz = texture(uVolume, uvw + vec3(0.0, uTexel.y, 0.0)).r - texture(uVolume, uvw - vec3(0.0, uTexel.y, 0.0)).r;
  float dy = texture(uVolume, uvw + vec3(0.0, 0.0, uTexel.z)).r - texture(uVolume, uvw - vec3(0.0, 0.0, uTexel.z)).r;
  vec3 g = -vec3(dx, dy, dz);
  float len = length(g);
  return len > 1e-6 ? g / len : vec3(0.0, 0.0, 1.0);
}

float calcAO(vec3 p, vec3 n) {
  float ao = 0.0;
  float stepMm = max(uFov.x, max(uFov.y, uFov.z)) * 0.014;
  float v1 = sampleNorm(p + n * stepMm);
  float v2 = sampleNorm(p + n * stepMm * 2.4);
  ao += clamp((v1 - uThreshNorm * 0.55) * 1.4, 0.0, 1.0) * 0.55;
  ao += clamp((v2 - uThreshNorm * 0.55) * 1.4, 0.0, 1.0) * 0.45;
  return clamp(1.0 - ao * 0.55, 0.38, 1.0);
}

void writeDepth(vec3 p) {
  vec4 clip = uViewProj * vec4(p, 1.0);
  gl_FragDepth = clamp((clip.z / clip.w) * 0.5 + 0.5, 0.0, 1.0);
}

vec3 shadeIso(vec3 p, float val, vec3 rd, bool isSoft) {
  vec3 n = calcGradient(p);
  if (dot(n, rd) > 0.0) n = -n;
  vec3 viewDir = normalize(-rd);
  vec3 lightKey = normalize(vec3(0.32, 0.45, 0.84));
  vec3 lightFill = normalize(vec3(-0.65, -0.15, 0.55));
  float diffKey = max(dot(n, lightKey), 0.0);
  float diffFill = max(dot(n, lightFill), 0.0);
  vec3 halfKey = normalize(lightKey + viewDir);
  float spec = pow(max(dot(n, halfKey), 0.0), isSoft ? 20.0 : 34.0);
  float rim = pow(1.0 - max(dot(n, viewDir), 0.0), 3.0);
  float ao = isSoft ? 1.0 : calcAO(p, n);

  vec3 baseCol;
  if (isSoft) {
    baseCol = vec3(0.86, 0.69, 0.59);
  } else if (uMode == 1) {
    // Ivory surgical bone (warm cortical bone + crisp white enamel)
    float enamel = smoothstep(0.56, 0.72, val);
    baseCol = mix(vec3(0.90, 0.84, 0.72), vec3(0.98, 0.98, 0.99), enamel);
  } else if (uMode == 2) {
    // Teeth porcelain
    baseCol = mix(vec3(0.92, 0.91, 0.86), vec3(1.0, 1.0, 1.0), smoothstep(0.58, 0.78, val));
  } else {
    // tresD-style crisp white clinical CT bone & enamel
    float enamel = smoothstep(0.54, 0.70, val);
    baseCol = mix(vec3(0.92, 0.90, 0.85), vec3(0.995, 0.995, 1.0), enamel);
  }

  float ambient = isSoft ? 0.44 : 0.36;
  vec3 lit = baseCol * (ambient + diffKey * 0.68 + diffFill * 0.22) * ao
           + vec3(1.0, 0.99, 0.97) * spec * (isSoft ? 0.08 : 0.22)
           + vec3(0.75, 0.85, 0.98) * rim * (isSoft ? 0.14 : 0.08);
  return clamp(lit * uBrightness, 0.0, 1.0);
}

void main() {
  vec3 ro = uCamPos;
  vec3 rd = normalize(vLocalPos - ro);
  vec2 hit = intersectBox(ro, rd, uClipMin, uClipMax);
  if (hit.x >= hit.y) discard;

  float span = hit.y - hit.x;
  float maxDim = max(uFov.x, max(uFov.y, uFov.z));
  float stepMm = max(maxDim / (220.0 * uQuality), 0.32);
  int maxSteps = int(min(640.0, ceil(span / stepMm) + 2.0));

  // Small blue-noise-like jitter to eliminate slice banding
  float jitter = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
  float t = hit.x + jitter * stepMm * 0.6;

  // Mode 4: X-Ray MIP / Radiograph projection
  if (uMode == 4) {
    float maxVal = 0.0;
    float accum = 0.0;
    float sumCount = 0.0;
    float xrStep = stepMm * 1.35;
    int xrSteps = int(min(320.0, ceil(span / xrStep) + 1.0));
    float tt = hit.x;
    for (int i = 0; i < 320; i++) {
      if (i >= xrSteps || tt > hit.y) break;
      float v = sampleNorm(ro + rd * tt);
      maxVal = max(maxVal, v);
      accum += smoothstep(0.18, 0.68, v);
      sumCount += 1.0;
      tt += xrStep;
    }
    float avg = sumCount > 0.0 ? accum / sumCount : 0.0;
    float mipNorm = smoothstep(0.24, 0.72, maxVal);
    float intensity = clamp((mipNorm * 0.68 + avg * 2.2) * uBrightness, 0.0, 1.0);
    if (intensity < 0.03) discard;
    fragColor = vec4(vec3(intensity * 0.94, intensity * 0.97, intensity), clamp(intensity * 1.15, 0.0, 1.0));
    writeDepth(ro + rd * (hit.x + span * 0.45));
    return;
  }

  // Mode 5: Airway lumen (cyan internal cavities + ghostly bone outline)
  if (uMode == 5) {
    float softLo = ( -320.0 + 1024.0) / 4095.0;
    float airHi = (-480.0 + 1024.0) / 4095.0;
    float boneLo = (380.0 + 1024.0) / 4095.0;
    bool enteredTissue = false;
    bool hitSurface = false;
    vec3 hitPos = ro;
    vec4 acc = vec4(0.0);
    for (int i = 0; i < 640; i++) {
      if (i >= maxSteps || t > hit.y || acc.a > 0.96) break;
      vec3 p = ro + rd * t;
      float v = sampleNorm(p);
      if (v > softLo) enteredTissue = true;
      if (enteredTissue && v < airHi && i > 4) {
        vec3 col = vec3(0.16, 0.80, 0.98);
        float a = 0.085;
        acc.rgb += (1.0 - acc.a) * col * a;
        acc.a += (1.0 - acc.a) * a;
        if (!hitSurface) { hitSurface = true; hitPos = p; }
      } else if (v >= boneLo) {
        vec3 col = vec3(0.84, 0.88, 0.92);
        float a = 0.055;
        acc.rgb += (1.0 - acc.a) * col * a;
        acc.a += (1.0 - acc.a) * a;
        if (!hitSurface) { hitSurface = true; hitPos = p; }
      }
      t += stepMm;
    }
    if (acc.a < 0.04) discard;
    fragColor = vec4(acc.rgb * uBrightness, clamp(acc.a, 0.0, 1.0));
    writeDepth(hitPos);
    return;
  }

  // Modes 0 (Bone), 1 (Ivory), 2 (Teeth), 3 (Soft+Bone)
  bool withSoft = (uMode == 3);
  float softThresh = (-310.0 + 1024.0) / 4095.0;
  vec3 softAccum = vec3(0.0);
  float softAlpha = 0.0;
  bool softHit = false;
  vec3 softPos = ro;

  float prevT = t;
  float prevV = sampleNorm(ro + rd * prevT);
  if (prevV >= uThreshNorm) {
    // Ray starts right on a clipped face inside bone: shade crisp cut plane!
    vec3 p = ro + rd * prevT;
    vec3 col = shadeIso(p, prevV, rd, false);
    fragColor = vec4(col, 1.0);
    writeDepth(p);
    return;
  }

  for (int i = 0; i < 640; i++) {
    if (i >= maxSteps || t > hit.y) break;
    vec3 p = ro + rd * t;
    float v = sampleNorm(p);

    if (withSoft && !softHit && v >= softThresh && v < uThreshNorm) {
      float a = prevT;
      float b = t;
      for (int r = 0; r < 3; r++) {
        float m = 0.5 * (a + b);
        if (sampleNorm(ro + rd * m) >= softThresh) b = m;
        else a = m;
      }
      softPos = ro + rd * b;
      softAccum = shadeIso(softPos, softThresh, rd, true);
      softAlpha = clamp(uSoftOpacity, 0.05, 0.92);
      softHit = true;
    }

    if (v >= uThreshNorm) {
      // 4-step binary refinement for sub-millimeter razor-sharp cortical & enamel surface
      float a = prevT;
      float b = t;
      for (int r = 0; r < 4; r++) {
        float m = 0.5 * (a + b);
        if (sampleNorm(ro + rd * m) >= uThreshNorm) b = m;
        else a = m;
      }
      vec3 hitP = ro + rd * b;
      float hitV = sampleNorm(hitP + rd * (stepMm * 0.6));
      vec3 boneCol = shadeIso(hitP, max(hitV, v), rd, false);
      vec3 finalCol = softHit ? mix(boneCol, softAccum, softAlpha) : boneCol;
      fragColor = vec4(finalCol, 1.0);
      writeDepth(softHit && softAlpha > 0.65 ? softPos : hitP);
      return;
    }

    // Mild adaptive empty-space skip through pure air
    float jump = v < 0.14 ? stepMm * 2.0 : stepMm;
    prevT = t;
    prevV = v;
    t += jump;
  }

  if (softHit) {
    fragColor = vec4(softAccum, softAlpha);
    writeDepth(softPos);
    return;
  }
  discard;
}
`;

export function DicomVolume3D({
  volume,
  shape,
  fovMm,
  axial,
  coronal,
  sagittal,
  clipAxis,
  clipFlip,
  showPlanes,
  showAxialGrid,
  renderMode,
  thresholdHu,
  softOpacity,
  isExpanded,
  onToggleExpand,
  onModeChange,
  onThresholdChange,
  onOpacityChange,
  onOpenMeshStudio,
  onFallbackToMesh,
}: {
  volume: Int16Array;
  shape: VolumeShapeYzx;
  fovMm: FovMmXyz;
  axial: number;
  coronal: number;
  sagittal: number;
  clipAxis: DicomClipAxis;
  clipFlip: boolean;
  showPlanes: boolean;
  showAxialGrid: boolean;
  renderMode: DicomRender3dMode;
  thresholdHu: number;
  softOpacity: number;
  isExpanded?: boolean;
  onToggleExpand?: () => void;
  onModeChange: (mode: DicomRender3dMode, defaultThreshHu: number) => void;
  onThresholdChange: (hu: number) => void;
  onOpacityChange: (opacity: number) => void;
  onOpenMeshStudio: () => void;
  onFallbackToMesh?: () => void;
}) {
  const { t } = useLocale();
  const hostRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [autoRotate, setAutoRotate] = useState(false);
  const [webglError, setWebglError] = useState(false);

  const fovVec = useMemo(() => new THREE.Vector3(
    Math.max(10, fovMm[0]),
    Math.max(10, fovMm[1]),
    Math.max(10, fovMm[2]),
  ), [fovMm]);

  const maxFov = Math.max(fovVec.x, fovVec.y, fovVec.z);

  const camStateRef = useRef({
    theta: 0.0,
    phi: Math.PI * 0.48,
    radius: maxFov * 2.15,
    target: new THREE.Vector3(0, 0, 0),
    autoRotate: false,
  });
  camStateRef.current.autoRotate = autoRotate;

  const sceneRef = useRef<{
    renderer: THREE.WebGLRenderer;
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    mat: THREE.RawShaderMaterial;
    axialGrid: THREE.LineSegments;
    coronalGrid: THREE.LineSegments;
    sagittalGrid: THREE.LineSegments;
    requestRender: (highQuality?: boolean) => void;
    disposeTex: () => void;
  } | null>(null);

  // Sync live props into refs so event listeners/timers stay fresh
  const propsRef = useRef({
    axial, coronal, sagittal, clipAxis, clipFlip, showPlanes, showAxialGrid,
    renderMode, thresholdHu, softOpacity, fovVec,
  });
  propsRef.current = {
    axial, coronal, sagittal, clipAxis, clipFlip, showPlanes, showAxialGrid,
    renderMode, thresholdHu, softOpacity, fovVec,
  };

  // Helper to apply uniforms + grid positions from latest props
  const syncUniforms = useMemo(() => () => {
    const ctx = sceneRef.current;
    if (!ctx) return;
    const p = propsRef.current;
    const fx = p.fovVec.x;
    const fy = p.fovVec.y;
    const fz = p.fovVec.z;

    const cMin = new THREE.Vector3(-fx * 0.5, -fy * 0.5, -fz * 0.5);
    const cMax = new THREE.Vector3(fx * 0.5, fy * 0.5, fz * 0.5);
    if (p.clipAxis === "axial") {
      const yCut = (p.axial - 0.5) * fy;
      if (p.clipFlip) cMin.y = yCut;
      else cMax.y = yCut;
    } else if (p.clipAxis === "coronal") {
      const zCut = (p.coronal - 0.5) * fz;
      if (p.clipFlip) cMin.z = zCut;
      else cMax.z = zCut;
    } else if (p.clipAxis === "sagittal") {
      const xCut = (p.sagittal - 0.5) * fx;
      if (p.clipFlip) cMin.x = xCut;
      else cMax.x = xCut;
    }

    ctx.mat.uniforms.uClipMin.value.copy(cMin);
    ctx.mat.uniforms.uClipMax.value.copy(cMax);
    ctx.mat.uniforms.uThreshNorm.value = huToNorm(p.thresholdHu);
    ctx.mat.uniforms.uSoftOpacity.value = p.softOpacity;
    ctx.mat.uniforms.uMode.value = MODE_INDEX[p.renderMode] ?? 0;

    ctx.axialGrid.visible = p.showAxialGrid || p.showPlanes;
    ctx.axialGrid.position.set(0, (p.axial - 0.5) * fy, 0);

    ctx.coronalGrid.visible = p.showPlanes;
    ctx.coronalGrid.position.set(0, 0, (p.coronal - 0.5) * fz);

    ctx.sagittalGrid.visible = p.showPlanes;
    ctx.sagittalGrid.position.set((p.sagittal - 0.5) * fx, 0, 0);
  }, []);

  // Init WebGL2 renderer & volume texture once per volume mount
  useEffect(() => {
    const canvas = canvasRef.current;
    const host = hostRef.current;
    if (!canvas || !host) return;

    const gl = canvas.getContext("webgl2", {
      alpha: false,
      antialias: true,
      powerPreference: "high-performance",
      preserveDrawingBuffer: false,
    });
    if (!gl) {
      setWebglError(true);
      onFallbackToMesh?.();
      return;
    }
    setWebglError(false);

    const renderer = new THREE.WebGLRenderer({ canvas, context: gl, antialias: true, powerPreference: "high-performance" });
    renderer.setClearColor(0x060c18, 1);
    renderer.autoClear = true;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(32, 1, 1, 4000);

    const tex = buildVolumeTexture3D(volume, shape);
    const [nY, nZ, nX] = shape;

    const mat = new THREE.RawShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: VERT_SHADER,
      fragmentShader: FRAG_SHADER,
      side: THREE.BackSide,
      transparent: true,
      depthTest: true,
      depthWrite: true,
      uniforms: {
        uVolume: { value: tex },
        uFov: { value: fovVec.clone() },
        uTexel: { value: new THREE.Vector3(1 / Math.max(1, nX), 1 / Math.max(1, nZ), 1 / Math.max(1, nY)) },
        uCamPos: { value: new THREE.Vector3() },
        uViewProj: { value: new THREE.Matrix4() },
        uThreshNorm: { value: huToNorm(propsRef.current.thresholdHu) },
        uSoftOpacity: { value: propsRef.current.softOpacity },
        uMode: { value: MODE_INDEX[propsRef.current.renderMode] ?? 0 },
        uQuality: { value: 1.0 },
        uClipMin: { value: fovVec.clone().multiplyScalar(-0.5) },
        uClipMax: { value: fovVec.clone().multiplyScalar(0.5) },
        uBrightness: { value: 1.04 },
      },
    });

    const boxGeom = new THREE.BoxGeometry(fovVec.x, fovVec.y, fovVec.z);
    const boxMesh = new THREE.Mesh(boxGeom, mat);
    boxMesh.renderOrder = 1;
    scene.add(boxMesh);

    const axialGrid = buildSliceWireGrid(fovVec.x * 1.18, fovVec.z * 1.18, 14, 0x22c55e, 0.78);
    axialGrid.renderOrder = 2;
    scene.add(axialGrid);

    const coronalGrid = buildSliceWireGrid(fovVec.x * 1.18, fovVec.y * 1.18, 12, 0x38bdf8, 0.55);
    coronalGrid.rotation.x = Math.PI * 0.5;
    coronalGrid.renderOrder = 2;
    scene.add(coronalGrid);

    const sagittalGrid = buildSliceWireGrid(fovVec.y * 1.18, fovVec.z * 1.18, 12, 0xf43f5e, 0.55);
    sagittalGrid.rotation.z = Math.PI * 0.5;
    sagittalGrid.renderOrder = 2;
    scene.add(sagittalGrid);

    const viewProj = new THREE.Matrix4();
    let rafId = 0;
    let idleTimer: ReturnType<typeof setTimeout> | null = null;
    let disposed = false;

    const resize = () => {
      const w = Math.max(1, host.clientWidth);
      const h = Math.max(1, host.clientHeight);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h, false);
    };

    const drawFrame = (highQuality: boolean) => {
      if (disposed) return;
      const w = Math.max(1, host.clientWidth);
      const h = Math.max(1, host.clientHeight);
      const targetDpr = highQuality ? Math.min(window.devicePixelRatio || 1, 2) : 1.0;
      if (Math.abs(renderer.getPixelRatio() - targetDpr) > 0.05) {
        renderer.setPixelRatio(targetDpr);
        renderer.setSize(w, h, false);
      }
      const c = camStateRef.current;
      const sinPhi = Math.sin(c.phi);
      camera.position.set(
        c.target.x + c.radius * sinPhi * Math.sin(c.theta),
        c.target.y + c.radius * Math.cos(c.phi),
        c.target.z + c.radius * sinPhi * Math.cos(c.theta),
      );
      camera.lookAt(c.target);
      camera.updateMatrixWorld();
      viewProj.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
      mat.uniforms.uCamPos.value.copy(camera.position);
      mat.uniforms.uViewProj.value.copy(viewProj);
      mat.uniforms.uQuality.value = highQuality ? 1.75 : 1.0;
      renderer.render(scene, camera);
    };

    const requestRender = (highQuality = false) => {
      if (disposed) return;
      if (idleTimer) {
        clearTimeout(idleTimer);
        idleTimer = null;
      }
      if (!rafId) {
        rafId = requestAnimationFrame(() => {
          rafId = 0;
          syncUniforms();
          drawFrame(highQuality);
          if (camStateRef.current.autoRotate) {
            camStateRef.current.theta += 0.012;
            requestRender(false);
          } else if (!highQuality) {
            idleTimer = setTimeout(() => {
              idleTimer = null;
              syncUniforms();
              drawFrame(true);
            }, 140);
          }
        });
      }
    };

    sceneRef.current = {
      renderer,
      scene,
      camera,
      mat,
      axialGrid,
      coronalGrid,
      sagittalGrid,
      requestRender,
      disposeTex: () => tex.dispose(),
    };

    resize();
    syncUniforms();
    drawFrame(true);

    const ro = new ResizeObserver(() => {
      resize();
      requestRender(false);
    });
    ro.observe(host);

    // Lightweight pointer orbit / pan / pinch / wheel controls
    const activePointers = new Map<number, { x: number; y: number }>();
    let prevPinchDist = 0;

    const onPointerDown = (e: PointerEvent) => {
      canvas.setPointerCapture(e.pointerId);
      activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (activePointers.size === 2) {
        const pts = Array.from(activePointers.values());
        prevPinchDist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
      }
    };
    const onPointerMove = (e: PointerEvent) => {
      const prev = activePointers.get(e.pointerId);
      if (!prev) return;
      const dx = e.clientX - prev.x;
      const dy = e.clientY - prev.y;
      activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

      const c = camStateRef.current;
      if (activePointers.size === 2) {
        const pts = Array.from(activePointers.values());
        const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
        if (prevPinchDist > 1) {
          c.radius = Math.max(maxFov * 0.5, Math.min(maxFov * 5.0, c.radius * (prevPinchDist / Math.max(1, dist))));
        }
        prevPinchDist = dist;
        requestRender(false);
        return;
      }

      if (e.buttons === 2 || e.shiftKey) {
        const panScale = c.radius * 0.0014;
        const right = new THREE.Vector3(Math.cos(c.theta), 0, -Math.sin(c.theta));
        const up = new THREE.Vector3(0, 1, 0);
        c.target.addScaledVector(right, -dx * panScale);
        c.target.addScaledVector(up, dy * panScale);
      } else {
        c.theta -= dx * 0.0085;
        c.phi = Math.max(0.08, Math.min(Math.PI - 0.08, c.phi - dy * 0.0085));
      }
      requestRender(false);
    };
    const onPointerUp = (e: PointerEvent) => {
      activePointers.delete(e.pointerId);
      if (activePointers.size < 2) prevPinchDist = 0;
    };
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const c = camStateRef.current;
      const factor = e.deltaY > 0 ? 1.09 : 0.92;
      c.radius = Math.max(maxFov * 0.5, Math.min(maxFov * 5.0, c.radius * factor));
      requestRender(false);
    };

    canvas.addEventListener("pointerdown", onPointerDown);
    canvas.addEventListener("pointermove", onPointerMove);
    canvas.addEventListener("pointerup", onPointerUp);
    canvas.addEventListener("pointercancel", onPointerUp);
    canvas.addEventListener("wheel", onWheel, { passive: false });

    return () => {
      disposed = true;
      if (rafId) cancelAnimationFrame(rafId);
      if (idleTimer) clearTimeout(idleTimer);
      ro.disconnect();
      canvas.removeEventListener("pointerdown", onPointerDown);
      canvas.removeEventListener("pointermove", onPointerMove);
      canvas.removeEventListener("pointerup", onPointerUp);
      canvas.removeEventListener("pointercancel", onPointerUp);
      canvas.removeEventListener("wheel", onWheel);
      boxGeom.dispose();
      mat.dispose();
      tex.dispose();
      axialGrid.geometry.dispose();
      (axialGrid.material as THREE.Material).dispose();
      coronalGrid.geometry.dispose();
      (coronalGrid.material as THREE.Material).dispose();
      sagittalGrid.geometry.dispose();
      (sagittalGrid.material as THREE.Material).dispose();
      renderer.dispose();
      sceneRef.current = null;
    };
  }, [volume, shape, fovVec, maxFov, syncUniforms, onFallbackToMesh]);

  // Trigger crisp re-render whenever slice, threshold, mode, clip, or autoRotate changes
  useEffect(() => {
    const ctx = sceneRef.current;
    if (!ctx) return;
    syncUniforms();
    ctx.requestRender(false);
  }, [axial, coronal, sagittal, clipAxis, clipFlip, showPlanes, showAxialGrid, renderMode, thresholdHu, softOpacity, autoRotate, syncUniforms]);

  const setView = (preset: "front" | "right" | "left" | "top" | "bottom" | "back" | "center") => {
    const c = camStateRef.current;
    if (preset === "center") {
      c.target.set(0, 0, 0);
      c.radius = maxFov * 2.15;
    } else if (preset === "front") {
      c.theta = 0; c.phi = Math.PI * 0.48; c.target.set(0, 0, 0);
    } else if (preset === "back") {
      c.theta = Math.PI; c.phi = Math.PI * 0.48; c.target.set(0, 0, 0);
    } else if (preset === "right") {
      c.theta = -Math.PI * 0.5; c.phi = Math.PI * 0.48; c.target.set(0, 0, 0);
    } else if (preset === "left") {
      c.theta = Math.PI * 0.5; c.phi = Math.PI * 0.48; c.target.set(0, 0, 0);
    } else if (preset === "top") {
      c.theta = 0; c.phi = 0.14; c.target.set(0, 0, 0);
    } else if (preset === "bottom") {
      c.theta = 0; c.phi = Math.PI - 0.14; c.target.set(0, 0, 0);
    }
    sceneRef.current?.requestRender(false);
  };

  if (webglError) {
    return (
      <div className="flex h-full w-full flex-col items-center justify-center gap-2 bg-[#060c18] p-4 text-center text-xs text-slate-300">
        <p>{t("WebGL2 is unavailable on this browser — switching to Mesh Studio.", "Trình duyệt chưa hỗ trợ WebGL2 — hãy dùng chế độ Mesh Tools.")}</p>
        <button
          type="button"
          onClick={onOpenMeshStudio}
          className="rounded-md bg-cyan-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-cyan-500"
        >
          {t("Open Mesh Tools", "Mở Mesh Tools")}
        </button>
      </div>
    );
  }

  return (
    <div
      ref={hostRef}
      className="relative h-full w-full overflow-hidden rounded-[10px] border border-slate-700/70 bg-[#060c18] select-none"
      onContextMenu={(e) => e.preventDefault()}
    >
      <canvas
        ref={canvasRef}
        aria-label={t("GPU 3D Volume Render", "Dựng hình thể tích 3D GPU")}
        className="block h-full w-full cursor-grab active:cursor-grabbing"
        style={{ touchAction: "none" }}
      />

      {/* Top Overlay: Label + Orientation Pills + Mesh Tools + Maximize */}
      <div className="pointer-events-none absolute inset-x-0 top-0 z-10 flex flex-wrap items-center justify-between gap-1.5 bg-gradient-to-b from-[#060c18]/90 via-[#060c18]/45 to-transparent p-2">
        <div className="pointer-events-auto flex flex-wrap items-center gap-1">
          <span className="rounded-md border border-emerald-400/40 bg-emerald-950/75 px-2 py-0.5 text-[10px] font-bold text-emerald-200 shadow">
            {t("3D render · GPU", "3D render · GPU")}
          </span>
          {(["front", "right", "left", "top", "bottom", "back", "center"] as const).map((p) => (
            <button
              key={p}
              type="button"
              onClick={() => setView(p)}
              className="rounded bg-slate-900/85 px-1.5 py-0.5 text-[10px] font-medium text-slate-200 border border-slate-700/70 hover:bg-slate-800 hover:text-white"
            >
              {p === "front" ? t("Front", "Trước")
                : p === "right" ? t("Right", "Phải")
                : p === "left" ? t("Left", "Trái")
                : p === "top" ? t("Top", "Trên")
                : p === "bottom" ? t("Bottom", "Dưới")
                : p === "back" ? t("Back", "Sau")
                : t("Center", "Giữa")}
            </button>
          ))}
          <button
            type="button"
            onClick={() => setAutoRotate((v) => !v)}
            className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-medium border ${
              autoRotate
                ? "border-emerald-400/70 bg-emerald-500/25 text-emerald-200"
                : "border-slate-700/70 bg-slate-900/85 text-slate-200 hover:bg-slate-800"
            }`}
          >
            <RotateCw size={10} className={autoRotate ? "animate-spin" : ""} /> {t("Rotate", "Xoay")}
          </button>
        </div>

        <div className="pointer-events-auto flex items-center gap-1">
          <button
            type="button"
            onClick={onOpenMeshStudio}
            className="inline-flex items-center gap-1 rounded-md border border-slate-600/80 bg-slate-900/85 px-2 py-0.5 text-[10px] font-semibold text-cyan-200 hover:bg-slate-800 hover:text-white"
            title={t("Switch to sculptable Mesh Studio (Measure/Sketch/Crop)", "Chuyển sang Mesh Studio để đo đạc/vẽ/cắt")}
          >
            <Wrench size={11} /> {t("Mesh Tools", "Mesh Tools")}
          </button>
          {onToggleExpand && (
            <button
              type="button"
              onClick={onToggleExpand}
              className="rounded-md border border-slate-700/80 bg-slate-900/85 p-1 text-slate-200 hover:bg-slate-800 hover:text-white"
              title={isExpanded ? t("Restore layout", "Thu gọn bố cục") : t("Maximize 3D render", "Phóng to mô hình 3D")}
              aria-label={isExpanded ? t("Restore layout", "Thu gọn bố cục") : t("Maximize 3D render", "Phóng to mô hình 3D")}
            >
              {isExpanded ? <Minimize2 size={12} /> : <Maximize2 size={12} />}
            </button>
          )}
        </div>
      </div>

      {/* Bottom Overlay: 6 GPU Presets + Live HU Threshold + Skin Opacity */}
      <div className="pointer-events-none absolute inset-x-0 bottom-0 z-10 flex flex-wrap items-center justify-between gap-2 bg-gradient-to-t from-[#060c18]/92 via-[#060c18]/55 to-transparent p-2">
        <div className="pointer-events-auto flex flex-wrap items-center gap-0.5 rounded-md border border-slate-700/70 bg-slate-950/85 p-0.5">
          {RENDER_MODE_LIST.map((m) => (
            <button
              key={m.id}
              type="button"
              onClick={() => onModeChange(m.id, m.defaultThresh)}
              className={`rounded px-1.5 py-0.5 text-[10px] font-semibold transition ${
                renderMode === m.id
                  ? "bg-emerald-500/25 text-emerald-200 border border-emerald-400/60"
                  : "text-slate-300 hover:bg-slate-800 hover:text-white"
              }`}
            >
              {t(m.labelEn, m.labelVi)}
            </button>
          ))}
        </div>

        <div className="pointer-events-auto flex flex-wrap items-center gap-2 rounded-md border border-slate-700/70 bg-slate-950/85 px-2 py-0.5 text-[10px] text-slate-300">
          <label className="flex items-center gap-1.5">
            <span>HU</span>
            <input
              type="range"
              min={-200}
              max={1500}
              step={10}
              value={Math.round(Math.max(-200, Math.min(1500, thresholdHu)))}
              onChange={(e) => onThresholdChange(Number(e.target.value))}
              className="h-1.5 w-24 cursor-pointer accent-emerald-400"
            />
            <strong className="w-10 text-right font-mono text-white">{Math.round(thresholdHu)}</strong>
          </label>
          {renderMode === "soft_bone" && (
            <label className="flex items-center gap-1.5">
              <span>{t("Skin", "Da")}</span>
              <input
                type="range"
                min={0.05}
                max={0.9}
                step={0.05}
                value={softOpacity}
                onChange={(e) => onOpacityChange(Number(e.target.value))}
                className="h-1.5 w-16 cursor-pointer accent-amber-400"
              />
            </label>
          )}
        </div>
      </div>
    </div>
  );
}
