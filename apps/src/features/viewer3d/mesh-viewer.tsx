import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { protectedOBJ } from "@/features/viewer3d/obj-materials";
import { STLLoader } from "three/addons/loaders/STLLoader.js";
import { PLYLoader } from "three/addons/loaders/PLYLoader.js";
import { RotateCcw, Ruler, Box, Grid3x3, Eraser } from "lucide-react";
import { request } from "@/shared/api/client";
import { filePath } from "@/shared/api/jobs";
import { type OutputFile } from "@/shared/api/types";
import { measurePoints, type MeasurementMode } from "@/features/viewer3d/measurements";
import { Loading, ErrorMessage } from "@/shared/components/common";
import { useLocale } from "@/shared/i18n/locale";
// Render parameters of the original "Three.js Photorealistic Studio" viewer
// (61edf04 app_3d.render_studio_viewer), so results look the same as there.
// That viewer ran three r128, whose legacy lighting scaled every light by PI;
// r155+ is physically based, so intensities are multiplied by PI to match.
const LEGACY_LIGHT = Math.PI;
const STUDIO_FOV = 22;
const STUDIO_BACKGROUND = "#1a1a1a";
// r128 had no colour management: the hex was used as a linear value.
const UNTEXTURED = new THREE.Color().setHex(0xdeb887, THREE.LinearSRGBColorSpace);
function studioMaterial(map: THREE.Texture | null, vertexColors: boolean) {
  if (map) {
    map.colorSpace = THREE.SRGBColorSpace;
    map.wrapS = map.wrapT = THREE.ClampToEdgeWrapping;
  }
  return new THREE.MeshPhongMaterial({
    map,
    vertexColors: !map && vertexColors,
    color: map || vertexColors ? 0xffffff : UNTEXTURED,
    shininess: 0,
    specular: 0x000000,
    side: THREE.DoubleSide,
  });
}
export function MeshViewer({
  jobId,
  files,
  localSource,
}: {
  jobId: string;
  files: OutputFile[];
  localSource?: { name: string; blob: Blob };
}) {
  const { t } = useLocale();
  // Job results list only textured OBJ meshes; STL/PLY stay downloadable in
  // the files tab. Local studio sources may still be derived STL/PLY.
  const modelPattern = localSource ? /\.(obj|stl|ply)$/i : /\.obj$/i;
  const models = files.filter((f) => modelPattern.test(f.name));
  const preferred =
    models.find((f) => f.name === "face_model_calibrated.obj")?.name ||
    models[0]?.name ||
    "";
  // Always show the calibrated model; other OBJ variants stay in the files tab.
  const selected = preferred;
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<unknown>();
  const [wireframe, setWireframe] = useState(false);
  const [measuring, setMeasuring] = useState(false);
  const [measurement, setMeasurement] = useState<number | null>(null);
  const [polyline, setPolyline] = useState<number | null>(null);
  const [area, setArea] = useState<number | null>(null);
  const [mode, setMode] = useState<MeasurementMode>("distance");
  const modeRef = useRef<MeasurementMode>("distance");
  useEffect(() => {
    modeRef.current = mode;
  }, [mode]);
  const [pointCount, setPointCount] = useState(0);
  const host = useRef<HTMLDivElement>(null);
  const actions = useRef<
    | {
        reset: () => void;
        clear: () => void;
        wire: (v: boolean) => void;
      }
    | undefined
  >(undefined);
  const measuringRef = useRef(false);
  useEffect(() => {
    measuringRef.current = measuring;
  }, [measuring]);
  useEffect(() => {
    if (!host.current || !selected) return;
    const container = host.current;
    const abort = new AbortController();
    let disposed = false;
    let renderer: THREE.WebGLRenderer | undefined;
    let controls: OrbitControls | undefined;
    let observer: ResizeObserver | undefined;
    let frame = 0;
    const blobUrls: string[] = [];
    let removePointer: () => void = () => {};
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(STUDIO_BACKGROUND);
    setError(undefined);
    setLoading(true);
    setMeasurement(null);
    setPolyline(null);
    setArea(null);
    setPointCount(0);
    async function load() {
      try {
        const buffer = localSource
          ? await localSource.blob.arrayBuffer()
          : await (
              await request(filePath(jobId, selected), { signal: abort.signal })
            ).arrayBuffer();
        if (disposed) return;
        let object: THREE.Object3D;
        let materialsApplied = false;
        const extension = selected.split(".").pop()?.toLowerCase();
        if (extension === "obj") {
          const result = await protectedOBJ(
            new TextDecoder().decode(buffer),
            jobId,
            files,
            abort.signal,
            blobUrls,
          );
          object = result.object;
          materialsApplied = result.materialsApplied;
        } else {
          const geometry =
            extension === "stl"
              ? new STLLoader().parse(buffer)
              : new PLYLoader().parse(buffer);
          geometry.computeVertexNormals();
          const material = studioMaterial(null, geometry.hasAttribute("color"));
          object =
            geometry.index || extension === "stl"
              ? new THREE.Mesh(geometry, material)
              : new THREE.Points(
                  geometry,
                  new THREE.PointsMaterial({
                    color: "#C8FF3E",
                    size: 0.6,
                    vertexColors: geometry.hasAttribute("color"),
                  }),
                );
        }
        object.traverse((child) => {
          if (child instanceof THREE.Mesh) {
            if (extension === "obj") {
              // Like the Studio: keep only the MTL texture, drop Kd/Ks/Ns.
              const old = Array.isArray(child.material)
                ? child.material
                : [child.material];
              const map =
                (materialsApplied &&
                  old.find(
                    (m): m is THREE.MeshPhongMaterial =>
                      m instanceof THREE.MeshPhongMaterial && !!m.map,
                  )?.map) ||
                null;
              old.forEach((m) => m.dispose());
              child.material = studioMaterial(
                child.geometry.hasAttribute("uv") ? map : null,
                child.geometry.hasAttribute("color"),
              );
            }
            (Array.isArray(child.material)
              ? child.material
              : [child.material]
            ).forEach((material) => {
              if ("wireframe" in material) material.wireframe = wireframe;
            });
          }
        });
        scene.add(object);
        const box = new THREE.Box3().setFromObject(object);
        if (box.isEmpty())
          throw new Error(t("This file contains no displayable 3D geometry.", "Tệp không chứa hình học có thể hiển thị."));
        const center = box.getCenter(new THREE.Vector3());
        object.position.sub(center);
        const size = box.getSize(new THREE.Vector3());
        const span = Math.max(size.x, size.y, size.z, 1);
        const radius = span / 2;
        const camera = new THREE.PerspectiveCamera(
          STUDIO_FOV,
          1,
          Math.max(0.1, radius * 0.01),
          Math.max(5000, radius * 30),
        );
        const reset = () => {
          const aspect =
            Math.max(container.clientWidth, 1) /
            Math.max(container.clientHeight, 1);
          // Studio framing: bounding radius over sin(fov/2), 5% margin. The
          // horizontal half-angle only matters on portrait (phone) viewports.
          const verticalHalf = THREE.MathUtils.degToRad(camera.fov / 2);
          const horizontalHalf = Math.atan(Math.tan(verticalHalf) * aspect);
          camera.aspect = aspect;
          camera.position.set(
            0,
            0,
            (radius / Math.sin(Math.min(verticalHalf, horizontalHalf))) * 1.05,
          );
          camera.updateProjectionMatrix();
          camera.lookAt(0, 0, 0);
          controls?.target.set(0, 0, 0);
          controls?.update();
        };
        renderer = new THREE.WebGLRenderer({ antialias: true });
        renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
        const anisotropy = renderer.capabilities.getMaxAnisotropy();
        object.traverse((child) => {
          if (child instanceof THREE.Mesh) {
            const map = (child.material as THREE.MeshPhongMaterial).map;
            if (map) map.anisotropy = anisotropy;
          }
        });
        renderer.domElement.setAttribute(
          "aria-label",
          t(
            "3D model: drag to orbit, scroll to zoom; enable ruler to pick points.",
            "Mô hình 3D: kéo để xoay, cuộn để thu phóng; bật thước đo để chọn hai điểm.",
          ),
        );
        renderer.domElement.setAttribute("role", "img");
        container.append(renderer.domElement);
        controls = new OrbitControls(camera, renderer.domElement);
        controls.enableDamping = true;
        controls.dampingFactor = 0.05;
        controls.minDistance = Math.max(0.1, radius * 0.05);
        controls.maxDistance = Math.max(2000, radius * 20);
        reset();
        // Studio lighting: soft ambient, a headlight that follows the camera
        // (no specular hot spot) and two weak lights balancing both sides of
        // the nose.
        scene.add(new THREE.AmbientLight(0xffffff, 0.85 * LEGACY_LIGHT));
        const headLight = new THREE.DirectionalLight(
          0xffffff,
          0.55 * LEGACY_LIGHT,
        );
        headLight.position.set(0, 0, 1);
        camera.add(headLight);
        scene.add(camera);
        const rightLight = new THREE.DirectionalLight(
          0xffffff,
          0.15 * LEGACY_LIGHT,
        );
        rightLight.position.set(100, 50, 150);
        scene.add(rightLight);
        const leftLight = new THREE.DirectionalLight(
          0xf1f5f9,
          0.15 * LEGACY_LIGHT,
        );
        leftLight.position.set(-100, 50, 150);
        scene.add(leftLight);

        const points: THREE.Vector3[] = [];
        const overlays = new THREE.Group();
        scene.add(overlays);
        const clear = () => {
          points.length = 0;
          overlays.traverse((o) => {
            if (o instanceof THREE.Mesh || o instanceof THREE.Line) {
              o.geometry.dispose();
              const materials = Array.isArray(o.material)
                ? o.material
                : [o.material];
              materials.forEach((m) => {
                Object.values(m).forEach((value) => {
                  if (value instanceof THREE.Texture) value.dispose();
                });
                m.dispose();
              });
            }
          });
          overlays.clear();
          setMeasurement(null);
          setPolyline(null);
          setArea(null);
          setPointCount(0);
        };
        const raycaster = new THREE.Raycaster();
        raycaster.params.Points.threshold = span * 0.01;
        const pointer = new THREE.Vector2();
        let down = { x: 0, y: 0 };
        const pointerDown = (event: PointerEvent) => {
          down = { x: event.clientX, y: event.clientY };
        };
        const pointerUp = (event: PointerEvent) => {
          if (
            !measuringRef.current ||
            Math.hypot(down.x - event.clientX, down.y - event.clientY) > 5
          )
            return;
          const rect = renderer!.domElement.getBoundingClientRect();
          pointer.set(
            ((event.clientX - rect.left) / rect.width) * 2 - 1,
            (-(event.clientY - rect.top) / rect.height) * 2 + 1,
          );
          raycaster.setFromCamera(pointer, camera);
          const hit = raycaster.intersectObject(object, true)[0];
          if (!hit) return;
          if (
            (modeRef.current === "distance" && points.length === 2) ||
            points.length >= 64
          )
            clear();
          points.push(hit.point.clone());
          overlays.traverse((child) => {
            if (child instanceof THREE.Mesh || child instanceof THREE.Line) {
              child.geometry.dispose();
              (Array.isArray(child.material)
                ? child.material
                : [child.material]
              ).forEach((material) => material.dispose());
            }
          });
          overlays.clear();
          points.forEach((point) => {
            const dot = new THREE.Mesh(
              new THREE.SphereGeometry(span * 0.007, 16, 16),
              new THREE.MeshBasicMaterial({
                color: "#FF7A59",
                depthTest: false,
              }),
            );
            dot.position.copy(point);
            dot.renderOrder = 10;
            overlays.add(dot);
          });
          if (points.length >= 2) {
            const linePoints =
              modeRef.current === "area" && points.length >= 3
                ? [...points, points[0]]
                : points;
            const line = new THREE.Line(
              new THREE.BufferGeometry().setFromPoints(linePoints),
              new THREE.LineBasicMaterial({
                color: "#FF7A59",
                depthTest: false,
              }),
            );
            line.renderOrder = 10;
            overlays.add(line);
          }
          const metrics = measurePoints(points);
          setMeasurement(metrics.directMm);
          setPolyline(metrics.polylineMm);
          setArea(metrics.areaMm2);
          setPointCount(points.length);
        };
        renderer.domElement.addEventListener("pointerdown", pointerDown);
        renderer.domElement.addEventListener("pointerup", pointerUp);
        removePointer = () => {
          renderer?.domElement.removeEventListener("pointerdown", pointerDown);
          renderer?.domElement.removeEventListener("pointerup", pointerUp);
        };
        actions.current = {
          reset,
          clear,
          wire: (value) =>
            object.traverse((o) => {
              if (o instanceof THREE.Mesh) {
                const m = Array.isArray(o.material) ? o.material : [o.material];
                m.forEach((material) => {
                  if ("wireframe" in material) material.wireframe = value;
                });
              }
            }),
        };
        observer = new ResizeObserver(() => {
          if (!renderer) return;
          const width = container.clientWidth,
            height = container.clientHeight;
          renderer.setSize(width, height);
          camera.aspect = width / Math.max(height, 1);
          camera.updateProjectionMatrix();
        });
        observer.observe(container);
        const animate = () => {
          if (disposed) return;
          controls?.update();
          renderer?.render(scene, camera);
          frame = requestAnimationFrame(animate);
        };
        animate();
        setLoading(false);
      } catch (e) {
        if (!disposed) {
          setError(e);
          setLoading(false);
        }
      }
    }
    load();
    return () => {
      disposed = true;
      abort.abort();
      cancelAnimationFrame(frame);
      removePointer();
      observer?.disconnect();
      controls?.dispose();
      scene.traverse((o) => {
        if (
          o instanceof THREE.Mesh ||
          o instanceof THREE.Points ||
          o instanceof THREE.Line
        ) {
          o.geometry.dispose();
          const materials = Array.isArray(o.material)
            ? o.material
            : [o.material];
          materials.forEach((m) => {
            Object.values(m).forEach((value) => {
              if (value instanceof THREE.Texture) value.dispose();
            });
            m.dispose();
          });
        }
      });
      blobUrls.forEach((url) => URL.revokeObjectURL(url));
      renderer?.dispose();
      renderer?.forceContextLoss();
      renderer?.domElement.remove();
      actions.current = undefined;
    };
    // Only reload geometry when the actual protected file changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [jobId, selected, localSource?.blob]);
  if (!models.length)
    return (
      <div className="empty-state">
        <Box size={32} />
        <h3>{t("No 3D model file", "Chưa có tệp mô hình 3D")}</h3>
        <p>{t("Other outputs can still be downloaded under Output files.", "Các kết quả khác vẫn có thể tải ở mục Tệp kết quả.")}</p>
      </div>
    );
  return (
    <div className="viewer-shell">
      <div className="viewer-panel">
        <div
          className={`mesh-canvas ${measuring ? "measuring" : ""}`}
          ref={host}
        />
        {loading && (
          <div className="viewer-overlay">
            <Loading text={t("Loading 3D geometry…", "Đang tải hình học 3D…")} />
          </div>
        )}
        {!!error && (
          <div className="viewer-overlay">
            <ErrorMessage error={error} />
          </div>
        )}
        <div className="viewer-hud">
          <div
            className="viewer-rail"
            role="toolbar"
            aria-label={t("Model tools", "Công cụ mô hình")}
            aria-orientation="vertical"
          >
            <button
              type="button"
              className="viewer-tool"
              aria-label={t("Reset view", "Đặt lại góc nhìn")}
              data-tip={t("Reset view", "Đặt lại góc nhìn")}
              onClick={() => actions.current?.reset()}
            >
              <RotateCcw />
            </button>
            <button
              type="button"
              className="viewer-tool"
              aria-label={t("Wireframe", "Lưới")}
              aria-pressed={wireframe}
              data-tip={wireframe ? t("Hide wireframe", "Tắt khung lưới") : t("Show wireframe", "Hiện khung lưới")}
              onClick={() => {
                setWireframe((v) => !v);
                actions.current?.wire(!wireframe);
              }}
            >
              <Grid3x3 />
            </button>
            <button
              type="button"
              className="viewer-tool"
              aria-label={t("Measure", "Đo")}
              aria-pressed={measuring}
              data-tip={measuring ? t("Exit measure mode", "Thoát chế độ đo") : t("Measure on model", "Đo trên mô hình")}
              onClick={() => {
                setMeasuring((v) => !v);
                actions.current?.clear();
              }}
            >
              <Ruler />
            </button>
          </div>
        </div>
        {measuring ? (
          <div className="viewer-measure">
            <label className="sr-only" htmlFor="measurement-mode">
              {t("Measurement tool", "Công cụ đo")}
            </label>
            <select
              id="measurement-mode"
              value={mode}
              onChange={(e) => {
                setMode(e.target.value as MeasurementMode);
                actions.current?.clear();
              }}
            >
              <option value="distance">{t("Two-point distance", "Khoảng cách hai điểm")}</option>
              <option value="polyline">{t("Dual ruler: direct / polyline", "Thước kép: thẳng / đường gấp khúc")}</option>
              <option value="area">{t("Projected polygon area (est.)", "Diện tích đa giác chiếu (ước lượng)")}</option>
            </select>
            <div role="status" className="measurement-result">
              {measurement !== null ? (
                mode === "area" ? (
                  <div className="readout">
                    <strong>
                      {area === null
                        ? t("Need at least 3 points", "Cần ít nhất 3 điểm")
                        : `${area.toFixed(2)} mm²`}
                    </strong>
                    <span>
                      {t(
                        `${pointCount} points · projected polygon, not true surface area`,
                        `${pointCount} điểm · đa giác chiếu, không phải diện tích bề mặt giải phẫu`,
                      )}
                    </span>
                  </div>
                ) : (
                  <>
                    <div className="readout">
                      <strong>{measurement.toFixed(2)} mm</strong>
                      <span>
                        {mode === "distance"
                          ? t("Direct · pick again for a new measurement", "Đường thẳng · chọn lại để đo mới")
                          : t("Direct", "Đường thẳng")}
                      </span>
                    </div>
                    {mode === "polyline" && polyline !== null && (
                      <div className="readout">
                        <strong>{polyline.toFixed(2)} mm</strong>
                        <span>{t(`Polyline · ${pointCount} points`, `Đường gấp khúc · ${pointCount} điểm`)}</span>
                      </div>
                    )}
                  </>
                )
              ) : (
                <span>
                  {pointCount === 0
                    ? t("Click the first point on the model surface.", "Chọn điểm đầu tiên trên bề mặt mô hình.")
                    : t("Click the second point on the model surface.", "Chọn điểm thứ hai trên bề mặt mô hình.")}
                </span>
              )}
            </div>
            <div className="viewer-measure-actions">
              <button
                type="button"
                className="viewer-chip"
                disabled={pointCount === 0}
                onClick={() => actions.current?.clear()}
              >
                <Eraser />
                {t("Clear points", "Xóa điểm")}
              </button>
            </div>
          </div>
        ) : (
          !loading &&
          !error && (
            <div className="viewer-caption" aria-hidden="true">
              {t("Drag to orbit · Scroll to zoom · Right-click to pan", "Kéo để xoay · Cuộn để phóng · Chuột phải để di chuyển")}
            </div>
          )
        )}
      </div>
      {measuring && mode !== "distance" && (
        <p className="clinical-note mt-3">
          {t(
            "Select points sequentially on the model (max 64). Polyline connects points with straight segments rather than geodesic paths. Area is an ordered projected polygon estimate and is not intended for surgical decisions.",
            "Chọn lần lượt các điểm trên mô hình (tối đa 64). Đường gấp khúc nối các điểm bằng đoạn thẳng, không tính đường ngắn nhất trên bề mặt. Diện tích là ước lượng chiếu của đa giác có thứ tự, không tự nhận diện vùng vạt và không dùng cho quyết định phẫu thuật.",
          )}
        </p>
      )}
    </div>
  );
}
