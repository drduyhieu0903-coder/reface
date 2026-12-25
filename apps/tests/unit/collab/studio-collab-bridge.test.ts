import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { createContext, runInContext } from "node:vm";
import { afterEach, expect, it, vi } from "vitest";

// Execute the generated page's real drawing code with its vendored Three.js.
// Only WebGL initialization/rendering is replaced; no websocket/DB is mocked.
function studio(cryptoApi: Pick<Crypto, "getRandomValues"> & Partial<Pick<Crypto, "randomUUID">> = crypto) {
  const directory = resolve(process.cwd(), "../api/services/studio_viewer");
  const html = readFileSync(resolve(directory, "studio.html"), "utf8");
  const code = Array.from(html.matchAll(/<script>([\s\S]*?)<\/script>/g)).at(-1)![1]
    .replaceAll(/__ARUCO_[A-Z0-9_]+__/g, "1")
    .replace(/            init\(\);\s*$/, `
      scene = new THREE.Scene();
      camera = new THREE.PerspectiveCamera(); camera.position.set(0,0,100);
      renderer = {domElement:document.createElement("canvas")};
      controls = {enabled:true};
      targetObject = new THREE.Mesh(new THREE.PlaneGeometry(10,10),new THREE.MeshBasicMaterial());
      scene.add(targetObject); raycaster = new THREE.Raycaster();
    `);
  const postMessage = vi.fn();
  const context = createContext({ document, console, crypto: cryptoApi, performance, setTimeout: () => 0, clearTimeout() {},
    requestAnimationFrame: () => 0, addEventListener() {}, innerWidth: 1000, innerHeight: 780, confirm: () => true,
    parent: { postMessage } });
  runInContext("window = this; self = this;", context);
  runInContext(readFileSync(resolve(directory, "vendor/three.min.js"), "utf8"), context);
  runInContext(code, context);
  const run = (source: string) => runInContext(source, context);
  return { run, postMessage };
}
afterEach(() => document.querySelectorAll(".annotation-label,.floating-label,.aruco-peer-label").forEach(el => el.remove()));
const note = { id: "7c1291e4-0587-4e60-9ac2-d1395e956f88", kind: "annotation", data: { number: 1, point: [0, 0, 0], offset: [20, -40], text: "sẹo cũ", color: 0x2349F0 } };

it("replays UUID marks without re-emitting them and updates annotations in place", () => {
  const { run, postMessage } = studio();
  run("arucoLive = true");
  run(`arucoApplyRemote(${JSON.stringify({ type: "mark.add", mark: note })})`);
  expect(postMessage).not.toHaveBeenCalled();
  expect(run("arucoMarkList()[0].id")).toBe(note.id);
  const label = document.querySelector(".annotation-label");
  run(`arucoApplyRemote(${JSON.stringify({ type: "mark.update", id: note.id, data: { ...note.data, point: [1, 2, 3], text: "changed", offset: [10, 11] } })})`);
  expect(document.querySelector(".annotation-label")).toBe(label);
  expect(run("arucoMarkList()[0].data.point")).toEqual([1, 2, 3]);
  expect(run("arucoMarkList()[0].data.text")).toBe("changed");
  expect(postMessage).not.toHaveBeenCalled();
  run(`arucoApplyRemote(${JSON.stringify({ type: "mark.delete", id: note.id })})`);
  expect(document.querySelector(".annotation-label")).toBeNull();
  expect(run("drawnObjects.length + annotations.length")).toBe(0);
});

it("assigns UUIDs to local notes and routes live undo only to the parent", () => {
  const { run, postMessage } = studio();
  run("arucoLive = true; createAnnotation(new THREE.Vector3(1,2,3), null)");
  const op = postMessage.mock.calls[0][0].op;
  expect(op.type).toBe("mark.add");
  expect(op.mark.id).toMatch(/^[0-9a-f-]{14}4[0-9a-f-]{21}$/);
  run("window.undo()");
  expect(postMessage).toHaveBeenLastCalledWith({ type: "ARUCO_COLLAB_UNDO" }, "*");
  expect(run("annotations.length")).toBe(1);
  run("arucoRole = 'viewer'; createAnnotation(new THREE.Vector3(),null)");
  expect(run("annotations.length")).toBe(1);
});

it("deletes a restored note without dragging it and syncs only that note's deletion", () => {
  const { run, postMessage } = studio();
  run(`arucoLive = true; arucoApplyRemote(${JSON.stringify({ type: "mark.add", mark: note })})`);
  run("createAnnotation(new THREE.Vector3(1,2,3), null)");
  const button = document.querySelector<HTMLButtonElement>('button[aria-label="Delete note"]')!;
  expect(button).not.toBeNull();

  postMessage.mockClear();
  run("arucoRole = 'viewer'");
  button.click();
  expect(run("annotations.length")).toBe(2);
  expect(postMessage).not.toHaveBeenCalled();

  run("arucoRole = 'editor'");
  button.dispatchEvent(new MouseEvent("mousedown", { bubbles: true }));
  expect(run("isDraggingAnnotation")).toBe(false);
  button.click();
  expect(run("annotations.length")).toBe(1);
  expect(run("drawnObjects.length")).toBe(1);
  expect(document.querySelectorAll(".annotation-label")).toHaveLength(1);
  expect(postMessage.mock.calls).toEqual([[{ type: "ARUCO_COLLAB_OP", op: { type: "mark.delete", id: note.id } }, "*"]]);
});

it("removes a remote stroke's complete geometry and clears all marks on reset", () => {
  const { run, postMessage } = studio();
  const mark = { id: note.id, kind: "stroke", data: { points: [[0, 0, 0], [1, 1, 0], [2, 1, 0]], style: { color: 0, opacity: 1, lineWidth: 0.002, zoom: 300 } } };
  run(`arucoLive = true; arucoApplyRemote(${JSON.stringify({ type: "mark.add", mark })})`);
  expect(run("drawnObjects.length")).toBeGreaterThan(0);
  run(`arucoApplyRemote(${JSON.stringify({ type: "mark.delete", id: mark.id })})`);
  expect(run("drawnObjects.length")).toBe(0);
  run(`arucoApplyRemote(${JSON.stringify({ type: "mark.add", mark: note })})`);
  run("arucoApplyRemote({type:'marks.reset',marks:[]})");
  expect(run("arucoMarkList().length")).toBe(0);
  expect(postMessage).not.toHaveBeenCalled();
});

it.each([
  ["distance", [[0, 0, 0], [2, 0, 0]]],
  ["direct-distance", [[0, 0, 0], [2, 0, 0]]],
  ["angle", [[1, 0, 0], [0, 0, 0], [0, 1, 0]]],
  ["area", [[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 0, 0]]],
])("replays %s measurements with their UUID and removes the label and all geometry", (type, points) => {
  const { run, postMessage } = studio();
  const mark = { id: note.id, kind: "measurement", data: { type, points, offset: [10, 20], style: { color: 0, opacity: 1, lineWidth: 0.002, zoom: 300 } } };
  run(`arucoLive = true; arucoApplyRemote(${JSON.stringify({ type: "mark.add", mark })})`);
  expect(run("arucoMarkList()[0].id")).toBe(mark.id);
  expect(run("arucoMarkList()[0].data.offset")).toEqual([10, 20]);
  run(`arucoApplyRemote(${JSON.stringify({ type: "mark.delete", id: mark.id })})`);
  expect(run("drawnObjects.length + measurements.length + floatingLabels.length")).toBe(0);
  expect(document.querySelector(".floating-label")).toBeNull();
  expect(postMessage).not.toHaveBeenCalled();
});

it("erases a whole grouped distance mark rather than leaving an unerasable group", () => {
  const { run, postMessage } = studio();
  const mark = { id: note.id, kind: "measurement", data: { type: "direct-distance", points: [[0, 0, 0], [2, 0, 0]], offset: [0, 0], style: { color: 0, opacity: 1, lineWidth: 0.002, zoom: 300 } } };
  run(`arucoLive = true; arucoApplyRemote(${JSON.stringify({ type: "mark.add", mark })})`);
  run("eraseAtPoint(new THREE.Vector3(1,0,0))");
  expect(run("arucoMarkList().length")).toBe(0);
  expect(postMessage).toHaveBeenCalledWith({ type: "ARUCO_COLLAB_OP", op: { type: "mark.delete", id: mark.id } }, "*");
});

it("erases the middle of a two-point line and syncs the deletion after replay", () => {
  const { run, postMessage } = studio();
  run(`
    arucoLive = true;
    currentZoom = 100;
    camera.updateMatrixWorld();
    mouse = new THREE.Vector2();
    renderer.domElement.getBoundingClientRect = () => ({ left: 0, top: 0, width: 200, height: 200 });
    function clickCanvas(x) {
      lastClickTime = 0;
      const event = { clientX: x, clientY: 100, button: 0 };
      onDown(event);
      onUp(event);
    }
    currentTool = 'line';
    clickCanvas(94);
    clickCanvas(106);
  `);
  expect(run("drawnObjects.length")).toBe(1);

  run("currentTool = 'eraser'; eraserRadius = 0.01; clickCanvas(100)");
  expect(run("drawnObjects.length")).toBe(0);
  const addOp = postMessage.mock.calls[0]?.[0].op;
  expect(addOp).toMatchObject({ type: "mark.add", mark: { kind: "stroke" } });
  const { id } = addOp.mark;
  const deleteOp = { type: "mark.delete", id };
  expect(postMessage).toHaveBeenLastCalledWith({ type: "ARUCO_COLLAB_OP", op: deleteOp }, "*");

  run(`arucoApplyRemote(${JSON.stringify(addOp)})`);
  expect(run("drawnObjects.length")).toBe(1);
  expect(run("arucoMarkList()[0].id")).toBe(id);
  postMessage.mockClear();
  run("clickCanvas(100)");
  expect(run("drawnObjects.length")).toBe(0);
  expect(postMessage.mock.calls).toEqual([[{ type: "ARUCO_COLLAB_OP", op: deleteOp }, "*"]]);
});


it.each([false, true])("creates v4 mark IDs without randomUUID when live mode is %s", live => {
  const { run } = studio({ getRandomValues: crypto.getRandomValues.bind(crypto) });
  run(`arucoLive = ${live}; createAnnotation(new THREE.Vector3(1,2,3), null)`);
  expect(run("arucoMarkList()[0].id")).toMatch(/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/);
});

it("orients back-facing double-sided STL hit normals toward the camera", () => {
  const { run } = studio();
  const z = run(`
    currentZoom = 100;
    camera.position.set(0, 0, 100);
    camera.lookAt(0, 0, 0);
    camera.updateMatrixWorld();
    // Rotate plane 180 deg so its geometry normal points -Z (away from camera)
    const backPlane = new THREE.Mesh(
      new THREE.PlaneGeometry(20, 20),
      new THREE.MeshBasicMaterial({ side: THREE.DoubleSide })
    );
    backPlane.rotation.y = Math.PI;
    backPlane.updateMatrixWorld(true);
    scene.remove(targetObject);
    targetObject = backPlane;
    scene.add(targetObject);
    raycaster.set(new THREE.Vector3(0, 0, 50), new THREE.Vector3(0, 0, -1));
    const hits = raycaster.intersectObject(targetObject, false);
    if (!hits.length) throw new Error("expected raycast hit");
    getOffsetPoint(hits[0]).z;
  `);
  expect(z).toBeGreaterThan(0);
});

it("measures curved IOS/CBCT ridge arcs tightly and replays identically from the opposite camera angle", () => {
  const { run } = studio();
  const res = run(`
    currentZoom = 60;
    SCALE_FACTOR = 1;
    camera.position.set(0, 0, 80);
    camera.lookAt(0, 0, 0);
    camera.updateMatrixWorld();
    const sphere = new THREE.Mesh(
      new THREE.SphereGeometry(15, 32, 24),
      new THREE.MeshBasicMaterial({ side: THREE.DoubleSide })
    );
    sphere.updateMatrixWorld(true);
    scene.remove(targetObject);
    targetObject = sphere;
    scene.add(targetObject);

    // Hit two points on the front hemisphere of the convex ridge/crown
    raycaster.set(new THREE.Vector3(-8, 0, 50), new THREE.Vector3(0, 0, -1));
    const h1 = raycaster.intersectObject(targetObject, false)[0];
    raycaster.set(new THREE.Vector3(8, 0, 50), new THREE.Vector3(0, 0, -1));
    const h2 = raycaster.intersectObject(targetObject, false)[0];
    const p1 = getOffsetPoint(h1);
    const p2 = getOffsetPoint(h2);
    measureDistance(p1, p2, 'surface');
    const initial = measurements[0];
    const initialSurface = initial.surfaceValue;
    const initialDirect = initial.directValue;

    // Replay the saved mark while viewing from the OPPOSITE side of the skull
    const mark = arucoMarkList()[0];
    camera.position.set(0, 0, -80);
    camera.lookAt(0, 0, 0);
    camera.updateMatrixWorld();
    arucoApplyRemote({ type: 'marks.reset', marks: [mark] });
    const replayed = measurements[0];
    ({ initialSurface, initialDirect, replayedSurface: replayed.surfaceValue, replayedDirect: replayed.directValue });
  `);
  // Arc over radius-15 sphere between x=-8 and x=8 is 2*15*asin(8/15) ~= 16.86 mm vs direct 16.0 mm
  expect(res.initialDirect).toBeCloseTo(16.0, 1);
  expect(res.initialSurface).toBeGreaterThan(res.initialDirect + 0.5);
  expect(Math.abs(res.replayedSurface - res.initialSurface)).toBeLessThan(0.25);
});

it("isolates the outer buccal shell area and includes flipped STL winding triangles", () => {
  const { run } = studio();
  const area = run(`
    currentZoom = 40;
    SCALE_FACTOR = 1;
    camera.position.set(0, 0, 60);
    camera.lookAt(0, 0, 0);
    camera.updateMatrixWorld();
    // Build a two-layer CBCT-like mesh:
    // Front buccal 6x6 patch at z=0 with flipped winding on half the triangles
    // Back lingual 6x6 patch at z=-10 (must be excluded from outer area!)
    const positions = new Float32Array([
      // Front tri 1 (normal +Z)
      -3, -3, 0,   3, -3, 0,   3,  3, 0,
      // Front tri 2 (normal -Z, flipped STL winding!)
      -3, -3, 0,  -3,  3, 0,   3,  3, 0,
      // Back lingual tri 1 at z=-10
      -3, -3, -10,  3, -3, -10,  3,  3, -10,
      // Back lingual tri 2 at z=-10
      -3, -3, -10,  3,  3, -10, -3,  3, -10
    ]);
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geom.computeVertexNormals();
    const mesh = new THREE.Mesh(geom, new THREE.MeshBasicMaterial({ side: THREE.DoubleSide }));
    mesh.updateMatrixWorld(true);
    scene.remove(targetObject);
    targetObject = mesh;
    scene.add(targetObject);

    const loop = [
      new THREE.Vector3(-2.8, -2.8, 0),
      new THREE.Vector3( 2.8, -2.8, 0),
      new THREE.Vector3( 2.8,  2.8, 0),
      new THREE.Vector3(-2.8,  2.8, 0),
      new THREE.Vector3(-2.8, -2.8, 0)
    ];
    const areaData = calculateArea(loop);
    fillClosedLoop(loop, areaData);
    areaData.value;
  `);
  // Full front 6x6 patch = 36 mm^2 (NOT 18 from dropped flipped tri, NOT 72 from double-counting back plate)
  expect(area).toBeGreaterThan(34);
  expect(area).toBeLessThan(38);
});

it("bakes 90-degree pitch and 180-degree horizontal rotations directly into mesh geometry", () => {
  const { run } = studio();
  const res = run(`
    const geom = new THREE.BufferGeometry();
    // Asymmetric single triangle pointing along +Z (DICOM Z-up)
    geom.setAttribute('position', new THREE.BufferAttribute(new Float32Array([
      -1, 0, 0,
       1, 0, 0,
       0, 0, 4,
    ]), 3));
    geom.computeVertexNormals();
    const mesh = new THREE.Mesh(geom, new THREE.MeshBasicMaterial());
    scene.remove(targetObject);
    targetObject = mesh;
    scene.add(targetObject);

    // 1. Pitch 90° (-90° around X): Z-up apex (0,0,4) -> Y-up apex (0,2,0) after re-centering
    window.rotateModel('pitch90');
    const afterPitch = (() => {
      const p = targetObject.geometry.attributes.position;
      return [p.getX(2), p.getY(2), p.getZ(2), targetObject.rotation.x];
    })();

    // 2. Flip horizontal (180° around Y): (x, y, z) -> (-x, y, -z)
    const beforeFlipX0 = targetObject.geometry.attributes.position.getX(0);
    window.flipModel('horizontal');
    const afterFlipX0 = targetObject.geometry.attributes.position.getX(0);
    const objText = window.generateCurrentMeshOBJText();
    ({ afterPitch, beforeFlipX0, afterFlipX0, objText, rotY: targetObject.rotation.y });
  `);
  expect(res.afterPitch[1]).toBeCloseTo(2.0, 4);
  expect(res.afterPitch[2]).toBeCloseTo(0.0, 4);
  expect(res.afterPitch[3]).toBe(0);
  expect(res.afterFlipX0).toBeCloseTo(-res.beforeFlipX0, 4);
  expect(res.rotY).toBe(0);
  expect(res.objText).toContain("v ");
});

it("accelerates dense mesh raycasting with BVH matching Three.js Raycaster and disposes brush previews", () => {
  const { run } = studio();
  const res = run(`
    const sphere = new THREE.Mesh(
      new THREE.SphereGeometry(15, 48, 32),
      new THREE.MeshBasicMaterial({ side: THREE.DoubleSide })
    );
    sphere.position.set(3, -2, 5);
    sphere.rotation.y = 0.35;
    sphere.updateMatrixWorld(true);
    scene.remove(targetObject);
    targetObject = sphere;
    scene.add(targetObject);

    raycaster.set(new THREE.Vector3(4, 1, 60), new THREE.Vector3(0, 0, -1));
    const exactHits = raycaster.intersectObject(sphere, false);
    const fastHits = raycastMeshFast(raycaster, sphere);
    const hasBvh = !!(sphere.geometry.userData && sphere.geometry.userData._bvh && sphere.geometry.userData._bvh.ready);
    const posDiff = exactHits[0].point.distanceTo(fastHits[0].point);
    const distDiff = Math.abs(exactHits[0].distance - fastHits[0].distance);

    // Check simplifyStrokePoints keeps endpoints and collapses collinear noise
    const dense = [];
    for (let i = 0; i <= 40; i++) dense.push(new THREE.Vector3(i * 0.2, 0, 0));
    const simplified = simplifyStrokePoints(dense, 0.25);

    // Check preview brush disposes previous geometry & material cleanly
    let disposedGeo = 0;
    let disposedMat = 0;
    drawPoints = [new THREE.Vector3(0, 0, 0), new THREE.Vector3(2, 0, 0), new THREE.Vector3(4, 1, 0)];
    updateBrushStroke(true);
    const first = tempMeshes[0];
    const origGeoDispose = first.geometry.dispose.bind(first.geometry);
    const origMatDispose = first.material.dispose.bind(first.material);
    first.geometry.dispose = () => { disposedGeo += 1; origGeoDispose(); };
    first.material.dispose = () => { disposedMat += 1; origMatDispose(); };
    drawPoints.push(new THREE.Vector3(6, 2, 0));
    updateBrushStroke(true);
    updateBrushStroke(false);

    ({
      hasBvh,
      exactCount: exactHits.length,
      fastCount: fastHits.length,
      posDiff,
      distDiff,
      denseLen: dense.length,
      simplifiedLen: simplified.length,
      keptStart: simplified[0].x,
      keptEnd: simplified[simplified.length - 1].x,
      disposedGeo,
      disposedMat,
    });
  `);
  expect(res.hasBvh).toBe(true);
  expect(res.fastCount).toBe(res.exactCount);
  expect(res.posDiff).toBeLessThan(1e-3);
  expect(res.distDiff).toBeLessThan(1e-3);
  expect(res.simplifiedLen).toBeLessThan(res.denseLen);
  expect(res.keptStart).toBeCloseTo(0, 5);
  expect(res.keptEnd).toBeCloseTo(8, 5);
  expect(res.disposedGeo).toBe(1);
  expect(res.disposedMat).toBe(1);
});

it("defaults 3D Studio to clean English and switches live between EN and VI", () => {
  const directory = resolve(process.cwd(), "../api/services/studio_viewer");
  const html = readFileSync(resolve(directory, "studio.html"), "utf8");
  expect(html).toContain('<html lang="en">');
  expect(html).toContain('<span class="tool-label">View</span>');
  expect(html).toContain("Realistic Bone");
  expect(html).toContain("Invisalign");
  expect(html).toContain("'ARUCO_STUDIO_LANG'");

  const { run } = studio();
  document.body.innerHTML = `<button class="tool-btn"><span class="tool-label">View</span></button><button id="btn-mode-boneIvory">Realistic Bone</button><button class="annotation-delete" aria-label="Delete note" title="Delete note"></button>`;
  expect(run("window.studioLang")).toBe("en");
  expect(document.querySelector(".tool-label")?.textContent).toBe("View");
  expect(document.querySelector("#btn-mode-boneIvory")?.textContent).toBe("Realistic Bone");

  run("window.setStudioLang('vi')");
  expect(run("window.studioLang")).toBe("vi");
  expect(document.documentElement.lang).toBe("vi");
  expect(document.querySelector(".tool-label")?.textContent).toBe("Góc nhìn");
  expect(document.querySelector("#btn-mode-boneIvory")?.textContent).toBe("Xương thực tế");
  expect(document.querySelector(".annotation-delete")?.getAttribute("aria-label")).toBe("Xóa ghi chú");

  run("window.setStudioLang('en')");
  expect(run("window.studioLang")).toBe("en");
  expect(document.documentElement.lang).toBe("en");
  expect(document.querySelector(".tool-label")?.textContent).toBe("View");
  expect(document.querySelector("#btn-mode-boneIvory")?.textContent).toBe("Realistic Bone");
  expect(document.querySelector(".annotation-delete")?.getAttribute("aria-label")).toBe("Delete note");
  document.body.innerHTML = "";
});
