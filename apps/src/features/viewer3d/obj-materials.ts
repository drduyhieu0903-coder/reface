import * as THREE from "three";
import { OBJLoader } from "three/addons/loaders/OBJLoader.js";
import { MTLLoader } from "three/addons/loaders/MTLLoader.js";
import { filePath } from "@/shared/api/jobs";
import { request } from "@/shared/api/client";
import { type OutputFile } from "@/shared/api/types";
import { tx } from "@/shared/i18n/locale";

// All references are matched against the backend's enumerated result basenames.
// Never allow an MTL reference to cause a browser request to an external URL.
export function resourceBasename(value: string) {
  let decoded = value;
  try {
    decoded = decodeURIComponent(value);
  } catch {
    /* retain literal filename */
  }
  return decoded.replaceAll("\\", "/").split("/").pop()?.split(/[?#]/)[0] || "";
}
export function referencedImages(mtl: string, files: OutputFile[]) {
  const lines = mtl
    .split(/\r?\n/)
    .filter((line) => /^\s*(map_\w+|bump|disp|decal|norm)\s+/i.test(line));
  return files.filter(
    (file) =>
      /\.(png|jpe?g|webp|bmp)$/i.test(file.name) &&
      lines.some((line) => line.trim().endsWith(file.name)),
  );
}
const transparent =
  "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVQIHWP4z8DwHwAFgAI/ScLbtAAAAABJRU5ErkJggg==";
export async function protectedOBJ(
  text: string,
  jobId: string,
  files: OutputFile[],
  signal: AbortSignal,
  blobUrls: string[],
) {
  const loader = new OBJLoader();
  const references = [...text.matchAll(/^\s*mtllib\s+(.+)$/gm)].map((match) =>
    resourceBasename(match[1].trim()),
  );
  const materialFile = files.find((file) => references.includes(file.name));
  if (!materialFile)
    return {
      object: loader.parse(text),
      materialsApplied: false,
      note: references.length
        ? tx(
            "No matching MTL file found in results; displaying neutral geometry.",
            "Không có tệp MTL tương ứng trong kết quả; hiển thị hình học trung tính.",
          )
        : "",
    };
  try {
    const mtl = await (
      await request(filePath(jobId, materialFile.name), { signal })
    ).text();
    const urls = new Map<string, string>();
    await Promise.all(
      referencedImages(mtl, files).map(async (file) => {
        const blob = await (
          await request(filePath(jobId, file.name), { signal })
        ).blob();
        signal.throwIfAborted();
        const url = URL.createObjectURL(blob);
        blobUrls.push(url);
        urls.set(file.name, url);
      }),
    );
    signal.throwIfAborted();
    const manager = new THREE.LoadingManager();
    manager.setURLModifier(
      (url) => urls.get(resourceBasename(url)) || transparent,
    );
    const mtlLoader = new MTLLoader(manager);
    mtlLoader.setMaterialOptions({ side: THREE.DoubleSide });
    const creator = mtlLoader.parse(mtl, "");
    creator.preload();
    loader.setMaterials(creator);
    return {
      object: loader.parse(text),
      materialsApplied: true,
      note: tx(
        "Materials and textures loaded via authenticated API.",
        "Vật liệu và texture được tải qua API có xác thực.",
      ),
    };
  } catch (error) {
    signal.throwIfAborted();
    return {
      object: loader.parse(text),
      materialsApplied: false,
      note: tx(
        `Could not load materials/textures; displaying neutral geometry. ${error instanceof Error ? error.message : ""}`,
        `Không tải được vật liệu/texture; hiển thị hình học trung tính. ${error instanceof Error ? error.message : ""}`,
      ),
    };
  }
}
