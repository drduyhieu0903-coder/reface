import { describe, it, expect } from "vitest";
import { resourceBasename, referencedImages } from "@/features/viewer3d/obj-materials";
describe("protected OBJ resource resolution", () => {
  it.each([
    ["../../texture.png", "texture.png"],
    ["https://external.invalid/a/texture.png?key=x", "texture.png"],
    ["folder\\texture.png", "texture.png"],
    ["a%20b.png", "a b.png"],
  ])("reduces %s to an enumerated basename", (value, expected) =>
    expect(resourceBasename(value)).toBe(expected),
  );
  it("only selects named images from the backend result listing", () => {
    const files = [
      { name: "texture.png", size_bytes: 10, url: "ignored" },
      { name: "report.pdf", size_bytes: 10, url: "ignored" },
      { name: "unreferenced.png", size_bytes: 10, url: "ignored" },
    ];
    expect(
      referencedImages(
        "newmtl skin\nmap_Kd https://external.invalid/texture.png\nmap_bump missing.png",
        files,
      ).map((f) => f.name),
    ).toEqual(["texture.png"]);
  });
});
