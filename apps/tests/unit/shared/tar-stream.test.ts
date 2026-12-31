import { describe, expect, it } from "vitest";
import { buildTarBlob } from "@/shared/lib/tar-stream";

function readNullTerminated(bytes: Uint8Array, start: number, len: number): string {
  const slice = bytes.subarray(start, start + len);
  const end = slice.indexOf(0);
  return new TextDecoder().decode(end >= 0 ? slice.subarray(0, end) : slice);
}

function readBlobBytes(blob: Blob): Promise<Uint8Array> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(new Uint8Array(reader.result as ArrayBuffer));
    reader.onerror = () => reject(reader.error);
    reader.readAsArrayBuffer(blob);
  });
}

describe("buildTarBlob", () => {
  it("packs multiple files into valid 512-byte POSIX ustar blocks", async () => {
    const f1 = new File([new Uint8Array([1, 2, 3, 4, 5])], "slice-A.dcm", { lastModified: 1700000000000 });
    const f2 = new File([new Uint8Array(512).fill(7)], "nested/dir/slice-B.dcm", { lastModified: 1700000000000 });
    const blob = buildTarBlob([f1, f2]);
    expect(blob.type).toBe("application/x-tar");
    expect(blob.size % 512).toBe(0);
    // f1: 512 hdr + 512 padded data; f2: 512 hdr + 512 exact data; trailer: 1024 zero bytes
    expect(blob.size).toBe(512 + 512 + 512 + 512 + 1024);

    const buf = await readBlobBytes(blob);
    expect(readNullTerminated(buf, 0, 100)).toBe("slice_00001_slice-A.dcm");
    expect(readNullTerminated(buf, 257, 6)).toBe("ustar");
    expect(parseInt(readNullTerminated(buf, 124, 12).trim(), 8)).toBe(5);
    expect(Array.from(buf.subarray(512, 517))).toEqual([1, 2, 3, 4, 5]);

    const h2 = 1024;
    expect(readNullTerminated(buf, h2, 100)).toBe("slice_00002_slice-B.dcm");
    expect(parseInt(readNullTerminated(buf, h2 + 124, 12).trim(), 8)).toBe(512);
    expect(buf[h2 + 512]).toBe(7);

    // Check trailing EOF zero blocks
    expect(buf.subarray(buf.length - 1024).every((b) => b === 0)).toBe(true);
  });
});
