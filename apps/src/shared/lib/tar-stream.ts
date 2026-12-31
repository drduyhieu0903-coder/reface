/**
 * Zero-copy POSIX ustar TAR bundler for browser File lists (e.g. a 500-slice CBCT DICOM folder).
 * Wraps the original File objects as BlobParts without reading pixel data into JS memory.
 */

const BLOCK_SIZE = 512;
const ZERO_BLOCK = new Uint8Array(BLOCK_SIZE);
const encoder = new TextEncoder();

function writeAscii(target: Uint8Array, offset: number, length: number, value: string): void {
  const bytes = encoder.encode(value);
  const count = Math.min(bytes.length, length);
  for (let i = 0; i < count; i++) {
    target[offset + i] = bytes[i];
  }
}

function writeOctal(target: Uint8Array, offset: number, length: number, value: number): void {
  const safe = Math.max(0, Math.floor(value));
  const oct = safe.toString(8).padStart(length - 1, "0");
  writeAscii(target, offset, length - 1, oct.slice(-(length - 1)));
  target[offset + length - 1] = 0;
}

function sanitizeEntryName(rawName: string, index: number): string {
  const base = rawName.replace(/\\/g, "/").split("/").pop() || `slice_${index}.dcm`;
  const ascii = base
    .replace(/[^A-Za-z0-9._-]/g, "_")
    .replace(/^\.+/, "")
    .slice(-76);
  const prefix = `slice_${String(index + 1).padStart(5, "0")}_`;
  return `${prefix}${ascii || "file.dcm"}`.slice(0, 99);
}

function createHeader(name: string, size: number, mtimeSec: number): Uint8Array {
  const header = new Uint8Array(BLOCK_SIZE);
  writeAscii(header, 0, 100, name);
  writeOctal(header, 100, 8, 0o644); // mode
  writeOctal(header, 108, 8, 0);     // uid
  writeOctal(header, 116, 8, 0);     // gid
  writeOctal(header, 124, 12, size); // size
  writeOctal(header, 136, 12, mtimeSec);
  // Checksum field filled with spaces during sum computation.
  header.fill(0x20, 148, 156);
  header[156] = 0x30; // '0' regular file
  writeAscii(header, 257, 6, "ustar");
  header[262] = 0;
  writeAscii(header, 263, 2, "00");

  let sum = 0;
  for (let i = 0; i < BLOCK_SIZE; i++) {
    sum += header[i];
  }
  const cksum = sum.toString(8).padStart(6, "0");
  writeAscii(header, 148, 6, cksum);
  header[154] = 0;
  header[155] = 0x20;
  return header;
}

export function buildTarBlob(files: readonly File[]): Blob {
  const parts: BlobPart[] = [];
  for (let i = 0; i < files.length; i++) {
    const file = files[i];
    const entryName = sanitizeEntryName(file.name, i);
    const mtimeSec = Math.floor((file.lastModified || Date.now()) / 1000);
    parts.push(createHeader(entryName, file.size, mtimeSec).buffer as ArrayBuffer);
    parts.push(file);
    const remainder = file.size % BLOCK_SIZE;
    if (remainder !== 0) {
      parts.push(ZERO_BLOCK.subarray(0, BLOCK_SIZE - remainder).buffer.slice(0, BLOCK_SIZE - remainder));
    }
  }
  // End-of-archive marker: two 512-byte zero blocks.
  parts.push(ZERO_BLOCK.buffer.slice(0, BLOCK_SIZE));
  parts.push(ZERO_BLOCK.buffer.slice(0, BLOCK_SIZE));
  return new Blob(parts, { type: "application/x-tar" });
}
