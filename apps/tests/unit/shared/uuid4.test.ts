import { afterEach, expect, it, vi } from "vitest";
import { uuid4 } from "@/shared/lib/uuid4";

const V4 = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;
afterEach(() => vi.unstubAllGlobals());

it("uses the native UUID generator when available", () => {
  const id = "00112233-4455-4677-8899-aabbccddeeff";
  vi.spyOn(crypto, "randomUUID").mockReturnValue(id);
  expect(uuid4()).toBe(id);
});

it("generates 1000 unique canonical v4 UUIDs without randomUUID", () => {
  vi.stubGlobal("crypto", { getRandomValues: crypto.getRandomValues.bind(crypto) });
  const ids = Array.from({ length: 1000 }, () => uuid4());
  expect(ids.every(id => V4.test(id))).toBe(true);
  expect(new Set(ids).size).toBe(1000);
});
