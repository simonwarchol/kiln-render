import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { ImarisDataProvider } from "../src/data/imaris-provider.js";

// test/fixtures/hdf5/generate.py (pyramid.ims): levels of 40×36×24,
// 20×18×12 and 10×9×6 voxels in 16×16×8 chunks, two uint16 channels.
const FIXTURE = join(__dirname, "fixtures", "hdf5", "pyramid.ims");
const value = (x: number, y: number, z: number, c: number, level: number) =>
  1 + x + 40 * y + 1500 * z + 10000 * c + 3000 * level;
/** Channel 1's first level-0 chunk was never written. */
const unwritten = (x: number, y: number, z: number, c: number, level: number) =>
  c === 1 && level === 0 && x < 16 && y < 16 && z < 8;

async function open() {
  const file = new File([readFileSync(FIXTURE)], "pyramid.ims");
  const provider = new ImarisDataProvider(file, { workers: 1 });
  await provider.initialize();
  return provider;
}

function expectVoxels(
  s: Awaited<ReturnType<ImarisDataProvider["channelSample"]>>,
  c: number,
) {
  const [w, h, d] = s.dims;
  let bad = 0;
  for (let z = 0; z < d; z++)
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const [X, Y, Z] = [x + s.origin[0], y + s.origin[1], z + s.origin[2]];
        const want = unwritten(X, Y, Z, c, s.level)
          ? 0
          : value(X, Y, Z, c, s.level);
        if (s.data[(z * h + y) * w + x] !== want) bad++;
      }
  expect(bad).toBe(0);
}

describe("ImarisDataProvider.channelSample", () => {
  it("reads the coarsest level with enough voxels", async () => {
    const p = await open();
    try {
      const s = await p.channelSample(0, { minVoxels: 1000 });
      expect(s.level).toBe(1);
      expect(s.dims).toEqual([20, 18, 12]);
      expect(s.origin).toEqual([0, 0, 0]);
      expect(s.dtype).toBe("uint16");
      expect(s.data).toBeInstanceOf(Uint16Array);
      expectVoxels(s, 0);
    } finally {
      p.dispose();
    }
  });

  it("falls back to full resolution, with unwritten chunks as zeros", async () => {
    const p = await open();
    try {
      const s = await p.channelSample(1);
      expect(s.level).toBe(0);
      expect(s.dims).toEqual([40, 36, 24]);
      expectVoxels(s, 1);
      expect(s.data[0]).toBe(0);
    } finally {
      p.dispose();
    }
  });

  it("reads a large level's central box only", async () => {
    const p = await open();
    try {
      const s = await p.channelSample(1, { maxVoxels: 3000 });
      expect(s.level).toBe(0);
      const n = s.dims[0] * s.dims[1] * s.dims[2];
      expect(n).toBeLessThanOrEqual(3000);
      expect(n).toBeGreaterThan(1500);
      expect(s.data.length).toBe(n);
      // Centred, and crossing chunk edges (and the unwritten chunk).
      [40, 36, 24].forEach((d, a) => {
        expect(s.origin[a]).toBe(Math.floor((d - s.dims[a]!) / 2));
      });
      expect(s.origin[0]).toBeLessThan(16);
      expectVoxels(s, 1);
    } finally {
      p.dispose();
    }
  });
});
