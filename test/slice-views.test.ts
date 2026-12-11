/**
 * Slice panels (orthogonal 2D views): the panel geometry, and the bricks the
 * REAL StreamingManager streams for a panel's plane (computeDesiredSet with
 * slice views set). A stub camera far from the volume keeps the 3D view at the
 * coarsest level, so finer bricks can only come from the slice planes.
 */
import { beforeEach, describe, expect, it, vi } from "vitest";
import { mat4 } from "wgpu-matrix";
import { DatasetConfig } from "../src/core/config.js";
import {
  fitSliceZoom,
  normalizedToWorld,
  panelPointToNormalized,
  sliceStreamView,
  snapToVoxel,
  stepVoxels,
  type Vec3,
  wheelStepVoxels,
} from "../src/core/slice-geometry.js";
import type { VolumeMetadata } from "../src/data/data-provider.js";
import { StreamingManager } from "../src/streaming/streaming-manager.js";
import { mockProvider, mockResources } from "./helpers/streaming-mocks.js";

describe("slice panel geometry", () => {
  it("maps panel pixels to the plane through the cursor", () => {
    const size = [1, 0.5, 0.25];
    // 100 px right at 100 px/unit = 1 world unit = all of x
    const p = panelPointToNormalized("xz", [0.5, 0.3, 0.5], 50, -25, 100, size);
    expect(p[0]).toBeCloseTo(1);
    expect(p[1]).toBeCloseTo(0.3); // normal: unchanged
    expect(p[2]).toBeCloseTo(0.5 - 0.25 / 0.25);
  });

  it("fits the volume's extent in the panel's plane", () => {
    const size = [1, 0.5, 0.25];
    expect(fitSliceZoom("xy", size, 400, 400, 1)).toBeCloseTo(400);
    expect(fitSliceZoom("yz", size, 100, 400, 1)).toBeCloseTo(400); // z: 0.25 in 100px
    expect(fitSliceZoom("yz", size, 400, 100, 1)).toBeCloseTo(200); // y: 0.5 in 100px
  });

  it("steps whole voxels and lands on voxel centres inside the volume", () => {
    expect(stepVoxels(0.5, 10, 1)).toBeCloseTo(0.65);
    expect(stepVoxels(0.51, 10, -2)).toBeCloseTo(0.35);
    expect(stepVoxels(0.95, 10, 5)).toBeCloseTo(0.95);
    expect(stepVoxels(0.05, 10, -5)).toBeCloseTo(0.05);
    expect(snapToVoxel(1, 10)).toBeCloseTo(0.95);
  });

  it("steps a few screen pixels per wheel step, at least one voxel", () => {
    // z: 0.25 world units over 1000 voxels.
    const size: Vec3 = [1, 1, 0.25];
    const dims: Vec3 = [4000, 4000, 1000];
    // Zoomed out, 100 px per unit: a z voxel is 0.025 px, so 2 px = 80 voxels.
    expect(wheelStepVoxels(2, 100, size, dims, 2)).toBe(80);
    // Zoomed in, 40 000 px per unit: a z voxel is 10 px, so one voxel.
    expect(wheelStepVoxels(2, 40_000, size, dims, 2)).toBe(1);
    expect(wheelStepVoxels(0, 100, size, dims, 2)).toBe(80);
  });

  it("streams the plane over the visible rectangle", () => {
    const size: Vec3 = [1, 1, 0.5];
    const dims: Vec3 = [100, 100, 100];
    const v = sliceStreamView(
      "xy",
      [0.5, 0.5, 0.751],
      200,
      100,
      50,
      size,
      dims,
    );
    expect(v.axis).toBe(2);
    // Through the centre of the cursor's voxel (z 75 of 100), as drawn.
    expect(v.depth).toBeCloseTo(normalizedToWorld([0.5, 0.5, 0.755], size)[2]);
    expect(v.min[0]).toBeCloseTo(-0.25);
    expect(v.max[0]).toBeCloseTo(0.25);
    expect(v.min[1]).toBeCloseTo(-0.125);
    expect(v.max[1]).toBeCloseTo(0.125);
    expect(v.pixelsPerUnit).toBe(200);
  });
});

// 512³ volume, 4 levels (brick grids 8 → 4 → 2 → 1), as in sse.test.ts.
function makeMetadata(): VolumeMetadata {
  const level = (lod: number) => {
    const d = 512 >> lod;
    const g = 8 >> lod;
    return {
      lod,
      dimensions: [d, d, d] as [number, number, number],
      brickGrid: [g, g, g] as [number, number, number],
      brickCount: g * g * g,
    };
  };
  return {
    name: "slices",
    dimensions: [512, 512, 512],
    brickSize: 64,
    physicalBrickSize: 66,
    maxLod: 3,
    bitDepth: 8,
    numChannels: 1,
    levels: [0, 1, 2, 3].map(level),
  };
}

// Far away: the 3D view wants only the root brick.
function farCamera() {
  const pos: [number, number, number] = [0, 0, 8];
  const view = mat4.lookAt(pos, [0, 0, 0], [0, 1, 0]);
  return {
    position: new Float32Array(pos),
    version: 1,
    isInteracting: () => false,
    getViewMatrix: () => view,
    getProjectionMatrix: (aspect: number) =>
      mat4.perspective(Math.PI / 4, aspect, 0.01, 100),
  };
}

const canvas = { width: 800, height: 600 } as unknown as HTMLCanvasElement;

/** `evictable`: update() may dispatch loads (the mocks serve them). */
async function freshSM(evictable = false): Promise<StreamingManager> {
  const sm = new StreamingManager(
    mockResources(1, { evictable }) as never,
    mockProvider(makeMetadata()),
    makeMetadata(),
    new DatasetConfig([512, 512, 512], [1, 1, 1]) as never,
    vi.fn(),
  );
  await vi.waitFor(() => expect(sm.baseLodLoaded).toBe(true));
  const priv = sm as unknown as {
    loadedBricks: Map<string, unknown>;
    emptyBricks: Set<string>;
    pinnedBricks: Set<string>;
  };
  priv.loadedBricks.clear();
  priv.emptyBricks.clear();
  priv.pinnedBricks.clear();
  return sm;
}

type Brick = { lod: number; bx: number; by: number; bz: number };

/** The desired bricks, without the temporary coarse fallbacks. */
function desired(sm: StreamingManager): Brick[] {
  const { desiredKeys, coarseFallbackKeys } = sm as unknown as {
    desiredKeys: Set<string>;
    coarseFallbackKeys: Set<string>;
  };
  return [...desiredKeys]
    .filter((k) => !coarseFallbackKeys.has(k))
    .map((k) => {
      const [, lod, bz, by, bx] = /^lod(\d+):(\d+)\/(\d+)\/(\d+)$/
        .exec(k)!
        .map(Number);
      return { lod: lod!, bx: bx!, by: by!, bz: bz! };
    });
}

/** World z of the centre of voxel `i` (of 512) along an axis of size 1. */
const voxelWorld = (i: number) => (i + 0.5) / 512 - 0.5;

beforeEach(() => {
  vi.clearAllMocks();
});

describe("streaming for slice panels", () => {
  it("without panels, a far camera stays at the coarsest level", async () => {
    const sm = await freshSM();
    sm.forceUpdate(farCamera() as never, canvas);
    expect(desired(sm).every((b) => b.lod === 3)).toBe(true);
  });

  it("streams full-resolution bricks along the plane, and only there", async () => {
    const sm = await freshSM();
    // XY panel at z voxel 100 (brick 1), 1 CSS px per voxel, whole plane.
    sm.setSliceViews([
      {
        axis: 2,
        depth: voxelWorld(100),
        min: [-0.5, -0.5, 0],
        max: [0.5, 0.5, 0],
        pixelsPerUnit: 512,
      },
    ]);
    sm.forceUpdate(farCamera() as never, canvas);
    const fine = desired(sm).filter((b) => b.lod === 0);
    expect(fine).toHaveLength(64); // 8 × 8 bricks of the z = 1 layer
    expect(fine.every((b) => b.bz === 1)).toBe(true);
  });

  it("streams only the visible part of a zoomed-in plane", async () => {
    const sm = await freshSM();
    // XZ panel at y voxel 300 (brick 4), showing x 0–0.1, z −0.1–0.1 of the volume.
    sm.setSliceViews([
      {
        axis: 1,
        depth: voxelWorld(300),
        min: [-0.5, 0, -0.1],
        max: [-0.4, 0, 0.1],
        pixelsPerUnit: 4000,
      },
    ]);
    sm.forceUpdate(farCamera() as never, canvas);
    const fine = desired(sm).filter((b) => b.lod === 0);
    expect(fine.length).toBeGreaterThan(0);
    for (const b of fine) {
      expect(b.by).toBe(4);
      expect(b.bx).toBe(0); // x −0.5…−0.4 lies in the first brick
      expect(b.bz).toBeGreaterThanOrEqual(3);
      expect(b.bz).toBeLessThanOrEqual(4);
    }
  });

  it("streams one layer for a cursor on a brick boundary", async () => {
    const sm = await freshSM();
    // z = 0.5 is the boundary of bricks 3 and 4; the panel shows voxel 256's.
    const one: Vec3 = [1, 1, 1];
    sm.setSliceViews([
      sliceStreamView(
        "xy",
        [0.5, 0.5, 0.5],
        512,
        512,
        512,
        one,
        [512, 512, 512],
      ),
    ]);
    sm.forceUpdate(farCamera() as never, canvas);
    const fine = desired(sm).filter((b) => b.lod === 0);
    expect(fine).toHaveLength(64);
    expect(fine.every((b) => b.bz === 4)).toBe(true);
  });

  it("keeps a finer level while the plane's children are loading", async () => {
    const sm = await freshSM();
    // 320 px per unit: a level-1 voxel is 1.25 px, between 0.7 × and 1 × the
    // allowed error, so level 1 splits only if its children are resident.
    sm.setSliceViews([
      {
        axis: 2,
        depth: voxelWorld(100),
        min: [-0.5, -0.5, 0],
        max: [0.5, 0.5, 0],
        pixelsPerUnit: 320,
      },
    ]);
    // The plane's level-0 bricks (z brick 1) are in flight; their level-1
    // parents' other children (z brick 0) are not.
    const { inFlightRequests } = sm as unknown as {
      inFlightRequests: Map<string, AbortController>;
    };
    for (let by = 0; by < 8; by++)
      for (let bx = 0; bx < 8; bx++)
        inFlightRequests.set(`lod0:1/${by}/${bx}`, new AbortController());
    sm.forceUpdate(farCamera() as never, canvas);
    const lods = desired(sm).map((b) => b.lod);
    expect(lods.filter((l) => l === 0)).toHaveLength(64);
    expect(lods).not.toContain(1);
  });

  it("picks the level from the panel's zoom", async () => {
    const sm = await freshSM();
    // 128 px for the whole plane: 4 voxels per pixel → level 2 (4×) is enough.
    sm.setSliceViews([
      {
        axis: 2,
        depth: voxelWorld(256),
        min: [-0.5, -0.5, 0],
        max: [0.5, 0.5, 0],
        pixelsPerUnit: 128,
      },
    ]);
    sm.forceUpdate(farCamera() as never, canvas);
    const lods = desired(sm).map((b) => b.lod);
    expect(Math.min(...lods)).toBe(2);
  });

  it("loads the panels' planes before the rest of the volume", async () => {
    const sm = await freshSM();
    // XY panel at z voxel 100 (brick 1), as above…
    sm.setSliceViews([
      {
        axis: 2,
        depth: voxelWorld(100),
        min: [-0.5, -0.5, 0],
        max: [0.5, 0.5, 0],
        pixelsPerUnit: 512,
      },
    ]);
    // …with the 3D camera inside the volume, nearer its own bricks than
    // the plane's far corners are to the panel's centre.
    const pos: [number, number, number] = [0, 0, 0.3];
    const view = mat4.lookAt(pos, [0, 0, -1], [0, 1, 0]);
    sm.forceUpdate(
      {
        ...farCamera(),
        position: new Float32Array(pos),
        getViewMatrix: () => view,
      } as never,
      canvas,
    );
    const { loadQueue, coarseFallbackKeys } = sm as unknown as {
      loadQueue: (Brick & { key: string })[];
      coarseFallbackKeys: Set<string>;
    };
    const queue = loadQueue.filter((b) => !coarseFallbackKeys.has(b.key));
    const onPlane = (b: Brick) => b.lod === 0 && b.bz === 1;
    const lastPlane = queue.findLastIndex(onPlane);
    const firstOther = queue.findIndex((b) => !onPlane(b));
    expect(queue.filter(onPlane)).toHaveLength(64);
    expect(firstOther).toBeGreaterThan(-1); // the 3D view wants bricks too
    expect(lastPlane).toBeLessThan(firstOther);
  });

  it("follows a moved panel within a few frames", async () => {
    const sm = await freshSM(true);
    const camera = farCamera();
    sm.forceUpdate(camera as never, canvas);
    const walk = vi.spyOn(
      sm as unknown as { computeDesiredSet(): void },
      "computeDesiredSet",
    );
    sm.setSliceViews([
      {
        axis: 0,
        depth: voxelWorld(10),
        min: [0, -0.5, -0.5],
        max: [0, 0.5, 0.5],
        pixelsPerUnit: 512,
      },
    ]);
    for (let i = 0; i < 4; i++) sm.update(camera as never, canvas);
    expect(walk).toHaveBeenCalled();
    expect(desired(sm).some((b) => b.lod === 0 && b.bx === 0)).toBe(true);
  });
});
