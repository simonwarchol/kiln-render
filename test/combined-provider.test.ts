/** CombinedProvider: one volume's channel slots drawn from several providers. */
import { describe, expect, it, vi } from "vitest";
import { CombinedProvider } from "../src/data/combined-provider.js";
import type { VolumeMetadata } from "../src/data/data-provider.js";
import { mockProvider } from "./helpers/streaming-mocks.js";

function meta(name: string, channels: string[], z = 100): VolumeMetadata {
  return {
    name,
    dimensions: [512, 512, z],
    brickSize: 64,
    physicalBrickSize: 66,
    maxLod: 3,
    levels: [],
    bitDepth: 16,
    numChannels: channels.length,
    channelNames: channels,
  };
}

async function combined() {
  const a = mockProvider(meta("a.ims", ["DAPI", "CD3"]));
  const b = mockProvider(meta("b.ims", ["extra"]));
  const p = new CombinedProvider([a, b]);
  return { a, b, p, metadata: await p.initialize() };
}

describe("CombinedProvider", () => {
  it("lists every source's channels as slots, in order", async () => {
    const { metadata } = await combined();
    expect(metadata.numChannels).toBe(3);
    expect(metadata.channelNames).toEqual(["DAPI", "CD3", "extra"]);
    expect(metadata.dimensions).toEqual([512, 512, 100]);
  });

  it("loads a slot's bricks from its own source", async () => {
    const { a, b, p } = await combined();
    await p.loadBrick(1, 2, 3, 4, 2);
    expect(b.loadBrick).toHaveBeenCalledWith(
      1,
      2,
      3,
      4,
      0,
      undefined,
      undefined,
    );
    expect(a.loadBrick).not.toHaveBeenCalled();
    expect(await p.loadBrick(1, 2, 3, 4, 3)).toBeNull();
  });

  it("finds a brick empty only when every source with shown slots does", async () => {
    const { a, b, p } = await combined();
    vi.mocked(a.isBrickEmpty).mockResolvedValue(true);
    expect(await p.isBrickEmpty(0, 0, 0, 0, 1, [1])).toBe(true);
    expect(a.isBrickEmpty).toHaveBeenLastCalledWith(0, 0, 0, 0, 1, [1]);
    expect(b.isBrickEmpty).not.toHaveBeenCalled();
    expect(await p.isBrickEmpty(0, 0, 0, 0, 1, [1, 2])).toBe(false);
    expect(b.isBrickEmpty).toHaveBeenLastCalledWith(0, 0, 0, 0, 1, [0]);
  });

  it("reports a stale brick under its combined slot", async () => {
    const b = mockProvider(meta("b.ims", ["extra"]));
    let report: ((...args: number[]) => void) | null = null;
    b.setBrickStaleListener = (l) => {
      report = l as never;
    };
    const p = new CombinedProvider([
      mockProvider(meta("a.ims", ["DAPI", "CD3"])),
      b,
    ]);
    await p.initialize();
    const listener = vi.fn();
    p.setBrickStaleListener(listener);
    report!(0, 1, 2, 3, 0);
    expect(listener).toHaveBeenCalledWith(0, 1, 2, 3, 2);
  });

  it("refuses sources of different sizes", async () => {
    const p = new CombinedProvider([
      mockProvider(meta("a.ims", ["DAPI"])),
      mockProvider(meta("b.ims", ["extra"], 50)),
    ]);
    await expect(p.initialize()).rejects.toThrow(/same size/);
  });
});

describe("CombinedProvider memory", () => {
  it("splits one volume's memory budgets by the channels each source shows", async () => {
    const a = mockProvider(meta("a.ims", ["DAPI", "CD3", "CD8"]));
    const b = mockProvider(meta("b.ims", ["extra"]));
    const setA = vi.fn();
    a.setMemoryShare = setA;
    // b doesn't take a share (optional): fine.
    await new CombinedProvider([a, b]).initialize();
    expect(setA).toHaveBeenCalledWith(0.75);
  });
});
