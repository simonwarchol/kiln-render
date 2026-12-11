/**
 * CombinedProvider — one volume's channels from several data providers (a
 * channel saved in its own .ims, say): its channel slots are each provider's
 * slots in turn, at most MAX_CHANNELS in all. The sources must share a voxel
 * grid and bit depth; the first one's metadata describes the volume. Slots
 * can't be repointed (`setChannelSource`): open the sources again instead.
 * The sources split one volume's memory budgets by the channels each shows.
 */

import { MAX_CHANNELS } from "../core/config.js";
import type {
  BrickLoadResult,
  BrickStaleListener,
  DataProvider,
  NetworkStats,
  VolumeMetadata,
} from "./data-provider.js";

type TargetFormat = "r8unorm" | "r16unorm" | "r16float";

export class CombinedProvider implements DataProvider {
  /** Per channel slot: its provider, and the slot there. */
  private slots: Array<{ provider: DataProvider; slot: number }> = [];
  private metadata: VolumeMetadata | null = null;

  constructor(private readonly providers: readonly DataProvider[]) {
    if (providers.length === 0) {
      throw new Error("CombinedProvider needs at least one provider");
    }
  }

  async initialize(): Promise<VolumeMetadata> {
    if (this.metadata) return this.metadata;
    const metas = await Promise.all(this.providers.map((p) => p.initialize()));
    const first = metas[0]!;
    for (const m of metas) {
      if (
        m.bitDepth !== first.bitDepth ||
        m.dimensions.some((d, a) => d !== first.dimensions[a])
      ) {
        throw new Error(
          `${m.name} (${m.dimensions.join("×")}) can't be shown with ` +
            `${first.name} (${first.dimensions.join("×")}): combined volumes ` +
            "need the same size and bit depth",
        );
      }
    }
    this.slots = metas.flatMap((m, i) =>
      Array.from({ length: m.numChannels }, (_, slot) => ({
        provider: this.providers[i]!,
        slot,
      })),
    );
    if (this.slots.length > MAX_CHANNELS) {
      throw new Error(
        `${this.slots.length} channels: at most ${MAX_CHANNELS} show at once`,
      );
    }
    // One volume's caches and decode workers, not one per source.
    for (const [i, m] of metas.entries()) {
      this.providers[i]!.setMemoryShare?.(m.numChannels / this.slots.length);
    }
    const perSlot = <T>(get: (m: VolumeMetadata) => T[] | undefined, or: T) =>
      metas.flatMap((m) =>
        Array.from({ length: m.numChannels }, (_, i) => get(m)?.[i] ?? or),
      );
    this.metadata = {
      ...first,
      numChannels: this.slots.length,
      channelWindows: perSlot((m) => m.channelWindows, undefined),
      channelNames: perSlot((m) => m.channelNames, ""),
      channelColors: perSlot<[number, number, number]>(
        (m) => m.channelColors,
        [1, 1, 1],
      ),
    };
    return this.metadata;
  }

  getMetadata(): VolumeMetadata {
    if (!this.metadata) {
      throw new Error("Metadata not loaded. Call initialize() first.");
    }
    return this.metadata;
  }

  getBrickGrid(lod: number): [number, number, number] {
    return this.providers[0]!.getBrickGrid(lod);
  }

  /** Called by KilnViewer with the atlas format; each source converts into it. */
  async setTargetFormat(format: TargetFormat): Promise<void> {
    await Promise.all(
      this.providers.map((p) =>
        (
          p as { setTargetFormat?(f: TargetFormat): void | Promise<void> }
        ).setTargetFormat?.(format),
      ),
    );
  }

  async loadBrick(
    lod: number,
    bx: number,
    by: number,
    bz: number,
    channelIndex = 0,
    signal?: AbortSignal,
    priority?: number,
  ): Promise<BrickLoadResult | null> {
    const s = this.slots[channelIndex];
    if (!s) return null;
    return s.provider.loadBrick(lod, bx, by, bz, s.slot, signal, priority);
  }

  setBrickStaleListener(listener: BrickStaleListener | null): void {
    for (const p of this.providers) {
      p.setBrickStaleListener?.(
        listener &&
          ((lod, bx, by, bz, ch) => {
            const slot = this.slots.findIndex(
              (s) => s.provider === p && s.slot === ch,
            );
            if (slot >= 0) listener(lod, bx, by, bz, slot);
          }),
      );
    }
  }

  /** Empty when each source finds it empty in its share of `channels`. */
  async isBrickEmpty(
    lod: number,
    bx: number,
    by: number,
    bz: number,
    maxThreshold?: number,
    channels?: readonly number[],
  ): Promise<boolean> {
    const wanted = channels ?? this.slots.map((_, i) => i);
    if (wanted.length === 0) return false;
    const empty = await Promise.all(
      this.providers.map((p) => {
        const own = wanted.flatMap((i) => {
          const s = this.slots[i];
          return s?.provider === p ? [s.slot] : [];
        });
        return own.length === 0
          ? true
          : p.isBrickEmpty(lod, bx, by, bz, maxThreshold, own);
      }),
    );
    return empty.every(Boolean);
  }

  getNetworkStats(): NetworkStats {
    const total: NetworkStats = {
      totalBytesDownloaded: 0,
      recentBytesPerSecond: 0,
      requestCount: 0,
    };
    for (const p of this.providers) {
      const s = p.getNetworkStats();
      total.totalBytesDownloaded += s.totalBytesDownloaded;
      total.recentBytesPerSecond += s.recentBytesPerSecond;
      total.requestCount += s.requestCount;
    }
    return total;
  }

  dispose(): void {
    for (const p of this.providers) p.dispose();
    this.metadata = null;
  }
}
