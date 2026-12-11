/**
 * A dataset's v1 chunk B-tree, searched by region: only the nodes whose key
 * range can hold a chunk of the region are read. A large volume's full index
 * is thousands of scattered node reads (a 6528×5248×1568 Imaris level in
 * 32×128×128 chunks: ~2,000 per channel), while a brick's chunks sit under a
 * handful of leaves.
 *
 * Keys order chunks by offset, slowest axis first (lexicographically), so
 * each child of a node holds one run of that order, between its key and the
 * next.
 */

import { type BTree1Node, btree1Node } from "./btree.js";
import type { Hdf5Context } from "./context.js";
import type { Hdf5ChunkRef } from "./reader.js";

/**
 * Whether some point of the box [lo, hi] (inclusive per axis) lies in [a, b]
 * in lexicographic order (axis 0 slowest).
 */
export function boxMeetsRange(
  lo: readonly number[],
  hi: readonly number[],
  a: readonly number[],
  b: readonly number[],
): boolean {
  const n = lo.length;
  // The smallest box point ≥ a: as long a prefix of `a` as the box allows,
  // then the next value past a's on that axis, then the box's minimum.
  let k = 0;
  while (k < n && a[k]! >= lo[k]! && a[k]! <= hi[k]!) k++;
  if (k === n) return true; // a itself is in the box
  for (let j = k; j >= 0; j--) {
    const v = Math.max(lo[j]!, a[j]! + 1);
    if (v > hi[j]!) continue;
    // p = a[0..j) , v , lo[j+1..]: is p ≤ b?
    for (let d = 0; d < n; d++) {
      const p = d < j ? a[d]! : d === j ? v : lo[d]!;
      if (p !== b[d]!) return p < b[d]!;
    }
    return true;
  }
  return false;
}

export class ChunkTree {
  /** Inner nodes, kept: few, and every search passes through them. */
  private readonly inner = new Map<number, Promise<BTree1Node>>();
  /** Leaves being read (shared by searches that need them meanwhile). */
  private readonly reading = new Map<number, Promise<BTree1Node>>();
  private readonly keySize: number;

  /**
   * `ndims`: the layout's dimensionality (the dataset rank plus the trailing
   * element-size axis); `chunkShape`: chunk dims in elements, dataset order.
   */
  constructor(
    private readonly ctx: Hdf5Context,
    private readonly root: number,
    ndims: number,
    private readonly chunkShape: readonly number[],
    private readonly kHint = 32,
  ) {
    this.keySize = 8 + 8 * ndims;
  }

  /**
   * Read the leaves holding the chunks of a region and pass each leaf's
   * chunks (all of them, some outside the region) to `visit`. `lo`/`hi`:
   * the region's first and last chunk, as chunk grid coordinates in dataset
   * order (inclusive). Leaves for which `skip(address)` is true aren't read.
   */
  async search(
    lo: readonly number[],
    hi: readonly number[],
    visit: (leaf: number, chunks: Hdf5ChunkRef[]) => void,
    skip?: (leaf: number) => boolean,
  ): Promise<void> {
    const walk = async (addr: number, leaf: boolean): Promise<void> => {
      const node = await this.node(addr, leaf);
      if (node.level === 0) {
        visit(addr, this.refs(node));
        return;
      }
      const children: Array<Promise<void>> = [];
      this.eachChild(node, (child, a, b) => {
        if (!boxMeetsRange(lo, hi, a, b)) return;
        if (node.level === 1 && skip?.(child)) return;
        children.push(walk(child, node.level === 1));
      });
      await Promise.all(children);
    };
    await walk(this.root, false);
  }

  /**
   * Read the inner nodes (all but the leaves), one at a time, so later
   * searches read only leaves. Stops early when `stop()` turns true (and
   * resumes where it was on the next call, inner nodes being kept).
   */
  async readInner(stop: () => boolean): Promise<void> {
    const walk = async (addr: number): Promise<boolean> => {
      if (stop()) return false;
      const node = await this.node(addr, false);
      if (node.level <= 1) return true;
      for (const e of node.entries) {
        if (!(await walk(e.child))) return false;
      }
      return true;
    };
    await walk(this.root);
  }

  private node(addr: number, leaf: boolean): Promise<BTree1Node> {
    const kept = this.inner.get(addr) ?? this.reading.get(addr);
    if (kept) return kept;
    const p = btree1Node(this.ctx, addr, this.keySize, this.kHint);
    if (leaf) {
      this.reading.set(addr, p);
      void p.then(
        () => this.reading.delete(addr),
        () => this.reading.delete(addr),
      );
    } else {
      this.inner.set(addr, p);
      p.catch(() => this.inner.delete(addr));
    }
    return p;
  }

  /** Each child with the chunk-grid bounds of its keys. */
  private eachChild(
    node: BTree1Node,
    fn: (child: number, lo: number[], hi: number[]) => void,
  ): void {
    const keys = node.entries.map((e) => this.gridKey(e.key));
    keys.push(this.gridKey(node.lastKey));
    for (let i = 0; i < node.entries.length; i++) {
      fn(node.entries[i]!.child, keys[i]!, keys[i + 1]!);
    }
  }

  /** A key's chunk offset as chunk grid coordinates (dataset order). */
  private gridKey(key: Uint8Array): number[] {
    const k = this.ctx.wrap(key);
    k.skip(8); // size, filter mask
    return this.chunkShape.map((c) => Math.floor(k.u64() / c));
  }

  private refs(node: BTree1Node): Hdf5ChunkRef[] {
    const rank = this.chunkShape.length;
    return node.entries.map((e) => {
      const k = this.ctx.wrap(e.key);
      const size = k.u32();
      const filterMask = k.u32();
      const offset: number[] = [];
      for (let i = 0; i < rank; i++) offset.push(k.u64());
      return { offset, address: this.ctx.base + e.child, size, filterMask };
    });
  }
}
