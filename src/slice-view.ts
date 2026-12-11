/**
 * SliceView — a 2D cross-section panel (XY, XZ or YZ) of a KilnViewer's
 * volume, drawn into its own canvas with the viewer's GPU device, brick atlas
 * and streaming: Neuroglancer-style orthogonal views beside the 3D view, at no
 * extra VRAM for the volume. Create one with `viewer.addSliceView()`.
 *
 * A viewer's panels share one cursor (`viewer.slicePosition`, also where the
 * 3D slice planes sit) and one zoom (`viewer.sliceZoom`). Each panel is
 * centred on the cursor, with crosshair lines marking the other two planes in
 * their axis colours (x red, y green, z blue; see SLICE_AXIS_COLORS).
 *
 * Controls: drag to pan (moves the cursor in the panel's plane); wheel to step
 * through slices (each step moves the cursor about WHEEL_STEP_PX on screen,
 * and at least one voxel); pinch to zoom; double-click to move the cursor to
 * a point. No keyboard shortcuts.
 */

import type { DatasetConfig } from "./core/config.js";
import type { Renderer } from "./core/renderer.js";
import {
  panelPointToNormalized,
  SLICE_AXIS_COLORS,
  SLICE_PLANE_AXES,
  type SlicePlane,
  type SliceStreamView,
  sliceStreamView,
  snapToVoxel,
  stepVoxels,
  type Vec3,
  wheelStepVoxels,
} from "./core/slice-geometry.js";
import type { TransferFunction } from "./core/transfer-function.js";
import { buildSliceViewShader } from "./shaders/index.js";
import { SLICE_VIEW_UNIFORMS } from "./shaders/uniform-layout.js";

/** GPU state shared by a viewer's slice panels. @internal */
export interface SliceViewPipeline {
  pipeline: GPURenderPipeline;
  /** Linear, clamped: for the atlas and the transfer function. */
  sampler: GPUSampler;
}

/** @internal */
export function createSliceViewPipeline(
  device: GPUDevice,
  format: GPUTextureFormat,
  atlasSize: number,
): SliceViewPipeline {
  const module = device.createShaderModule({
    label: "slice view",
    code: buildSliceViewShader(atlasSize),
  });
  return {
    pipeline: device.createRenderPipeline({
      label: "slice view",
      layout: "auto",
      vertex: { module, entryPoint: "vs" },
      fragment: { module, entryPoint: "fs", targets: [{ format }] },
      primitive: { topology: "triangle-list" },
    }),
    sampler: device.createSampler({ magFilter: "linear", minFilter: "linear" }),
  };
}

/** What a slice panel needs from its viewer. @internal */
export interface SliceViewHost {
  readonly device: GPUDevice;
  readonly canvasFormat: GPUTextureFormat;
  readonly renderer: Renderer;
  readonly config: DatasetConfig;
  readonly transferFunction: TransferFunction;
  readonly pipeline: SliceViewPipeline;
  /** Canvas pixels per CSS pixel. */
  readonly pixelRatio: number;
  /** The shared cursor, 0–1 per axis. */
  readonly slicePosition: Vec3;
  /** Effective zoom: CSS pixels per world unit. */
  readonly zoom: number;
  /** Move the cursor from a panel (user input). */
  moveCursor(position: Vec3): void;
  /** Zoom all panels by `factor` (user input). */
  zoomBy(factor: number): void;
  /** A panel's size changed (the fitted zoom may follow). */
  layoutChanged(): void;
  detach(view: SliceView): void;
}

/** The live panel on each canvas: a new one disposes it. */
const canvasPanel = new WeakMap<HTMLCanvasElement, SliceView>();

/** Wheel delta (pixels) of one slice step on a trackpad. */
const TRACKPAD_STEP_PX = 25;
/** Wheel delta (pixels) of a mouse notch: one step each. */
const MOUSE_NOTCH_PX = 100;
/** A delta at least this large is a mouse wheel, not a trackpad. */
const MOUSE_MIN_PX = 50;
/** On-screen distance (CSS px) one slice step moves the cursor. */
const WHEEL_STEP_PX = 2;
/** Zoom per wheel notch when ctrl is reported (a mouse with ctrl held). */
const NOTCH_ZOOM = 1.25;

export class SliceView {
  readonly plane: SlicePlane;
  readonly canvas: HTMLCanvasElement;

  private readonly host: SliceViewHost;
  private readonly context: GPUCanvasContext;
  private readonly uniformBuffer: GPUBuffer;
  private readonly bindGroup: GPUBindGroup;
  private readonly scratch = new Float32Array(SLICE_VIEW_UNIFORMS.size / 4);
  private readonly scratchView = new DataView(this.scratch.buffer);
  private readonly listeners = new AbortController();
  private readonly resizeObserver: ResizeObserver;
  private dirty = true;
  private disposed = false;
  private cssWidth = 0;
  private cssHeight = 0;

  private readonly pointers = new Map<number, { x: number; y: number }>();
  private pinch: { dist: number; cx: number; cy: number } | null = null;
  private wheelAccum = 0;

  /** @internal Use `KilnViewer.addSliceView`. */
  constructor(
    host: SliceViewHost,
    canvas: HTMLCanvasElement,
    plane: SlicePlane,
  ) {
    if (!(plane in SLICE_PLANE_AXES)) {
      throw new Error(`Unknown slice plane "${plane}" (xy, xz or yz)`);
    }
    this.host = host;
    this.canvas = canvas;
    this.plane = plane;

    const context = canvas.getContext("webgpu");
    if (!context) throw new Error("Failed to get WebGPU canvas context");
    this.context = context;
    canvasPanel.get(canvas)?.dispose();
    canvasPanel.set(canvas, this);
    context.configure({ device: host.device, format: host.canvasFormat });

    const { device, renderer, transferFunction, pipeline } = host;
    const resources = renderer.resources;
    this.uniformBuffer = device.createBuffer({
      label: `slice view ${plane}`,
      size: SLICE_VIEW_UNIFORMS.size,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.bindGroup = device.createBindGroup({
      layout: pipeline.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: pipeline.sampler },
        { binding: 2, resource: resources.atlasView(0) },
        { binding: 3, resource: pipeline.sampler },
        { binding: 4, resource: transferFunction.texture.createView() },
        { binding: 6, resource: resources.indirection.texture.createView() },
        { binding: 8, resource: resources.atlasView(1) },
        { binding: 9, resource: resources.atlasView(2) },
        { binding: 10, resource: resources.atlasView(3) },
        { binding: 11, resource: resources.atlasView(4) },
        { binding: 12, resource: resources.atlasView(5) },
      ],
    });

    // Pointer events cover mouse, pen and touch; the browser mustn't pan or
    // zoom the page under a touch drag.
    canvas.style.touchAction = "none";
    const signal = this.listeners.signal;
    canvas.addEventListener("pointerdown", (e) => this.onPointerDown(e), {
      signal,
    });
    canvas.addEventListener("pointermove", (e) => this.onPointerMove(e), {
      signal,
    });
    const end = (e: PointerEvent) => this.onPointerUp(e);
    canvas.addEventListener("pointerup", end, { signal });
    canvas.addEventListener("pointercancel", end, { signal });
    canvas.addEventListener("wheel", (e) => this.onWheel(e), {
      signal,
      passive: false,
    });
    canvas.addEventListener("dblclick", (e) => this.onDoubleClick(e), {
      signal,
    });

    // Uniforms fixed for the panel: its axes and crosshair colours.
    const [h, v] = SLICE_PLANE_AXES[plane];
    const o = SLICE_VIEW_UNIFORMS.offsets;
    const d = this.scratch;
    d[o.axisRight / 4 + h] = 1;
    d[o.axisDown / 4 + v] = 1;
    d.set(SLICE_AXIS_COLORS[h]!, o.crosshairRight / 4);
    d[o.crosshairRight / 4 + 3] = 0.85;
    d.set(SLICE_AXIS_COLORS[v]!, o.crosshairDown / 4);
    d[o.crosshairDown / 4 + 3] = 0.85;
    d.set(host.config.normalizedSize, o.normalizedSize / 4);
    d.set(host.config.dimensions, o.datasetSize / 4);
    d[o.outside / 4 + 3] = 1;

    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(canvas);
    this.resize();
  }

  /**
   * The point (0–1 per axis) under a client position, or null outside the
   * volume — e.g. to show the voxel under the pointer.
   */
  pointAt(clientX: number, clientY: number): Vec3 | null {
    const rect = this.canvas.getBoundingClientRect();
    const p = panelPointToNormalized(
      this.plane,
      this.host.slicePosition,
      clientX - (rect.left + rect.width / 2),
      clientY - (rect.top + rect.height / 2),
      this.host.zoom,
      this.host.config.normalizedSize,
    );
    return p.every((v) => v >= 0 && v <= 1) ? p : null;
  }

  /** Stop drawing, release the canvas and detach from the viewer. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.listeners.abort();
    this.resizeObserver.disconnect();
    this.uniformBuffer.destroy();
    canvasPanel.delete(this.canvas);
    this.context.unconfigure();
    this.host.detach(this);
  }

  // ── Viewer side (internal) ────────────────────────────────────────────────

  /** @internal CSS size of the panel. */
  get cssSize(): [number, number] {
    return [this.cssWidth, this.cssHeight];
  }

  /** @internal */
  get needsRender(): boolean {
    return this.dirty && !this.disposed;
  }

  /** @internal */
  markDirty(): void {
    this.dirty = true;
  }

  /** @internal The bricks this panel shows, for streaming (null when hidden). */
  streamView(): SliceStreamView | null {
    if (this.disposed || this.cssWidth < 1 || this.cssHeight < 1) return null;
    return sliceStreamView(
      this.plane,
      this.host.slicePosition,
      this.host.zoom,
      this.cssWidth,
      this.cssHeight,
      this.host.config.normalizedSize,
      this.host.config.dimensions,
    );
  }

  /** @internal Size the canvas to its CSS box at the viewer's pixel ratio. */
  resize(): void {
    if (this.disposed) return;
    const maxDim = this.host.device.limits.maxTextureDimension2D;
    const r = this.host.pixelRatio;
    this.cssWidth = this.canvas.clientWidth;
    this.cssHeight = this.canvas.clientHeight;
    const width = Math.max(1, Math.min(Math.round(this.cssWidth * r), maxDim));
    const height = Math.max(
      1,
      Math.min(Math.round(this.cssHeight * r), maxDim),
    );
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
    this.dirty = true;
    this.host.layoutChanged();
  }

  /**
   * @internal Draw the panel into the frame's `encoder` (the viewer's render
   * loop calls this).
   */
  render(encoder: GPUCommandEncoder): void {
    this.dirty = false;
    const { renderer, config } = this.host;
    const n = SLICE_PLANE_AXES[this.plane][2];
    const o = SLICE_VIEW_UNIFORMS.offsets;
    const d = this.scratch;
    const size = config.normalizedSize;
    const pos = this.host.slicePosition;
    const ratio = this.canvas.width / Math.max(1, this.cssWidth);

    // Centred on the cursor, through the centre of its voxel along the normal
    // (a cursor between two voxels, moved from another panel, would blend them).
    for (let a = 0; a < 3; a++) {
      const p = a === n ? snapToVoxel(pos[a]!, config.dimensions[a]!) : pos[a]!;
      d[o.center / 4 + a] = (p - 0.5) * size[a]!;
    }
    d[o.worldPerPixel / 4] = 1 / (this.host.zoom * ratio);
    d[o.crosshairWidth / 4] = Math.max(1, Math.round(ratio));
    this.scratchView.setUint32(o.numChannels, renderer.numChannels, true);
    d[o.windowCenter / 4] = renderer.windowCenter;
    d[o.windowWidth / 4] = renderer.windowWidth;
    d[o.screenSize / 4] = this.canvas.width;
    d[o.screenSize / 4 + 1] = this.canvas.height;
    d[o.floatMin / 4] = renderer.floatMin;
    d[o.floatMax / 4] = renderer.floatMax;
    const bg = renderer.background;
    d.set(bg, o.background / 4);
    for (let c = 0; c < 3; c++) d[o.outside / 4 + c] = bg[c]! * 0.55;
    d.set(renderer.channelColors, o.channelColors / 4);
    d.set(renderer.channelWindowCenter, o.channelWindowCenter / 4);
    d.set(renderer.channelWindowWidth, o.channelWindowWidth / 4);
    this.host.device.queue.writeBuffer(
      this.uniformBuffer,
      0,
      d as Float32Array<ArrayBuffer>,
    );

    const pass = encoder.beginRenderPass({
      label: `slice view ${this.plane}`,
      colorAttachments: [
        {
          view: this.context.getCurrentTexture().createView(),
          clearValue: [0, 0, 0, 1],
          loadOp: "clear",
          storeOp: "store",
        },
      ],
    });
    pass.setPipeline(this.host.pipeline.pipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.draw(3);
    pass.end();
  }

  // ── Interaction ───────────────────────────────────────────────────────────

  private onPointerDown(e: PointerEvent): void {
    if (e.pointerType === "mouse" && e.button !== 0) return;
    this.canvas.setPointerCapture(e.pointerId);
    this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    this.pinch = this.pointers.size === 2 ? this.pinchState() : null;
  }

  private onPointerMove(e: PointerEvent): void {
    const last = this.pointers.get(e.pointerId);
    if (!last) return;
    if (this.pointers.size === 1) {
      const dx = e.clientX - last.x;
      const dy = e.clientY - last.y;
      last.x = e.clientX;
      last.y = e.clientY;
      this.pan(dx, dy);
      return;
    }
    last.x = e.clientX;
    last.y = e.clientY;
    const next = this.pinchState();
    if (this.pinch && next) {
      if (this.pinch.dist > 0) this.host.zoomBy(next.dist / this.pinch.dist);
      this.pan(next.cx - this.pinch.cx, next.cy - this.pinch.cy);
    }
    this.pinch = next;
  }

  private onPointerUp(e: PointerEvent): void {
    if (!this.pointers.delete(e.pointerId)) return;
    if (this.canvas.hasPointerCapture(e.pointerId)) {
      this.canvas.releasePointerCapture(e.pointerId);
    }
    this.pinch = this.pointers.size === 2 ? this.pinchState() : null;
  }

  /** Distance and midpoint of the first two pointers. */
  private pinchState(): { dist: number; cx: number; cy: number } | null {
    const [a, b] = [...this.pointers.values()];
    if (!a || !b) return null;
    return {
      dist: Math.hypot(b.x - a.x, b.y - a.y),
      cx: (a.x + b.x) / 2,
      cy: (a.y + b.y) / 2,
    };
  }

  /** Drag the image by `dx`, `dy` CSS pixels: the cursor moves the other way. */
  private pan(dx: number, dy: number): void {
    if (dx === 0 && dy === 0) return;
    this.host.moveCursor(
      panelPointToNormalized(
        this.plane,
        this.host.slicePosition,
        -dx,
        -dy,
        this.host.zoom,
        this.host.config.normalizedSize,
      ),
    );
  }

  private onWheel(e: WheelEvent): void {
    e.preventDefault();
    const unit = e.deltaMode === 1 ? 40 : e.deltaMode === 2 ? 800 : 1;
    const delta = e.deltaY * unit;
    if (delta === 0) return;

    if (e.ctrlKey) {
      // A trackpad pinch arrives as a wheel event with ctrlKey set, so this
      // is pinch-to-zoom; browsers give no way to tell it from ctrl + wheel.
      const factor =
        Math.abs(delta) >= MOUSE_MIN_PX
          ? delta > 0
            ? 1 / NOTCH_ZOOM
            : NOTCH_ZOOM
          : Math.exp(-delta * 0.01);
      this.host.zoomBy(factor);
      return;
    }

    let steps: number;
    if (Math.abs(delta) >= MOUSE_MIN_PX) {
      // A fast spin reports bigger deltas: more steps.
      steps =
        Math.sign(delta) *
        Math.max(1, Math.round(Math.abs(delta) / MOUSE_NOTCH_PX));
      this.wheelAccum = 0;
    } else {
      this.wheelAccum += delta;
      steps = Math.trunc(this.wheelAccum / TRACKPAD_STEP_PX);
      this.wheelAccum -= steps * TRACKPAD_STEP_PX;
    }
    if (steps === 0) return;
    this.stepSlices(steps);
  }

  /**
   * Move the cursor `steps` wheel steps along this panel's normal: each about
   * WHEEL_STEP_PX on screen at the current zoom, and at least one voxel.
   */
  private stepSlices(steps: number): void {
    const n = SLICE_PLANE_AXES[this.plane][2];
    const { dimensions, normalizedSize } = this.host.config;
    const voxels = wheelStepVoxels(
      n,
      this.host.zoom,
      normalizedSize,
      dimensions,
      WHEEL_STEP_PX,
    );
    const p = this.host.slicePosition;
    p[n] = stepVoxels(p[n], dimensions[n], steps * voxels);
    this.host.moveCursor(p);
  }

  private onDoubleClick(e: MouseEvent): void {
    const p = this.pointAt(e.clientX, e.clientY);
    if (!p) return;
    const dims = this.host.config.dimensions;
    const [h, v] = SLICE_PLANE_AXES[this.plane];
    p[h] = snapToVoxel(p[h], dims[h]);
    p[v] = snapToVoxel(p[v], dims[v]);
    this.host.moveCursor(p);
  }
}
