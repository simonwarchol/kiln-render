/**
 * Volume Renderer using proxy box geometry
 */

import { mat4 } from "wgpu-matrix";
import {
  accumulateShader,
  axisShader,
  blitShader,
  buildComputeShader,
  buildSlicePlanesShader,
  RENDER_MODE,
  wireframeShader,
} from "../shaders/index.js";
import { COMPUTE_UNIFORMS, SLICE_UNIFORMS } from "../shaders/uniform-layout.js";
import { createAxis, createBox } from "../utils/geometry.js";
import { perfCount, perfOn } from "../utils/perf-log.js";
import type { Camera } from "./camera.js";
import { clipToWorld, type DatasetConfig } from "./config.js";
import { depthCueFor } from "./depth-cue.js";
import { SLICE_AXIS_COLORS } from "./slice-geometry.js";
import type { TransferFunction } from "./transfer-function.js";
import type { VolumeResources } from "./volume-resources.js";

// Volume render mode (shader-side)
export type VolumeRenderMode = "dvr" | "mip" | "iso" | "slice";

type ComputeMode = keyof typeof RENDER_MODE;

/** pre-allocated compute/accumulation resources for one render scale */
interface ScaleSet {
  scale: number;
  width: number;
  height: number;
  outputTexture: GPUTexture;
  outputView: GPUTextureView;
  accumTextures: [GPUTexture, GPUTexture];
  accumViews: [GPUTextureView, GPUTextureView];
  accumBindGroups: [GPUBindGroup, GPUBindGroup];
  computeBindGroup: GPUBindGroup;
  directBlitBindGroup: GPUBindGroup;
  blitBindGroups: [GPUBindGroup, GPUBindGroup];
  accumIndex: number;
  accumFrameCount: number;
}

export class Renderer {
  private device: GPUDevice;

  /** Volume atlas textures, indirection table, and slot allocator */
  readonly resources: VolumeResources;

  get numChannels(): number {
    return this.resources.numChannels;
  }
  get canvas() {
    return this.resources.canvas;
  }

  // Show wireframe box
  showWireframe = false;

  // Density scale for DVR compositing (1.0 = default)
  densityScale = 1.0;

  // Show axis helper
  showAxis = false;

  // Jitter: randomize ray start position per frame to dither brick seams
  enableJitter = true;

  // TAA: accumulate jittered frames for temporal anti-aliasing
  enableTAA = true;

  // Volume render mode: dvr, mip, or iso
  volumeRenderMode: VolumeRenderMode = "dvr";

  // ISO surface threshold (0-1)
  isoValue = 0.2;

  // Windowing/Leveling for 16-bit data (0-1 normalized range)
  // windowCenter: center of the display window (default 0.5 = middle of range)
  // windowWidth: width of the display window (default 1.0 = full range)
  windowCenter = 0.5;
  windowWidth = 1.0;

  // Float normalization range (raw atlas value → [0, 1]).
  // For uint8/uint16 data these stay at 0/1 (identity — shader expression is a no-op).
  // For float32 data the viewer sets these from metadata.dataRange after load.
  floatMin = 0;
  floatMax = 1;

  // Axis-aligned clipping planes (0-1 normalized range)
  clipMin = new Float32Array([0, 0, 0]);
  clipMax = new Float32Array([1, 1, 1]);

  // Slice planes — active when volumeRenderMode === 'slice'
  sliceX = 0.5;
  sliceY = 0.5;
  sliceZ = 0.5;
  showSliceX = true;
  showSliceY = true;
  showSliceZ = true;

  /**
   * Outline the three slice planes (at sliceX/Y/Z, coloured by their normal
   * axis as in the 2D slice panels) in any render mode.
   */
  showSliceOutlines = false;

  // Compute output scale relative to the canvas (the viewer drops to a draft
  // scale while the camera moves or bricks stream in).
  renderScale = 1;

  /**
   * Frames averaged before the image counts as converged (TAA). The viewer
   * lowers it for draft frames: a zoomed multichannel frame can cost hundreds
   * of ms of GPU time.
   */
  maxAccumFrames = 16;

  /** Premultiplied background composited behind the volume (alpha 0 = transparent). */
  readonly background = new Float32Array([0.05, 0.05, 0.05, 1]);

  /** DVR stops marching once accumulated alpha exceeds this. */
  earlyExitAlpha = 0.95;

  /**
   * Ray step multiplier: 1 for full quality. Draft frames use a larger step
   * — the frame cost is mostly 3D texture reads, so halving the ray count
   * (render scale) helps less than halving the samples per ray.
   */
  stepScale = 1;

  /**
   * Depth cue strength, 0 (off) to 1: colour fades with distance from the
   * camera across the clip box (see core/depth-cue.ts).
   */
  depthCue = 0;

  // Overlay pipelines (rasterized wireframe, axis, slice)
  private wireframePipeline: GPURenderPipeline;
  private axisPipeline: GPURenderPipeline;
  private slicePipeline: GPURenderPipeline;
  private sliceBindGroup: GPUBindGroup;
  private sliceUniformBuffer: GPUBuffer;

  // Compute-based pipeline: one per render mode, specialised (pipeline
  // overrides) for the mode and channel count. Built lazily; the ones not in
  // use compile in the background.
  private readonly computeLayout: GPUBindGroupLayout;
  private readonly computeModule: GPUShaderModule;
  private readonly computePipelines = new Map<
    ComputeMode,
    GPUComputePipeline
  >();
  private blitPipeline: GPURenderPipeline;
  private computeUniformBuffer: GPUBuffer;

  // Temporal accumulation
  private accumPipeline: GPUComputePipeline;
  private accumUniformBuffer: GPUBuffer;

  // pre-allocated per-scale resources.
  // avoids texture/bind-group creation on gesture start/end

  private scaleSets = new Map<number, ScaleSet>();
  private active!: ScaleSet;

  private prevVP: Float32Array | null = null;

  // Overlay bind groups
  private wireframeBindGroup: GPUBindGroup;
  private axisBindGroup: GPUBindGroup;

  // Buffers
  private vertexBuffer: GPUBuffer;
  private wireframeIndexBuffer: GPUBuffer;
  private wireframeUniformBuffer: GPUBuffer;
  private axisVertexBuffer: GPUBuffer;
  private axisUniformBuffer: GPUBuffer;
  /** Slice plane outlines: 3 planes × 4 edges × 2 vertices of (pos, colour). */
  private outlineVertexBuffer: GPUBuffer;
  private readonly outlineScratch = new Float32Array(3 * 8 * 6);

  // Depth
  private depthTexture: GPUTexture;
  private depthView: GPUTextureView;

  // Samplers (reused across bind groups)
  private volumeSampler: GPUSampler;
  private tfSampler: GPUSampler;
  private blitSampler: GPUSampler;
  private tfTexture: GPUTexture;

  // Counts
  private wireframeIndexCount: number;

  // Screen size (full resolution)
  private screenWidth = 1;
  private screenHeight = 1;

  // Frame counter for temporal jitter
  private frameIndex = 0;

  private readonly config: DatasetConfig;

  // Per-channel display colors: RGBA (rgb = hue, a = opacity, see setChannelColor).
  // Defaults for ch0–5: RGB primaries then secondaries.
  readonly channelColors = new Float32Array([
    1,
    0,
    0,
    1, // ch0: red
    0,
    1,
    0,
    1, // ch1: green
    0,
    0,
    1,
    1, // ch2: blue
    0,
    1,
    1,
    1, // ch3: cyan
    1,
    0,
    1,
    1, // ch4: magenta
    1,
    1,
    0,
    1, // ch5: yellow
  ]);

  // Per-channel windowing (0-1 normalized). Packed into array<vec4f, 2> on the
  // GPU (8 floats); only the first MAX_CHANNELS entries are meaningful.
  readonly channelWindowCenter = new Float32Array([
    0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0, 0,
  ]);
  readonly channelWindowWidth = new Float32Array([
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0, 0,
  ]);

  // Pre-allocated scratch buffers (avoid per-frame GC pressure)
  private readonly vpScratch = new Float32Array(16);
  private readonly invVPScratch = new Float32Array(16);
  private readonly computeUniformScratch = new Float32Array(
    COMPUTE_UNIFORMS.size / 4,
  );
  private readonly computeUniformView = new DataView(
    this.computeUniformScratch.buffer,
  );
  private readonly accumScratch = new Float32Array(4);
  private readonly sliceUniformScratch = new Float32Array(
    SLICE_UNIFORMS.size / 4,
  );
  private readonly sliceUniformView = new DataView(
    this.sliceUniformScratch.buffer,
  );

  constructor(
    device: GPUDevice,
    format: GPUTextureFormat,
    resources: VolumeResources,
    config: DatasetConfig,
  ) {
    this.device = device;
    this.config = config;
    this.resources = resources;

    // Create geometry (normalized proxy based on dataset aspect ratio)
    const box = createBox(config.normalizedSize);

    this.vertexBuffer = device.createBuffer({
      size: box.vertices.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(
      this.vertexBuffer,
      0,
      box.vertices as Float32Array<ArrayBuffer>,
    );

    this.wireframeIndexBuffer = device.createBuffer({
      size: box.wireframeIndices.byteLength,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(
      this.wireframeIndexBuffer,
      0,
      box.wireframeIndices as Uint16Array<ArrayBuffer>,
    );
    this.wireframeIndexCount = box.wireframeIndices.length;

    // Create axis geometry (slightly larger than normalized proxy for visibility)
    const axis = createAxis(0.6);
    this.axisVertexBuffer = device.createBuffer({
      size: axis.vertices.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(
      this.axisVertexBuffer,
      0,
      axis.vertices as Float32Array<ArrayBuffer>,
    );

    this.outlineVertexBuffer = device.createBuffer({
      size: this.outlineScratch.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });

    // Wireframe: mat4 mvp (64)
    this.wireframeUniformBuffer = device.createBuffer({
      size: 64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // Axis: mat4 vp (64)
    this.axisUniformBuffer = device.createBuffer({
      size: 64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // Transfer function texture will be set externally
    this.tfTexture = null!; // Will be set by setTransferFunction()

    // Create samplers (stored as members for reuse)
    this.volumeSampler = device.createSampler({
      magFilter: "linear",
      minFilter: "linear",
    });

    this.tfSampler = device.createSampler({
      magFilter: "linear",
      minFilter: "linear",
      addressModeU: "clamp-to-edge",
    });

    this.blitSampler = device.createSampler({
      magFilter: "linear",
      minFilter: "linear",
    });

    // Depth stencil state
    const depthStencil: GPUDepthStencilState = {
      depthWriteEnabled: true,
      depthCompare: "less",
      format: "depth24plus",
    };

    // Create depth texture (will be resized)
    this.depthTexture = device.createTexture({
      size: [1, 1],
      format: "depth24plus",
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.depthView = this.depthTexture.createView();

    // Vertex buffer layout
    const vertexLayout: GPUVertexBufferLayout = {
      arrayStride: 12,
      attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }],
    };

    // Wireframe pipeline
    const wireframeModule = device.createShaderModule({
      code: wireframeShader,
    });
    this.wireframePipeline = device.createRenderPipeline({
      layout: "auto",
      vertex: {
        module: wireframeModule,
        entryPoint: "vs",
        buffers: [vertexLayout],
      },
      fragment: {
        module: wireframeModule,
        entryPoint: "fs",
        targets: [{ format }],
      },
      primitive: { topology: "line-list" },
      depthStencil,
    });

    // Axis pipeline
    const axisModule = device.createShaderModule({ code: axisShader });
    const axisVertexLayout: GPUVertexBufferLayout = {
      arrayStride: 24, // 6 floats (pos + color)
      attributes: [
        { shaderLocation: 0, offset: 0, format: "float32x3" }, // position
        { shaderLocation: 1, offset: 12, format: "float32x3" }, // color
      ],
    };
    this.axisPipeline = device.createRenderPipeline({
      layout: "auto",
      vertex: {
        module: axisModule,
        entryPoint: "vs",
        buffers: [axisVertexLayout],
      },
      fragment: { module: axisModule, entryPoint: "fs", targets: [{ format }] },
      primitive: { topology: "line-list" },
      depthStencil,
    });

    // Slice planes pipeline
    this.sliceUniformBuffer = device.createBuffer({
      size: SLICE_UNIFORMS.size,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const sliceModule = device.createShaderModule({
      code: buildSlicePlanesShader(resources.atlasSize),
    });
    this.slicePipeline = device.createRenderPipeline({
      layout: "auto",
      vertex: { module: sliceModule, entryPoint: "vs" },
      fragment: {
        module: sliceModule,
        entryPoint: "fs",
        targets: [
          {
            format,
            blend: {
              color: {
                srcFactor: "src-alpha",
                dstFactor: "one-minus-src-alpha",
                operation: "add",
              },
              alpha: {
                srcFactor: "one",
                dstFactor: "one-minus-src-alpha",
                operation: "add",
              },
            },
          },
        ],
      },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil,
    });

    // Slice bind group created when TF is set
    this.sliceBindGroup = null!;

    // Wireframe and axis bind groups (don't depend on TF)
    this.wireframeBindGroup = device.createBindGroup({
      layout: this.wireframePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.wireframeUniformBuffer } },
      ],
    });

    this.axisBindGroup = device.createBindGroup({
      layout: this.axisPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: this.axisUniformBuffer } }],
    });

    // ===== Compute shader pipeline =====

    this.computeUniformBuffer = device.createBuffer({
      size: COMPUTE_UNIFORMS.size,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.computeModule = device.createShaderModule({
      code: buildComputeShader(resources.atlasSize),
    });
    const stage = GPUShaderStage.COMPUTE;
    const volume = (binding: number): GPUBindGroupLayoutEntry => ({
      binding,
      visibility: stage,
      texture: { sampleType: "float", viewDimension: "3d" },
    });
    this.computeLayout = device.createBindGroupLayout({
      label: "raymarch",
      entries: [
        { binding: 0, visibility: stage, buffer: { type: "uniform" } },
        { binding: 1, visibility: stage, sampler: { type: "filtering" } },
        volume(2),
        { binding: 3, visibility: stage, sampler: { type: "filtering" } },
        { binding: 4, visibility: stage, texture: { sampleType: "float" } },
        {
          binding: 6,
          visibility: stage,
          texture: { sampleType: "uint", viewDimension: "3d" },
        },
        {
          binding: 7,
          visibility: stage,
          storageTexture: { access: "write-only", format: "rgba16float" },
        },
        volume(8),
        volume(9),
        volume(10),
        volume(11),
        volume(12),
        {
          binding: 13,
          visibility: stage,
          buffer: { type: "read-only-storage" },
        },
      ],
    });
    this.computePipeline("dvr");
    for (const mode of ["mip", "iso"] as const) {
      device
        .createComputePipelineAsync(this.computePipelineDescriptor(mode))
        .then((pipeline) => {
          if (!this.computePipelines.has(mode))
            this.computePipelines.set(mode, pipeline);
        })
        .catch(() => {
          /* built synchronously on first use instead */
        });
    }

    // Blit pipeline (fullscreen quad to display compute output)
    const blitModule = device.createShaderModule({ code: blitShader });
    this.blitPipeline = device.createRenderPipeline({
      layout: "auto",
      vertex: { module: blitModule, entryPoint: "vs" },
      fragment: { module: blitModule, entryPoint: "fs", targets: [{ format }] },
      primitive: { topology: "triangle-list" },
      depthStencil: {
        depthWriteEnabled: false,
        depthCompare: "always",
        format: "depth24plus",
      },
    });

    // Accumulation pipeline
    const accumModule = device.createShaderModule({ code: accumulateShader });
    this.accumPipeline = device.createComputePipeline({
      layout: "auto",
      compute: { module: accumModule, entryPoint: "main" },
    });

    // Accumulation uniform buffer: vec2 screenSize (8) + weight (4) + pad (4) = 16
    this.accumUniformBuffer = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // initial dummy scale set (will be properly sized at first resize)
    this.active = this.buildScaleSet(this.renderScale);
    this.scaleSets.set(this.renderScale, this.active);
  }

  /** Callback invoked when the scene needs a re-render (parameter change, brick arrival, etc.) */
  onDirty?: () => void;

  /** Signal that the scene changed and needs a re-render (without resetting accumulation) */
  markDirty(): void {
    this.onDirty?.();
  }

  /** Reset temporal accumulation (call when rendering parameters change) */
  resetAccumulation(): void {
    for (const set of this.scaleSets.values()) {
      set.accumFrameCount = 0;
    }
    this.onDirty?.();
  }

  private get isSliceMode(): boolean {
    return this.volumeRenderMode === "slice";
  }

  private computePipelineDescriptor(
    mode: ComputeMode,
  ): GPUComputePipelineDescriptor {
    return {
      label: `raymarch:${mode}`,
      layout: this.device.createPipelineLayout({
        bindGroupLayouts: [this.computeLayout],
      }),
      compute: {
        module: this.computeModule,
        entryPoint: "main",
        constants: {
          RENDER_MODE: RENDER_MODE[mode],
          NUM_CHANNELS: this.numChannels,
        },
      },
    };
  }

  private computePipeline(mode: ComputeMode): GPUComputePipeline {
    let pipeline = this.computePipelines.get(mode);
    if (!pipeline) {
      pipeline = this.device.createComputePipeline(
        this.computePipelineDescriptor(mode),
      );
      this.computePipelines.set(mode, pipeline);
    }
    return pipeline;
  }

  /** Frames accumulated into the current image (for perf logging). */
  get accumulatedFrames(): number {
    return this.active.accumFrameCount;
  }

  /** Whether the image is stable (no further rendering will change the output) */
  get isConverged(): boolean {
    return (
      this.isSliceMode ||
      !this.enableTAA ||
      this.active.accumFrameCount >= this.maxAccumFrames
    );
  }

  /**
   * Set the display color and opacity for a channel (0–5): volume rendering
   * scales the channel's density by `a`, MIP its colour; 0 hides it. Resets
   * accumulation when it changes anything.
   */
  setChannelColor(ch: number, r: number, g: number, b: number, a = 1.0): void {
    const base = Math.min(Math.max(0, ch), 5) * 4;
    const c = this.channelColors;
    // Compared as stored (float32).
    const same =
      c[base] === Math.fround(r) &&
      c[base + 1] === Math.fround(g) &&
      c[base + 2] === Math.fround(b) &&
      c[base + 3] === Math.fround(a);
    if (perfOn) {
      perfCount(
        same ? "channel colour sets, unchanged" : "channel colour sets",
      );
    }
    // Re-applying the same colour would restart convergence for nothing.
    if (same) return;
    c[base] = r;
    c[base + 1] = g;
    c[base + 2] = b;
    c[base + 3] = a;
    this.resetAccumulation();
  }

  /**
   * Set the window center and width for a channel (0–5). Resets accumulation
   * when it changes anything.
   */
  setChannelWindow(ch: number, center: number, width: number): void {
    const i = Math.min(Math.max(0, ch), 5);
    const same =
      this.channelWindowCenter[i] === Math.fround(center) &&
      this.channelWindowWidth[i] === Math.fround(width);
    if (perfOn) {
      perfCount(
        same ? "channel window sets, unchanged" : "channel window sets",
      );
    }
    if (same) return;
    this.channelWindowCenter[i] = center;
    this.channelWindowWidth[i] = width;
    this.resetAccumulation();
  }

  /**
   * Set the transfer function and recreate bind groups
   */
  setTransferFunction(tf: TransferFunction): void {
    this.tfTexture = tf.texture;
    this.recreateVolumeBindGroups();
  }

  private recreateVolumeBindGroups(): void {
    if (!this.tfTexture) return;

    this.sliceBindGroup = this.device.createBindGroup({
      layout: this.slicePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.sliceUniformBuffer } },
        { binding: 1, resource: this.volumeSampler },
        { binding: 2, resource: this.resources.atlasView(0) },
        { binding: 3, resource: this.tfSampler },
        { binding: 4, resource: this.tfTexture.createView() },
        {
          binding: 6,
          resource: this.resources.indirection.texture.createView(),
        },
        { binding: 8, resource: this.resources.atlasView(1) },
        { binding: 9, resource: this.resources.atlasView(2) },
        { binding: 10, resource: this.resources.atlasView(3) },
        { binding: 11, resource: this.resources.atlasView(4) },
        { binding: 12, resource: this.resources.atlasView(5) },
      ],
    });

    // rebuild bind groups for all pre-allocated scale sets
    for (const set of this.scaleSets.values()) {
      this.rebuildScaleSetBindGroups(set);
    }
  }

  /** Render target size in pixels (1×1 until the first resize). */
  get width(): number {
    return this.screenWidth;
  }
  get height(): number {
    return this.screenHeight;
  }

  resize(width: number, height: number) {
    this.screenWidth = width;
    this.screenHeight = height;

    // Resize depth texture (always full resolution for overlays)
    this.depthTexture.destroy();
    this.depthTexture = this.device.createTexture({
      size: [width, height],
      format: "depth24plus",
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.depthView = this.depthTexture.createView();

    // rebuild all pre-allocated scale sets at new screen size
    // Always include the current renderScale — it may have been set externally
    // (e.g. via ViewerOptions) before this first resize, and wouldn't be in the map yet.
    const scales = Array.from(
      new Set([...this.scaleSets.keys(), this.renderScale]),
    );
    for (const set of this.scaleSets.values()) this.destroyScaleSet(set);
    this.scaleSets.clear();

    for (const scale of scales) {
      this.scaleSets.set(scale, this.buildScaleSet(scale));
    }
    this.active = this.scaleSets.get(this.renderScale)!;
  }

  prepareScale(scale: number): void {
    if (this.scaleSets.has(scale)) return;
    this.scaleSets.set(scale, this.buildScaleSet(scale));
  }

  /** switch to a pre-allocated scale set */
  activateScale(scale: number): void {
    if (this.renderScale === scale) return;
    this.renderScale = scale;
    let set = this.scaleSets.get(scale);
    if (!set) {
      set = this.buildScaleSet(scale);
      this.scaleSets.set(scale, set);
    }
    this.active = set;
    this.active.accumFrameCount = 0;
    this.active.accumIndex = 0;
  }

  private buildScaleSet(scale: number): ScaleSet {
    const width = Math.max(1, Math.round(this.screenWidth * scale));
    const height = Math.max(1, Math.round(this.screenHeight * scale));
    const usage =
      GPUTextureUsage.STORAGE_BINDING |
      GPUTextureUsage.TEXTURE_BINDING |
      GPUTextureUsage.COPY_SRC;

    const outputTexture = this.device.createTexture({
      size: [width, height],
      format: "rgba16float",
      usage,
    });
    const outputView = outputTexture.createView();
    const accumTextures: [GPUTexture, GPUTexture] = [
      this.device.createTexture({
        size: [width, height],
        format: "rgba16float",
        usage,
      }),
      this.device.createTexture({
        size: [width, height],
        format: "rgba16float",
        usage,
      }),
    ];
    const accumViews: [GPUTextureView, GPUTextureView] = [
      accumTextures[0].createView(),
      accumTextures[1].createView(),
    ];

    const set: ScaleSet = {
      scale,
      width,
      height,
      outputTexture,
      outputView,
      accumTextures,
      accumViews,
      accumBindGroups: [null!, null!],
      computeBindGroup: null!,
      directBlitBindGroup: null!,
      blitBindGroups: [null!, null!],
      accumIndex: 0,
      accumFrameCount: 0,
    };

    this.rebuildScaleSetBindGroups(set);
    return set;
  }

  private destroyScaleSet(set: ScaleSet): void {
    set.outputTexture.destroy();
    for (const tex of set.accumTextures) tex.destroy();
  }

  private rebuildScaleSetBindGroups(set: ScaleSet): void {
    if (!this.tfTexture) return;

    set.computeBindGroup = this.device.createBindGroup({
      layout: this.computeLayout,
      entries: [
        { binding: 0, resource: { buffer: this.computeUniformBuffer } },
        { binding: 1, resource: this.volumeSampler },
        { binding: 2, resource: this.resources.atlasView(0) },
        { binding: 3, resource: this.tfSampler },
        { binding: 4, resource: this.tfTexture.createView() },
        {
          binding: 6,
          resource: this.resources.indirection.texture.createView(),
        },
        { binding: 7, resource: set.outputView },
        { binding: 8, resource: this.resources.atlasView(1) },
        { binding: 9, resource: this.resources.atlasView(2) },
        { binding: 10, resource: this.resources.atlasView(3) },
        { binding: 11, resource: this.resources.atlasView(4) },
        { binding: 12, resource: this.resources.atlasView(5) },
        { binding: 13, resource: { buffer: this.resources.slotMax } },
      ],
    });

    const accumLayout = this.accumPipeline.getBindGroupLayout(0);
    set.accumBindGroups = [
      this.device.createBindGroup({
        layout: accumLayout,
        entries: [
          { binding: 0, resource: { buffer: this.accumUniformBuffer } },
          { binding: 1, resource: set.outputView },
          { binding: 2, resource: set.accumViews[1] },
          { binding: 3, resource: set.accumViews[0] },
        ],
      }),
      this.device.createBindGroup({
        layout: accumLayout,
        entries: [
          { binding: 0, resource: { buffer: this.accumUniformBuffer } },
          { binding: 1, resource: set.outputView },
          { binding: 2, resource: set.accumViews[0] },
          { binding: 3, resource: set.accumViews[1] },
        ],
      }),
    ];

    const blitLayout = this.blitPipeline.getBindGroupLayout(0);
    set.directBlitBindGroup = this.device.createBindGroup({
      layout: blitLayout,
      entries: [
        { binding: 0, resource: set.outputView },
        { binding: 1, resource: this.blitSampler },
      ],
    });
    set.blitBindGroups = [
      this.device.createBindGroup({
        layout: blitLayout,
        entries: [
          { binding: 0, resource: set.accumViews[0] },
          { binding: 1, resource: this.blitSampler },
        ],
      }),
      this.device.createBindGroup({
        layout: blitLayout,
        entries: [
          { binding: 0, resource: set.accumViews[1] },
          { binding: 1, resource: this.blitSampler },
        ],
      }),
    ];
  }

  private updateSliceUniforms(vp: Float32Array): void {
    const o = SLICE_UNIFORMS.offsets;
    const d = this.sliceUniformScratch;
    const dv = this.sliceUniformView;
    d.set(vp, o.mvp / 4);
    d.set(this.config.normalizedSize, o.normalizedSize / 4);
    d.set(this.config.dimensions, o.datasetSize / 4);
    d[o.windowCenter / 4] = this.windowCenter;
    d[o.windowWidth / 4] = this.windowWidth;
    d[o.floatMin / 4] = this.floatMin;
    d[o.floatMax / 4] = this.floatMax;
    d[o.slicePositions / 4] = this.sliceX;
    d[o.slicePositions / 4 + 1] = this.sliceY;
    d[o.slicePositions / 4 + 2] = this.sliceZ;
    dv.setUint32(o.sliceXEnabled, this.showSliceX ? 1 : 0, true);
    dv.setUint32(o.sliceYEnabled, this.showSliceY ? 1 : 0, true);
    dv.setUint32(o.sliceZEnabled, this.showSliceZ ? 1 : 0, true);
    dv.setUint32(o.numChannels, this.numChannels, true);
    d.set(this.channelColors, o.channelColors / 4);
    d.set(this.channelWindowCenter, o.channelWindowCenter / 4);
    d.set(this.channelWindowWidth, o.channelWindowWidth / 4);
    d.set(this.background, o.background / 4);
    this.device.queue.writeBuffer(
      this.sliceUniformBuffer,
      0,
      d as Float32Array<ArrayBuffer>,
    );
  }

  /** Write the slice plane outlines (line list) at the current positions. */
  private updateSliceOutlines(): void {
    const ns = this.config.normalizedSize;
    const positions = [this.sliceX, this.sliceY, this.sliceZ];
    const out = this.outlineScratch;
    let i = 0;
    const corner = (
      n: number,
      h: number,
      v: number,
      sh: number,
      sv: number,
    ) => {
      const p = [0, 0, 0];
      p[n] = (positions[n]! - 0.5) * ns[n]!;
      p[h] = sh * ns[h]! * 0.5;
      p[v] = sv * ns[v]! * 0.5;
      const c = SLICE_AXIS_COLORS[n]!;
      out.set([p[0]!, p[1]!, p[2]!, c[0], c[1], c[2]], i);
      i += 6;
    };
    for (let n = 0; n < 3; n++) {
      const h = (n + 1) % 3;
      const v = (n + 2) % 3;
      const loop: Array<[number, number]> = [
        [-1, -1],
        [1, -1],
        [1, 1],
        [-1, 1],
      ];
      for (let k = 0; k < 4; k++) {
        const a = loop[k]!;
        const b = loop[(k + 1) % 4]!;
        corner(n, h, v, a[0], a[1]);
        corner(n, h, v, b[0], b[1]);
      }
    }
    this.device.queue.writeBuffer(
      this.outlineVertexBuffer,
      0,
      out as Float32Array<ArrayBuffer>,
    );
  }

  render(colorView: GPUTextureView, camera: Camera) {
    const aspect = this.depthTexture.width / this.depthTexture.height;
    const view = camera.getViewMatrix();
    const proj = camera.getProjectionMatrix(aspect);
    mat4.multiply(proj, view, this.vpScratch);

    this.renderCompute(colorView, camera, this.vpScratch);

    this.frameIndex++;
  }

  /**
   * Copy the current volume result (TAA-accumulated if enabled; rgba16float,
   * premultiplied over `background`) into layer `layer` of `dst`.
   */
  copyResultTo(
    encoder: GPUCommandEncoder,
    dst: GPUTexture,
    layer: number,
  ): void {
    const src = this.enableTAA
      ? this.active.accumTextures[(1 - this.active.accumIndex) as 0 | 1]
      : this.active.outputTexture;
    encoder.copyTextureToTexture(
      { texture: src },
      { texture: dst, origin: [0, 0, layer] },
      [Math.min(src.width, dst.width), Math.min(src.height, dst.height), 1],
    );
  }

  private renderCompute(
    colorView: GPUTextureView,
    camera: Camera,
    vp: Float32Array,
  ) {
    // Detect camera movement for temporal accumulation reset
    let vpChanged = true;
    if (this.prevVP) {
      vpChanged = false;
      for (let i = 0; i < 16; i++) {
        if (Math.abs(vp[i]! - this.prevVP[i]!) > 1e-6) {
          vpChanged = true;
          break;
        }
      }
    }
    if (!this.prevVP) this.prevVP = new Float32Array(16);
    this.prevVP.set(vp);
    if (vpChanged) {
      for (const set of this.scaleSets.values()) set.accumFrameCount = 0;
    }

    // Compute inverse view-projection for ray generation (writes into scratch buffer)
    mat4.inverse(vp, this.invVPScratch);

    // Update compute uniforms (offsets from COMPUTE_UNIFORMS — single source of truth)
    const o = COMPUTE_UNIFORMS.offsets;
    const d = this.computeUniformScratch;
    const dv = this.computeUniformView;
    d.set(this.invVPScratch, o.inverseViewProj / 4);
    d.set(camera.position, o.cameraPos / 4);
    d.set(this.config.dimensions, o.datasetSize / 4);
    d.set(this.config.normalizedSize, o.normalizedSize / 4);
    d[o.isoValue / 4] = this.isoValue;
    d[o.screenSize / 4] = this.active.width;
    d[o.screenSize / 4 + 1] = this.active.height;
    dv.setUint32(o.frameIndex, this.frameIndex, true);
    dv.setUint32(o.jitter, this.enableJitter && this.enableTAA ? 1 : 0, true);
    d[o.windowCenter / 4] = this.windowCenter;
    d[o.windowWidth / 4] = this.windowWidth;
    d[o.floatMin / 4] = this.floatMin;
    d[o.floatMax / 4] = this.floatMax;
    d.set(this.clipMin, o.clipMin / 4);
    d[o.densityScale / 4] = this.densityScale;
    d.set(this.clipMax, o.clipMax / 4);
    d.set(this.channelColors, o.channelColors / 4);
    d.set(this.channelWindowCenter, o.channelWindowCenter / 4);
    d.set(this.channelWindowWidth, o.channelWindowWidth / 4);
    d.set(this.background, o.background / 4);
    d[o.earlyExitAlpha / 4] = this.earlyExitAlpha;
    d[o.stepScale / 4] = this.stepScale;
    const box = clipToWorld(
      this.config.normalizedSize,
      this.clipMin,
      this.clipMax,
    );
    const cue = depthCueFor(camera.position, box.lo, box.hi, this.depthCue);
    d[o.depthCueNear / 4] = cue.near;
    d[o.depthCueScale / 4] = cue.scale;
    this.device.queue.writeBuffer(
      this.computeUniformBuffer,
      0,
      d as Float32Array<ArrayBuffer>,
    );

    const encoder = this.device.createCommandEncoder();
    const workgroupsX = Math.ceil(this.active.width / 8);
    const workgroupsY = Math.ceil(this.active.height / 8);

    if (!this.isSliceMode) {
      // Normal volume compute path (brick maxima first: the marcher skips by them)
      this.resources.encodeSlotMax(encoder);
      const computePass = encoder.beginComputePass();
      computePass.setPipeline(
        this.computePipeline(this.volumeRenderMode as ComputeMode),
      );
      computePass.setBindGroup(0, this.active.computeBindGroup);
      computePass.dispatchWorkgroups(workgroupsX, workgroupsY, 1);
      computePass.end();

      // Temporal accumulation pass
      if (this.enableTAA) {
        const weight = 1.0 / (this.active.accumFrameCount + 1);
        this.accumScratch[0] = this.active.width;
        this.accumScratch[1] = this.active.height;
        this.accumScratch[2] = weight;
        this.device.queue.writeBuffer(
          this.accumUniformBuffer,
          0,
          this.accumScratch as Float32Array<ArrayBuffer>,
        );

        const accumPass = encoder.beginComputePass();
        accumPass.setPipeline(this.accumPipeline);
        accumPass.setBindGroup(
          0,
          this.active.accumBindGroups[this.active.accumIndex],
        );
        accumPass.dispatchWorkgroups(workgroupsX, workgroupsY, 1);
        accumPass.end();
      }

      // Advance accumulation state (capped: diminishing returns beyond that)
      if (this.enableTAA) {
        this.active.accumIndex = (1 - this.active.accumIndex) as 0 | 1;
        if (this.active.accumFrameCount < this.maxAccumFrames) {
          this.active.accumFrameCount++;
        }
      }
    }

    // update uniforms for overlay pass
    if (this.showWireframe) {
      this.device.queue.writeBuffer(
        this.wireframeUniformBuffer,
        0,
        vp as Float32Array<ArrayBuffer>,
      );
    }
    if (this.isSliceMode) {
      this.updateSliceUniforms(vp);
    }

    // Single merged pass: blit volume (if any) then draw overlays.
    // Always clears — avoids a tile flush+reload on TBDR GPUs.
    // Depth is never read back, so discard saves a full-screen write.
    const overlayPass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: colorView,
          clearValue: [0.05, 0.05, 0.05, 1],
          loadOp: "clear",
          storeOp: "store",
        },
      ],
      depthStencilAttachment: {
        view: this.depthView,
        depthClearValue: 1,
        depthLoadOp: "clear",
        depthStoreOp: "discard",
      },
    });

    // Blit volume compute result as first draw (depthCompare: 'always', no depth write)
    if (!this.isSliceMode) {
      // select blit source: TAA accumulation result or direct compute output
      const blitBG = this.enableTAA
        ? this.active.blitBindGroups[(1 - this.active.accumIndex) as 0 | 1]!
        : this.active.directBlitBindGroup;
      overlayPass.setPipeline(this.blitPipeline);
      overlayPass.setBindGroup(0, blitBG);
      overlayPass.draw(3);
    }

    // Slice plane outlines and axis share the axis pipeline (vp uniform).
    if (this.showAxis || this.showSliceOutlines) {
      this.device.queue.writeBuffer(
        this.axisUniformBuffer,
        0,
        vp as Float32Array<ArrayBuffer>,
      );
    }

    // Outlines before the planes: a plane edge at the same depth then
    // doesn't hide its outline.
    if (this.showSliceOutlines) {
      this.updateSliceOutlines();
      overlayPass.setPipeline(this.axisPipeline);
      overlayPass.setBindGroup(0, this.axisBindGroup);
      overlayPass.setVertexBuffer(0, this.outlineVertexBuffer);
      overlayPass.draw(this.outlineScratch.length / 6);
    }

    // Draw slice planes
    if (this.isSliceMode && this.sliceBindGroup) {
      overlayPass.setPipeline(this.slicePipeline);
      overlayPass.setBindGroup(0, this.sliceBindGroup);
      overlayPass.draw(6, 3); // 6 vertices × 3 instances (X, Y, Z planes)
    }

    // Draw wireframe
    if (this.showWireframe) {
      overlayPass.setPipeline(this.wireframePipeline);
      overlayPass.setBindGroup(0, this.wireframeBindGroup);
      overlayPass.setVertexBuffer(0, this.vertexBuffer);
      overlayPass.setIndexBuffer(this.wireframeIndexBuffer, "uint16");
      overlayPass.drawIndexed(this.wireframeIndexCount);
    }

    // Draw axis
    if (this.showAxis) {
      overlayPass.setPipeline(this.axisPipeline);
      overlayPass.setBindGroup(0, this.axisBindGroup);
      overlayPass.setVertexBuffer(0, this.axisVertexBuffer);
      overlayPass.draw(6);
    }

    overlayPass.end();

    this.device.queue.submit([encoder.finish()]);
  }
}
