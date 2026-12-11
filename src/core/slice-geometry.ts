/**
 * Geometry of the 2D cross-section panels (`SliceView`): which volume axes a
 * panel shows, and conversions between the shared cursor (0–1 per axis),
 * world space (the renderer's normalised volume, centred on the origin) and a
 * panel's CSS pixels.
 */

export type Vec3 = [number, number, number];
export type Axis = 0 | 1 | 2;

/** A cross-section panel, named by the two axes it shows. */
export type SlicePlane = "xy" | "xz" | "yz";

/**
 * Volume axes a panel shows: [screen right, screen down, normal]. XY and XZ
 * share x across the screen and XY and YZ share y down it, so in a grid of
 * `[XY YZ / XZ 3D]` the crosshairs line up from panel to panel (as in Fiji's
 * orthogonal views).
 */
export const SLICE_PLANE_AXES: Readonly<
  Record<SlicePlane, readonly [Axis, Axis, Axis]>
> = {
  xy: [0, 1, 2],
  xz: [0, 2, 1],
  yz: [2, 1, 0],
};

/**
 * Colour of the plane normal to each axis (x red, y green, z blue): a panel's
 * crosshair lines are the other two planes, and the 3D view outlines all three.
 */
export const SLICE_AXIS_COLORS: readonly Readonly<Vec3>[] = [
  [1, 0.32, 0.32],
  [0.3, 0.85, 0.35],
  [0.35, 0.6, 1],
];

/** What a slice panel needs streamed: the bricks its plane crosses on screen. */
export interface SliceStreamView {
  /** Normal axis (0 = x, 1 = y, 2 = z). */
  axis: Axis;
  /** Plane position along the normal, world units. */
  depth: number;
  /** Visible region, world units (the normal axis is ignored). */
  min: Vec3;
  max: Vec3;
  /** CSS pixels per world unit. */
  pixelsPerUnit: number;
}

/** Normalised point (0–1 per axis) → world. */
export function normalizedToWorld(
  p: Readonly<Vec3>,
  size: Readonly<Vec3>,
): Vec3 {
  return [
    (p[0] - 0.5) * size[0],
    (p[1] - 0.5) * size[1],
    (p[2] - 0.5) * size[2],
  ];
}

/**
 * The normalised point `dx`, `dy` CSS pixels from the centre of a panel
 * centred on `position` (its plane passes through it), at `zoom` CSS pixels
 * per world unit. May lie outside 0–1.
 */
export function panelPointToNormalized(
  plane: SlicePlane,
  position: Readonly<Vec3>,
  dx: number,
  dy: number,
  zoom: number,
  size: Readonly<Vec3>,
): Vec3 {
  const [h, v] = SLICE_PLANE_AXES[plane];
  const p: Vec3 = [...position];
  p[h] += dx / zoom / size[h];
  p[v] += dy / zoom / size[v];
  return p;
}

/**
 * Zoom (CSS pixels per world unit) at which the volume's extent in a panel's
 * plane fits `width` × `height` CSS pixels, with a margin.
 */
export function fitSliceZoom(
  plane: SlicePlane,
  size: Readonly<Vec3>,
  width: number,
  height: number,
  margin = 0.95,
): number {
  const [h, v] = SLICE_PLANE_AXES[plane];
  return Math.min(width / size[h], height / size[v]) * margin;
}

/**
 * Move a normalised coordinate by whole voxels along an axis of `dim` voxels,
 * landing on a voxel centre inside the volume.
 */
export function stepVoxels(p: number, dim: number, steps: number): number {
  const i = Math.floor(p * dim) + steps;
  return (Math.min(dim - 1, Math.max(0, i)) + 0.5) / dim;
}

/**
 * Voxels along `axis` that one wheel step moves a slice at `zoom` (CSS pixels
 * per world unit): about `px` on screen, so the cursor moves at the same
 * speed in the other panels however far out the panels are zoomed, and never
 * less than one voxel, so a zoomed-in panel still steps slice by slice.
 */
export function wheelStepVoxels(
  axis: Axis,
  zoom: number,
  size: Readonly<Vec3>,
  dimensions: Readonly<Vec3>,
  px: number,
): number {
  const pxPerVoxel = (zoom * size[axis]) / dimensions[axis];
  return Math.max(1, Math.round(px / pxPerVoxel));
}

/** The centre of the voxel a normalised coordinate falls in. */
export function snapToVoxel(p: number, dim: number): number {
  return stepVoxels(p, dim, 0);
}

/**
 * The bricks a panel needs: its plane (through the centre of the voxel the
 * cursor is in, as drawn), over the world rectangle it shows (`width` ×
 * `height` CSS pixels around `position`, at `zoom`).
 */
export function sliceStreamView(
  plane: SlicePlane,
  position: Readonly<Vec3>,
  zoom: number,
  width: number,
  height: number,
  size: Readonly<Vec3>,
  dimensions: Readonly<Vec3>,
): SliceStreamView {
  const [h, v, n] = SLICE_PLANE_AXES[plane];
  const p: Vec3 = [...position];
  p[n] = snapToVoxel(p[n], dimensions[n]);
  const centre = normalizedToWorld(p, size);
  const min: Vec3 = [...centre];
  const max: Vec3 = [...centre];
  const halfW = width / 2 / zoom;
  const halfH = height / 2 / zoom;
  min[h] -= halfW;
  max[h] += halfW;
  min[v] -= halfH;
  max[v] += halfH;
  return { axis: n, depth: centre[n], min, max, pixelsPerUnit: zoom };
}
