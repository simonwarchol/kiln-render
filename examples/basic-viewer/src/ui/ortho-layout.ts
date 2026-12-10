/**
 * Orthogonal views (Neuroglancer-style): the 3D canvas moves into a 2×2 grid
 * beside XY, YZ and XZ slice panels that share its bricks and streaming
 * (`KilnViewer.addSliceView`). Laid out `[XY YZ / XZ 3D]`, so the crosshairs
 * line up from panel to panel, with the planes outlined in the 3D view.
 */

import {
  type KilnViewer,
  SLICE_AXIS_COLORS,
  SLICE_PLANE_AXES,
  type SlicePlane,
  type SliceView,
} from "kiln-render";

const PANELS: Array<SlicePlane | "3d"> = ["xy", "yz", "xz", "3d"];

const HELP =
  "Drag: pan · Wheel: next slice (Shift: ×10) · Ctrl/⌘ + wheel or pinch: zoom · Double-click: move the cursor";

export class OrthoLayout {
  private grid: HTMLElement | null = null;
  private views: SliceView[] = [];
  private home: { parent: Node; next: Node | null } | null = null;
  private outlinesBefore = false;

  constructor(
    private readonly viewer: KilnViewer,
    private readonly canvas3d: HTMLCanvasElement,
    /** Called after the layout is switched on or off. */
    private readonly onToggle?: (active: boolean) => void,
  ) {}

  get active(): boolean {
    return this.grid !== null;
  }

  toggle(): void {
    if (this.active) this.disable();
    else this.enable();
  }

  enable(): void {
    if (this.grid) return;
    const grid = document.createElement("div");
    grid.className = "ortho-grid";
    const slices: Array<[HTMLCanvasElement, SlicePlane]> = [];
    for (const panel of PANELS) {
      const cell = document.createElement("div");
      cell.className = "ortho-cell";
      const label = document.createElement("span");
      label.className = "ortho-label";
      if (panel === "3d") {
        const parent = this.canvas3d.parentNode;
        if (parent) {
          this.home = { parent, next: this.canvas3d.nextSibling };
        }
        cell.appendChild(this.canvas3d);
        label.textContent = "3D";
      } else {
        const canvas = document.createElement("canvas");
        canvas.title = HELP;
        cell.appendChild(canvas);
        slices.push([canvas, panel]);
        // Coloured as the plane's outline in 3D (its normal axis).
        const [r, g, b] = SLICE_AXIS_COLORS[SLICE_PLANE_AXES[panel][2]]!;
        label.style.color = `rgb(${r * 255}, ${g * 255}, ${b * 255})`;
        label.textContent = panel.toUpperCase();
      }
      cell.appendChild(label);
      grid.appendChild(cell);
    }
    // Under the top bar and control panels (later in the body).
    document.body.insertBefore(grid, document.body.firstChild);
    this.grid = grid;
    // In the document, so the panels start at their laid-out size.
    this.views = slices.map(([canvas, plane]) =>
      this.viewer.addSliceView(canvas, plane),
    );
    const r = this.viewer.renderer;
    this.outlinesBefore = r.showSliceOutlines;
    r.showSliceOutlines = true;
    r.markDirty();
    this.onToggle?.(true);
  }

  disable(): void {
    if (!this.grid) return;
    for (const view of this.views) view.dispose();
    this.views = [];
    if (this.home) {
      this.home.parent.insertBefore(this.canvas3d, this.home.next);
      this.home = null;
    } else {
      document.body.insertBefore(this.canvas3d, document.body.firstChild);
    }
    this.grid.remove();
    this.grid = null;
    const r = this.viewer.renderer;
    r.showSliceOutlines = this.outlinesBefore;
    r.markDirty();
    this.onToggle?.(false);
  }
}

const GRID_ICON_SVG =
  '<svg viewBox="0 0 16 16"><path d="M1 1h6.25v6.25H1zm7.75 0H15v6.25H8.75zM1 8.75h6.25V15H1zm7.75 0H15V15H8.75z" fill="none" stroke="currentColor" stroke-width="1.2"/></svg>';

/** A top-bar button (before Share) that toggles the orthogonal views. */
export function mountOrthoButton(onClick: () => void): HTMLButtonElement {
  const button = document.createElement("button");
  button.className = "toolbar-btn";
  button.title = "Orthogonal views: XY, YZ and XZ slices beside 3D";
  button.setAttribute("aria-pressed", "false");
  button.innerHTML = GRID_ICON_SVG;
  button.addEventListener("click", onClick);
  const share = document.getElementById("share-btn");
  if (share?.parentNode) share.parentNode.insertBefore(button, share);
  else document.body.appendChild(button);
  return button;
}
