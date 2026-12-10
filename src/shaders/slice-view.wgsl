// 2D slice panel: one axis-aligned cross-section, looked at straight on, with
// crosshair lines through the cursor (the panel's centre) marking the other
// two planes.

struct VertexOut {
    @builtin(position) position: vec4f,
}

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VertexOut {
    let corners = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    var out: VertexOut;
    out.position = vec4f(corners[vi], 0.0, 1.0);
    return out;
}

@fragment
fn fs(@builtin(position) frag: vec4f) -> @location(0) vec4f {
    // Device pixels from the panel centre (y down).
    let px = frag.xy - uniforms.screenSize * 0.5;
    let world = uniforms.center
        + uniforms.axisRight * (px.x * uniforms.worldPerPixel)
        + uniforms.axisDown * (px.y * uniforms.worldPerPixel);
    let unit = world / uniforms.normalizedSize + 0.5;

    var color = uniforms.outside.rgb;
    if (all(unit >= vec3f(0.0)) && all(unit <= vec3f(1.0))) {
        color = sliceOverBackground(sampleSliceColor(unit * uniforms.datasetSize), uniforms.background);
    }

    let hw = uniforms.crosshairWidth * 0.5;
    if (hw > 0.0) {
        let right = uniforms.crosshairRight;
        let down = uniforms.crosshairDown;
        if (px.x >= -hw && px.x < hw) {
            color = mix(color, right.rgb, right.a);
        } else if (px.y >= -hw && px.y < hw) {
            color = mix(color, down.rgb, down.a);
        }
    }
    return vec4f(color, 1.0);
}
