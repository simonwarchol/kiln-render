// Cross-section colour at one point: shared by the 3D slice planes and the 2D
// slice panels, so both show the same image. Needs a `uniforms` with
// datasetSize, numChannels, floatMin/floatMax, windowCenter/windowWidth and
// the per-channel colours and windows.

// Premultiplied (rgb, alpha) at `voxelPos` (finest-level voxel units).
// Multichannel adds the windowed channels in their colours, as MIP composites
// its maxima; one channel is windowed through the transfer function. Bricks
// not loaded yet, and known-empty ones, are transparent.
fn sampleSliceColor(voxelPos: vec3f) -> vec4f {
    let p = clamp(voxelPos, vec3f(0.0), uniforms.datasetSize - vec3f(0.001));
    let indirection = lookupIndirection(floor(p / LOGICAL_BRICK_SIZE));
    if (indirection.w == 0u || indirection.w == 255u) { return vec4f(0.0); }
    let lodScale = getLodScale(indirection);
    let floatInvRange = 1.0 / max(uniforms.floatMax - uniforms.floatMin, 0.0001);

    if (uniforms.numChannels > 1u) {
        var rgb = vec3f(0.0);
        var peak = 0.0;
        for (var ch = 0u; ch < uniforms.numChannels; ch++) {
            let c = uniforms.channelColors[ch];
            if (c.a <= 0.0) { continue; }
            let raw = sampleAtlasCh(ch, p, indirection, lodScale);
            let norm = clamp((raw - uniforms.floatMin) * floatInvRange, 0.0, 1.0);
            let ww = max(chWindowWidth(ch), 0.0001);
            let d = clamp((norm - (chWindowCenter(ch) - ww * 0.5)) / ww, 0.0, 1.0);
            rgb += d * c.rgb * c.a;
            peak = max(peak, d);
        }
        return vec4f(rgb, peak);
    }

    let raw = sampleAtlas(p, indirection, lodScale);
    let density = clamp((raw - uniforms.floatMin) * floatInvRange, 0.0, 1.0);
    let w = applyWindow(density, uniforms.windowCenter, uniforms.windowWidth);
    let tf = textureSampleLevel(tfTexture, tfSampler, vec2f(w, 0.5), 0.0);
    return vec4f(tf.rgb * tf.a, tf.a);
}

// Opaque colour of a cross-section point over the background.
fn sliceOverBackground(c: vec4f, background: vec4f) -> vec3f {
    return min(c.rgb + background.rgb * (1.0 - c.a), vec3f(1.0));
}
