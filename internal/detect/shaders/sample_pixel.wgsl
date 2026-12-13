// How both module samplers turn a warped position into a pixel, matching the
// host's pixelOf and moduleInReach.

override PIXEL_SNAP: f32;

// pixel_of truncates a warped sampling coordinate to the pixel that holds it,
// counting a position just short of a boundary as on it. A finder core or block
// corner warps exactly onto its pattern centre, often a whole pixel, and plain
// truncation would let this f32 warp and the host's f64 one land on different
// sides.
fn pixel_of(v: f32) -> i32 {
    return i32(v + PIXEL_SNAP);
}

// module_in_reach admits a centre at most one pixel outside the image. It tests
// the snapped position, the one pixel_of truncates, and does so before any
// conversion to i32: a malformed projective denominator must not reach an
// integer conversion whose result differs between shader implementations.
fn module_in_reach(centre: vec2<f32>, width: i32, height: i32) -> bool {
    let p = centre + vec2<f32>(PIXEL_SNAP);
    return p.x == p.x && p.y == p.y &&
        p.x > -2.0 && p.x < f32(width + 1) &&
        p.y > -2.0 && p.y < f32(height + 1);
}
