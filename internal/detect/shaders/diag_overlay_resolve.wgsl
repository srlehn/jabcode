// Paints the overlay: a pixel a segment owns takes that segment's colour, and
// every other pixel keeps the frame's, made opaque.

struct Segment {
    ax: f32,
    ay: f32,
    bx: f32,
    by: f32,
    thickness: u32,
    color: u32,
}

struct Params {
    width: u32,
    height: u32,
    count: u32,
}

@group(0) @binding(0) var<storage, read> frame: array<u32>;
@group(0) @binding(1) var<storage, read> owner: array<u32>;
@group(0) @binding(2) var<storage, read> segments: array<Segment>;
@group(0) @binding(3) var<storage, read_write> painted: array<u32>;
@group(0) @binding(4) var<storage, read> params: Params;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.width || id.y >= params.height {
        return;
    }
    let pixel = id.y * params.width + id.x;
    let number = owner[pixel];
    if number == 0u {
        painted[pixel] = frame[pixel] | 0xff000000u;
        return;
    }
    painted[pixel] = segments[number - 1u].color;
}
