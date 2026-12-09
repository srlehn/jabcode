// Stamps every overlay segment into an owner map: each pixel a segment covers
// keeps the highest segment number that covers it, so the resolve pass paints
// the last segment drawn there, as later strokes cover earlier ones on a host
// image, whatever order the invocations run in.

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

@group(0) @binding(0) var<storage, read> segments: array<Segment>;
@group(0) @binding(1) var<storage, read_write> owner: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read> params: Params;

fn stamp(x: i32, y: i32, half: i32, number: u32) {
    for (var dy = -half; dy <= half; dy++) {
        for (var dx = -half; dx <= half; dx++) {
            let px = x + dx;
            let py = y + dy;
            if px >= 0 && py >= 0 && px < i32(params.width) && py < i32(params.height) {
                atomicMax(&owner[u32(py) * params.width + u32(px)], number);
            }
        }
    }
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.count {
        return;
    }
    let segment = segments[id.x];
    let half = i32(segment.thickness / 2u);
    let delta = vec2<f32>(segment.bx - segment.ax, segment.by - segment.ay);
    let steps = u32(length(delta)) + 1u;
    for (var i = 0u; i <= steps; i++) {
        let t = f32(i) / f32(steps);
        stamp(
            i32(segment.ax + t * delta.x),
            i32(segment.ay + t * delta.y),
            half,
            id.x + 1u,
        );
    }
}
