// Composes a pass's packed threshold masks into the picture `--diag` writes:
// each binarized channel's mask in its own colour channel, opaque, so the
// colours name which independent thresholds fired. One packed word holds
// eight pixels, three mask bits each, red's bit lowest.

struct Params {
    width: u32,
    height: u32,
}

@group(0) @binding(0) var<storage, read> masks: array<u32>;
@group(0) @binding(1) var<storage, read_write> picture: array<u32>;
@group(0) @binding(2) var<storage, read> params: Params;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.width || id.y >= params.height {
        return;
    }
    let pixel = id.y * params.width + id.x;
    let bits = (masks[pixel / 8u] >> (3u * (pixel % 8u))) & 7u;
    var rgba = 0xff000000u;
    if (bits & 1u) != 0u {
        rgba |= 0x000000ffu;
    }
    if (bits & 2u) != 0u {
        rgba |= 0x0000ff00u;
    }
    if (bits & 4u) != 0u {
        rgba |= 0x00ff0000u;
    }
    picture[pixel] = rgba;
}
