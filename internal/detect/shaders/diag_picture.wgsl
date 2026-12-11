// Turns a picture the device holds into the image.NRGBA `--diag` writes. Each
// output pixel is the floor of the per-channel mean over its factor-by-factor
// block of source pixels, clipped at the source's edge, which is how the
// sink reduces a picture over its size cap on the host. A factor of one copies
// the picture. A frame's fourth byte is not alpha, so an opaque picture is
// written with alpha 255.

struct Params {
    width: u32,
    height: u32,
    factor: u32,
    opaque: u32,
}

@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<storage, read_write> picture: array<u32>;
@group(0) @binding(2) var<storage, read> params: Params;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let factor = params.factor;
    let out_width = (params.width + factor - 1u) / factor;
    let out_height = (params.height + factor - 1u) / factor;
    if id.x >= out_width || id.y >= out_height {
        return;
    }
    let x_end = min((id.x + 1u) * factor, params.width);
    let y_end = min((id.y + 1u) * factor, params.height);
    var sum = vec4<u32>(0u);
    var count = 0u;
    for (var y = id.y * factor; y < y_end; y += 1u) {
        for (var x = id.x * factor; x < x_end; x += 1u) {
            let rgba = source[y * params.width + x];
            sum += vec4<u32>(rgba & 0xffu, (rgba >> 8u) & 0xffu, (rgba >> 16u) & 0xffu, rgba >> 24u);
            count += 1u;
        }
    }
    var mean = sum / vec4<u32>(count);
    if params.opaque != 0u {
        mean.w = 255u;
    }
    picture[id.y * out_width + id.x] = mean.x | (mean.y << 8u) | (mean.z << 16u) | (mean.w << 24u);
}
