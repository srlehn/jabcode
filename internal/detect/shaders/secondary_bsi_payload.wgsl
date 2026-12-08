// Reads the full BSI secondary palette and publishes the shared payload
// classifier and LDPC parameters. The sampled symbol remains resident.

const RESULT_SECONDARY_STATE: u32 = 64u;
const RESULT_PROFILE: u32 = 33u;
const STATE_FAILED: u32 = 2u;
const STATUS_OK: u32 = 0u;
const PROFILE_PRE_V2_C: u32 = 4u;

const CONTROL_ROOT_SLOT: u32 = 1u;
const CONTROL_POOL_COUNT: u32 = 0u;
const CONTROL_POOL_START: u32 = 109u;
const CONTROL_HOST_POSITION: u32 = 7u;
const CONTROL_HOST_POOL: u32 = 8u;
const CONTROL_ACTIVE: u32 = 15u;

const GRID_MODULES: u32 = 1u;
const RECORD_STATUS: u32 = METADATA_RECORD_STATUS;
const RECORD_MODULES: u32 = METADATA_RECORD_MODULES;
const RECORD_NC: u32 = METADATA_RECORD_NC;
const RECORD_COLORS: u32 = METADATA_RECORD_COLORS;
const RECORD_VERSION_X: u32 = METADATA_RECORD_VERSION_X;
const RECORD_VERSION_Y: u32 = METADATA_RECORD_VERSION_Y;
const RECORD_ECL_X: u32 = METADATA_RECORD_ECL_X;
const RECORD_ECL_Y: u32 = METADATA_RECORD_ECL_Y;
const RECORD_MASK: u32 = METADATA_RECORD_MASK;
const RECORD_SYNDROME_1: u32 = METADATA_RECORD_SYNDROME_1;
const RECORD_SYNDROME_2: u32 = METADATA_RECORD_SYNDROME_2;
const RECORD_PALETTE: u32 = METADATA_RECORD_PALETTE;
const RECORD_NORMALIZED: u32 = METADATA_RECORD_NORMALIZED;
const RECORD_THRESHOLDS: u32 = METADATA_RECORD_THRESHOLDS;

const PAYLOAD_SIDE_X: u32 = PAYLOAD_PARAM_SIDE_X;
const PAYLOAD_SIDE_Y: u32 = PAYLOAD_PARAM_SIDE_Y;
const PAYLOAD_META_MODULES: u32 = PAYLOAD_PARAM_META_MODULES;
const PAYLOAD_COLORS: u32 = PAYLOAD_PARAM_COLOR_NUMBER;
const PAYLOAD_BITS: u32 = PAYLOAD_PARAM_BITS_PER_MODULE;
const PAYLOAD_MASK: u32 = PAYLOAD_PARAM_MASK_TYPE;
const PAYLOAD_AP_NUM_X: u32 = PAYLOAD_PARAM_AP_NUM_X;
const PAYLOAD_AP_NUM_Y: u32 = PAYLOAD_PARAM_AP_NUM_Y;
const PAYLOAD_GROSS_BITS: u32 = PAYLOAD_PARAM_GROSS_BITS;
const PAYLOAD_GENERATOR: u32 = PAYLOAD_PARAM_GENERATOR;
const PAYLOAD_COPIES: u32 = PAYLOAD_PARAM_PALETTE_COPIES;
const PAYLOAD_SYMBOL_TYPE: u32 = PAYLOAD_PARAM_SYMBOL_TYPE;
const PAYLOAD_THRESHOLDS: u32 = PAYLOAD_PARAM_PALETTE_THRESHOLDS;
const PAYLOAD_EXTREMES: u32 = PAYLOAD_PARAM_PALETTE_EXTREMES;
const PAYLOAD_NORMALIZED: u32 = PAYLOAD_PARAM_NORMALIZED_PALETTE;
const PAYLOAD_PALETTE_BYTES: u32 = PAYLOAD_PARAM_PALETTE_BYTES;
const PAYLOAD_ADMISSION: u32 = PAYLOAD_PARAM_ADMISSION;
const PAYLOAD_DATA_MODULES: u32 = PAYLOAD_PARAM_DATA_MODULES;
const PAYLOAD_NET_BITS: u32 = PAYLOAD_PARAM_NET_BITS;
const PAYLOAD_WC: u32 = PAYLOAD_PARAM_WC;
const PAYLOAD_WR: u32 = PAYLOAD_PARAM_WR;
const PAYLOAD_PALETTE_SEPARATION: u32 = PAYLOAD_PARAM_PALETTE_SEPARATION;
const PAYLOAD_PALETTE_DISAGREEMENT: u32 = PAYLOAD_PARAM_PALETTE_DISAGREEMENT;
const PAYLOAD_LAYOUT: u32 = PAYLOAD_PARAM_LAYOUT;
const PAYLOAD_WORDS: u32 = PAYLOAD_PARAM_WORDS;

const LDPC_ADMISSION: u32 = 13u;
const ADMISSION_OPEN: u32 = 0u;
const ADMISSION_REJECTED: u32 = 2u;

const PALETTE_POS = array<vec2<i32>, 32>(
    vec2<i32>(4, 5), vec2<i32>(4, 6), vec2<i32>(4, 7), vec2<i32>(4, 8),
    vec2<i32>(4, 9), vec2<i32>(4, 10), vec2<i32>(4, 11), vec2<i32>(4, 12),
    vec2<i32>(5, 12), vec2<i32>(5, 11), vec2<i32>(5, 10), vec2<i32>(5, 9),
    vec2<i32>(5, 8), vec2<i32>(5, 7), vec2<i32>(5, 6), vec2<i32>(5, 5),
    vec2<i32>(6, 5), vec2<i32>(6, 6), vec2<i32>(6, 7), vec2<i32>(6, 8),
    vec2<i32>(6, 9), vec2<i32>(6, 10), vec2<i32>(6, 11), vec2<i32>(6, 12),
    vec2<i32>(7, 12), vec2<i32>(7, 11), vec2<i32>(7, 10), vec2<i32>(7, 9),
    vec2<i32>(7, 8), vec2<i32>(7, 7), vec2<i32>(7, 6), vec2<i32>(7, 5),
);
const BSI_MAP_16 = array<u32, 16>(
    0u, 1u, 2u, 3u, 12u, 13u, 14u, 15u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u,
);
const BSI_MAP_32 = array<u32, 32>(
    0u, 1u, 6u, 7u, 24u, 25u, 30u, 31u, 2u, 3u, 4u, 5u, 8u, 9u, 10u, 11u,
    12u, 13u, 14u, 15u, 16u, 17u, 18u, 19u, 20u, 21u, 22u, 23u, 26u, 27u, 28u, 29u,
);
const BSI_MAP_64 = array<u32, 64>(
    0u, 3u, 12u, 15u, 48u, 51u, 60u, 63u, 1u, 2u, 4u, 5u, 6u, 7u, 8u, 9u,
    10u, 11u, 13u, 14u, 16u, 17u, 18u, 19u, 20u, 21u, 22u, 23u, 24u, 25u, 26u, 27u,
    28u, 29u, 30u, 31u, 32u, 33u, 34u, 35u, 36u, 37u, 38u, 39u, 40u, 41u, 42u, 43u,
    44u, 45u, 46u, 47u, 49u, 50u, 52u, 53u, 54u, 55u, 56u, 57u, 58u, 59u, 61u, 62u,
);

@group(0) @binding(0) var<storage, read_write> result: array<u32>;
@group(0) @binding(1) var<storage, read_write> control: array<u32>;
@group(0) @binding(2) var<storage, read> grid: array<u32>;
@group(0) @binding(3) var<storage, read_write> record: array<u32>;
@group(0) @binding(4) var<storage, read_write> payload: array<u32>;
@group(0) @binding(5) var<storage, read_write> ldpc: array<u32>;
@group(0) @binding(6) var<storage, read_write> scratch: array<u32>;

fn control_at(field: u32) -> u32 { return CONTROL_BASE + field; }

fn host_result_base() -> u32 {
    let mapped = control[control_at(CONTROL_HOST_POOL)];
    if mapped == 0u {
        return control[control_at(CONTROL_ROOT_SLOT)] * RESULT_WORDS;
    }
    return RESULT_SECONDARY_BASE + (mapped - 1u) * RESULT_WORDS;
}

fn fail() {
    let root = control[control_at(CONTROL_ROOT_SLOT)] * RESULT_WORDS;
    result[root + RESULT_SECONDARY_STATE] = STATE_FAILED;
    control[control_at(CONTROL_POOL_COUNT)] = control[control_at(CONTROL_POOL_START)];
    control[control_at(CONTROL_ACTIVE)] = 0u;
    payload[PAYLOAD_ADMISSION] = ADMISSION_REJECTED;
    ldpc[LDPC_ADMISSION] = ADMISSION_REJECTED;
}

fn module_rgb(x: i32, y: i32, width: i32) -> vec3<u32> {
    let word = grid[GRID_MODULES + u32(y * width + x)];
    return vec3<u32>(word & 0xffu, (word >> 8u) & 0xffu, (word >> 16u) & 0xffu);
}

fn palette_at(copy: u32, color: u32, colors: u32) -> u32 {
    return RECORD_PALETTE + (copy * colors + color) * 3u;
}

fn palette_rgb(copy: u32, color: u32, colors: u32) -> vec3<u32> {
    let at = palette_at(copy, color, colors);
    return vec3<u32>(record[at], record[at + 1u], record[at + 2u]);
}

fn put_palette(copy: u32, color: u32, colors: u32, rgb: vec3<u32>) {
    let at = palette_at(copy, color, colors);
    record[at] = rgb.x;
    record[at + 1u] = rgb.y;
    record[at + 2u] = rgb.z;
}

fn palette_position(host: u32, width: i32, height: i32, available: u32, color: u32) -> vec2<i32> {
    var index = color;
    if available > 8u && color >= available / 2u { index -= available / 2u; }
    let base = PALETTE_POS[index];
    var out = base;
    if host == 2u || host == 3u {
        if available > 8u && color >= available / 2u {
            if width > height { out = vec2<i32>(base.y, height - 1 - base.x); }
            else { out = vec2<i32>(width - 1 - base.y, base.x); }
        }
    } else if available <= 8u || color < available / 2u {
        if width > height { out = vec2<i32>(base.y, height - 1 - base.x); }
        else { out = vec2<i32>(width - 1 - base.y, base.x); }
    }
    return out;
}

fn pre_v2_palette_position(width: i32, height: i32, color: u32) -> vec2<i32> {
    let base = PALETTE_POS[color / 2u];
    if (color & 1u) == 0u {
        return base;
    }
    if width > height {
        return vec2<i32>(base.y, height - 1 - base.x);
    }
    return vec2<i32>(width - 1 - base.y, base.x);
}

fn bsi_map(index: u32, available: u32) -> u32 {
    if available == 16u { return BSI_MAP_16[index]; }
    if available == 32u { return BSI_MAP_32[index]; }
    return BSI_MAP_64[index];
}

fn deinterleave(colors: u32, available: u32) {
    if available < 16u { return; }
    for (var copy = 0u; copy < 2u; copy += 1u) {
        let base = palette_at(copy, 0u, colors);
        for (var at = 0u; at < available * 3u; at += 1u) { scratch[at] = record[base + at]; }
        for (var observed = 0u; observed < available; observed += 1u) {
            let canonical = bsi_map(observed, available);
            for (var channel = 0u; channel < 3u; channel += 1u) {
                record[base + canonical * 3u + channel] = scratch[observed * 3u + channel];
            }
        }
    }
}

fn palette_byte(at: u32) -> u32 { return record[RECORD_PALETTE + at]; }
fn put_palette_byte(at: u32, value: u32) { record[RECORD_PALETTE + at] = value; }
fn lerp_byte(a: u32, b: u32, wa: u32, wb: u32) -> u32 { return (a * wa + b * wb) / (wa + wb); }
fn copy_palette(dst: u32, src: u32, count: u32) {
    for (var at = 0u; at < count; at += 1u) { put_palette_byte(dst + at, palette_byte(src + at)); }
}

fn interpolate_block(offset: u32, span: u32) {
    for (var at = 0u; at < span; at += 1u) {
        put_palette_byte(offset + span + at, lerp_byte(palette_byte(offset + at), palette_byte(offset + 2u * span + at), 1u, 1u));
    }
    for (var at = 0u; at < span; at += 1u) {
        let lo = palette_byte(offset + 2u * span + at);
        let hi = palette_byte(offset + 5u * span + at);
        put_palette_byte(offset + 3u * span + at, lerp_byte(lo, hi, 2u, 1u));
        put_palette_byte(offset + 4u * span + at, lerp_byte(lo, hi, 1u, 2u));
    }
    for (var at = 0u; at < span; at += 1u) {
        put_palette_byte(offset + 6u * span + at, lerp_byte(palette_byte(offset + 5u * span + at), palette_byte(offset + 7u * span + at), 1u, 1u));
    }
}

fn expand_subblock(dst: u32, src: u32) {
    copy_palette(dst + 84u, src + 36u, 12u);
    copy_palette(dst + 60u, src + 24u, 12u);
    copy_palette(dst + 24u, src + 12u, 12u);
    copy_palette(dst, src, 12u);
    for (var at = 0u; at < 12u; at += 1u) {
        put_palette_byte(dst + 12u + at, lerp_byte(palette_byte(dst + at), palette_byte(dst + 24u + at), 1u, 1u));
        put_palette_byte(dst + 36u + at, lerp_byte(palette_byte(dst + 24u + at), palette_byte(dst + 60u + at), 2u, 1u));
        put_palette_byte(dst + 48u + at, lerp_byte(palette_byte(dst + at), palette_byte(dst + 60u + at), 1u, 2u));
        put_palette_byte(dst + 72u + at, lerp_byte(palette_byte(dst + 60u + at), palette_byte(dst + 84u + at), 1u, 1u));
    }
}

fn interpolate(colors: u32) {
    if colors != 128u && colors != 256u { return; }
    for (var copy = 0u; copy < 2u; copy += 1u) {
        let offset = colors * 3u * copy;
        if colors == 128u {
            copy_palette(offset + 336u, offset + 144u, 48u);
            copy_palette(offset + 240u, offset + 96u, 48u);
            copy_palette(offset + 96u, offset + 48u, 48u);
            interpolate_block(offset, 48u);
        } else {
            expand_subblock(offset + 672u, offset + 144u);
            expand_subblock(offset + 480u, offset + 96u);
            expand_subblock(offset + 192u, offset + 48u);
            expand_subblock(offset, offset);
            interpolate_block(offset, 96u);
        }
    }
}

fn put_f32(at: u32, value: f32) { record[at] = bitcast<u32>(value); }

fn normalize(colors: u32) {
    if colors > 8u { return; }
    for (var copy = 0u; copy < 2u; copy += 1u) {
        for (var color = 0u; color < colors; color += 1u) {
            let rgb = palette_rgb(copy, color, colors);
            let maximum = max(rgb.x, max(rgb.y, rgb.z));
            let out = RECORD_NORMALIZED + (copy * colors + color) * 4u;
            if maximum == 0u {
                for (var at = 0u; at < 4u; at += 1u) { record[out + at] = 0u; }
            } else {
                put_f32(out, f32(rgb.x) / f32(maximum));
                put_f32(out + 1u, f32(rgb.y) / f32(maximum));
                put_f32(out + 2u, f32(rgb.z) / f32(maximum));
                put_f32(out + 3u, f32(rgb.x + rgb.y + rgb.z) / (3.0 * 255.0));
            }
        }
        var low = vec3<u32>(0u);
        var high = vec3<u32>(0u);
        if colors == 2u {
            low = palette_rgb(copy, 0u, colors);
            high = palette_rgb(copy, 1u, colors);
        } else if colors == 4u {
            let c0 = palette_rgb(copy, 0u, colors); let c1 = palette_rgb(copy, 1u, colors);
            let c2 = palette_rgb(copy, 2u, colors); let c3 = palette_rgb(copy, 3u, colors);
            low = vec3<u32>(max(c0.x, c1.x), max(c0.y, c2.y), max(c2.z, c3.z));
            high = vec3<u32>(min(c2.x, c3.x), min(c1.y, c3.y), min(c0.z, c1.z));
        } else {
            let c0 = palette_rgb(copy, 0u, colors); let c1 = palette_rgb(copy, 1u, colors);
            let c2 = palette_rgb(copy, 2u, colors); let c3 = palette_rgb(copy, 3u, colors);
            let c4 = palette_rgb(copy, 4u, colors); let c5 = palette_rgb(copy, 5u, colors);
            let c6 = palette_rgb(copy, 6u, colors); let c7 = palette_rgb(copy, 7u, colors);
            low = vec3<u32>(max(max(c0.x, c1.x), max(c2.x, c3.x)), max(max(c0.y, c1.y), max(c4.y, c5.y)), max(max(c0.z, c2.z), max(c4.z, c6.z)));
            high = vec3<u32>(min(min(c4.x, c5.x), min(c6.x, c7.x)), min(min(c2.y, c3.y), min(c6.y, c7.y)), min(min(c1.z, c3.z), min(c5.z, c7.z)));
        }
        let out = RECORD_THRESHOLDS + copy * 3u;
        put_f32(out, f32(low.x + high.x) / 2.0);
        put_f32(out + 1u, f32(low.y + high.y) / 2.0);
        put_f32(out + 2u, f32(low.z + high.z) / 2.0);
    }
}

fn palette_evidence(colors: u32) -> vec2<f32> {
    var disagreement = 0.0;
    for (var color = 0u; color < colors; color += 1u) {
        disagreement += distance(vec3<f32>(palette_rgb(0u, color, colors)), vec3<f32>(palette_rgb(1u, color, colors)));
    }
    disagreement /= f32(colors);
    var separation = 3.402823e38;
    for (var a = 0u; a < colors; a += 1u) {
        let mean_a = floor(0.5 * vec3<f32>(palette_rgb(0u, a, colors) + palette_rgb(1u, a, colors)));
        for (var b = a + 1u; b < colors; b += 1u) {
            let mean_b = floor(0.5 * vec3<f32>(palette_rgb(0u, b, colors) + palette_rgb(1u, b, colors)));
            separation = min(separation, distance(mean_a, mean_b));
        }
    }
    return vec2<f32>(separation, disagreement);
}

@compute @workgroup_size(1)
fn main() {
    if control[control_at(CONTROL_ACTIVE)] == 0u { return; }
    if record[RECORD_STATUS] != STATUS_OK || grid[0] == 0u { fail(); return; }
    for (var at = 0u; at < PAYLOAD_WORDS; at += 1u) { payload[at] = 0u; }
    let colors = record[RECORD_COLORS];
    let width = i32(record[RECORD_VERSION_X] * 4u + 17u);
    let height = i32(record[RECORD_VERSION_Y] * 4u + 17u);
    let available = min(colors, 64u);
    let host = control[control_at(CONTROL_HOST_POSITION)];
    let pre_v2 = result[host_result_base() + RESULT_PROFILE] == PROFILE_PRE_V2_C;
    for (var color = 0u; color < available; color += 1u) {
        let position = select(
            palette_position(host, width, height, available, color),
            pre_v2_palette_position(width, height, color),
            pre_v2,
        );
        let opposite = vec2<i32>(width - 1 - position.x, height - 1 - position.y);
        if position.x < 0 || position.y < 0 || position.x >= width || position.y >= height ||
            opposite.x < 0 || opposite.y < 0 || opposite.x >= width || opposite.y >= height {
            fail();
            return;
        }
        put_palette(0u, color, colors, module_rgb(position.x, position.y, width));
        put_palette(1u, color, colors, module_rgb(opposite.x, opposite.y, width));
    }
    if !pre_v2 {
        deinterleave(colors, available);
    }
    interpolate(colors);
    normalize(colors);

    payload[PAYLOAD_SIDE_X] = u32(width);
    payload[PAYLOAD_SIDE_Y] = u32(height);
    payload[PAYLOAD_META_MODULES] = select(record[RECORD_MODULES], 0u, pre_v2);
    payload[PAYLOAD_COLORS] = colors;
    payload[PAYLOAD_BITS] = record[RECORD_NC] + 1u;
    payload[PAYLOAD_MASK] = record[RECORD_MASK];
    payload[PAYLOAD_AP_NUM_X] = host;
    payload[PAYLOAD_AP_NUM_Y] = 0u;
    payload[PAYLOAD_GENERATOR] = 1u;
    payload[PAYLOAD_COPIES] = 2u;
    payload[PAYLOAD_SYMBOL_TYPE] = 1u;
    payload[PAYLOAD_WC] = record[RECORD_ECL_X];
    payload[PAYLOAD_WR] = record[RECORD_ECL_Y];
    payload[PAYLOAD_LAYOUT] = 1u;
    payload[PAYLOAD_GROSS_BITS] = 0u;
    payload[PAYLOAD_DATA_MODULES] = 0u;
    payload[PAYLOAD_NET_BITS] = 0u;
    for (var at = 0u; at < 6u; at += 1u) { payload[PAYLOAD_THRESHOLDS + at] = record[RECORD_THRESHOLDS + at]; }
    if colors <= 8u {
        for (var at = 0u; at < colors * 2u * 4u; at += 1u) { payload[PAYLOAD_NORMALIZED + at] = record[RECORD_NORMALIZED + at]; }
    } else {
        for (var at = 0u; at < colors * 2u * 3u; at += 1u) { payload[PAYLOAD_PALETTE_BYTES + at] = record[RECORD_PALETTE + at]; }
    }
    if colors == 8u {
        for (var copy = 0u; copy < 2u; copy += 1u) {
            let black = palette_rgb(copy, 0u, colors);
            let white = palette_rgb(copy, 7u, colors);
            payload[PAYLOAD_EXTREMES + copy * 2u] = black.x + black.y + black.z;
            payload[PAYLOAD_EXTREMES + copy * 2u + 1u] = white.x + white.y + white.z;
        }
    }
    let evidence = palette_evidence(colors);
    payload[PAYLOAD_PALETTE_SEPARATION] = bitcast<u32>(evidence.x);
    payload[PAYLOAD_PALETTE_DISAGREEMENT] = bitcast<u32>(evidence.y);
    let admission = select(ADMISSION_REJECTED, ADMISSION_OPEN,
        record[RECORD_SYNDROME_1] == 0u && record[RECORD_SYNDROME_2] == 0u);
    payload[PAYLOAD_ADMISSION] = admission;
    ldpc[LDPC_ADMISSION] = admission;
}
