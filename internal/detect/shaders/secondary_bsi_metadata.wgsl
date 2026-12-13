// Interprets a canonical BSI secondary metadata strip in resident memory.
// Each dispatch advances one dependency boundary around the shared hard LDPC
// corrector; no sampled module or decoded field crosses to the host.

override MIN_SIDE_VERSION: u32;
override MAX_SIDE_VERSION: u32;
override MIN_COL_WEIGHT: u32;
override MIN_ROW_WEIGHT: u32;
override BSI_MAX_ROW_WEIGHT: u32;
override EVIDENCE_INITIAL: u32;
override EVIDENCE_CORRECTIONS: u32;

const PROFILE_BSI: u32 = 3u;
const METADATA_BATCH_FLAG: u32 = 0x10000u;
const METADATA_SECONDARY_FLAG: u32 = 0x20000u;

const STATUS_OK: u32 = 0u;
const STATUS_FAILED: u32 = 3u;
const STATUS_ECC_ORDER: u32 = 5u;

const CONTROL_ROOT_SLOT: u32 = 1u;
const CONTROL_POOL_SLOT: u32 = 5u;
const CONTROL_HOST_POSITION: u32 = 7u;
const CONTROL_HOST_POOL: u32 = 8u;
const CONTROL_ACTIVE: u32 = 15u;
const CONTROL_STAGE: u32 = 44u;

const STAGE_PART1: u32 = 0u;
const STAGE_PART2: u32 = 1u;
const STAGE_PART3: u32 = 2u;
const STAGE_FINISH: u32 = 3u;

const RESULT_NC: u32 = 5u;
const RESULT_COLORS: u32 = 6u;
const RESULT_VERSION_X: u32 = 7u;
const RESULT_VERSION_Y: u32 = 8u;
const RESULT_ECL_X: u32 = 9u;
const RESULT_ECL_Y: u32 = 10u;
const RESULT_MASK: u32 = 11u;

const GRID_MODULES: u32 = 1u;
const SAMPLE_METADATA_CONTROL: u32 = 27u;

const RECORD_STATUS: u32 = METADATA_RECORD_STATUS;
const RECORD_MODULES: u32 = METADATA_RECORD_MODULES;
const RECORD_WALK_X: u32 = METADATA_RECORD_WALK_X;
const RECORD_WALK_Y: u32 = METADATA_RECORD_WALK_Y;
const RECORD_NC: u32 = METADATA_RECORD_NC;
const RECORD_COLORS: u32 = METADATA_RECORD_COLORS;
const RECORD_VERSION_X: u32 = METADATA_RECORD_VERSION_X;
const RECORD_VERSION_Y: u32 = METADATA_RECORD_VERSION_Y;
const RECORD_ECL_X: u32 = METADATA_RECORD_ECL_X;
const RECORD_ECL_Y: u32 = METADATA_RECORD_ECL_Y;
const RECORD_MASK: u32 = METADATA_RECORD_MASK;
const RECORD_FLAGS: u32 = METADATA_RECORD_FLAGS;
const RECORD_SYNDROME_1: u32 = METADATA_RECORD_SYNDROME_1;
const RECORD_SYNDROME_2: u32 = METADATA_RECORD_SYNDROME_2;
const RECORD_PART1_INITIAL: u32 = METADATA_RECORD_PART1_INITIAL;
const RECORD_PART1_CORRECTIONS: u32 = METADATA_RECORD_PART1_CORRECTIONS;
const RECORD_PALETTE: u32 = METADATA_RECORD_PALETTE;
const RECORD_NORMALIZED: u32 = METADATA_RECORD_NORMALIZED;
const RECORD_THRESHOLDS: u32 = METADATA_RECORD_THRESHOLDS;
const RECORD_PART2_INITIAL: u32 = METADATA_RECORD_PART2_INITIAL;
const RECORD_PART2_CORRECTIONS: u32 = METADATA_RECORD_PART2_CORRECTIONS;
const RECORD_SYNDROME_3: u32 = METADATA_RECORD_SYNDROME_3;
const RECORD_DOCKED_POSITION: u32 = METADATA_RECORD_DOCKED_POSITION;
const RECORD_PART3_GROSS: u32 = METADATA_RECORD_PART3_GROSS;
const RECORD_PENDING_VALUE: u32 = METADATA_RECORD_PENDING_VALUE;
const RECORD_PENDING_BITS: u32 = METADATA_RECORD_PENDING_BITS;
const RECORD_WORDS: u32 = METADATA_RECORD_WORDS;

const PALETTE_POS = array<vec2<i32>, 8>(
    vec2<i32>(4, 5), vec2<i32>(4, 6), vec2<i32>(4, 7), vec2<i32>(4, 8),
    vec2<i32>(4, 9), vec2<i32>(4, 10), vec2<i32>(4, 11), vec2<i32>(4, 12),
);

@group(0) @binding(0) var<storage, read> result: array<u32>;
@group(0) @binding(1) var<storage, read> control: array<u32>;
@group(0) @binding(2) var<storage, read> grid: array<u32>;
@group(0) @binding(3) var<storage, read_write> bits: array<u32>;
@group(0) @binding(4) var<storage, read> net: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> record: array<u32>;
@group(0) @binding(6) var<storage, read_write> sample: array<u32>;

fn control_at(field: u32) -> u32 { return CONTROL_BASE + field; }

fn host_base() -> u32 {
    let mapped = control[control_at(CONTROL_HOST_POOL)];
    if mapped == 0u {
        return control[control_at(CONTROL_ROOT_SLOT)] * RESULT_WORDS;
    }
    return RESULT_SECONDARY_BASE + (mapped - 1u) * RESULT_WORDS;
}

fn module_rgb(position: vec2<i32>) -> vec3<u32> {
    let at = u32(position.y) * 5u + u32(position.x);
    let word = grid[GRID_MODULES + at];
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

fn put_f32(at: u32, value: f32) { record[at] = bitcast<u32>(value); }
fn record_f32(at: u32) -> f32 { return bitcast<f32>(record[at]); }

fn normalize_palette(colors: u32, stride: u32) {
    for (var copy = 0u; copy < 2u; copy += 1u) {
        for (var color = 0u; color < colors; color += 1u) {
            let rgb = palette_rgb(copy, color, stride);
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
            low = palette_rgb(copy, 0u, stride);
            high = palette_rgb(copy, 1u, stride);
        } else if colors == 4u {
            let c0 = palette_rgb(copy, 0u, stride);
            let c1 = palette_rgb(copy, 1u, stride);
            let c2 = palette_rgb(copy, 2u, stride);
            let c3 = palette_rgb(copy, 3u, stride);
            low = vec3<u32>(max(c0.x, c1.x), max(c0.y, c2.y), max(c2.z, c3.z));
            high = vec3<u32>(min(c2.x, c3.x), min(c1.y, c3.y), min(c0.z, c1.z));
        } else {
            let c0 = palette_rgb(copy, 0u, stride);
            let c1 = palette_rgb(copy, 1u, stride);
            let c2 = palette_rgb(copy, 2u, stride);
            let c3 = palette_rgb(copy, 3u, stride);
            let c4 = palette_rgb(copy, 4u, stride);
            let c5 = palette_rgb(copy, 5u, stride);
            let c6 = palette_rgb(copy, 6u, stride);
            let c7 = palette_rgb(copy, 7u, stride);
            low = vec3<u32>(
                max(max(c0.x, c1.x), max(c2.x, c3.x)),
                max(max(c0.y, c1.y), max(c4.y, c5.y)),
                max(max(c0.z, c2.z), max(c4.z, c6.z)),
            );
            high = vec3<u32>(
                min(min(c4.x, c5.x), min(c6.x, c7.x)),
                min(min(c2.y, c3.y), min(c6.y, c7.y)),
                min(min(c1.z, c3.z), min(c5.z, c7.z)),
            );
        }
        let out = RECORD_THRESHOLDS + copy * 3u;
        put_f32(out, f32(low.x + high.x) / 2.0);
        put_f32(out + 1u, f32(low.y + high.y) / 2.0);
        put_f32(out + 2u, f32(low.z + high.z) / 2.0);
    }
}

fn classify(rgb_u: vec3<u32>, colors: u32, stride: u32) -> u32 {
    let value = vec3<f32>(rgb_u);
    let threshold = vec3<f32>(
        record_f32(RECORD_THRESHOLDS),
        record_f32(RECORD_THRESHOLDS + 1u),
        record_f32(RECORD_THRESHOLDS + 2u),
    );
    if value.x < threshold.x && value.y < threshold.y && value.z < threshold.z {
        return 0u;
    }
    let maximum = max(1.0, max(value.x, max(value.y, value.z)));
    let normalized = value / maximum;
    var closest = 4.0;
    var selected = 0u;
    for (var color = 0u; color < colors; color += 1u) {
        let at = RECORD_NORMALIZED + color * 4u;
        let delta = vec3<f32>(record_f32(at), record_f32(at + 1u), record_f32(at + 2u)) - normalized;
        let distance = dot(delta, delta);
        if distance < closest {
            closest = distance;
            selected = color;
        }
    }
    if colors == 8u && (selected == 0u || selected == 7u) {
        let black = palette_rgb(0u, 0u, stride);
        let white = palette_rgb(0u, 7u, stride);
        selected = select(7u, 0u,
            rgb_u.x + rgb_u.y + rgb_u.z <
            (black.x + black.y + black.z + white.x + white.y + white.z) / 2u);
    }
    return selected;
}

fn bits_per_module(colors: u32) -> u32 {
    var bits_out = 0u;
    var value = colors;
    while value > 1u { value >>= 1u; bits_out += 1u; }
    return bits_out;
}

fn advance(position: ptr<function, vec2<i32>>, count: u32) {
    if count == 38u {
        *position = vec2<i32>(2, 5);
    } else if (count & 1u) != 0u {
        (*position).x += 1;
    } else {
        (*position).x -= 1;
        (*position).y += 1;
    }
}

fn read_classified(length: u32, colors: u32, stride: u32, use_pending: bool) -> bool {
    var emitted = 0u;
    var pending = select(0u, record[RECORD_PENDING_BITS], use_pending);
    var pending_value = select(0u, record[RECORD_PENDING_VALUE], use_pending);
    while pending > 0u && emitted < length {
        bits[emitted] = (pending_value >> (pending - 1u)) & 1u;
        emitted += 1u;
        pending -= 1u;
    }
    var position = vec2<i32>(i32(record[RECORD_WALK_X]), i32(record[RECORD_WALK_Y]));
    var taken = record[RECORD_MODULES];
    let per_module = bits_per_module(colors);
    while emitted < length {
        if position.x < 0 || position.x >= 5 || position.y < 0 || position.y >= 20 {
            return false;
        }
        let value = classify(module_rgb(position), colors, stride);
        var consumed = 0u;
        while consumed < per_module && emitted < length {
            bits[emitted] = (value >> (per_module - 1u - consumed)) & 1u;
            emitted += 1u;
            consumed += 1u;
        }
        pending = per_module - consumed;
        pending_value = value & ((1u << pending) - 1u);
        taken += 1u;
        advance(&position, taken);
    }
    record[RECORD_PENDING_BITS] = pending;
    record[RECORD_PENDING_VALUE] = pending_value;
    record[RECORD_MODULES] = taken;
    record[RECORD_WALK_X] = u32(position.x);
    record[RECORD_WALK_Y] = u32(position.y);
    return true;
}

fn message_field(offset: u32, width: u32) -> u32 {
    var value = 0u;
    for (var bit = 0u; bit < width; bit += 1u) {
        value = (value << 1u) | (atomicLoad(&net[1u + offset + bit]) & 1u);
    }
    return value;
}

fn ecl_length(version_x: u32, version_y: u32) -> u32 {
    let maximum = max(version_x, version_y);
    if maximum <= 4u { return 10u; }
    if maximum <= 8u { return 12u; }
    if maximum <= 16u { return 14u; }
    return 16u;
}

fn stage_part1() {
    for (var at = 0u; at < RECORD_WORDS; at += 1u) { record[at] = 0u; }
    record[RECORD_STATUS] = STATUS_FAILED;
    if control[control_at(CONTROL_ACTIVE)] == 0u || grid[0] == 0u { return; }
    let base = host_base();
    let nc = result[base + RESULT_NC];
    let colors = result[base + RESULT_COLORS];
    if nc > 7u || colors != (1u << (nc + 1u)) { return; }
    record[RECORD_STATUS] = STATUS_OK;
    record[RECORD_NC] = nc;
    record[RECORD_COLORS] = colors;
    record[RECORD_VERSION_X] = result[base + RESULT_VERSION_X];
    record[RECORD_VERSION_Y] = result[base + RESULT_VERSION_Y];
    record[RECORD_ECL_X] = result[base + RESULT_ECL_X];
    record[RECORD_ECL_Y] = result[base + RESULT_ECL_Y];
    record[RECORD_MASK] = result[base + RESULT_MASK];
    record[RECORD_WALK_X] = 0u;
    record[RECORD_WALK_Y] = 1u;
    let metadata_colors = min(colors, 8u);
    for (var color = 0u; color < metadata_colors; color += 1u) {
        let rgb = module_rgb(PALETTE_POS[color]);
        put_palette(0u, color, colors, rgb);
        put_palette(1u, color, colors, rgb);
    }
    normalize_palette(metadata_colors, colors);
    if !read_classified(6u, metadata_colors, colors, false) {
        record[RECORD_STATUS] = STATUS_FAILED;
        return;
    }
    sample[SAMPLE_METADATA_CONTROL] = PROFILE_BSI | METADATA_BATCH_FLAG |
        METADATA_SECONDARY_FLAG | (control[control_at(CONTROL_POOL_SLOT)] << 8u);
}

fn stage_part2() {
    if record[RECORD_STATUS] != STATUS_OK { return; }
    record[RECORD_SYNDROME_1] = atomicLoad(&net[0]);
    record[RECORD_PART1_INITIAL] = atomicLoad(&net[EVIDENCE_INITIAL]);
    record[RECORD_PART1_CORRECTIONS] = atomicLoad(&net[EVIDENCE_CORRECTIONS]);
    if record[RECORD_SYNDROME_1] != 0u {
        record[RECORD_STATUS] = STATUS_FAILED;
        return;
    }
    let ss = message_field(0u, 1u);
    let se = message_field(1u, 1u);
    let sf = message_field(2u, 1u);
    record[RECORD_FLAGS] = ss | (se << 1u) | (sf << 2u);
    let length = (ss * 5u + sf * 3u) * 2u;
    record[RECORD_PART3_GROSS] = length;
    let colors = min(record[RECORD_COLORS], 8u);
    if length != 0u && !read_classified(length, colors, record[RECORD_COLORS], true) {
        record[RECORD_STATUS] = STATUS_FAILED;
    }
}

fn stage_part3() {
    if record[RECORD_STATUS] != STATUS_OK { return; }
    let gross = record[RECORD_PART3_GROSS];
    if gross != 0u {
        record[RECORD_SYNDROME_2] = atomicLoad(&net[0]);
        record[RECORD_PART2_INITIAL] = atomicLoad(&net[EVIDENCE_INITIAL]);
        record[RECORD_PART2_CORRECTIONS] = atomicLoad(&net[EVIDENCE_CORRECTIONS]);
        if record[RECORD_SYNDROME_2] != 0u {
            record[RECORD_STATUS] = STATUS_FAILED;
            return;
        }
    }
    let flags = record[RECORD_FLAGS];
    let ss = flags & 1u;
    let se = (flags >> 1u) & 1u;
    let sf = (flags >> 2u) & 1u;
    var offset = 0u;
    if ss != 0u {
        let version = message_field(offset, 5u) + 1u;
        let host = control[control_at(CONTROL_HOST_POSITION)];
        if host == 2u || host == 3u {
            record[RECORD_VERSION_X] = version;
        } else {
            record[RECORD_VERSION_Y] = version;
        }
        offset += 5u;
    }
    if sf != 0u {
        let host = control[control_at(CONTROL_HOST_POSITION)];
        var docked = 0u;
        var input = 0u;
        for (var position = 0u; position < 4u; position += 1u) {
            if position != host {
                docked |= message_field(offset + input, 1u) << (3u - position);
                input += 1u;
            }
        }
        record[RECORD_DOCKED_POSITION] = docked;
    }
    let length = select(0u, ecl_length(record[RECORD_VERSION_X], record[RECORD_VERSION_Y]) * 2u, se != 0u);
    record[RECORD_PART3_GROSS] = length;
    let colors = min(record[RECORD_COLORS], 8u);
    if length != 0u && !read_classified(length, colors, record[RECORD_COLORS], true) {
        record[RECORD_STATUS] = STATUS_FAILED;
    }
}

fn stage_finish() {
    if record[RECORD_STATUS] != STATUS_OK { return; }
    let gross = record[RECORD_PART3_GROSS];
    if gross != 0u {
        record[RECORD_SYNDROME_3] = atomicLoad(&net[0]);
        record[RECORD_SYNDROME_2] |= record[RECORD_SYNDROME_3];
        record[RECORD_PART2_INITIAL] += atomicLoad(&net[EVIDENCE_INITIAL]);
        record[RECORD_PART2_CORRECTIONS] += atomicLoad(&net[EVIDENCE_CORRECTIONS]);
        if record[RECORD_SYNDROME_3] != 0u {
            record[RECORD_STATUS] = STATUS_FAILED;
            return;
        }
        let net_length = gross / 2u;
        let half = net_length / 2u;
        record[RECORD_ECL_X] = message_field(0u, half) + MIN_COL_WEIGHT;
        record[RECORD_ECL_Y] = message_field(half, half) + MIN_ROW_WEIGHT;
    }
    let vx = record[RECORD_VERSION_X];
    let vy = record[RECORD_VERSION_Y];
    let wc = record[RECORD_ECL_X];
    let wr = record[RECORD_ECL_Y];
    if vx < MIN_SIDE_VERSION || vx > MAX_SIDE_VERSION ||
        vy < MIN_SIDE_VERSION || vy > MAX_SIDE_VERSION ||
        wc < MIN_COL_WEIGHT || wc >= wr || wr > BSI_MAX_ROW_WEIGHT {
        record[RECORD_STATUS] = STATUS_ECC_ORDER;
    }
}

@compute @workgroup_size(1)
fn main() {
    switch control[control_at(CONTROL_STAGE)] {
        case STAGE_PART1: { stage_part1(); }
        case STAGE_PART2: { stage_part2(); }
        case STAGE_PART3: { stage_part3(); }
        case STAGE_FINISH: { stage_finish(); }
        default: {}
    }
}
