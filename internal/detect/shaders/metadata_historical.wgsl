// Interprets the BSI-era primary metadata formats without returning the sampled
// grid to the host. One serial lane runs each selected stage because the strip
// walk, palette construction, and corrected fields are inherently ordered.

override SIDE_BASE: u32;
override SIDE_STEP: u32;
override MIN_SIDE_VERSION: u32;
override MAX_SIDE_VERSION: u32;
override ERROR_CORRECTION_BITS: u32;
override MIN_COL_WEIGHT: u32;
override MIN_ROW_WEIGHT: u32;
override METADATA_PARAM_MAX_ROW_WEIGHT: u32;
override EVIDENCE_INITIAL: u32;
override EVIDENCE_CORRECTIONS: u32;

const PROFILE_BSI: u32 = 3u;
const PROFILE_PRE_V2_C: u32 = 4u;

const STAGE_PART1: u32 = 3u;
const STAGE_PALETTE: u32 = 4u;
const STAGE_PART2: u32 = 5u;
const STAGE_PART3: u32 = 6u;
const STAGE_FINISH: u32 = 7u;

const STATUS_OK: u32 = 0u;
const STATUS_DEFAULT: u32 = 1u;
const STATUS_FAILED: u32 = 3u;
const STATUS_SIZE_MISMATCH: u32 = 4u;
const STATUS_ECC_ORDER: u32 = 5u;

const GRID_MODULES: u32 = 1u;
const PARAM_SIDE_X: u32 = 0u;
const PARAM_SIDE_Y: u32 = 1u;
const PARAM_DEFAULT_NC: u32 = 2u;
const PARAM_DEFAULT_WC: u32 = 4u;
const PARAM_DEFAULT_WR: u32 = 5u;
const PARAM_DEFAULT_MASK: u32 = 6u;
const PARAM_STAGE: u32 = 7u;
const PARAM_PROFILE: u32 = METADATA_PARAM_PROFILE;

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
const RECORD_PART3_INITIAL: u32 = METADATA_RECORD_PART3_INITIAL;
const RECORD_PART3_CORRECTIONS: u32 = METADATA_RECORD_PART3_CORRECTIONS;
const RECORD_DOCKED_POSITION: u32 = METADATA_RECORD_DOCKED_POSITION;
const RECORD_PART3_GROSS: u32 = METADATA_RECORD_PART3_GROSS;
const RECORD_PENDING_VALUE: u32 = METADATA_RECORD_PENDING_VALUE;
const RECORD_PENDING_BITS: u32 = METADATA_RECORD_PENDING_BITS;

const METADATA_START: vec2<i32> = vec2<i32>(6, 1);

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

@group(0) @binding(0) var<storage, read> params: array<u32>;
@group(0) @binding(1) var<storage, read> grid: array<u32>;
@group(0) @binding(2) var<storage, read_write> bits: array<u32>;
@group(0) @binding(3) var<storage, read> net: array<u32>;
@group(0) @binding(4) var<storage, read_write> record: array<u32>;
@group(0) @binding(5) var<storage, read> evidence: array<atomic<u32>>;

fn valid(position: vec2<i32>) -> bool {
    return position.x >= 0 && position.y >= 0 &&
        position.x < i32(params[PARAM_SIDE_X]) && position.y < i32(params[PARAM_SIDE_Y]);
}

fn module_rgb(position: vec2<i32>) -> vec3<u32> {
    let at = u32(position.y) * params[PARAM_SIDE_X] + u32(position.x);
    let word = grid[GRID_MODULES + at];
    return vec3<u32>(word & 0xffu, (word >> 8u) & 0xffu, (word >> 16u) & 0xffu);
}

fn advance(position: ptr<function, vec2<i32>>, count: i32) {
    let width = i32(params[PARAM_SIDE_X]);
    let height = i32(params[PARAM_SIDE_Y]);
    let phase = count % 4;
    if phase == 0 || phase == 2 {
        (*position).y = height - 1 - (*position).y;
    }
    if phase == 1 || phase == 3 {
        (*position).x = width - 1 - (*position).x;
    }
    if phase == 0 {
        if count <= 20 || (count >= 44 && count <= 68) ||
            (count >= 96 && count <= 124) || (count >= 156 && count <= 172) {
            (*position).y += 1;
        } else if (count > 20 && count < 44) || (count > 68 && count < 96) ||
            (count > 124 && count < 156) {
            (*position).x -= 1;
        }
    }
    if count == 44 || count == 96 || count == 156 {
        let swap = (*position).x;
        (*position).x = (*position).y;
        (*position).y = swap;
    }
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

fn put_f32(at: u32, value: f32) {
    record[at] = bitcast<u32>(value);
}

fn record_f32(at: u32) -> f32 {
    return bitcast<f32>(record[at]);
}

fn decode_module_nc(rgb_u: vec3<u32>) -> u32 {
    let rgb = vec3<f32>(rgb_u);
    if rgb.x < 80.0 && rgb.y < 80.0 && rgb.z < 80.0 {
        return 0u;
    }
    var channel = array<f32, 3>(rgb.x, rgb.y, rgb.z);
    let mean = (rgb.x + rgb.y + rgb.z) / 3.0;
    let spread = rgb - vec3<f32>(mean);
    let variance = dot(spread, spread) / 3.0;
    var lo = 0u;
    var mid = 1u;
    var hi = 2u;
    if channel[lo] > channel[hi] {
        let swap = lo; lo = hi; hi = swap;
    }
    if channel[lo] > channel[mid] {
        let swap = lo; lo = mid; mid = swap;
    }
    if channel[mid] > channel[hi] {
        let swap = mid; mid = hi; hi = swap;
    }
    if sqrt(variance) / channel[hi] <= 0.08 {
        return 7u;
    }
    var value = array<u32, 3>(0u, 0u, 0u);
    value[hi] = 1u;
    if channel[mid] / channel[lo] > channel[hi] / channel[mid] {
        value[mid] = 1u;
    }
    return (value[0] << 2u) + (value[1] << 1u) + value[2];
}

fn physical_copy(corner: u32) -> u32 {
    if params[PARAM_SIDE_X] > params[PARAM_SIDE_Y] {
        return array<u32, 4>(0u, 1u, 1u, 0u)[corner];
    }
    return array<u32, 4>(0u, 0u, 1u, 1u)[corner];
}

fn bsi_palette_position(color: u32) -> vec2<i32> {
    switch color {
        case 0u: { return vec2<i32>(4, 1); }
        case 1u: { return vec2<i32>(4, 2); }
        case 2u: { return vec2<i32>(5, 1); }
        case 3u: { return vec2<i32>(5, 2); }
        case 4u: { return vec2<i32>(2, 4); }
        case 5u: { return vec2<i32>(2, 5); }
        case 6u: { return vec2<i32>(1, 4); }
        default: { return vec2<i32>(1, 5); }
    }
}

fn nearest_corner(x: u32, y: u32) -> u32 {
    let side_x = i32(params[PARAM_SIDE_X]);
    let side_y = i32(params[PARAM_SIDE_Y]);
    let px = array<i32, 4>(6, side_x - 7, side_x - 7, 6);
    let py = array<i32, 4>(3, 3, side_y - 4, side_y - 4);
    var best = sqrt(f32(side_x * side_x + side_y * side_y));
    var chosen = 0u;
    for (var corner = 0u; corner < 4u; corner += 1u) {
        let dx = f32(i32(x) - px[corner]);
        let dy = f32(i32(y) - py[corner]);
        let distance = sqrt(dx * dx + dy * dy);
        if distance < best {
            best = distance;
            chosen = corner;
        }
    }
    return chosen;
}

fn normalize_palette(colors: u32, stride: u32) {
    for (var copy = 0u; copy < 2u; copy += 1u) {
        for (var color = 0u; color < min(colors, 8u); color += 1u) {
            let rgb = palette_rgb(copy, color, stride);
            let maximum = max(rgb.x, max(rgb.y, rgb.z));
            let out = RECORD_NORMALIZED + (copy * min(colors, 8u) + color) * 4u;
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
        } else if colors == 8u {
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

fn classify(rgb: vec3<u32>, x: u32, y: u32, colors: u32, stride: u32) -> u32 {
    let copy = physical_copy(nearest_corner(x, y));
    if colors > 8u {
        let value = vec3<f32>(rgb);
        var closest = 3.0 * 255.0 * 255.0 + 1.0;
        var selected = 0u;
        for (var color = 0u; color < colors; color += 1u) {
            let delta = vec3<f32>(palette_rgb(copy, color, stride)) - value;
            let distance = dot(delta, delta);
            if distance < closest {
                closest = distance;
                selected = color;
            }
        }
        return selected;
    }
    let threshold = vec3<f32>(
        record_f32(RECORD_THRESHOLDS + copy * 3u),
        record_f32(RECORD_THRESHOLDS + copy * 3u + 1u),
        record_f32(RECORD_THRESHOLDS + copy * 3u + 2u),
    );
    let value = vec3<f32>(rgb);
    if value.x < threshold.x && value.y < threshold.y && value.z < threshold.z {
        return 0u;
    }
    let maximum = max(1.0, max(value.x, max(value.y, value.z)));
    let normalized = value / maximum;
    var closest = 4.0;
    var selected = 0u;
    let base = RECORD_NORMALIZED + copy * colors * 4u;
    for (var color = 0u; color < colors; color += 1u) {
        let at = base + color * 4u;
        let delta = vec3<f32>(record_f32(at), record_f32(at + 1u), record_f32(at + 2u)) - normalized;
        let distance = dot(delta, delta);
        if distance < closest {
            closest = distance;
            selected = color;
        }
    }
    if colors == 8u && (selected == 0u || selected == 7u) {
        let black = palette_rgb(copy, 0u, stride);
        let white = palette_rgb(copy, 7u, stride);
        selected = select(7u, 0u,
            rgb.x + rgb.y + rgb.z < (black.x + black.y + black.z + white.x + white.y + white.z) / 2u);
    }
    return selected;
}

fn bits_per_module(colors: u32) -> u32 {
    var count = 0u;
    var value = colors;
    while value > 1u { value >>= 1u; count += 1u; }
    return count;
}

fn copy_palette(dst: u32, src: u32, count: u32) {
    for (var at = 0u; at < count; at += 1u) { record[dst + at] = record[src + at]; }
}

fn lerp_byte(a: u32, b: u32, wa: u32, wb: u32) -> u32 {
    return (a * wa + b * wb) / (wa + wb);
}

fn interpolate_block(offset: u32, span: u32) {
    for (var at = 0u; at < span; at += 1u) {
        record[offset + span + at] = lerp_byte(record[offset + at], record[offset + 2u * span + at], 1u, 1u);
    }
    for (var at = 0u; at < span; at += 1u) {
        let lo = record[offset + 2u * span + at];
        let hi = record[offset + 5u * span + at];
        record[offset + 3u * span + at] = lerp_byte(lo, hi, 2u, 1u);
        record[offset + 4u * span + at] = lerp_byte(lo, hi, 1u, 2u);
    }
    for (var at = 0u; at < span; at += 1u) {
        record[offset + 6u * span + at] = lerp_byte(record[offset + 5u * span + at], record[offset + 7u * span + at], 1u, 1u);
    }
}

fn expand_subblock(dst: u32, src: u32) {
    copy_palette(dst + 84u, src + 36u, 12u);
    copy_palette(dst + 60u, src + 24u, 12u);
    copy_palette(dst + 24u, src + 12u, 12u);
    copy_palette(dst, src, 12u);
    for (var at = 0u; at < 12u; at += 1u) {
        record[dst + 12u + at] = lerp_byte(record[dst + at], record[dst + 24u + at], 1u, 1u);
        record[dst + 36u + at] = lerp_byte(record[dst + 24u + at], record[dst + 60u + at], 2u, 1u);
        record[dst + 48u + at] = lerp_byte(record[dst + at], record[dst + 60u + at], 1u, 2u);
        record[dst + 72u + at] = lerp_byte(record[dst + 60u + at], record[dst + 84u + at], 1u, 1u);
    }
}

fn interpolate_palette(colors: u32) {
    if colors != 128u && colors != 256u { return; }
    for (var copy = 0u; copy < 2u; copy += 1u) {
        let offset = RECORD_PALETTE + colors * 3u * copy;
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

fn read_pre_palette(reset: bool) -> bool {
    let colors = record[RECORD_COLORS];
    var position = vec2<i32>(i32(record[RECORD_WALK_X]), i32(record[RECORD_WALK_Y]));
    var taken = record[RECORD_MODULES];
    if reset {
        position = vec2<i32>(METADATA_START.x, METADATA_START.y);
        taken = 0u;
    }
    var copy = select(0u, 1u, taken != 0u);
    let switch_on_odd = params[PARAM_SIDE_X] > params[PARAM_SIDE_Y];
    var color = 0i;
    var counter = 0u;
    let available = min(colors, 64u);
    while color < i32(available) {
        if !valid(position) { return false; }
        put_palette(copy, u32(color), colors, module_rgb(position));
        taken += 1u;
        advance(&position, i32(taken));
        counter += 1u;
        switch counter % 4u {
            case 1u: { color += 1; if switch_on_odd { copy = 1u - copy; } }
            case 2u: { color -= 1; if !switch_on_odd { copy = 1u - copy; } }
            case 3u: { color += 1; if switch_on_odd { copy = 1u - copy; } }
            default: { color += 1; if !switch_on_odd { copy = 1u - copy; } }
        }
    }
    record[RECORD_MODULES] = taken;
    record[RECORD_WALK_X] = u32(position.x);
    record[RECORD_WALK_Y] = u32(position.y);
    interpolate_palette(colors);
    normalize_palette(colors, colors);
    return true;
}

fn load_pre_default() {
    record[RECORD_STATUS] = STATUS_DEFAULT;
    record[RECORD_NC] = params[PARAM_DEFAULT_NC];
    record[RECORD_COLORS] = 1u << (params[PARAM_DEFAULT_NC] + 1u);
    record[RECORD_DOCKED_POSITION] = 0u;
    record[RECORD_PART3_GROSS] = 12u;
    if !read_pre_palette(true) { record[RECORD_STATUS] = STATUS_FAILED; }
}

fn read_bsi_first_palette() -> bool {
    let colors = record[RECORD_COLORS];
    let available = min(colors, 8u);
    let width = i32(params[PARAM_SIDE_X]);
    let height = i32(params[PARAM_SIDE_Y]);
    for (var color = 0u; color < available; color += 1u) {
        let first = bsi_palette_position(color);
        let second = vec2<i32>(width - 1 - first.x, height - 7 + first.y);
        if !valid(first) || !valid(second) { return false; }
        put_palette(0u, color, colors, module_rgb(first));
        put_palette(1u, color, colors, module_rgb(second));
    }
    normalize_palette(available, colors);
    return true;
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
        if !valid(position) { return false; }
        let value = classify(module_rgb(position), u32(position.x), u32(position.y), colors, stride);
        var consumed = 0u;
        while consumed < per_module && emitted < length {
            bits[emitted] = (value >> (per_module - 1u - consumed)) & 1u;
            emitted += 1u;
            consumed += 1u;
        }
        pending = per_module - consumed;
        pending_value = value & ((1u << pending) - 1u);
        taken += 1u;
        advance(&position, i32(taken));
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
        value = (value << 1u) | (net[1u + offset + bit] & 1u);
    }
    return value;
}

fn stage_part1() {
    record[RECORD_STATUS] = STATUS_OK;
    record[RECORD_MODULES] = 0u;
    record[RECORD_SYNDROME_1] = 1u;
    record[RECORD_SYNDROME_2] = 1u;
    record[RECORD_SYNDROME_3] = 1u;
    record[RECORD_PART1_INITIAL] = 0u;
    record[RECORD_PART1_CORRECTIONS] = 0u;
    record[RECORD_PART2_INITIAL] = 0u;
    record[RECORD_PART2_CORRECTIONS] = 0u;
    record[RECORD_PART3_INITIAL] = 0u;
    record[RECORD_PART3_CORRECTIONS] = 0u;
    record[RECORD_DOCKED_POSITION] = 0u;
    record[RECORD_PENDING_BITS] = 0u;
    if grid[0] == 0u {
        record[RECORD_STATUS] = STATUS_FAILED;
        return;
    }
    var position = vec2<i32>(METADATA_START.x, METADATA_START.y);
    for (var bit = 0u; bit < 6u; bit += 1u) {
        if !valid(position) { record[RECORD_STATUS] = STATUS_FAILED; return; }
        let rgb = module_rgb(position);
        if params[PARAM_PROFILE] == PROFILE_BSI {
            let bright = select(0u, 1u, rgb.x > 100u) + select(0u, 1u, rgb.y > 100u) + select(0u, 1u, rgb.z > 100u);
            bits[bit] = select(0u, 1u, bright > 1u);
        } else {
            let color = decode_module_nc(rgb);
            if color != 0u && color != 7u {
                load_pre_default();
                return;
            }
            bits[bit] = select(0u, 1u, color == 7u);
        }
        let taken = bit + 1u;
        advance(&position, i32(taken));
        record[RECORD_MODULES] = taken;
    }
    record[RECORD_WALK_X] = u32(position.x);
    record[RECORD_WALK_Y] = u32(position.y);
}

fn stage_palette() {
    if record[RECORD_STATUS] != STATUS_OK { return; }
    record[RECORD_SYNDROME_1] = net[0];
    record[RECORD_PART1_INITIAL] = atomicLoad(&evidence[EVIDENCE_INITIAL]);
    record[RECORD_PART1_CORRECTIONS] = atomicLoad(&evidence[EVIDENCE_CORRECTIONS]);
    if net[0] != 0u {
        if params[PARAM_PROFILE] == PROFILE_PRE_V2_C { load_pre_default(); }
        else { record[RECORD_STATUS] = STATUS_FAILED; }
        return;
    }
    let nc = message_field(0u, 3u);
    let colors = 1u << (nc + 1u);
    record[RECORD_NC] = nc;
    record[RECORD_COLORS] = colors;
    var ok = false;
    if params[PARAM_PROFILE] == PROFILE_BSI { ok = read_bsi_first_palette(); }
    else { ok = read_pre_palette(false); }
    if !ok { record[RECORD_STATUS] = STATUS_FAILED; }
}

fn stage_part2() {
    if record[RECORD_STATUS] != STATUS_OK { return; }
    record[RECORD_PENDING_BITS] = 0u;
    let full_colors = record[RECORD_COLORS];
    let colors = select(full_colors, min(full_colors, 8u), params[PARAM_PROFILE] == PROFILE_BSI);
    let length = select(12u, 14u, params[PARAM_PROFILE] == PROFILE_BSI);
    if !read_classified(length, colors, full_colors, false) { record[RECORD_STATUS] = STATUS_FAILED; }
}

fn stage_part3() {
    if record[RECORD_STATUS] != STATUS_OK { return; }
    record[RECORD_SYNDROME_2] = net[0];
    record[RECORD_PART2_INITIAL] = atomicLoad(&evidence[EVIDENCE_INITIAL]);
    record[RECORD_PART2_CORRECTIONS] = atomicLoad(&evidence[EVIDENCE_CORRECTIONS]);
    if net[0] != 0u {
        if params[PARAM_PROFILE] == PROFILE_PRE_V2_C { load_pre_default(); }
        else { record[RECORD_STATUS] = STATUS_FAILED; }
        return;
    }
    let ss = message_field(0u, 1u);
    let vf = message_field(1u, 2u);
    record[RECORD_MASK] = message_field(3u, 3u);
    var version_length = vf + 1u;
    if ss == 0u && vf == 0u { version_length = 2u; }
    if ss != 0u { version_length = vf * 2u + 4u; }
    var gross = 0u;
    var sf = 0u;
    if params[PARAM_PROFILE] == PROFILE_BSI {
        sf = message_field(6u, 1u);
        gross = (version_length + vf * 2u + 10u + select(0u, 4u, sf != 0u)) * 2u;
    } else {
        gross = version_length * 2u + 12u;
    }
    record[RECORD_PART3_GROSS] = gross;
    let full_colors = record[RECORD_COLORS];
    let colors = select(full_colors, min(full_colors, 8u), params[PARAM_PROFILE] == PROFILE_BSI);
    if !read_classified(gross, colors, full_colors, true) {
        record[RECORD_STATUS] = STATUS_FAILED;
        return;
    }
    record[RECORD_PENDING_VALUE] = ss | (sf << 1u);
    record[RECORD_PENDING_BITS] = vf;
}

fn bsi_map(index: u32, available: u32) -> u32 {
    if available == 16u { return BSI_MAP_16[index]; }
    if available == 32u { return BSI_MAP_32[index]; }
    return BSI_MAP_64[index];
}

fn finish_bsi_palette() -> bool {
    let colors = record[RECORD_COLORS];
    let available = min(colors, 64u);
    let width = i32(params[PARAM_SIDE_X]);
    let height = i32(params[PARAM_SIDE_Y]);
    for (var color = 8u; color < min(available, 16u); color += 1u) {
        let base = bsi_palette_position(color - 8u);
        var first = vec2<i32>(width - 7 + base.x, base.y);
        if width > height { first = vec2<i32>(6 - base.x, height - 7 + base.y); }
        var second = vec2<i32>(width - 1 - first.x, height - 7 + first.y);
        if width > height { second.y = first.y - (height - 7); }
        if !valid(first) || !valid(second) { return false; }
        put_palette(0u, color, colors, module_rgb(first));
        put_palette(1u, color, colors, module_rgb(second));
    }
    if available > 16u {
        var position = vec2<i32>(i32(record[RECORD_WALK_X]), i32(record[RECORD_WALK_Y]));
        var taken = record[RECORD_MODULES];
        var copy = 0u;
        var switch_first_third = false;
        if width > height {
            switch taken % 4u {
                case 0u: { copy = 0u; switch_first_third = true; }
                case 3u: { copy = 0u; }
                case 1u: { copy = 1u; }
                default: { copy = 1u; switch_first_third = true; }
            }
        } else {
            switch taken % 4u {
                case 0u: { copy = 0u; }
                case 1u: { copy = 0u; switch_first_third = true; }
                case 2u: { copy = 1u; }
                default: { copy = 1u; switch_first_third = true; }
            }
        }
        var color = 16i;
        var counter = 0u;
        while color < i32(available) {
            if !valid(position) { return false; }
            put_palette(copy, u32(color), colors, module_rgb(position));
            taken += 1u;
            advance(&position, i32(taken));
            counter += 1u;
            switch counter % 4u {
                case 1u: { color += 1; if switch_first_third { copy = 1u - copy; } }
                case 2u: { color -= 1; if !switch_first_third { copy = 1u - copy; } }
                case 3u: { color += 1; if switch_first_third { copy = 1u - copy; } }
                default: { color += 1; if !switch_first_third { copy = 1u - copy; } }
            }
        }
        record[RECORD_MODULES] = taken;
        record[RECORD_WALK_X] = u32(position.x);
        record[RECORD_WALK_Y] = u32(position.y);
    }
    if available >= 16u {
        for (var copy = 0u; copy < 2u; copy += 1u) {
            let base = RECORD_PALETTE + copy * colors * 3u;
            for (var at = 0u; at < available * 3u; at += 1u) { bits[at] = record[base + at]; }
            for (var observed = 0u; observed < available; observed += 1u) {
                let canonical = bsi_map(observed, available);
                for (var channel = 0u; channel < 3u; channel += 1u) {
                    record[base + canonical * 3u + channel] = bits[observed * 3u + channel];
                }
            }
        }
    }
    interpolate_palette(colors);
    normalize_palette(colors, colors);
    return true;
}

fn stage_finish() {
    if record[RECORD_STATUS] != STATUS_OK { return; }
    record[RECORD_SYNDROME_3] = net[0];
    record[RECORD_PART3_INITIAL] = atomicLoad(&evidence[EVIDENCE_INITIAL]);
    record[RECORD_PART3_CORRECTIONS] = atomicLoad(&evidence[EVIDENCE_CORRECTIONS]);
    if net[0] != 0u {
        if params[PARAM_PROFILE] == PROFILE_PRE_V2_C { load_pre_default(); }
        else { record[RECORD_STATUS] = STATUS_FAILED; }
        return;
    }
    let rectangular = (record[RECORD_PENDING_VALUE] & 1u) != 0u;
    let sf = (record[RECORD_PENDING_VALUE] >> 1u) & 1u;
    let vf = record[RECORD_PENDING_BITS];
    let gross = record[RECORD_PART3_GROSS];
    var version_length = vf + 1u;
    if !rectangular && vf == 0u { version_length = 2u; }
    if rectangular { version_length = vf * 2u + 4u; }
    var version_x = 0u;
    var version_y = 0u;
    if !rectangular {
        var version = message_field(0u, version_length);
        version += select(1u << (vf + 1u) | 1u, 1u, vf == 0u);
        version_x = version;
        version_y = version;
    } else {
        let half = version_length / 2u;
        version_x = message_field(0u, half) + 1u;
        version_y = message_field(half, half) + 1u;
    }
    let ecl_offset = version_length;
    var ecl_half = ERROR_CORRECTION_BITS / 2u;
    if params[PARAM_PROFILE] == PROFILE_BSI { ecl_half = vf + 5u; }
    let ecl_x = message_field(ecl_offset, ecl_half) + MIN_COL_WEIGHT;
    let ecl_y = message_field(ecl_offset + ecl_half, ecl_half) + MIN_ROW_WEIGHT;
    var docked = 0u;
    if params[PARAM_PROFILE] == PROFILE_BSI && sf != 0u {
        docked = message_field(ecl_offset + ecl_half * 2u, 4u);
    }
    record[RECORD_VERSION_X] = version_x;
    record[RECORD_VERSION_Y] = version_y;
    record[RECORD_ECL_X] = ecl_x;
    record[RECORD_ECL_Y] = ecl_y;
    record[RECORD_DOCKED_POSITION] = docked;
    if version_x < MIN_SIDE_VERSION || version_x > MAX_SIDE_VERSION ||
        version_y < MIN_SIDE_VERSION || version_y > MAX_SIDE_VERSION ||
        SIDE_BASE + SIDE_STEP * version_x != params[PARAM_SIDE_X] ||
        SIDE_BASE + SIDE_STEP * version_y != params[PARAM_SIDE_Y] {
        record[RECORD_STATUS] = STATUS_SIZE_MISMATCH;
        return;
    }
    if ecl_x < MIN_COL_WEIGHT || ecl_x >= ecl_y || ecl_y > params[METADATA_PARAM_MAX_ROW_WEIGHT] {
        if params[PARAM_PROFILE] == PROFILE_PRE_V2_C { load_pre_default(); }
        else { record[RECORD_STATUS] = STATUS_ECC_ORDER; }
        return;
    }
    if params[PARAM_PROFILE] == PROFILE_BSI && !finish_bsi_palette() {
        record[RECORD_STATUS] = STATUS_FAILED;
    }
}

@compute @workgroup_size(1)
fn main() {
    switch params[PARAM_STAGE] {
        case STAGE_PART1: { stage_part1(); }
        case STAGE_PALETTE: { stage_palette(); }
        case STAGE_PART2: { stage_part2(); }
        case STAGE_PART3: { stage_part3(); }
        case STAGE_FINISH: { stage_finish(); }
        default: {}
    }
}
