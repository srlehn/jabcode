// Publishes the two far alignment-pattern predictions after secondary metadata
// has established the symbol's complete rectangular geometry.

override RESULT_HEADER_WORDS: u32;

const RESULT_SECONDARY_STATE: u32 = 64u;
const STATE_FAILED: u32 = 2u;
const RESULT_COLORS: u32 = 6u;
const RESULT_SIDE_X: u32 = 31u;
const RESULT_SIDE_Y: u32 = 32u;
const RESULT_PROFILE: u32 = 33u;
const PROFILE_PRE_V2_C: u32 = 4u;

const STATUS_OK: u32 = 0u;
const RECORD_STATUS: u32 = METADATA_RECORD_STATUS;
const RECORD_VERSION_X: u32 = METADATA_RECORD_VERSION_X;
const RECORD_VERSION_Y: u32 = METADATA_RECORD_VERSION_Y;

const CONTROL_ROOT_SLOT: u32 = 1u;
const CONTROL_POOL_COUNT: u32 = 0u;
const CONTROL_POOL_START: u32 = 109u;
const CONTROL_HOST_POOL: u32 = 8u;
const CONTROL_FAR_0: u32 = 11u;
const CONTROL_FAR_1: u32 = 12u;
const CONTROL_SIGN: u32 = 13u;
const CONTROL_DOCKED_POSITION: u32 = 14u;
const CONTROL_ACTIVE: u32 = 15u;
const CONTROL_PATTERNS: u32 = 16u;
const CONTROL_UNIT: u32 = 40u;

const PATTERN_WORDS: u32 = 6u;
const PARAM_WIDTH: u32 = 0u;
const PARAM_HEIGHT: u32 = 1u;
const PARAM_NAPX: u32 = 2u;
const PARAM_NAPY: u32 = 3u;
const PARAM_MODE: u32 = 4u;
const PARAM_EXPLICIT: u32 = 50u;
const EXPLICIT_HISTORICAL: u32 = 2u;
const PARAM_POSITION: u32 = 51u;
const POSITION_WORDS: u32 = 11u;

const SAMPLE_WIDTH: u32 = 0u;
const SAMPLE_HEIGHT: u32 = 1u;
const INDIRECT_PREDICT: u32 = 0u;
const INDIRECT_REDUCE: u32 = 3u;
const INDIRECT_FINISH: u32 = 6u;

@group(0) @binding(0) var<storage, read_write> result: array<u32>;
@group(0) @binding(1) var<storage, read_write> control: array<u32>;
@group(0) @binding(2) var<storage, read_write> align: array<u32>;
@group(0) @binding(3) var<storage, read> sample: array<u32>;
@group(0) @binding(4) var<storage, read> record: array<u32>;
@group(0) @binding(5) var<storage, read_write> indirect: array<u32>;

fn control_at(field: u32) -> u32 { return CONTROL_BASE + field; }

fn host_base() -> u32 {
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
    for (var at = 0u; at < 9u; at += 1u) { indirect[at] = 0u; }
}

fn point(pattern: u32) -> vec2<f32> {
    let at = control_at(CONTROL_PATTERNS + pattern * PATTERN_WORDS);
    return vec2<f32>(bitcast<f32>(control[at + 2u]), bitcast<f32>(control[at + 3u]));
}

fn module_size(pattern: u32) -> f32 {
    return bitcast<f32>(control[control_at(CONTROL_PATTERNS + pattern * PATTERN_WORDS + 4u)]);
}

fn palette_byte(base: u32, copy: u32, color: u32, colors: u32, channel: u32) -> u32 {
    let byte_index = (copy * colors + color) * 3u + channel;
    let packed = result[base + RESULT_HEADER_WORDS + byte_index / 4u];
    return (packed >> ((byte_index % 4u) * 8u)) & 0xffu;
}

fn physical_copy(side_x: u32, side_y: u32, pattern: u32) -> u32 {
    if side_x > side_y {
        return array<u32, 4>(0u, 1u, 1u, 0u)[pattern];
    }
    return array<u32, 4>(0u, 0u, 1u, 1u)[pattern];
}

fn unit(value: vec2<f32>) -> vec2<f32> {
    let distance = length(value);
    if distance <= 0.0 { return vec2<f32>(0.0); }
    return value / distance;
}

fn write_command(offset: u32, groups: u32) {
    indirect[offset] = groups;
    indirect[offset + 1u] = 1u;
    indirect[offset + 2u] = 1u;
}

fn write_candidate(index: u32, centre: vec2<f32>, module: f32, u: vec2<f32>, v: vec2<f32>, pattern: u32) {
    let at = PARAM_POSITION + index * POSITION_WORDS;
    align[at] = bitcast<u32>(centre.x);
    align[at + 1u] = bitcast<u32>(centre.y);
    align[at + 2u] = bitcast<u32>(module);
    align[at + 3u] = bitcast<u32>(u.x);
    align[at + 4u] = bitcast<u32>(u.y);
    align[at + 5u] = bitcast<u32>(v.x);
    align[at + 6u] = bitcast<u32>(v.y);
    align[at + 7u] = bitcast<u32>(2.0 * module);
    let base = host_base();
    if result[base + RESULT_PROFILE] == PROFILE_PRE_V2_C {
        for (var channel = 0u; channel < 3u; channel += 1u) {
            align[at + 8u + channel] = 0u;
        }
    } else {
        // A BSI alignment-pattern core is palette colour 0 of the copy for that
        // pattern, whatever the pattern's type.
        let copy = physical_copy(result[base + RESULT_SIDE_X], result[base + RESULT_SIDE_Y], pattern);
        let colors = result[base + RESULT_COLORS];
        for (var channel = 0u; channel < 3u; channel += 1u) {
            align[at + 8u + channel] = select(0u, 1u,
                palette_byte(base, copy, 0u, colors, channel) > 100u);
        }
    }
}

@compute @workgroup_size(1)
fn main() {
    if control[control_at(CONTROL_ACTIVE)] == 0u { return; }
    if record[RECORD_STATUS] != STATUS_OK {
        fail();
        return;
    }
    let side_x = record[RECORD_VERSION_X] * 4u + 17u;
    let side_y = record[RECORD_VERSION_Y] * 4u + 17u;
    let position = control[control_at(CONTROL_DOCKED_POSITION)];
    var docked_side = side_x;
    var undocked_side = side_y;
    if position == 2u || position == 3u {
        docked_side = side_y;
        undocked_side = side_x;
    }
    let near0 = control[control_at(9u)];
    let near1 = control[control_at(10u)];
    if docked_side <= 7u || undocked_side <= 7u {
        fail();
        return;
    }
    let module = distance(point(near0), point(near1)) / f32(docked_side - 7u);
    if module <= 0.0 {
        fail();
        return;
    }
    let sign = bitcast<f32>(control[control_at(CONTROL_SIGN)]);
    let unit0 = vec2<f32>(
        bitcast<f32>(control[control_at(CONTROL_UNIT)]),
        bitcast<f32>(control[control_at(CONTROL_UNIT + 1u)]),
    );
    let unit1 = vec2<f32>(
        bitcast<f32>(control[control_at(CONTROL_UNIT + 2u)]),
        bitcast<f32>(control[control_at(CONTROL_UNIT + 3u)]),
    );
    let pair = unit(point(near1) - point(near0));
    let distance_out = f32(undocked_side - 7u) * module;
    let far0 = control[control_at(CONTROL_FAR_0)];
    let far1 = control[control_at(CONTROL_FAR_1)];
    write_candidate(0u, point(near0) + sign * distance_out * unit0, module, pair, unit0, far0);
    write_candidate(1u, point(near1) + sign * distance_out * unit1, module, pair, unit1, far1);
    align[PARAM_WIDTH] = sample[SAMPLE_WIDTH];
    align[PARAM_HEIGHT] = sample[SAMPLE_HEIGHT];
    align[PARAM_NAPX] = 2u;
    align[PARAM_NAPY] = 1u;
    align[PARAM_MODE] = 0u;
    align[PARAM_EXPLICIT] = EXPLICIT_HISTORICAL;
    write_command(INDIRECT_PREDICT, 64u);
    write_command(INDIRECT_REDUCE, 2u);
    write_command(INDIRECT_FINISH, 1u);
}
