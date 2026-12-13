// Selects the next docked edge in breadth-first order and publishes its two
// near alignment-pattern predictions. All queue cursors and symbol mappings
// remain in resident control memory across the fixed command graph.

override MIN_SIDE_VERSION: u32;
override MAX_SIDE_VERSION: u32;
override MIN_COL_WEIGHT: u32;
override RESULT_MAGIC: u32;
override RESULT_VERSION: u32;
override RESULT_HEADER_WORDS: u32;
override RESULT_DESCRIPTOR: u32;

const RESULT_META_STATUS: u32 = 2u;
const RESULT_PAYLOAD_STATUS: u32 = 3u;
const RESULT_NC: u32 = 5u;
const RESULT_COLORS: u32 = 6u;
const RESULT_SIDE_X: u32 = 31u;
const RESULT_SIDE_Y: u32 = 32u;
const RESULT_PROFILE: u32 = 33u;
const RESULT_DOCKED: u32 = 39u;
const RESULT_PATTERNS: u32 = 40u;
const RESULT_SECONDARY_STATE: u32 = 64u;
const PATTERN_WORDS: u32 = 6u;

const PROFILE_BSI: u32 = 3u;
const PROFILE_PRE_V2_C: u32 = 4u;
const PAYLOAD_OK: u32 = 0u;
const STATUS_OK: u32 = 0u;
const STATUS_DEFAULT: u32 = 1u;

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
const RECORD_PART1_INITIAL: u32 = METADATA_RECORD_PART1_INITIAL;
const RECORD_PART1_CORRECTIONS: u32 = METADATA_RECORD_PART1_CORRECTIONS;
const RECORD_PART2_INITIAL: u32 = METADATA_RECORD_PART2_INITIAL;
const RECORD_PART2_CORRECTIONS: u32 = METADATA_RECORD_PART2_CORRECTIONS;
const RECORD_DOCKED_POSITION: u32 = METADATA_RECORD_DOCKED_POSITION;

const CONTROL_POOL_COUNT: u32 = 0u;
const CONTROL_POOL_START: u32 = 109u;
const CONTROL_ROOT_SLOT: u32 = 1u;
const CONTROL_INDEX: u32 = 2u;
const CONTROL_HOST_CURSOR: u32 = 3u;
const CONTROL_POSITION_CURSOR: u32 = 4u;
const CONTROL_POOL_SLOT: u32 = 5u;
const CONTROL_HOST: u32 = 6u;
const CONTROL_HOST_POSITION: u32 = 7u;
const CONTROL_HOST_POOL: u32 = 8u;
const CONTROL_NEAR_0: u32 = 9u;
const CONTROL_NEAR_1: u32 = 10u;
const CONTROL_FAR_0: u32 = 11u;
const CONTROL_FAR_1: u32 = 12u;
const CONTROL_SIGN: u32 = 13u;
const CONTROL_DOCKED_POSITION: u32 = 14u;
const CONTROL_ACTIVE: u32 = 15u;
const CONTROL_PATTERNS: u32 = 16u;
const CONTROL_UNIT: u32 = 40u;
const CONTROL_MAP: u32 = 48u;
const CONTROL_ROOT_LAST: u32 = 110u;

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
const SAMPLE_METADATA_CONTROL: u32 = 27u;

const METADATA_BATCH_FLAG: u32 = 0x10000u;
const METADATA_SECONDARY_FLAG: u32 = 0x20000u;

const INDIRECT_NEAR_PREDICT: u32 = 0u;
const INDIRECT_NEAR_REDUCE: u32 = 3u;
const INDIRECT_NEAR_FINISH: u32 = 6u;
const INDIRECT_WORDS: u32 = 15u;

const STATE_OPEN: u32 = 0u;
const STATE_COMPLETE: u32 = 1u;
const STATE_FAILED: u32 = 2u;
// The tree was cut off by the result pool that earlier roots hold, which says
// nothing about the tree itself.
const STATE_EXHAUSTED: u32 = 3u;

@group(0) @binding(0) var<storage, read_write> result: array<u32>;
@group(0) @binding(1) var<storage, read_write> control: array<u32>;
@group(0) @binding(2) var<storage, read_write> align: array<u32>;
@group(0) @binding(3) var<storage, read_write> sample: array<u32>;
@group(0) @binding(4) var<storage, read_write> indirect: array<u32>;
@group(0) @binding(5) var<storage, read_write> record: array<u32>;
@group(0) @binding(6) var<storage, read_write> level_success: array<atomic<u32>>;

fn control_at(field: u32) -> u32 {
    return CONTROL_BASE + field;
}

fn primary_base(slot: u32) -> u32 {
    return slot * RESULT_WORDS;
}

fn secondary_base(slot: u32) -> u32 {
    return RESULT_SECONDARY_BASE + slot * RESULT_WORDS;
}

fn host_base(index: u32) -> u32 {
    if index == 0u {
        return primary_base(control[control_at(CONTROL_ROOT_SLOT)]);
    }
    let mapped = control[control_at(CONTROL_MAP + index)];
    if mapped == 0u {
        return 0xffffffffu;
    }
    return secondary_base(mapped - 1u);
}

fn root_admitted(base: u32) -> bool {
    let profile = result[base + RESULT_PROFILE];
    let metadata_status = result[base + RESULT_META_STATUS];
    return result[base] == RESULT_MAGIC && result[base + 1u] == RESULT_VERSION &&
        (profile == PROFILE_BSI || profile == PROFILE_PRE_V2_C) &&
        (metadata_status == STATUS_OK ||
            (profile == PROFILE_PRE_V2_C && metadata_status == STATUS_DEFAULT)) &&
        result[base + RESULT_PAYLOAD_STATUS] == PAYLOAD_OK;
}

// One queue serves every geometry alternative of every historical variant.
// resolve_root leaves the root slot on the root this iteration serves: the
// current one while its tree is open, otherwise the next admitted root in the
// slot order the host tries candidates in. Every admitted root's tree is
// evaluated, not just the first, so the host can still compare complete
// candidates. It returns false once no open root is left.
fn resolve_root() -> bool {
    let current = control[control_at(CONTROL_ROOT_SLOT)];
    let last = control[control_at(CONTROL_ROOT_LAST)];
    for (var slot = current; slot <= last; slot += 1u) {
        if slot != current {
            control[control_at(CONTROL_INDEX)] = 0u;
            control[control_at(CONTROL_HOST_CURSOR)] = 0u;
            control[control_at(CONTROL_POSITION_CURSOR)] = 0u;
        }
        let base = primary_base(slot);
        let state = result[base + RESULT_SECONDARY_STATE];
        if state == STATE_OPEN &&
            (control[control_at(CONTROL_INDEX)] != 0u || root_admitted(base)) {
            control[control_at(CONTROL_ROOT_SLOT)] = slot;
            return true;
        }
    }
    control[control_at(CONTROL_ROOT_SLOT)] = last;
    return false;
}

fn close_root(root: u32, state: u32) {
    result[root + RESULT_SECONDARY_STATE] = state;
    control[control_at(CONTROL_POOL_COUNT)] = control[control_at(CONTROL_POOL_START)];
    control[control_at(CONTROL_ACTIVE)] = 0u;
}

fn fail(root: u32) {
    close_root(root, STATE_FAILED);
}

fn point(base: u32, pattern: u32) -> vec2<f32> {
    let at = base + RESULT_PATTERNS + pattern * PATTERN_WORDS;
    return vec2<f32>(bitcast<f32>(result[at + 2u]), bitcast<f32>(result[at + 3u]));
}

fn module_size(base: u32) -> f32 {
    var total = 0.0;
    for (var pattern = 0u; pattern < 4u; pattern += 1u) {
        total += bitcast<f32>(result[base + RESULT_PATTERNS + pattern * PATTERN_WORDS + 4u]);
    }
    return total / 4.0;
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
    if distance <= 0.0 {
        return vec2<f32>(0.0);
    }
    return value / distance;
}

fn write_command(offset: u32, groups: u32) {
    indirect[offset] = groups;
    indirect[offset + 1u] = 1u;
    indirect[offset + 2u] = 1u;
}

fn write_candidate(
    index: u32,
    centre: vec2<f32>,
    module: f32,
    u: vec2<f32>,
    v: vec2<f32>,
    base: u32,
    pattern: u32,
) {
    let at = PARAM_POSITION + index * POSITION_WORDS;
    align[at] = bitcast<u32>(centre.x);
    align[at + 1u] = bitcast<u32>(centre.y);
    align[at + 2u] = bitcast<u32>(module);
    align[at + 3u] = bitcast<u32>(u.x);
    align[at + 4u] = bitcast<u32>(u.y);
    align[at + 5u] = bitcast<u32>(v.x);
    align[at + 6u] = bitcast<u32>(v.y);
    align[at + 7u] = bitcast<u32>(2.0 * module);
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
            align[at + 8u + channel] = select(
                0u, 1u, palette_byte(base, copy, 0u, colors, channel) > 100u,
            );
        }
    }
}

fn prepare_pre_v2_record(base: u32, position: u32) -> bool {
    let descriptor = base + RESULT_DESCRIPTOR + position * 5u;
    if result[descriptor] == 0u {
        return false;
    }
    let version_x = result[descriptor + 1u];
    let version_y = result[descriptor + 2u];
    let ecl_x = result[descriptor + 3u];
    let ecl_y = result[descriptor + 4u];
    if version_x < MIN_SIDE_VERSION || version_x > MAX_SIDE_VERSION ||
        version_y < MIN_SIDE_VERSION || version_y > MAX_SIDE_VERSION ||
        ecl_x < MIN_COL_WEIGHT || ecl_x >= ecl_y || ecl_y > MAX_ROW_WEIGHT {
        return false;
    }
    record[RECORD_STATUS] = STATUS_OK;
    record[RECORD_MODULES] = 0u;
    record[RECORD_NC] = result[base + RESULT_NC];
    record[RECORD_COLORS] = result[base + RESULT_COLORS];
    record[RECORD_VERSION_X] = version_x;
    record[RECORD_VERSION_Y] = version_y;
    record[RECORD_ECL_X] = ecl_x;
    record[RECORD_ECL_Y] = ecl_y;
    record[RECORD_MASK] = result[base + 11u];
    record[RECORD_SYNDROME_1] = 0u;
    record[RECORD_SYNDROME_2] = 0u;
    record[RECORD_PART1_INITIAL] = 0u;
    record[RECORD_PART1_CORRECTIONS] = 0u;
    record[RECORD_PART2_INITIAL] = 0u;
    record[RECORD_PART2_CORRECTIONS] = 0u;
    record[RECORD_DOCKED_POSITION] = 0u;
    return true;
}

@compute @workgroup_size(1)
fn main() {
    for (var at = 0u; at < INDIRECT_WORDS; at += 1u) {
        indirect[at] = 0u;
    }
    align[PARAM_NAPX] = 0u;
    align[PARAM_NAPY] = 0u;
    control[control_at(CONTROL_ACTIVE)] = 0u;

    if !resolve_root() {
        return;
    }
    let root = primary_base(control[control_at(CONTROL_ROOT_SLOT)]);
    if control[control_at(CONTROL_INDEX)] == 0u {
        control[control_at(CONTROL_POOL_START)] = control[control_at(CONTROL_POOL_COUNT)];
        control[control_at(CONTROL_INDEX)] = 1u;
    }
    let profile = result[root + RESULT_PROFILE];
    var host = control[control_at(CONTROL_HOST_CURSOR)];
    var position = control[control_at(CONTROL_POSITION_CURSOR)];
    let next = control[control_at(CONTROL_INDEX)];
    var selected = false;
    loop {
        if host >= next {
            result[root + RESULT_SECONDARY_STATE] = STATE_COMPLETE;
            atomicStore(&level_success[0], 1u);
            return;
        }
        let base = host_base(host);
        if base == 0xffffffffu {
            fail(root);
            return;
        }
        let docked = result[base + RESULT_DOCKED];
        while position < 4u {
            let mask = 1u << (3u - position);
            if (docked & mask) != 0u {
                selected = true;
                break;
            }
            position += 1u;
        }
        if selected {
            break;
        }
        host += 1u;
        position = 0u;
    }
    let pool = control[control_at(CONTROL_POOL_COUNT)];
    if next > RESULT_SECONDARY_SLOTS {
        fail(root);
        return;
    }
    if pool >= RESULT_SECONDARY_SLOTS {
        close_root(root, STATE_EXHAUSTED);
        return;
    }
    control[control_at(CONTROL_POOL_COUNT)] = pool + 1u;
    control[control_at(CONTROL_POOL_SLOT)] = pool;
    control[control_at(CONTROL_HOST)] = host;
    control[control_at(CONTROL_DOCKED_POSITION)] = position;
    control[control_at(CONTROL_HOST_CURSOR)] = host;
    control[control_at(CONTROL_POSITION_CURSOR)] = position + 1u;
    control[control_at(CONTROL_ACTIVE)] = 1u;

    let base = host_base(host);
    if result[base + RESULT_PROFILE] != profile ||
        (profile == PROFILE_PRE_V2_C && !prepare_pre_v2_record(base, position)) {
        fail(root);
        return;
    }
    if profile == PROFILE_PRE_V2_C {
        sample[SAMPLE_METADATA_CONTROL] = PROFILE_PRE_V2_C | METADATA_BATCH_FLAG |
            METADATA_SECONDARY_FLAG | (pool << 8u);
    }
    let p0 = point(base, 0u);
    let p1 = point(base, 1u);
    let p2 = point(base, 2u);
    let p3 = point(base, 3u);
    let top = unit(p1 - p0);
    let bottom = unit(p2 - p3);
    let left = unit(p3 - p0);
    let right = unit(p2 - p1);
    var along0 = top;
    var along1 = bottom;
    var sign = 1.0;
    var near = vec2<u32>(0u, 3u);
    var far = vec2<u32>(1u, 2u);
    var host_patterns = vec2<u32>(1u, 2u);
    var host_position = 2u;
    if position == 2u {
        along0 = bottom;
        along1 = top;
        sign = -1.0;
        near = vec2<u32>(2u, 1u);
        far = vec2<u32>(3u, 0u);
        host_patterns = vec2<u32>(3u, 0u);
        host_position = 3u;
    } else if position == 1u {
        along0 = right;
        along1 = left;
        near = vec2<u32>(1u, 0u);
        far = vec2<u32>(2u, 3u);
        host_patterns = vec2<u32>(2u, 3u);
        host_position = 0u;
    } else if position == 0u {
        along0 = left;
        along1 = right;
        sign = -1.0;
        near = vec2<u32>(3u, 2u);
        far = vec2<u32>(0u, 1u);
        host_patterns = vec2<u32>(0u, 1u);
        host_position = 1u;
    }
    let module = module_size(base);
    if module <= 0.0 {
        fail(root);
        return;
    }
    let axis_u = unit(top + bottom);
    let axis_v = unit(left + right);
    let centre0 = point(base, host_patterns.x) + sign * 7.0 * module * along0;
    let centre1 = point(base, host_patterns.y) + sign * 7.0 * module * along1;
    write_candidate(0u, centre0, module, axis_u, axis_v, base, near.x);
    write_candidate(1u, centre1, module, axis_u, axis_v, base, near.y);
    align[PARAM_WIDTH] = sample[SAMPLE_WIDTH];
    align[PARAM_HEIGHT] = sample[SAMPLE_HEIGHT];
    align[PARAM_NAPX] = 2u;
    align[PARAM_NAPY] = 1u;
    align[PARAM_MODE] = 0u;
    align[PARAM_EXPLICIT] = EXPLICIT_HISTORICAL;
    control[control_at(CONTROL_NEAR_0)] = near.x;
    control[control_at(CONTROL_NEAR_1)] = near.y;
    control[control_at(CONTROL_FAR_0)] = far.x;
    control[control_at(CONTROL_FAR_1)] = far.y;
    control[control_at(CONTROL_SIGN)] = bitcast<u32>(sign);
    control[control_at(CONTROL_HOST_POSITION)] = host_position;
    control[control_at(CONTROL_HOST_POOL)] = select(0u, control[control_at(CONTROL_MAP + host)], host != 0u);
    control[control_at(CONTROL_UNIT)] = bitcast<u32>(along0.x);
    control[control_at(CONTROL_UNIT + 1u)] = bitcast<u32>(along0.y);
    control[control_at(CONTROL_UNIT + 2u)] = bitcast<u32>(along1.x);
    control[control_at(CONTROL_UNIT + 3u)] = bitcast<u32>(along1.y);
    write_command(INDIRECT_NEAR_PREDICT, 64u);
    write_command(INDIRECT_NEAR_REDUCE, 2u);
    write_command(INDIRECT_NEAR_FINISH, 1u);
}
