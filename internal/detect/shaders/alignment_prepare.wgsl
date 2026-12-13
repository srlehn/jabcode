// Starts a paired alignment candidate from one fixed direct-result slot. The
// direct result is the authority for the interpreted version, while resident
// finder control supplies the physical quad. No host-visible geometry sits
// between those two pieces of evidence. A direct slot whose payload decoded
// starts none: like the host's read, the batch resamples by alignment pattern
// only after the finder-pattern sample failed.
//
// RESULT_PAYLOAD_STATUS and PAYLOAD_OK are prepended by the host.

override SIDE_BASE: u32;
override SIDE_STEP: u32;
override MIN_SIDE_VERSION: u32;
override MAX_SIDE_VERSION: u32;
override MIN_SIDE: u32;
override MAX_SIDE: u32;
override FIRST_ALIGNMENT_VERSION: u32;
override RESULT_MAGIC: u32;
override RESULT_VERSION: u32;

const RESULT_META_STATUS: u32 = 2u;
const RESULT_VERSION_X: u32 = 7u;
const RESULT_VERSION_Y: u32 = 8u;
const RESULT_SIDE_X: u32 = 31u;
const RESULT_SIDE_Y: u32 = 32u;
const RESULT_PROFILE: u32 = 33u;
const RESULT_SLOT: u32 = 34u;

const STATUS_OK: u32 = 0u;
const STATUS_DEFAULT: u32 = 1u;
const STATUS_SIZE_MISMATCH: u32 = 4u;
const STATUS_ECC_ORDER: u32 = 5u;

const SAMPLE_WIDTH: u32 = 0u;
const SAMPLE_HEIGHT: u32 = 1u;
const SAMPLE_SIDE_X: u32 = 2u;
const SAMPLE_SIDE_Y: u32 = 3u;
const SAMPLE_DEST_X: u32 = 23u;
const SAMPLE_DEST_Y: u32 = 24u;
const SAMPLE_DEST_WIDTH: u32 = 25u;
const SAMPLE_DEST_HEIGHT: u32 = 26u;
const SAMPLE_METADATA_CONTROL: u32 = 27u;
const METADATA_PROFILE_MASK: u32 = 0xffu;
const METADATA_SLOT_SHIFT: u32 = 8u;

const CONTROL_VALID: u32 = 3u;
const CONTROL_PATTERNS: u32 = 4u;
const PATTERN_WORDS: u32 = 6u;
const PATTERN_DIRECTION: u32 = 1u;
const PATTERN_X: u32 = 2u;
const PATTERN_Y: u32 = 3u;
const PATTERN_MODULE: u32 = 4u;

const PARAM_WIDTH: u32 = 0u;
const PARAM_HEIGHT: u32 = 1u;
const PARAM_NAPX: u32 = 2u;
const PARAM_NAPY: u32 = 3u;
const PARAM_MODE: u32 = 4u;
const PARAM_CORE_R: u32 = 5u;
const PARAM_CORE_G: u32 = 6u;
const PARAM_CORE_B: u32 = 7u;
const PARAM_SIDE_X: u32 = 8u;
const PARAM_SIDE_Y: u32 = 9u;
const PARAM_MODULE_MAX: u32 = 10u;
const PARAM_QUAD: u32 = 11u;
const PARAM_AP_POS_X: u32 = 19u;
const PARAM_AP_POS_Y: u32 = 28u;
const PARAM_TRANSFORM: u32 = 37u;
const PARAM_CORNER_MODULE: u32 = 46u;
const PARAM_EXPLICIT: u32 = 50u;
const PARAM_POSITION: u32 = 51u;
const POSITION_WORDS: u32 = 11u;

const MODE_PREDICT: u32 = 0u;
const TILES: u32 = 32u;
const CELL_WORDS: u32 = 6u;
const CELL_FOUND: u32 = 0u;
const CELL_CX: u32 = 1u;
const CELL_CY: u32 = 2u;
const CELL_MODULE: u32 = 3u;
const CELL_DIRECTION: u32 = 4u;
const MAX_CELLS: u32 = 81u;

const INDIRECT_SAMPLE: u32 = 0u;
const INDIRECT_ATTEMPT: u32 = 3u;
const INDIRECT_CONFIRM_X: u32 = 6u;
const INDIRECT_CONFIRM_X_FOLD: u32 = 9u;
const INDIRECT_GRID_PREDICT: u32 = 18u;
const INDIRECT_GRID_REDUCE_1: u32 = 21u;
const INDIRECT_GRID_REFINE: u32 = 24u;
const INDIRECT_GRID_REDUCE_2: u32 = 27u;
const INDIRECT_RECTS: u32 = 30u;
const INDIRECT_COMMAND_WORDS: u32 = 33u;
const INDIRECT_STATE: u32 = 33u;
const INDIRECT_INITIAL_X: u32 = 34u;
const INDIRECT_INITIAL_Y: u32 = 35u;
const INDIRECT_CONFIRMED_X: u32 = 36u;
const INDIRECT_CONFIRMED_Y: u32 = 37u;

const STATE_START: u32 = 0u;
const STATE_CONFIRM_X: u32 = 1u;
const STATE_CONFIRMED: u32 = 3u;
const STATE_FAILED: u32 = 4u;
const STATE_READY: u32 = 5u;
const CONFIRM_CANDIDATES: u32 = 10u;

// The alignment tables live in a buffer, not in this shader: a const array
// indexed by a runtime version reads as zero here, and internal/tables is where
// they are written down. The positions start after one pattern count per
// version.
const AP_TABLE_POS: u32 = 32u;
const AP_TABLE_STRIDE: u32 = 9u;

fn ap_num(version: u32) -> u32 {
    return ap_table[version - 1u];
}

fn ap_pos(version: u32, index: u32) -> u32 {
    return ap_table[AP_TABLE_POS + (version - 1u) * AP_TABLE_STRIDE + index];
}

@group(0) @binding(0) var<storage, read> result: array<u32>;
@group(0) @binding(1) var<storage, read_write> sample: array<u32>;
@group(0) @binding(2) var<storage, read> control: array<u32>;
@group(0) @binding(3) var<storage, read_write> params: array<u32>;
@group(0) @binding(4) var<storage, read_write> cells: array<u32>;
@group(0) @binding(5) var<storage, read_write> indirect: array<u32>;
@group(0) @binding(6) var<storage, read_write> sampled: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read> ap_table: array<u32>;

fn finite(value: f32) -> bool {
    return value == value && abs(value) <= 3.402823e38;
}

fn pattern_word(slot: u32, field: u32) -> u32 {
    return control[CONTROL_PATTERNS + slot * PATTERN_WORDS + field];
}

fn square_to_quad() -> array<f32, 9> {
    let p0 = vec2<f32>(bitcast<f32>(pattern_word(0u, PATTERN_X)), bitcast<f32>(pattern_word(0u, PATTERN_Y)));
    let p1 = vec2<f32>(bitcast<f32>(pattern_word(1u, PATTERN_X)), bitcast<f32>(pattern_word(1u, PATTERN_Y)));
    let p2 = vec2<f32>(bitcast<f32>(pattern_word(2u, PATTERN_X)), bitcast<f32>(pattern_word(2u, PATTERN_Y)));
    let p3 = vec2<f32>(bitcast<f32>(pattern_word(3u, PATTERN_X)), bitcast<f32>(pattern_word(3u, PATTERN_Y)));
    let delta3 = p0 - p1 + p2 - p3;
    var out: array<f32, 9>;
    if delta3.x == 0.0 && delta3.y == 0.0 {
        out[0] = p1.x - p0.x;
        out[1] = p1.y - p0.y;
        out[2] = 0.0;
        out[3] = p3.x - p0.x;
        out[4] = p3.y - p0.y;
        out[5] = 0.0;
        out[6] = p0.x;
        out[7] = p0.y;
        out[8] = 1.0;
        return out;
    }
    let delta1 = p1 - p2;
    let delta2 = p3 - p2;
    let denominator = delta1.x * delta2.y - delta2.x * delta1.y;
    let a13 = (delta3.x * delta2.y - delta2.x * delta3.y) / denominator;
    let a23 = (delta1.x * delta3.y - delta3.x * delta1.y) / denominator;
    out[0] = p1.x - p0.x + a13 * p1.x;
    out[1] = p1.y - p0.y + a13 * p1.y;
    out[2] = a13;
    out[3] = p3.x - p0.x + a23 * p3.x;
    out[4] = p3.y - p0.y + a23 * p3.y;
    out[5] = a23;
    out[6] = p0.x;
    out[7] = p0.y;
    out[8] = 1.0;
    return out;
}

fn source_transform(quad: array<f32, 9>, x0: f32, y0: f32, x1: f32, y1: f32) -> array<f32, 9> {
    let dx = x1 - x0;
    let dy = y1 - y0;
    var out: array<f32, 9>;
    out[0] = quad[0] / dx;
    out[1] = quad[1] / dx;
    out[2] = quad[2] / dx;
    out[3] = quad[3] / dy;
    out[4] = quad[4] / dy;
    out[5] = quad[5] / dy;
    out[6] = quad[6] - x0 * out[0] - y0 * out[3];
    out[7] = quad[7] - x0 * out[1] - y0 * out[4];
    out[8] = quad[8] - x0 * out[2] - y0 * out[5];
    return out;
}

fn command(at: u32, x: u32) {
    indirect[at] = x;
    indirect[at + 1u] = 1u;
    indirect[at + 2u] = 1u;
}

fn point(corner: u32) -> vec2<f32> {
    return vec2<f32>(
        bitcast<f32>(params[PARAM_QUAD + corner * 2u]),
        bitcast<f32>(params[PARAM_QUAD + corner * 2u + 1u]),
    );
}

fn side_for_version(version: u32) -> u32 {
    return SIDE_BASE + SIDE_STEP * version;
}

fn walk_version(side_version: i32, target: u32) -> i32 {
    var next_version = side_version;
    var direction = 1;
    var up = 0;
    var down = 0;
    for (var at = 0u; at <= target; at += 1u) {
        let current = next_version;
        if at == target {
            return current;
        }
        direction = -direction;
        if direction == -1 {
            up += 1;
            next_version = up * direction + side_version;
            if next_version < i32(FIRST_ALIGNMENT_VERSION) || next_version > i32(MAX_SIDE_VERSION) {
                direction = -direction;
                up -= 1;
                down += 1;
                next_version = down * direction + side_version;
            }
        } else {
            down += 1;
            next_version = down * direction + side_version;
            if next_version < i32(FIRST_ALIGNMENT_VERSION) || next_version > i32(MAX_SIDE_VERSION) {
                direction = -direction;
                down -= 1;
                up += 1;
                next_version = up * direction + side_version;
            }
        }
    }
    return side_version;
}

fn basis_valid(u: vec2<f32>, u_modules: f32, v: vec2<f32>, v_modules: f32) -> bool {
    if u_modules <= 0.0 || v_modules <= 0.0 {
        return false;
    }
    let a = u / u_modules;
    let b = v / v_modules;
    let an = length(a);
    let bn = length(b);
    return finite(an) && finite(bn) && an > 0.0 && bn > 0.0 &&
        length(a + b) > 0.0 && length(a - b) > 0.0;
}

fn write_candidate(
    index: u32,
    version: i32,
    first_corner: u32,
    second_corner: u32,
    u: vec2<f32>,
    u_modules: f32,
    v: vec2<f32>,
    v_modules: f32,
) -> bool {
    if version < i32(MIN_SIDE_VERSION) || version > i32(MAX_SIDE_VERSION) ||
        !basis_valid(u, u_modules, v, v_modules) {
        return false;
    }
    let first = point(first_corner);
    let edge = point(second_corner) - first;
    let edge_length = length(edge);
    let module = bitcast<f32>(params[PARAM_CORNER_MODULE + first_corner]);
    if !finite(edge_length) || edge_length <= 0.0 ||
        !finite(module) || module <= 0.0 {
        return false;
    }
    let module_distance = ap_pos(u32(version), 1u) - ap_pos(u32(version), 0u);
    let centre = first + edge / edge_length * (module * f32(module_distance));
    let base = PARAM_POSITION + index * POSITION_WORDS;
    params[base] = bitcast<u32>(centre.x);
    params[base + 1u] = bitcast<u32>(centre.y);
    params[base + 2u] = bitcast<u32>(module);
    params[base + 3u] = bitcast<u32>(u.x / u_modules);
    params[base + 4u] = bitcast<u32>(u.y / u_modules);
    params[base + 5u] = bitcast<u32>(v.x / v_modules);
    params[base + 6u] = bitcast<u32>(v.y / v_modules);
    params[base + 7u] = bitcast<u32>(2.0 * module);
    params[base + 8u] = params[PARAM_CORE_R];
    params[base + 9u] = params[PARAM_CORE_G];
    params[base + 10u] = params[PARAM_CORE_B];
    return finite(centre.x) && finite(centre.y);
}

fn prepare_x_confirmation(version_x: u32, version_y: u32) -> bool {
    let span_x = f32(side_for_version(version_x) - 7u);
    let span_y = f32(side_for_version(version_y) - 7u);
    let across = point(3u) - point(0u);
    let top = point(1u) - point(0u);
    let bottom = point(2u) - point(3u);
    if !basis_valid(top, span_x, across, span_y) ||
        !basis_valid(bottom, span_x, across, span_y) {
        return false;
    }
    for (var edge = 0u; edge < 2u; edge += 1u) {
        let first = select(0u, 3u, edge == 1u);
        let second = select(1u, 2u, edge == 1u);
        let along = select(top, bottom, edge == 1u);
        for (var at = 0u; at < 5u; at += 1u) {
            let version = walk_version(i32(version_x), at);
            if !write_candidate(
                edge * 5u + at, version, first, second,
                along, span_x, across, span_y,
            ) {
                return false;
            }
        }
    }
    params[PARAM_NAPX] = CONFIRM_CANDIDATES;
    params[PARAM_NAPY] = 1u;
    params[PARAM_MODE] = MODE_PREDICT;
    params[PARAM_EXPLICIT] = 1u;
    return true;
}

var<workgroup> entry_state: u32;

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_id) local: vec3<u32>) {
    let lane = local.x;
    if lane == 0u {
        entry_state = indirect[INDIRECT_STATE];
    }
    workgroupBarrier();
    if entry_state == STATE_FAILED || entry_state == STATE_READY {
        return;
    }
    if lane < MAX_CELLS {
        for (var word = 0u; word < CELL_WORDS; word += 1u) {
            cells[lane * CELL_WORDS + word] = 0u;
        }
    }
    if lane < INDIRECT_COMMAND_WORDS {
        indirect[lane] = 0u;
    }
    if lane == 0u {
        atomicStore(&sampled[0], 0u);
    }
    storageBarrier();
    workgroupBarrier();
    if lane != 0u {
        return;
    }
    if control[CONTROL_VALID] == 0u {
        indirect[INDIRECT_STATE] = STATE_FAILED;
        return;
    }

    let metadata_control = sample[SAMPLE_METADATA_CONTROL];
    let slot = (metadata_control >> METADATA_SLOT_SHIFT) & 0xffu;
    if slot >= arrayLength(&result) / RESULT_WORDS {
        indirect[INDIRECT_STATE] = STATE_FAILED;
        return;
    }
    let base = slot * RESULT_WORDS;
    if result[base] != RESULT_MAGIC || result[base + 1u] != RESULT_VERSION ||
        result[base + RESULT_SLOT] != slot ||
        result[base + RESULT_PROFILE] != (metadata_control & METADATA_PROFILE_MASK) ||
        result[base + RESULT_SIDE_X] == 0u || result[base + RESULT_SIDE_Y] == 0u {
        indirect[INDIRECT_STATE] = STATE_FAILED;
        return;
    }
    let status = result[base + RESULT_META_STATUS];
    if (status != STATUS_DEFAULT && status != STATUS_OK &&
        status != STATUS_SIZE_MISMATCH && status != STATUS_ECC_ORDER) ||
        result[base + RESULT_PAYLOAD_STATUS] == PAYLOAD_OK {
        indirect[INDIRECT_STATE] = STATE_FAILED;
        return;
    }

    let direct_side_x = result[base + RESULT_SIDE_X];
    let direct_side_y = result[base + RESULT_SIDE_Y];
    let valid_side_x = direct_side_x >= MIN_SIDE && direct_side_x <= MAX_SIDE &&
        (direct_side_x - SIDE_BASE) % SIDE_STEP == 0u;
    let valid_side_y = direct_side_y >= MIN_SIDE && direct_side_y <= MAX_SIDE &&
        (direct_side_y - SIDE_BASE) % SIDE_STEP == 0u;
    if !valid_side_x || !valid_side_y {
        indirect[INDIRECT_STATE] = STATE_FAILED;
        return;
    }
    let initial_x = (direct_side_x - SIDE_BASE) / SIDE_STEP;
    let initial_y = (direct_side_y - SIDE_BASE) / SIDE_STEP;

    params[PARAM_WIDTH] = sample[SAMPLE_WIDTH];
    params[PARAM_HEIGHT] = sample[SAMPLE_HEIGHT];
    params[PARAM_MODE] = MODE_PREDICT;
    // APX has the default palette's yellow core.
    params[PARAM_CORE_R] = 1u;
    params[PARAM_CORE_G] = 1u;
    params[PARAM_CORE_B] = 0u;
    var module_sum = 0.0;
    for (var corner = 0u; corner < 4u; corner += 1u) {
        let cx = bitcast<f32>(pattern_word(corner, PATTERN_X));
        let cy = bitcast<f32>(pattern_word(corner, PATTERN_Y));
        let module = bitcast<f32>(pattern_word(corner, PATTERN_MODULE));
        if !finite(cx) || !finite(cy) || !finite(module) || module <= 0.0 {
            indirect[INDIRECT_STATE] = STATE_FAILED;
            return;
        }
        params[PARAM_QUAD + corner * 2u] = bitcast<u32>(cx);
        params[PARAM_QUAD + corner * 2u + 1u] = bitcast<u32>(cy);
        params[PARAM_CORNER_MODULE + corner] = bitcast<u32>(module);
        module_sum += module;
    }

    var version_x = result[base + RESULT_VERSION_X];
    var version_y = result[base + RESULT_VERSION_Y];
    if status == STATUS_DEFAULT {
        if entry_state == STATE_START {
            indirect[INDIRECT_INITIAL_X] = initial_x;
            indirect[INDIRECT_INITIAL_Y] = initial_y;
            indirect[INDIRECT_CONFIRMED_X] = 0u;
            indirect[INDIRECT_CONFIRMED_Y] = 0u;
            if (initial_x < FIRST_ALIGNMENT_VERSION && initial_y < FIRST_ALIGNMENT_VERSION) ||
                !prepare_x_confirmation(initial_x, initial_y) {
                indirect[INDIRECT_STATE] = STATE_FAILED;
                return;
            }
            indirect[INDIRECT_STATE] = STATE_CONFIRM_X;
            command(INDIRECT_CONFIRM_X, CONFIRM_CANDIDATES * TILES);
            command(INDIRECT_CONFIRM_X_FOLD, CONFIRM_CANDIDATES);
            return;
        }
        if entry_state != STATE_CONFIRMED {
            indirect[INDIRECT_STATE] = STATE_FAILED;
            return;
        }
        version_x = indirect[INDIRECT_CONFIRMED_X];
        version_y = indirect[INDIRECT_CONFIRMED_Y];
    } else if entry_state != STATE_START {
        indirect[INDIRECT_STATE] = STATE_FAILED;
        return;
    }
    if version_x < MIN_SIDE_VERSION || version_x > MAX_SIDE_VERSION ||
        version_y < MIN_SIDE_VERSION || version_y > MAX_SIDE_VERSION ||
        (version_x < FIRST_ALIGNMENT_VERSION && version_y < FIRST_ALIGNMENT_VERSION) {
        indirect[INDIRECT_STATE] = STATE_FAILED;
        return;
    }
    let n_ap_x = ap_num(version_x);
    let n_ap_y = ap_num(version_y);
    let cell_count = n_ap_x * n_ap_y;
    let side_x = SIDE_BASE + SIDE_STEP * version_x;
    let side_y = SIDE_BASE + SIDE_STEP * version_y;
    let width = sample[SAMPLE_WIDTH];
    let height = sample[SAMPLE_HEIGHT];
    if cell_count > MAX_CELLS || width == 0u || height == 0u {
        indirect[INDIRECT_STATE] = STATE_FAILED;
        return;
    }

    let first_x = f32(ap_pos(version_x, 0u));
    let first_y = f32(ap_pos(version_y, 0u));
    let last_x = f32(ap_pos(version_x, n_ap_x - 1u));
    let last_y = f32(ap_pos(version_y, n_ap_y - 1u));
    let transform = source_transform(square_to_quad(), first_x, first_y, last_x, last_y);
    for (var word = 0u; word < 9u; word += 1u) {
        if !finite(transform[word]) {
            indirect[INDIRECT_STATE] = STATE_FAILED;
            return;
        }
    }

    params[PARAM_NAPX] = n_ap_x;
    params[PARAM_NAPY] = n_ap_y;
    params[PARAM_MODE] = MODE_PREDICT;
    params[PARAM_SIDE_X] = side_x;
    params[PARAM_SIDE_Y] = side_y;
    params[PARAM_EXPLICIT] = 0u;
    params[PARAM_MODULE_MAX] = bitcast<u32>(0.75 * module_sum);
    for (var at = 0u; at < 9u; at += 1u) {
        params[PARAM_AP_POS_X + at] = ap_pos(version_x, at);
        params[PARAM_AP_POS_Y + at] = ap_pos(version_y, at);
        params[PARAM_TRANSFORM + at] = bitcast<u32>(transform[at]);
    }

    let corners = array<u32, 4>(
        0u,
        n_ap_x - 1u,
        cell_count - 1u,
        (n_ap_y - 1u) * n_ap_x,
    );
    for (var corner = 0u; corner < 4u; corner += 1u) {
        let cell = corners[corner] * CELL_WORDS;
        cells[cell + CELL_FOUND] = 1u;
        cells[cell + CELL_CX] = pattern_word(corner, PATTERN_X);
        cells[cell + CELL_CY] = pattern_word(corner, PATTERN_Y);
        cells[cell + CELL_MODULE] = pattern_word(corner, PATTERN_MODULE);
        cells[cell + CELL_DIRECTION] = pattern_word(corner, PATTERN_DIRECTION);
    }

    sample[SAMPLE_SIDE_X] = side_x;
    sample[SAMPLE_SIDE_Y] = side_y;
    sample[SAMPLE_DEST_X] = 0u;
    sample[SAMPLE_DEST_Y] = 0u;
    sample[SAMPLE_DEST_WIDTH] = side_x;
    sample[SAMPLE_DEST_HEIGHT] = side_y;
    atomicStore(&sampled[0], 1u);

    indirect[INDIRECT_STATE] = STATE_READY;
    command(INDIRECT_SAMPLE, (side_x * side_y + 63u) / 64u);
    command(INDIRECT_ATTEMPT, 1u);
    command(INDIRECT_GRID_PREDICT, cell_count * TILES);
    command(INDIRECT_GRID_REDUCE_1, cell_count);
    command(INDIRECT_GRID_REFINE, cell_count * TILES);
    command(INDIRECT_GRID_REDUCE_2, cell_count);
    command(INDIRECT_RECTS, 1u);
}
