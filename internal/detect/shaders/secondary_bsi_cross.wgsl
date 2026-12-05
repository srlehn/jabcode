// Converts the two near BSI alignment patterns into the canonical 5 by 20
// cross-edge metadata sample. A failed pair closes only its root candidate.

const RESULT_WORDS_LOCAL: u32 = RESULT_WORDS;
const RESULT_SECONDARY_STATE: u32 = 64u;
const RESULT_PROFILE: u32 = 33u;
const PROFILE_PRE_V2_C: u32 = 4u;
const STATE_FAILED: u32 = 2u;
const PATTERN_WORDS: u32 = 6u;

const CONTROL_ROOT_SLOT: u32 = 1u;
const CONTROL_POOL_COUNT: u32 = 0u;
const CONTROL_POOL_START: u32 = 109u;
const CONTROL_ACTIVE: u32 = 15u;
const CONTROL_NEAR_0: u32 = 9u;
const CONTROL_NEAR_1: u32 = 10u;
const CONTROL_DOCKED_POSITION: u32 = 14u;
const CONTROL_PATTERNS: u32 = 16u;

const CELL_WORDS: u32 = 6u;
const CELL_FOUND: u32 = 0u;
const CELL_CX: u32 = 1u;
const CELL_CY: u32 = 2u;
const CELL_MODULE: u32 = 3u;
const CELL_DIRECTION: u32 = 4u;

const SAMPLE_WIDTH: u32 = 0u;
const SAMPLE_HEIGHT: u32 = 1u;
const SAMPLE_SIDE_X: u32 = 2u;
const SAMPLE_SIDE_Y: u32 = 3u;
const SAMPLE_REGIME: u32 = 4u;
const SAMPLE_KX: u32 = 5u;
const SAMPLE_KY: u32 = 6u;
const SAMPLE_TRANSFORM: u32 = 8u;
const SAMPLE_DEST_X: u32 = 23u;
const SAMPLE_DEST_Y: u32 = 24u;
const SAMPLE_DEST_WIDTH: u32 = 25u;
const SAMPLE_DEST_HEIGHT: u32 = 26u;

const INDIRECT_METADATA_SAMPLE: u32 = 9u;
const INDIRECT_ACTIVE: u32 = 3u;
// The metadata walk's one-workgroup gate. Pre-v2 C secondaries carry no
// metadata of their own, so it stays closed for them while the queue's other
// stages run on INDIRECT_ACTIVE.
const INDIRECT_METADATA_ACTIVE: u32 = 12u;

@group(0) @binding(0) var<storage, read_write> result: array<u32>;
@group(0) @binding(1) var<storage, read_write> control: array<u32>;
@group(0) @binding(2) var<storage, read> cells: array<u32>;
@group(0) @binding(3) var<storage, read_write> sample: array<u32>;
@group(0) @binding(4) var<storage, read_write> grid: array<u32>;
@group(0) @binding(5) var<storage, read_write> indirect: array<u32>;

fn control_at(field: u32) -> u32 { return CONTROL_BASE + field; }

fn fail() {
    let root = control[control_at(CONTROL_ROOT_SLOT)] * RESULT_WORDS_LOCAL;
    result[root + RESULT_SECONDARY_STATE] = STATE_FAILED;
    control[control_at(CONTROL_POOL_COUNT)] = control[control_at(CONTROL_POOL_START)];
    control[control_at(CONTROL_ACTIVE)] = 0u;
}

fn cell_point(index: u32) -> vec2<f32> {
    let base = index * CELL_WORDS;
    return vec2<f32>(bitcast<f32>(cells[base + CELL_CX]), bitcast<f32>(cells[base + CELL_CY]));
}

fn host_result_base() -> u32 {
    let mapped = control[control_at(8u)];
    if mapped == 0u {
        return control[control_at(CONTROL_ROOT_SLOT)] * RESULT_WORDS_LOCAL;
    }
    return RESULT_SECONDARY_BASE + (mapped - 1u) * RESULT_WORDS_LOCAL;
}

fn host_point(pattern: u32) -> vec2<f32> {
    let base = host_result_base() + 40u + pattern * PATTERN_WORDS;
    return vec2<f32>(bitcast<f32>(result[base + 2u]), bitcast<f32>(result[base + 3u]));
}

fn square_to_quad(p0: vec2<f32>, p1: vec2<f32>, p2: vec2<f32>, p3: vec2<f32>) -> array<f32, 9> {
    let delta3 = p0 - p1 + p2 - p3;
    var out: array<f32, 9>;
    if delta3.x == 0.0 && delta3.y == 0.0 {
        out[0] = p1.x - p0.x; out[1] = p1.y - p0.y; out[2] = 0.0;
        out[3] = p3.x - p0.x; out[4] = p3.y - p0.y; out[5] = 0.0;
        out[6] = p0.x; out[7] = p0.y; out[8] = 1.0;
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
    out[6] = p0.x; out[7] = p0.y; out[8] = 1.0;
    return out;
}

fn source_transform(quad: array<f32, 9>, width: f32, height: f32) -> array<f32, 9> {
    let dx = width - 7.0;
    let dy = height - 7.0;
    var out: array<f32, 9>;
    out[0] = quad[0] / dx; out[1] = quad[1] / dx; out[2] = quad[2] / dx;
    out[3] = quad[3] / dy; out[4] = quad[4] / dy; out[5] = quad[5] / dy;
    out[6] = quad[6] - 3.5 * out[0] - 3.5 * out[3];
    out[7] = quad[7] - 3.5 * out[1] - 3.5 * out[4];
    out[8] = quad[8] - 3.5 * out[2] - 3.5 * out[5];
    return out;
}

fn write_pattern(pattern: u32, cell: u32) {
    let dst = control_at(CONTROL_PATTERNS + pattern * PATTERN_WORDS);
    let src = cell * CELL_WORDS;
    control[dst] = pattern;
    control[dst + 1u] = cells[src + CELL_DIRECTION];
    control[dst + 2u] = cells[src + CELL_CX];
    control[dst + 3u] = cells[src + CELL_CY];
    control[dst + 4u] = cells[src + CELL_MODULE];
    control[dst + 5u] = 1u;
}

@compute @workgroup_size(1)
fn main() {
    indirect[INDIRECT_METADATA_SAMPLE] = 0u;
    indirect[INDIRECT_ACTIVE] = 0u;
    indirect[INDIRECT_METADATA_ACTIVE] = 0u;
    if control[control_at(CONTROL_ACTIVE)] == 0u {
        return;
    }
    if cells[CELL_FOUND] == 0u || cells[CELL_WORDS + CELL_FOUND] == 0u {
        fail();
        return;
    }
    let near0 = control[control_at(CONTROL_NEAR_0)];
    let near1 = control[control_at(CONTROL_NEAR_1)];
    write_pattern(near0, 0u);
    write_pattern(near1, 1u);
    if result[host_result_base() + RESULT_PROFILE] == PROFILE_PRE_V2_C {
        indirect[INDIRECT_ACTIVE] = 1u;
        indirect[INDIRECT_ACTIVE + 1u] = 1u;
        indirect[INDIRECT_ACTIVE + 2u] = 1u;
        return;
    }
    let position = control[control_at(CONTROL_DOCKED_POSITION)];
    var host0 = 1u;
    var host1 = 2u;
    var cross_height = f32(result[host_result_base() + 32u]);
    if position == 2u { host0 = 3u; host1 = 0u; }
    if position == 1u { host0 = 2u; host1 = 3u; cross_height = f32(result[host_result_base() + 31u]); }
    if position == 0u { host0 = 0u; host1 = 1u; cross_height = f32(result[host_result_base() + 31u]); }
    let quad = square_to_quad(host_point(host0), cell_point(0u), cell_point(1u), host_point(host1));
    var transform = source_transform(quad, 14.0, cross_height);
    transform[6] += 7.0 * transform[0];
    transform[7] += 7.0 * transform[1];
    transform[8] += 7.0 * transform[2];
    sample[SAMPLE_SIDE_X] = 5u;
    sample[SAMPLE_SIDE_Y] = 20u;
    sample[SAMPLE_DEST_X] = 0u;
    sample[SAMPLE_DEST_Y] = 0u;
    sample[SAMPLE_DEST_WIDTH] = 5u;
    sample[SAMPLE_DEST_HEIGHT] = 20u;
    let module = 0.5 * (bitcast<f32>(cells[CELL_MODULE]) + bitcast<f32>(cells[CELL_WORDS + CELL_MODULE]));
    sample[SAMPLE_REGIME] = select(1u, 0u, module < 9.0);
    sample[SAMPLE_KX] = u32(clamp(i32(0.7 * module + 0.5), 3, 32));
    sample[SAMPLE_KY] = sample[SAMPLE_KX];
    for (var at = 0u; at < 9u; at += 1u) {
        sample[SAMPLE_TRANSFORM + at] = bitcast<u32>(transform[at]);
    }
    grid[0] = 1u;
    indirect[INDIRECT_ACTIVE] = 1u;
    indirect[INDIRECT_ACTIVE + 1u] = 1u;
    indirect[INDIRECT_ACTIVE + 2u] = 1u;
    indirect[INDIRECT_METADATA_SAMPLE] = 2u;
    indirect[INDIRECT_METADATA_SAMPLE + 1u] = 1u;
    indirect[INDIRECT_METADATA_SAMPLE + 2u] = 1u;
    indirect[INDIRECT_METADATA_ACTIVE] = 1u;
    indirect[INDIRECT_METADATA_ACTIVE + 1u] = 1u;
    indirect[INDIRECT_METADATA_ACTIVE + 2u] = 1u;
}
