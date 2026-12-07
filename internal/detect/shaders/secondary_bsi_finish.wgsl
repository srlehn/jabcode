// Completes a BSI secondary finder quad, inferring at most one missing far
// pattern, and publishes the full-symbol sampling transform.

const RESULT_SECONDARY_STATE: u32 = 64u;
const STATE_FAILED: u32 = 2u;
const STATUS_OK: u32 = 0u;
const RECORD_STATUS: u32 = METADATA_RECORD_STATUS;
const RECORD_VERSION_X: u32 = METADATA_RECORD_VERSION_X;
const RECORD_VERSION_Y: u32 = METADATA_RECORD_VERSION_Y;

const CONTROL_ROOT_SLOT: u32 = 1u;
const CONTROL_POOL_COUNT: u32 = 0u;
const CONTROL_POOL_START: u32 = 109u;
const CONTROL_FAR_0: u32 = 11u;
const CONTROL_FAR_1: u32 = 12u;
const CONTROL_ACTIVE: u32 = 15u;
const CONTROL_PATTERNS: u32 = 16u;
const PATTERN_WORDS: u32 = 6u;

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

const INDIRECT_ACTIVE: u32 = 3u;
const INDIRECT_FULL_SAMPLE: u32 = 9u;

@group(0) @binding(0) var<storage, read_write> result: array<u32>;
@group(0) @binding(1) var<storage, read_write> control: array<u32>;
@group(0) @binding(2) var<storage, read> cells: array<u32>;
@group(0) @binding(3) var<storage, read_write> sample: array<u32>;
@group(0) @binding(4) var<storage, read_write> grid: array<u32>;
@group(0) @binding(5) var<storage, read> record: array<u32>;
@group(0) @binding(6) var<storage, read_write> indirect: array<u32>;

fn control_at(field: u32) -> u32 { return CONTROL_BASE + field; }

fn fail() {
    let root = control[control_at(CONTROL_ROOT_SLOT)] * RESULT_WORDS;
    result[root + RESULT_SECONDARY_STATE] = STATE_FAILED;
    control[control_at(CONTROL_POOL_COUNT)] = control[control_at(CONTROL_POOL_START)];
    control[control_at(CONTROL_ACTIVE)] = 0u;
    indirect[INDIRECT_ACTIVE] = 0u;
    indirect[INDIRECT_FULL_SAMPLE] = 0u;
}

fn pattern_point(pattern: u32) -> vec2<f32> {
    let at = control_at(CONTROL_PATTERNS + pattern * PATTERN_WORDS);
    return vec2<f32>(bitcast<f32>(control[at + 2u]), bitcast<f32>(control[at + 3u]));
}

fn pattern_module(pattern: u32) -> f32 {
    return bitcast<f32>(control[control_at(CONTROL_PATTERNS + pattern * PATTERN_WORDS + 4u)]);
}

fn write_cell_pattern(pattern: u32, cell: u32) {
    let dst = control_at(CONTROL_PATTERNS + pattern * PATTERN_WORDS);
    let src = cell * CELL_WORDS;
    control[dst] = pattern;
    control[dst + 1u] = cells[src + CELL_DIRECTION];
    control[dst + 2u] = cells[src + CELL_CX];
    control[dst + 3u] = cells[src + CELL_CY];
    control[dst + 4u] = cells[src + CELL_MODULE];
    control[dst + 5u] = 1u;
}

fn write_inferred(pattern: u32, centre: vec2<f32>, module: f32) {
    let dst = control_at(CONTROL_PATTERNS + pattern * PATTERN_WORDS);
    control[dst] = pattern;
    control[dst + 1u] = 0u;
    control[dst + 2u] = bitcast<u32>(centre.x);
    control[dst + 3u] = bitcast<u32>(centre.y);
    control[dst + 4u] = bitcast<u32>(module);
    control[dst + 5u] = 1u;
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

fn write_command(offset: u32, groups: u32) {
    indirect[offset] = groups;
    indirect[offset + 1u] = 1u;
    indirect[offset + 2u] = 1u;
}

@compute @workgroup_size(1)
fn main() {
    if control[control_at(CONTROL_ACTIVE)] == 0u { return; }
    if record[RECORD_STATUS] != STATUS_OK {
        fail();
        return;
    }
    let far0 = control[control_at(CONTROL_FAR_0)];
    let far1 = control[control_at(CONTROL_FAR_1)];
    let found0 = cells[CELL_FOUND] != 0u;
    let found1 = cells[CELL_WORDS + CELL_FOUND] != 0u;
    if !found0 && !found1 {
        fail();
        return;
    }
    if found0 { write_cell_pattern(far0, 0u); }
    if found1 { write_cell_pattern(far1, 1u); }
    let near0 = control[control_at(9u)];
    let near1 = control[control_at(10u)];
    if !found0 {
        let avg_bd = 0.5 * (pattern_module(near1) + pattern_module(far1));
        let avg_ad = 0.5 * (pattern_module(near0) + pattern_module(far1));
        if avg_bd <= 0.0 { fail(); return; }
        let centre = (pattern_point(far1) - pattern_point(near1)) / avg_bd * avg_ad + pattern_point(near0);
        let module = (pattern_module(near0) + pattern_module(near1) + pattern_module(far1)) / 3.0;
        write_inferred(far0, centre, module);
    }
    if !found1 {
        let avg_ac = 0.5 * (pattern_module(near0) + pattern_module(far0));
        let avg_bc = 0.5 * (pattern_module(near1) + pattern_module(far0));
        if avg_ac <= 0.0 { fail(); return; }
        let centre = (pattern_point(far0) - pattern_point(near0)) / avg_ac * avg_bc + pattern_point(near1);
        let module = (pattern_module(near0) + pattern_module(near1) + pattern_module(far0)) / 3.0;
        write_inferred(far1, centre, module);
    }
    for (var index = 0u; index < 4u; index += 1u) {
        let p = pattern_point(index);
        if p.x < 0.0 || p.y < 0.0 || p.x >= f32(sample[SAMPLE_WIDTH]) || p.y >= f32(sample[SAMPLE_HEIGHT]) {
            fail();
            return;
        }
    }
    let side_x = record[RECORD_VERSION_X] * 4u + 17u;
    let side_y = record[RECORD_VERSION_Y] * 4u + 17u;
    let quad = square_to_quad(pattern_point(0u), pattern_point(1u), pattern_point(2u), pattern_point(3u));
    let transform = source_transform(quad, f32(side_x), f32(side_y));
    sample[SAMPLE_SIDE_X] = side_x;
    sample[SAMPLE_SIDE_Y] = side_y;
    sample[SAMPLE_DEST_X] = 0u;
    sample[SAMPLE_DEST_Y] = 0u;
    sample[SAMPLE_DEST_WIDTH] = side_x;
    sample[SAMPLE_DEST_HEIGHT] = side_y;
    var module = 0.0;
    for (var index = 0u; index < 4u; index += 1u) { module += pattern_module(index); }
    module /= 4.0;
    sample[SAMPLE_REGIME] = select(1u, 0u, module < 9.0);
    sample[SAMPLE_KX] = u32(clamp(i32(0.7 * module + 0.5), 3, 32));
    sample[SAMPLE_KY] = sample[SAMPLE_KX];
    for (var at = 0u; at < 9u; at += 1u) { sample[SAMPLE_TRANSFORM + at] = bitcast<u32>(transform[at]); }
    grid[0] = 1u;
    write_command(INDIRECT_ACTIVE, 1u);
    write_command(INDIRECT_FULL_SAMPLE, (side_x * side_y + 63u) / 64u);
}
