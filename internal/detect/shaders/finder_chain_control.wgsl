// Configures one family's chain over the shared scan's output for one
// direction. The geometry is read from the shared scan parameters rather than
// recomputed, so both families chain over the basis that was actually scanned.
//
// Two of these run between one pair of barriers, one per lane, which is sound
// only because every buffer written below belongs to that lane.

const BIN_FLAGS: u32 = 5u;

const SCAN_WIDTH: u32 = 0u;
const SCAN_HEIGHT: u32 = 1u;
const SCAN_DX: u32 = 4u;
const SCAN_DY: u32 = 5u;
const SCAN_NX: u32 = 6u;
const SCAN_NY: u32 = 7u;
const SCAN_Q_LO: u32 = 8u;
const SCAN_Q_STEP: u32 = 9u;
const SCAN_LINE_COUNT: u32 = 10u;
const SCAN_REGION: u32 = 14u;
const SCAN_DEGREES: u32 = 18u;

const COMPACT_CAPACITY: u32 = 33268u;
const CHAIN_CLASSIFY_CURRENT: u32 = 3264u;
const CHAIN_CLASSIFY_BSI: u32 = 1876u;
const CHAIN_CROSS_COLOR_BITS: u32 = 0u;
const CHAIN_COLOR_SOURCE: u32 = 2u;
const CHAIN_SEEK_CHANNEL_SHIFT: u32 = 4u;

@group(0) @binding(0) var<storage, read> binarizer: array<u32>;

// This lane's gate. A family does not chain because its sibling is active; that
// would credit it with a direction it never asked for.
@group(0) @binding(1) var<storage, read> gate: array<u32>;

@group(0) @binding(2) var<storage, read> scan_params: array<u32>;
@group(0) @binding(3) var<storage, read_write> chain_params: array<u32>;
@group(0) @binding(4) var<storage, read_write> chain_args: array<u32>;

// family[0] is this lane's seek channel and family[1] its source-verdict rule.
@group(0) @binding(5) var<storage, read> family: array<u32>;

// Per-region counter blocks, four words each. Reading only its own region is
// what keeps an overflowing sibling from enlarging or truncating this lane.
@group(0) @binding(6) var<storage, read> counters: array<u32>;

// This lane's summary, for the raw count the host's overflow check reads. The
// chain's own atomics never touch that word.
@group(0) @binding(7) var<storage, read_write> summary: array<u32>;

// Must match the directional chain kernel's workgroup size.
const CHAIN_WORKGROUP_SIZE: u32 = 64u;
const SUMMARY_REQUIRED: u32 = 6u;

fn direction(angle: f32) -> vec3<f32> {
    let radians = angle * 0.017453292519943295;
    let c = cos(radians);
    let s = sin(radians);
    let major = max(abs(c), abs(s));
    return vec3<f32>(c / major, s / major, 1.0 / major);
}

fn put_direction(word: u32, value: vec3<f32>) {
    chain_params[word + 0u] = bitcast<u32>(value.x);
    chain_params[word + 1u] = bitcast<u32>(value.y);
    chain_params[word + 2u] = bitcast<u32>(value.z);
}

@compute @workgroup_size(1)
fn main() {
    let channel = family[0];
    let region = scan_params[15u + channel];
    let stride = scan_params[SCAN_REGION];
    // Unclamped, because the host reads it to tell a complete list from a
    // truncated one. A region that overflowed chains nothing: the surviving
    // prefix would only spend device time on a result that gets discarded.
    let required = counters[region * 4u];
    summary[SUMMARY_REQUIRED] = required;
    var found = required;
    if found > stride { found = 0u; }

    let angle = bitcast<f32>(scan_params[SCAN_DEGREES]);
    let base = direction(angle);
    let nx = bitcast<f32>(scan_params[SCAN_NX]);
    let ny = bitcast<f32>(scan_params[SCAN_NY]);

    chain_params[0] = scan_params[SCAN_WIDTH];
    chain_params[1] = scan_params[SCAN_HEIGHT];
    chain_params[2] = stride;
    chain_params[3] = ((binarizer[BIN_FLAGS] & 2u) >> 1u) | CHAIN_COLOR_SOURCE |
        (channel << CHAIN_SEEK_CHANNEL_SHIFT);
    chain_params[4] = CHAIN_CLASSIFY_CURRENT;
    chain_params[5] = CHAIN_CLASSIFY_BSI;
    chain_params[6] = CHAIN_CROSS_COLOR_BITS;
    chain_params[7] = COMPACT_CAPACITY;
    chain_params[8] = bitcast<u32>(base.x);
    chain_params[9] = bitcast<u32>(base.y);
    chain_params[10] = bitcast<u32>(nx);
    chain_params[11] = bitcast<u32>(ny);
    chain_params[12] = scan_params[SCAN_Q_LO];
    chain_params[13] = scan_params[SCAN_Q_STEP];
    put_direction(14u, base);
    put_direction(17u, direction(angle + 90.0));
    put_direction(20u, direction(angle + 45.0));
    put_direction(23u, direction(angle - 45.0));
    chain_params[26] = region * stride;

    // An inactive lane costs a dispatch with no work.
    let count = select(0u, found, gate[0] != 0u);
    chain_args[0] = (count + CHAIN_WORKGROUP_SIZE - 1u) / CHAIN_WORKGROUP_SIZE;
    chain_args[1] = 1u;
    chain_args[2] = 1u;
    chain_args[3] = count;
}
