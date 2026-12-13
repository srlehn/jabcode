// Publishes one metadata parameter block from tables retained when the route
// context is created. Palette placement and format defaults are immutable;
// rebuilding them in every candidate dispatch wasted work and made a tiny
// control step depend on compiler handling of large shader constant arrays.
// Only the sampled side and its alignment positions vary per attempt.

override SIDE_BASE: u32;
override SIDE_STEP: u32;
override MIN_SIDE_VERSION: u32;
override MIN_SIDE: u32;
override MAX_SIDE: u32;
override METADATA_AP_POS_SLOTS: u32;
override METADATA_PARAM_WORDS: u32;
override METADATA_STATIC_AP_NUM_BASE: u32;
override METADATA_STATIC_AP_POS_BASE: u32;

const PROFILE_COUNT: u32 = 5u;
const SAMPLE_SIDE_X: u32 = 25u;
const SAMPLE_SIDE_Y: u32 = 26u;
const SAMPLE_METADATA_PROFILE: u32 = 27u;
const SAMPLE_METADATA_PROFILE_MASK: u32 = 0xffu;

const PARAM_SIDE_X: u32 = 0u;
const PARAM_SIDE_Y: u32 = 1u;
const PARAM_AP_NUM_X: u32 = METADATA_PARAM_PAYLOAD_AP_NUM_X;
const PARAM_AP_NUM_Y: u32 = METADATA_PARAM_PAYLOAD_AP_NUM_Y;
const PARAM_AP_POS_X: u32 = METADATA_PARAM_PAYLOAD_AP_POS_X;
const PARAM_AP_POS_Y: u32 = METADATA_PARAM_PAYLOAD_AP_POS_Y;
const PARAM_PROFILE: u32 = METADATA_PARAM_PROFILE;

@group(0) @binding(0) var<storage, read> sample: array<u32>;
@group(0) @binding(1) var<storage, read_write> grid: array<u32>;
@group(0) @binding(2) var<storage, read_write> params: array<u32>;
@group(0) @binding(3) var<storage, read> tables: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) local: vec3<u32>) {
    let lane = local.x;
    let profile = sample[SAMPLE_METADATA_PROFILE] & SAMPLE_METADATA_PROFILE_MASK;
    let side_x = sample[SAMPLE_SIDE_X];
    let side_y = sample[SAMPLE_SIDE_Y];
    let valid_x = side_x >= MIN_SIDE && side_x <= MAX_SIDE && (side_x - SIDE_BASE) % SIDE_STEP == 0u;
    let valid_y = side_y >= MIN_SIDE && side_y <= MAX_SIDE && (side_y - SIDE_BASE) % SIDE_STEP == 0u;
    if profile >= PROFILE_COUNT || !valid_x || !valid_y {
        if lane == 0u {
            grid[0] = 0u;
        }
        return;
    }

    let template = profile * METADATA_PARAM_WORDS;
    for (var word = lane; word < METADATA_PARAM_WORDS; word += 64u) {
        params[word] = tables[template + word];
    }
    storageBarrier();
    workgroupBarrier();

    if lane != 0u {
        return;
    }
    // The tables are indexed from the first side version.
    let index_x = (side_x - SIDE_BASE) / SIDE_STEP - MIN_SIDE_VERSION;
    let index_y = (side_y - SIDE_BASE) / SIDE_STEP - MIN_SIDE_VERSION;
    params[PARAM_SIDE_X] = side_x;
    params[PARAM_SIDE_Y] = side_y;
    params[PARAM_PROFILE] = profile;
    params[PARAM_AP_NUM_X] = tables[METADATA_STATIC_AP_NUM_BASE + index_x];
    params[PARAM_AP_NUM_Y] = tables[METADATA_STATIC_AP_NUM_BASE + index_y];
    for (var at = 0u; at < METADATA_AP_POS_SLOTS; at += 1u) {
        params[PARAM_AP_POS_X + at] = tables[METADATA_STATIC_AP_POS_BASE + index_x * METADATA_AP_POS_SLOTS + at];
        params[PARAM_AP_POS_Y + at] = tables[METADATA_STATIC_AP_POS_BASE + index_y * METADATA_AP_POS_SLOTS + at];
    }
}
