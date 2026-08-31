// Commits one packed secondary to the breadth-first index map. A failed pack
// closes the root so no later queue iteration can consume stale output.

const RESULT_MAGIC: u32 = 0x4A414252u;
const RESULT_VERSION: u32 = 3u;
const RESULT_META_STATUS: u32 = 2u;
const RESULT_PAYLOAD_STATUS: u32 = 3u;
const RESULT_SLOT: u32 = 34u;
const RESULT_GEOMETRY: u32 = 35u;
const RESULT_SECONDARY_STATE: u32 = 64u;
const STATE_FAILED: u32 = 2u;

const CONTROL_ROOT_SLOT: u32 = 1u;
const CONTROL_POOL_COUNT: u32 = 0u;
const CONTROL_POOL_START: u32 = 109u;
const CONTROL_INDEX: u32 = 2u;
const CONTROL_POOL_SLOT: u32 = 5u;
const CONTROL_ACTIVE: u32 = 15u;
const CONTROL_MAP: u32 = 48u;

@group(0) @binding(0) var<storage, read_write> result: array<u32>;
@group(0) @binding(1) var<storage, read_write> control: array<u32>;

fn control_at(field: u32) -> u32 { return CONTROL_BASE + field; }

fn fail() {
    let root = control[control_at(CONTROL_ROOT_SLOT)] * RESULT_WORDS;
    result[root + RESULT_SECONDARY_STATE] = STATE_FAILED;
    control[control_at(CONTROL_POOL_COUNT)] = control[control_at(CONTROL_POOL_START)];
    control[control_at(CONTROL_ACTIVE)] = 0u;
}

@compute @workgroup_size(1)
fn main() {
    if control[control_at(CONTROL_ACTIVE)] == 0u { return; }
    let pool = control[control_at(CONTROL_POOL_SLOT)];
    let index = control[control_at(CONTROL_INDEX)];
    let base = RESULT_SECONDARY_BASE + pool * RESULT_WORDS;
    if result[base] != RESULT_MAGIC || result[base + 1u] != RESULT_VERSION ||
        result[base + RESULT_META_STATUS] != 0u || result[base + RESULT_PAYLOAD_STATUS] != 0u ||
        result[base + RESULT_SLOT] != control[control_at(CONTROL_ROOT_SLOT)] ||
        result[base + RESULT_GEOMETRY] != index {
        fail();
        return;
    }
    control[control_at(CONTROL_MAP + index)] = pool + 1u;
    control[control_at(CONTROL_INDEX)] = index + 1u;
}
