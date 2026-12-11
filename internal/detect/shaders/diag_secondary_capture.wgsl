// Keeps, for a diagnosed batch, a record of every docked secondary the
// historical queue starts: the root it belongs to, its index, its host and the
// host side it docks to, the metadata the queue read or inherited for it, the
// metadata strip and full module grid the queue sampled for it, the finder quad
// the full grid was sampled through, and whether the queue committed it. The
// queue samples every secondary into one working grid, keeps its metadata in
// one working record and hands a failed tree's result slots to the next root,
// so each started secondary takes the next record of its own, kept for the
// whole batch.
//
// One dispatch follows each queue stage the phase word names. START opens a
// record when the queue's prepare left a secondary active. METADATA and SAMPLE
// copy the working grid while that secondary is still active, the sampler ran
// for it and its validity word says every module landed in the frame. SAMPLE
// also keeps the working metadata, whatever the sampler made of the grid: the
// queue samples a full grid only for a secondary whose metadata it holds. END
// marks the record committed when the queue's commit advanced past the
// secondary, and closes it.

const CONTROL_ROOT_SLOT: u32 = 1u;
const CONTROL_INDEX: u32 = 2u;
const CONTROL_HOST: u32 = 6u;
const CONTROL_HOST_POSITION: u32 = 7u;
const CONTROL_DOCKED_POSITION: u32 = 14u;
const CONTROL_ACTIVE: u32 = 15u;
const CONTROL_PATTERNS: u32 = 16u;

const INDIRECT_SAMPLE: u32 = 9u;
const INDIRECT_METADATA_ACTIVE: u32 = 12u;

@group(0) @binding(0) var<storage, read> control: array<u32>;
@group(0) @binding(1) var<storage, read> params: array<u32>;
@group(0) @binding(2) var<storage, read> grid: array<u32>;
@group(0) @binding(3) var<storage, read> indirect: array<u32>;
@group(0) @binding(4) var<storage, read_write> capture: array<u32>;
@group(0) @binding(5) var<storage, read> record: array<u32>;

fn control_at(field: u32) -> u32 {
    return CONTROL_BASE + field;
}

fn header(record: u32) -> u32 {
    return CAPTURE_HEADERS + record * HEADER_WORDS;
}

fn active() -> bool {
    return control[control_at(CONTROL_ACTIVE)] != 0u;
}

fn open_record() {
    capture[CAPTURE_CURRENT] = 0u;
    let record = capture[CAPTURE_COUNT];
    if !active() || record >= CAPACITY {
        return;
    }
    capture[CAPTURE_COUNT] = record + 1u;
    capture[CAPTURE_CURRENT] = record + 1u;
    let at = header(record);
    capture[at + HEADER_ROOT] = control[control_at(CONTROL_ROOT_SLOT)];
    capture[at + HEADER_INDEX] = control[control_at(CONTROL_INDEX)];
    capture[at + HEADER_HOST] = control[control_at(CONTROL_HOST)];
    capture[at + HEADER_DOCKED_POSITION] = control[control_at(CONTROL_DOCKED_POSITION)];
    capture[at + HEADER_HOST_POSITION] = control[control_at(CONTROL_HOST_POSITION)];
    capture[at + HEADER_STAGE] = STAGE_STARTED;
}

fn close_record() {
    let current = capture[CAPTURE_CURRENT];
    capture[CAPTURE_CURRENT] = 0u;
    if current == 0u {
        return;
    }
    let at = header(current - 1u);
    if active() && control[control_at(CONTROL_INDEX)] == capture[at + HEADER_INDEX] + 1u {
        capture[at + HEADER_STAGE] |= STAGE_COMMITTED;
    }
}

@compute @workgroup_size(COPY_WORKGROUP)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let phase = capture[CAPTURE_PHASE];
    if phase == PHASE_START || phase == PHASE_END {
        if id.x != 0u {
            return;
        }
        if phase == PHASE_START {
            open_record();
        } else {
            close_record();
        }
        return;
    }
    let current = capture[CAPTURE_CURRENT];
    if current == 0u || !active() || indirect[INDIRECT_SAMPLE] == 0u {
        return;
    }
    let slot = current - 1u;
    let at = header(slot);
    var stage = STAGE_SAMPLED;
    var side = HEADER_SIDE;
    var region = 2u * slot + 1u;
    if phase == PHASE_METADATA {
        if indirect[INDIRECT_METADATA_ACTIVE] == 0u {
            return;
        }
        stage = STAGE_METADATA;
        side = HEADER_METADATA_SIDE;
        region = 2u * slot;
    } else if id.x == 0u {
        for (var word = 0u; word < META_WORDS; word += 1u) {
            capture[at + HEADER_META + word] = record[METADATA_RECORD_NC + word];
        }
        capture[at + HEADER_META_DOCKED] = record[METADATA_RECORD_DOCKED_POSITION];
        capture[at + HEADER_STAGE] |= STAGE_DESCRIBED;
    }
    // A module the sampler rejected clears the validity word and leaves its
    // cell holding whatever an earlier use of the working grid put there.
    if grid[0] == 0u {
        return;
    }
    let side_x = params[SAMPLE_SIDE_X];
    let side_y = params[SAMPLE_SIDE_Y];
    let words = 1u + side_x * side_y;
    if words > GRID_WORDS {
        return;
    }
    if id.x < words {
        capture[CAPTURE_GRIDS + region * GRID_WORDS + id.x] = grid[id.x];
    }
    if id.x != 0u {
        return;
    }
    capture[at + side] = side_x;
    capture[at + side + 1u] = side_y;
    capture[at + HEADER_STAGE] |= stage;
    if phase == PHASE_SAMPLE {
        for (var word = 0u; word < 4u * PATTERN_WORDS; word += 1u) {
            capture[at + HEADER_PATTERNS + word] = control[control_at(CONTROL_PATTERNS + word)];
        }
    }
}
