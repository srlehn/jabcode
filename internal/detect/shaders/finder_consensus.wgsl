// SelectFinderQuadByGeometry over the family pool, for a decision whose quad is
// inconsistent: of every quad with one candidate of each type, the one with the
// best ScoreFinderQuad, which then replaces the decision's.
//
// The host walks the types' candidates in pool order, nests them FP0 outermost,
// keeps a strictly better score and, at one FP0 to FP2, the first FP3 among
// equals. Numbering the quads in that nesting, the winner is the lowest number
// at the lowest score, so the device scores every quad in parallel and reduces
// twice: the score's bits first, which order as the scores do since none is
// negative, then the number. The host's bounding rectangle and module prunes
// only skip quads the score's own gates reject, so scoring all of them changes
// nothing.
//
// The candidates are the pool as it stood when the decision took its quad. The
// live pool goes on merging every later direction, replacing matched entries
// with better-supported ones, while the host's fallback keeps the candidates
// its winning direction saw; scoring the live pool could pick another quad or
// pass the limit on quads where the host does not. A decision's first quad is
// the only inconsistent one it ever holds, so a copy taken after each fold
// once that quad is in place, and only then, is that pool.
//
// One kernel, five stages, chosen by the stage word: copy the pool, which runs
// after every fold's decision; then partition the copy by type and size the
// scoring; score; pick; and apply the winner. Beyond the host's limit on quads
// it does nothing, as the host does.
//
// After a stream's row walk it runs in row mode: a stream samples the rows'
// quad, as the host's sampler repairs it, before any other direction may
// replace it, so a winner there also stops the directional folds. The host
// still turns the scan when that quad does not decode, which the device cannot
// do once its folds are stopped, so a winner there is marked in the decision's
// diagnostics for the batch to leave its family unjudged.

const STAGE_PARTITION: u32 = 0u;
const STAGE_SCORE: u32 = 1u;
const STAGE_PICK: u32 = 2u;
const STAGE_APPLY: u32 = 3u;
const STAGE_SNAPSHOT: u32 = 4u;

const WORKGROUP: u32 = 256u;
const MAX_QUADS: u32 = 4000000u;

const PAT_WORDS: u32 = 6u;
const PAT_TYP: u32 = 0u;
const PAT_DIRECTION: u32 = 1u;
const PAT_X: u32 = 2u;
const PAT_Y: u32 = 3u;
const PAT_MODULE: u32 = 4u;

const POOL_COUNT: u32 = 0u;

const DECISION_HAVE: u32 = 0u;
const DECISION_CONSISTENT: u32 = 1u;
const DECISION_DECLINED: u32 = 2u;
const DECISION_MISSING: u32 = 3u;
const DECISION_PATTERNS: u32 = 8u;
const DECISION_DIAGNOSTIC: u32 = 83u;
const DIAGNOSTIC_ROW_REPAIRED: u32 = 1u << 14u;

// The copy: whether this locate has taken it, its entry count, its entries.
const SNAPSHOT_TAKEN: u32 = 0u;
const SNAPSHOT_COUNT: u32 = 1u;
const SNAPSHOT_ENTRIES: u32 = 2u;

// The scratch record: whether the stage runs, the number of quads, each type's
// count and its first index in the partition, then the partition itself.
const META_ACTIVE: u32 = 0u;
const META_QUADS: u32 = 1u;
const META_COUNT: u32 = 2u;
const META_OFFSET: u32 = 6u;
const META_WORDS: u32 = 10u;

const BEST_SCORE: u32 = 0u;
const BEST_QUAD: u32 = 1u;
const NONE: u32 = 0xffffffffu;

@group(0) @binding(0) var<storage, read> params: array<u32>;
@group(0) @binding(1) var<storage, read_write> decision: array<u32>;
@group(0) @binding(2) var<storage, read> pool: array<u32>;
@group(0) @binding(3) var<storage, read> pool_record: array<u32>;
@group(0) @binding(4) var<storage, read_write> scratch: array<u32>;
@group(0) @binding(5) var<storage, read_write> best: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> indirect: array<u32>;
// The directional folds' indirect size, which row mode zeroes.
@group(0) @binding(7) var<storage, read_write> later: array<u32>;
@group(0) @binding(8) var<storage, read_write> snapshot: array<u32>;

const PARAM_STAGE: u32 = 0u;
const PARAM_ROW: u32 = 1u;

var<workgroup> pending: u32;

fn entry(index: u32, field: u32) -> u32 {
    return snapshot[SNAPSHOT_ENTRIES + index * PAT_WORDS + field];
}

// snapshot_pool copies the pool, across the workgroup, the first time this
// locate's decision holds a quad the consensus may replace.
fn snapshot_pool(lane: u32) {
    if lane == 0u {
        let wanted = snapshot[SNAPSHOT_TAKEN] == 0u && decision[DECISION_HAVE] != 0u &&
            decision[DECISION_CONSISTENT] == 0u && decision[DECISION_DECLINED] == 0u &&
            decision[DECISION_MISSING] == 0u;
        pending = select(0u, 1u, wanted);
    }
    workgroupBarrier();
    if pending == 0u {
        return;
    }
    let room = min(arrayLength(&pool), arrayLength(&snapshot) - SNAPSHOT_ENTRIES) / PAT_WORDS;
    let count = min(pool_record[POOL_COUNT], room);
    for (var word = lane; word < count * PAT_WORDS; word += WORKGROUP) {
        snapshot[SNAPSHOT_ENTRIES + word] = pool[word];
    }
    if lane == 0u {
        snapshot[SNAPSHOT_COUNT] = count;
        snapshot[SNAPSHOT_TAKEN] = 1u;
    }
}

// pool_index is the pool entry of corner t, at its number within its type.
fn pool_index(t: u32, number: u32) -> u32 {
    return scratch[META_WORDS + scratch[META_OFFSET + t] + number];
}

// quad_entries numbers back into the four pool entries, FP3 varying fastest.
fn quad_entries(quad: u32) -> array<u32, 4> {
    var entries: array<u32, 4>;
    var rest = quad;
    for (var k = 0u; k < 4u; k += 1u) {
        let t = 3u - k;
        let count = scratch[META_COUNT + t];
        entries[t] = pool_index(t, rest % count);
        rest = rest / count;
    }
    return entries;
}

fn score_entries(entries: array<u32, 4>) -> vec2<f32> {
    var px: array<f32, 4>;
    var py: array<f32, 4>;
    var ms: array<f32, 4>;
    for (var t = 0u; t < 4u; t += 1u) {
        px[t] = bitcast<f32>(entry(entries[t], PAT_X));
        py[t] = bitcast<f32>(entry(entries[t], PAT_Y));
        ms[t] = bitcast<f32>(entry(entries[t], PAT_MODULE));
    }
    return score_quad(px, py, ms);
}

// partition lists each type's entries of the copy in pool order and sizes the
// scoring dispatches, or sizes them empty where the decision needs no
// consensus.
fn partition() {
    for (var t = 0u; t < 4u; t += 1u) {
        scratch[META_COUNT + t] = 0u;
    }
    atomicStore(&best[BEST_SCORE], NONE);
    atomicStore(&best[BEST_QUAD], NONE);
    scratch[META_ACTIVE] = 0u;
    scratch[META_QUADS] = 0u;
    indirect[0] = 0u;
    indirect[1] = 1u;
    indirect[2] = 1u;
    // A decision with a constructed corner keeps its alternatives, and a
    // consistent or declined one needs nothing.
    if decision[DECISION_HAVE] == 0u || decision[DECISION_CONSISTENT] != 0u ||
        decision[DECISION_DECLINED] != 0u || decision[DECISION_MISSING] != 0u ||
        snapshot[SNAPSHOT_TAKEN] == 0u {
        return;
    }
    let count = snapshot[SNAPSHOT_COUNT];
    let room = arrayLength(&scratch) - META_WORDS;
    if count > room {
        return;
    }
    for (var i = 0u; i < count; i += 1u) {
        let t = entry(i, PAT_TYP);
        if t < 4u {
            scratch[META_COUNT + t] += 1u;
        }
    }
    var offset = 0u;
    var quads = 1u;
    for (var t = 0u; t < 4u; t += 1u) {
        let n = scratch[META_COUNT + t];
        scratch[META_OFFSET + t] = offset;
        offset += n;
        if n == 0u || quads > MAX_QUADS / n {
            return;
        }
        quads *= n;
    }
    var placed: array<u32, 4>;
    for (var i = 0u; i < count; i += 1u) {
        let t = entry(i, PAT_TYP);
        if t < 4u {
            scratch[META_WORDS + scratch[META_OFFSET + t] + placed[t]] = i;
            placed[t] += 1u;
        }
    }
    scratch[META_ACTIVE] = 1u;
    scratch[META_QUADS] = quads;
    indirect[0] = (quads + WORKGROUP - 1u) / WORKGROUP;
}

// apply writes the winning quad into the decision, each corner's direction
// reduced to its sign as the host's consensus leaves it, and records the quad
// as consistent, which it is under stricter gates than the decision's.
fn apply() {
    let quad = atomicLoad(&best[BEST_QUAD]);
    if scratch[META_ACTIVE] == 0u || quad == NONE {
        return;
    }
    let entries = quad_entries(quad);
    for (var t = 0u; t < 4u; t += 1u) {
        for (var w = 0u; w < PAT_WORDS; w += 1u) {
            var word = entry(entries[t], w);
            if w == PAT_DIRECTION {
                word = bitcast<u32>(select(-1, 1, bitcast<i32>(word) >= 0));
            }
            decision[DECISION_PATTERNS + t * PAT_WORDS + w] = word;
        }
    }
    decision[DECISION_CONSISTENT] = 1u;
    if params[PARAM_ROW] != 0u {
        decision[DECISION_DIAGNOSTIC] |= DIAGNOSTIC_ROW_REPAIRED;
        later[0] = 0u;
        later[1] = 0u;
        later[2] = 0u;
    }
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let stage = params[PARAM_STAGE];
    if stage == STAGE_SNAPSHOT {
        snapshot_pool(gid.x);
        return;
    }
    if stage == STAGE_PARTITION || stage == STAGE_APPLY {
        if gid.x != 0u {
            return;
        }
        if stage == STAGE_PARTITION {
            partition();
            // The final consensus is the copy's last reader, so the next
            // locate starts without it; row mode leaves it for that one.
            if params[PARAM_ROW] == 0u {
                snapshot[SNAPSHOT_TAKEN] = 0u;
            }
        } else {
            apply();
        }
        return;
    }
    let quad = gid.x;
    if scratch[META_ACTIVE] == 0u || quad >= scratch[META_QUADS] {
        return;
    }
    let scored = score_entries(quad_entries(quad));
    if scored.y == 0.0 {
        return;
    }
    let bits = bitcast<u32>(scored.x);
    if stage == STAGE_SCORE {
        atomicMin(&best[BEST_SCORE], bits);
    } else if bits == atomicLoad(&best[BEST_SCORE]) {
        atomicMin(&best[BEST_QUAD], quad);
    }
}
