// Fused windows compacted by subgroup ballot when the workgroup layout permits
// it, with the portable workgroup scan selected inside the same dispatch when
// it does not.
//
// The workgroup scan costs log2(WORKGROUP) rounds and two barriers per round to
// answer one question: how many boundaries precede mine in this block. A
// subgroup answers it in one ballot and one countOneBits with no barrier,
// leaving only a scan across the handful of subgroups in the workgroup.
//
// The fast path derives a subgroup index as local_invocation_index /
// subgroup_size, which is meaningful only when the workgroup is partitioned
// into full, linearly assigned subgroups. RequireFullSubgroups guarantees the
// subgroups are full; neither Vulkan nor the WGSL subgroups extension defines
// the assignment order. Every workgroup therefore measures that relationship
// and uniformly chooses the workgroup scan when it does not hold. The choice
// never crosses the host.
//
// subgroupBallot must be reached in uniform control flow. The call sits above
// the adaptive branch in the block loop, whose bounds come from the workgroup
// id and the read-only parameter block. The layout flag is initialized and
// settled across barriers before it controls a branch containing barriers, so
// every invocation in the workgroup takes the same compaction path.

const MAX_SUBGROUPS: u32 = WORKGROUP / 4u;

var<workgroup> subgroup_totals: array<u32, MAX_SUBGROUPS>;
var<workgroup> flags: array<u32, WORKGROUP>;
var<workgroup> layout_linear: atomic<u32>;

fn ballot_count(b: vec4<u32>) -> u32 {
    return countOneBits(b.x) + countOneBits(b.y) + countOneBits(b.z) + countOneBits(b.w);
}

// ballot_prefix counts set bits strictly below id. The shift is never 32: the
// middle branch only runs when id - base is 1..31, and id == base contributes
// nothing.
fn ballot_prefix(b: vec4<u32>, id: u32) -> u32 {
    var total = 0u;
    for (var w = 0u; w < 4u; w++) {
        let base = w * 32u;
        if id >= base + 32u {
            total = total + countOneBits(b[w]);
        } else if id > base {
            total = total + countOneBits(b[w] & ((1u << (id - base)) - 1u));
        }
    }
    return total;
}

// Hillis-Steele inclusive scan over flags. It is reached uniformly by a whole
// workgroup only when the subgroup lane mapping is not linear.
fn scan_inclusive(lane: u32) -> u32 {
    var offset = 1u;
    loop {
        if offset >= WORKGROUP {
            break;
        }
        var addend = 0u;
        if lane >= offset {
            addend = flags[lane - offset];
        }
        workgroupBarrier();
        if lane >= offset {
            flags[lane] = flags[lane] + addend;
        }
        workgroupBarrier();
        offset = offset * 2u;
    }
    return flags[lane];
}

@compute @workgroup_size(WORKGROUP)
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
    @builtin(subgroup_size) sg_size: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32,
) {
    let line = group.x;
    let channel = group.y;
    if line >= params.line_count || (params.channel_mask & (1u << channel)) == 0u {
        return;
    }
    let origin = line_origin(line);
    let clip = clip_line(origin);
    if clip.z == 0 {
        return;
    }
    let key = line * 3u + channel;
    let span_start = clip.x;
    let span_end = clip.y;

    if lane == 0u {
        carry = 0u;
        atomicStore(&layout_linear, 1u);
    }
    workgroupBarrier();
    if sg_size < 4u || WORKGROUP % sg_size != 0u || sg_lane != lane % sg_size {
        atomicStore(&layout_linear, 0u);
    }
    workgroupBarrier();
    let use_ballot = atomicLoad(&layout_linear) != 0u;

    var block = span_start;
    loop {
        if block > span_end {
            break;
        }
        let i = block + i32(lane);
        let starts = block_flag(origin, channel, i, span_start, i <= span_end, lane);

        // The ballot is unconditional even when the portable result will be
        // selected, which keeps the subgroup operation in uniform control flow.
        let ballot = subgroupBallot(starts);
        var index = 0u;
        var n = 0u;
        if use_ballot {
            let sg_index = lane / sg_size;
            let sg_count = WORKGROUP / sg_size;
            let within = ballot_prefix(ballot, sg_lane);
            if sg_lane == 0u {
                subgroup_totals[sg_index] = ballot_count(ballot);
            }
            workgroupBarrier();
            var before = 0u;
            for (var s = 0u; s < sg_count; s++) {
                if s < sg_index {
                    before = before + subgroup_totals[s];
                }
                n = n + subgroup_totals[s];
            }
            index = before + within + 1u;
        } else {
            workgroupBarrier();
            flags[lane] = select(0u, 1u, starts);
            workgroupBarrier();
            index = scan_inclusive(lane);
            n = flags[WORKGROUP - 1u];
        }
        if starts {
            bpos[5u + index - 1u] = bitcast<u32>(i);
        }
        workgroupBarrier();

        flush_block(origin, channel, key, n, lane);
        block += i32(WORKGROUP);
    }

    // The terminal boundary closes the last run, and closes the last windows
    // with it, so it goes through the same path as a one-boundary block.
    if lane == 0u {
        bpos[5u] = bitcast<u32>(span_end + 1);
    }
    workgroupBarrier();
    flush_block(origin, channel, key, 1u, lane);
}
