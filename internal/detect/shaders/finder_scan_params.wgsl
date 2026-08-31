// Shared parameter block and mask binding for the directional scan kernels.
//
// The directional prototypes differ only in how they compact and in how the
// masks are stored, so everything they agree on lives here and is concatenated
// ahead of a mask accessor, the geometry helpers and one body. Duplicating the
// clip and the addressing per prototype would make them incomparable the first
// time one of the copies was fixed.

struct Params {
    width: u32,
    height: u32,
    channel_mask: u32,
    // Samples per line, uniform across lines so a run slot is a plain
    // (line, channel, index) triple and needs no prefix over earlier lines.
    line_length: u32,
    dx: f32,
    dy: f32,
    nx: f32,
    ny: f32,
    q_lo: f32,
    q_step: f32,
    line_count: u32,
    // Boundary slots available per line and channel. Writes past it are
    // dropped, but the count reported is the true one so the host can tell a
    // complete list from a truncated one and grow or reroute.
    run_capacity: u32,
    // Words per channel plane in the bitplane layout. The interleaved layout
    // ignores it.
    plane_words: u32,
    // Behaviour bits. Only the fused window kernels read them.
    flags: u32,
    // Records reserved per region. One sweep carries both seek channels, and
    // the families consuming them are independent ladders: one overflowing must
    // not truncate the other or leave it looking covered.
    region_stride: u32,
    // Which region each channel records into. Three scalars rather than an
    // array because this block is uniform, where array elements sit on a
    // sixteen-byte stride and the host's packed words would land wrong.
    channel_region_0: u32,
    channel_region_1: u32,
    channel_region_2: u32,
    // The direction this sweep runs, so the family-local chain control derives
    // its walk basis from the angle that was scanned rather than recovering it
    // from the basis vectors.
    direction_degrees: f32,
}

// FLAG_EMIT_UNCONFIRMED makes the fused window kernels record every window that
// passed along the scan line, whether or not an off-line walk confirmed it, with
// the verdict still attached to each record.
//
// It exists because the counters cannot answer the question the cross-check has
// to be judged on. counters[3] gives the number of pre-cross-check windows, and
// a number cannot be diffed against the CPU sweep's candidate set: two runs with
// equal totals can have exchanged candidates. This mode makes the set itself
// readable, so the filter's recall is measured rather than inferred.
//
// It is a measurement mode, not a route: the walks still run and the extra
// records still cost bandwidth. Nothing selects it automatically.
const FLAG_EMIT_UNCONFIRMED: u32 = 1u;

// FLAG_SKIP_CROSS_CHECK drops the off-line walks entirely, so every window that
// passes along the scan line is recorded with no verdict attached.
//
// This is the route's mode, and the reason is capability rather than speed. The
// CPU seek reports every along-line signature and confirms much later, on the
// other two channels; the walks here confirm on the seek channel and reject
// candidates that chain would have kept. Skipping them makes this stage a
// candidate generator and nothing else, which is what it is replacing. That it
// is also the cheapest mode - the walks are most of the stage's cost - is a
// convenience, not the argument.
const FLAG_SKIP_CROSS_CHECK: u32 = 2u;

// Neither address space is a style choice. `masks` is a runtime-sized array,
// which WGSL permits only in the storage address space; no host API could make
// it a uniform buffer. Params is a fixed block of nineteen scalars read
// identically by every invocation, which is what the uniform address space is
// for and what puts it on the constant path where hardware has one. Uniform
// raises the struct's required alignment to 16 and leaves the scalars packed,
// which is why the region map is three scalars and not an array: array elements
// there would sit on a sixteen-byte stride and the host's packed words would
// land on the wrong offsets.
//
// For params alone the choice would not have affected correctness either way:
// the analysis treats read-only module-scope variables as uniform, storage or
// not. But read-only is not the whole story, and the distinction matters for the
// barrier-carrying loops below. A *fixed* access such as params.line_length is
// uniform, which is what lets those loops be proved uniform. An *indexed* access
// such as masks[pixel] is not: indexing propagates the uniformity of the index,
// and the mask reads here are indexed by sample position, which is per lane.
// That is fine because no barrier or subgroup operation is ever reached through
// a branch on a mask value - the sampled bits only ever feed data, never control
// flow that a collective operation sits inside.
@group(0) @binding(0) var<storage, read> masks: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;

// region_of maps a scan channel to the record region it writes into.
fn region_of(channel: u32) -> u32 {
    switch channel {
    case 0u: { return params.channel_region_0; }
    case 1u: { return params.channel_region_1; }
    default: { return params.channel_region_2; }
    }
}
