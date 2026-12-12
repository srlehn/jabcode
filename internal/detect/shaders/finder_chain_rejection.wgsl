@group(0) @binding(8) var<storage, read_write> finder_rejections: array<atomic<u32>>;

fn rejection_mix(seed: u32, value: u32) -> u32 {
    return (seed ^ value) * 16777619u;
}

var<private> rejection_hit: u32;
var<private> rejection_output: u32;

// The line/channel and first run boundary identify the window independently
// of the atomic append order of the scan that produced it.
fn window_score(hit: u32) -> u32 {
    let at = (chain_params.record_base + hit) * 8u;
    var x = rejection_mix(records.data[at], records.data[at + 1u]);
    x ^= x >> 16u;
    x *= 0x7feb352du;
    return x ^ (x >> 15u);
}

fn note_finder_rejection(rejection: FinderReject) {
    // A pass the retry schedule skipped walks masks an earlier pass left.
    if atomicLoad(&finder_rejections[REJECT_PREPARED]) == 0u { return; }
    let pass = atomicLoad(&finder_rejections[REJECT_PASS]);
    let base = atomicLoad(&finder_rejections[REJECT_ANGLE]);
    let walk = i32(base) + rejection.angle;
    if rejection_output == 0u {
        atomicAdd(&finder_rejections[rejection.stage], 1u);
        let cell_x = min(u32(max(0.0, rejection.cx) * f32(REJECT_GRID) / f32(chain_params.width)), REJECT_GRID - 1u);
        let cell_y = min(u32(max(0.0, rejection.cy) * f32(REJECT_GRID) / f32(chain_params.height)), REJECT_GRID - 1u);
        var bucket = rejection_mix(pass, rejection.stage);
        bucket = rejection_mix(bucket, u32(rejection.typ + 1));
        bucket = rejection_mix(bucket, u32(rejection.channel + 1));
        bucket = rejection_mix(bucket, bitcast<u32>(walk));
        bucket = rejection_mix(bucket, rejection.reason);
        bucket = rejection_mix(bucket, u32(rejection.confirms));
        bucket = rejection_mix(bucket, cell_y * REJECT_GRID + cell_x);
        let slot = (bucket % (REJECT_CAPACITY / REJECT_BUCKET_KEEP)) * REJECT_BUCKET_KEEP
            + window_score(rejection_hit) % REJECT_BUCKET_KEEP;
        let next = atomicExchange(&finder_rejections[REJECT_HEADER + slot], rejection_hit + 1u);
        atomicStore(&finder_rejections[REJECT_LINKS + rejection_hit], next);
        return;
    }
    let at = REJECT_SAMPLE_BASE + (rejection_output - 1u) * REJECT_SAMPLE_WORDS;
    atomicStore(&finder_rejections[at + 0u], rejection.stage);
    atomicStore(&finder_rejections[at + 1u], pass);
    atomicStore(&finder_rejections[at + 2u], bitcast<u32>(rejection.typ));
    atomicStore(&finder_rejections[at + 3u], bitcast<u32>(rejection.channel));
    atomicStore(&finder_rejections[at + 4u], base);
    atomicStore(&finder_rejections[at + 5u], bitcast<u32>(walk));
    atomicStore(&finder_rejections[at + 6u], bitcast<u32>(rejection.cx));
    atomicStore(&finder_rejections[at + 7u], bitcast<u32>(rejection.cy));
    atomicStore(&finder_rejections[at + 8u], bitcast<u32>(rejection.ms));
    atomicStore(&finder_rejections[at + 9u], u32(rejection.confirms));
    atomicStore(&finder_rejections[at + 10u], rejection.reason);
    for (var run = 0u; run < 5u; run++) {
        atomicStore(&finder_rejections[at + 11u + run], u32(rejection.runs[run]));
    }
}

fn note_finder_chain_result(result: Outcome, rejection: FinderReject, failed: bool) {
    if (result.flags & (CHAIN_COLOR_EVALUATED | CHAIN_COLOR_OK)) == CHAIN_COLOR_EVALUATED {
        note_finder_rejection(finder_reject(REJECT_CHAIN_SIGNAL, result.typ, -1,
            result.cx, result.cy, result.ms));
    } else if failed {
        note_finder_rejection(rejection);
    }
}
