@group(0) @binding(8) var<storage, read_write> finder_rejections: array<atomic<u32>>;

fn rejection_mix(seed: u32, value: u32) -> u32 {
    return (seed ^ value) * 16777619u;
}

fn note_finder_rejection(rejection: FinderReject) {
    // A pass the retry schedule skipped walks masks an earlier pass left.
    if atomicLoad(&finder_rejections[REJECT_PREPARED]) == 0u { return; }
    atomicAdd(&finder_rejections[rejection.stage], 1u);
    let pass = atomicLoad(&finder_rejections[REJECT_PASS]);
    let base = atomicLoad(&finder_rejections[REJECT_ANGLE]);
    let walk = i32(base) + rejection.angle;
    let cell_x = min(u32(max(0.0, rejection.cx) * f32(REJECT_GRID) / f32(chain_params.width)), REJECT_GRID - 1u);
    let cell_y = min(u32(max(0.0, rejection.cy) * f32(REJECT_GRID) / f32(chain_params.height)), REJECT_GRID - 1u);
    var bucket = rejection_mix(pass, rejection.stage);
    bucket = rejection_mix(bucket, u32(rejection.typ + 1));
    bucket = rejection_mix(bucket, u32(rejection.channel + 1));
    bucket = rejection_mix(bucket, bitcast<u32>(walk));
    bucket = rejection_mix(bucket, rejection.reason);
    bucket = rejection_mix(bucket, u32(rejection.confirms));
    bucket = rejection_mix(bucket, cell_y * REJECT_GRID + cell_x) | 1u;
    // Probe neighbouring entries when two different buckets hash to the same
    // slot. Each bucket and the whole capture have independent sample limits.
    for (var probe = 0u; probe < 4u; probe++) {
        let slot = (bucket + probe) % REJECT_CAPACITY;
        let claim = atomicCompareExchangeWeak(&finder_rejections[REJECT_HEADER + slot], 0u, bucket);
        if !claim.exchanged && claim.old_value != bucket { continue; }
        if atomicAdd(&finder_rejections[REJECT_BUCKET_COUNT + slot], 1u) >= REJECT_BUCKET_KEEP {
            return;
        }
        let sample = atomicAdd(&finder_rejections[REJECT_COUNT], 1u);
        if sample >= REJECT_CAPACITY { return; }
        let at = REJECT_SAMPLE_BASE + sample * REJECT_SAMPLE_WORDS;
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
        return;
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
