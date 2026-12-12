// One invocation owns each sample slot after the directional chain completes.
// The list order may vary. Select by score and break ties with the actual
// window coordinates. Across dispatches equal scores keep the earlier pass
// and direction, whose traversal order is fixed.
fn select_rejection(slot: u32) {
    var link = atomicExchange(&finder_rejections[REJECT_HEADER + slot], 0u);
    if link == 0u { return; }
    var best = link - 1u;
    var score = window_score(best);
    loop {
        link = atomicLoad(&finder_rejections[REJECT_LINKS + link - 1u]);
        if link == 0u { break; }
        let hit = link - 1u;
        let rank = window_score(hit);
        let a = (chain_params.record_base + hit) * 8u;
        let b = (chain_params.record_base + best) * 8u;
        if rank < score || (rank == score && (records.data[a] < records.data[b] ||
            (records.data[a] == records.data[b] && records.data[a + 1u] < records.data[b + 1u]))) {
            best = hit;
            score = rank;
        }
    }
    var output = atomicLoad(&finder_rejections[REJECT_INDEX + slot]);
    if output != 0u && score >= atomicLoad(&finder_rejections[REJECT_SCORE + slot]) { return; }
    if output == 0u {
        output = atomicAdd(&finder_rejections[REJECT_COUNT], 1u) + 1u;
        atomicStore(&finder_rejections[REJECT_INDEX + slot], output);
    }
    atomicStore(&finder_rejections[REJECT_SCORE + slot], score);
    rejection_output = output;
    atomicStore(&finder_rejections[REJECT_SAMPLE_BASE + output * REJECT_SAMPLE_WORDS - 1u], slot);
    // Reconstruct just the chosen walk while its masks and raw hit are still
    // resident. Only the original dispatch updates the finder summaries.
    _ = process_directional_hit(best);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if atomicLoad(&finder_rejections[REJECT_SELECT]) != 0u {
        if id.x < REJECT_CAPACITY { select_rejection(id.x); }
    } else if id.x < dispatch_args[3] {
        rejection_hit = id.x;
        summarize(process_directional_hit(id.x), directional_seed(id.x).ms);
    }
}
