@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= dispatch_args[3] { return; }
    summarize(process_directional_hit(id.x), directional_seed(id.x).ms);
}
