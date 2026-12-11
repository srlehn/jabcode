// Digests a prepared `--diag` picture, so the host can tell a repeat of a
// picture it already holds without downloading it. Each of four lanes is the
// wrapping sum, over every word, of the word scrambled together with its index
// under the lane's own seed. A sum is the same in any order, so the digest does
// not depend on how invocations are scheduled, and the index keeps a picture
// apart from a rearrangement of its pixels. The digest must start zeroed.

struct Params {
    words: u32,
}

@group(0) @binding(0) var<storage, read> picture: array<u32>;
@group(0) @binding(1) var<storage, read_write> digest: array<atomic<u32>, 4>;
@group(0) @binding(2) var<storage, read> params: Params;

const SEEDS = array<u32, 4>(0x9e3779b9u, 0x85ebca6bu, 0xc2b2ae35u, 0x27d4eb2fu);

var<workgroup> partial: array<atomic<u32>, 4>;

// scramble is a bijective integer hash, so two words at the same index never
// scramble alike.
fn scramble(value: u32) -> u32 {
    var x = value;
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

@compute @workgroup_size(WORKGROUP)
fn main(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    if local < 4u {
        atomicStore(&partial[local], 0u);
    }
    workgroupBarrier();
    var sums = array<u32, 4>(0u, 0u, 0u, 0u);
    for (var i = id.x; i < params.words; i += groups.x * WORKGROUP) {
        let word = picture[i];
        for (var lane = 0u; lane < 4u; lane += 1u) {
            sums[lane] += scramble(word ^ scramble(i ^ SEEDS[lane]));
        }
    }
    for (var lane = 0u; lane < 4u; lane += 1u) {
        atomicAdd(&partial[lane], sums[lane]);
    }
    workgroupBarrier();
    if local < 4u {
        atomicAdd(&digest[local], atomicLoad(&partial[local]));
    }
}
