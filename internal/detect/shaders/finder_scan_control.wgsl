// Configures the sweep both families share for one direction: geometry once,
// and the channel mask as the union of the families still asking for it. The
// family-local half is finder_chain_control.wgsl. A control writing both could
// only run once per family, and the second run would reconfigure the first
// family's scan.
//
// A settled family contributes no channel, so its sibling continuing does not
// put it back in the sweep.

const BIN_WIDTH: u32 = 0u;
const BIN_HEIGHT: u32 = 1u;
const BIN_ROW_STRIDE: u32 = 9u;

const DIRECTION_COUNT: u32 = 6u;
const SCAN_SKIP_CROSS_CHECK: u32 = 2u;
const MAX_LANES: u32 = 2u;

@group(0) @binding(0) var<storage, read> binarizer: array<u32>;

// Each lane's indirect gate: three dimension words, x saying whether that
// family still wants work. A lane the caller did not ask for has no gate, so
// lanes[] reports it inactive instead.
@group(0) @binding(1) var<storage, read> gate_a: array<u32>;
@group(0) @binding(2) var<storage, read> gate_b: array<u32>;

@group(0) @binding(3) var<storage, read_write> cursor: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> scan_params: array<u32>;
@group(0) @binding(5) var<storage, read_write> scan_args: array<u32>;

// lanes[0] is a bit per slot saying which lanes this locate weighs; lanes[1 + i]
// is slot i's seek channel and lanes[1 + MAX_LANES + i] the region it records
// into. Slots are fixed, so a locate running one family leaves the other's slot
// inactive rather than taking its place and its gate. The cursor is here rather
// than on a lane because one direction basis serves both.
@group(0) @binding(6) var<storage, read> lanes: array<u32>;
@group(0) @binding(7) var<storage, read> success: array<u32>;

fn direction_degrees(slot: u32) -> f32 {
    switch slot {
    case 0u: { return 90.0; }
    case 1u: { return 15.0; }
    case 2u: { return 30.0; }
    case 3u: { return 45.0; }
    case 4u: { return 60.0; }
    default: { return 75.0; }
    }
}

fn direction(angle: f32) -> vec3<f32> {
    let radians = angle * 0.017453292519943295;
    let c = cos(radians);
    let s = sin(radians);
    let major = max(abs(c), abs(s));
    return vec3<f32>(c / major, s / major, 1.0 / major);
}

fn lane_active(index: u32) -> bool {
    if success[0] != 0u {
        return false;
    }
    if (lanes[0] & (1u << index)) == 0u {
        return false;
    }
    if index == 0u {
        return gate_a[0] != 0u;
    }
    return gate_b[0] != 0u;
}

@compute @workgroup_size(1)
fn main() {
    let slot = atomicAdd(&cursor[0], 1u);
    if slot >= DIRECTION_COUNT {
        scan_args[0] = 0u;
        scan_args[1] = 1u;
        scan_args[2] = 1u;
        scan_args[3] = 0u;
        return;
    }

    let width = binarizer[BIN_WIDTH];
    let height = binarizer[BIN_HEIGHT];
    let step = max(binarizer[BIN_ROW_STRIDE], 1u);
    let degrees = direction_degrees(slot);
    let base = direction(degrees);
    let radians = degrees * 0.017453292519943295;
    let nx = -sin(radians);
    let ny = cos(radians);
    let x_extent = f32(max(width, 1u) - 1u);
    let y_extent = f32(max(height, 1u) - 1u);
    let q_lo = min(0.0, x_extent * nx) + min(0.0, y_extent * ny);
    let q_hi = max(0.0, x_extent * nx) + max(0.0, y_extent * ny);
    let line_count = u32(floor((q_hi - q_lo) / f32(step))) + 1u;

    // Active lanes only, so both gates closed means a zero-width dispatch.
    var mask = 0u;
    var wanted = false;
    for (var index = 0u; index < MAX_LANES; index++) {
        if !lane_active(index) {
            continue;
        }
        mask = mask | (1u << lanes[1u + index]);
        wanted = true;
    }

    scan_params[0] = width;
    scan_params[1] = height;
    scan_params[2] = mask;
    scan_params[3] = width + height;
    scan_params[4] = bitcast<u32>(base.x);
    scan_params[5] = bitcast<u32>(base.y);
    scan_params[6] = bitcast<u32>(nx);
    scan_params[7] = bitcast<u32>(ny);
    scan_params[8] = bitcast<u32>(q_lo);
    scan_params[9] = bitcast<u32>(f32(step));
    scan_params[10] = line_count;
    scan_params[11] = 0u;
    scan_params[12] = 0u;
    scan_params[13] = SCAN_SKIP_CROSS_CHECK;
    scan_params[14] = scan_region_capacity(width, height);
    for (var channel = 0u; channel < 3u; channel++) {
        scan_params[15u + channel] = 0u;
    }
    for (var index = 0u; index < MAX_LANES; index++) {
        if (lanes[0] & (1u << index)) == 0u {
            continue;
        }
        scan_params[15u + lanes[1u + index]] = lanes[1u + MAX_LANES + index];
    }
    scan_params[18] = bitcast<u32>(degrees);

    scan_args[0] = select(0u, line_count, wanted);
    scan_args[1] = 3u;
    scan_args[2] = 1u;
    scan_args[3] = 0u;
}
