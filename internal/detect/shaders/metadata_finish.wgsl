// Turns Part II's corrected bits into the symbol's declared shape: the two side
// versions, the two ECC weights and the mask reference.
//
// It exists as its own dispatch because the fields are only readable after the
// correction, and the correction is a dispatch of its own. Reading them on the
// host instead would be a second download, and it would have to happen before
// the payload correction rather than with the result, so no later fusion could
// absorb it.

override ERROR_CORRECTION_BITS: u32;
override MIN_COL_WEIGHT: u32;
override MIN_ROW_WEIGHT: u32;
override METADATA_PARAM_MAX_ROW_WEIGHT: u32;
override EVIDENCE_INITIAL: u32;
override EVIDENCE_CORRECTIONS: u32;

const STATUS_OK: u32 = 0u;
// The declared side does not match the grid the sampler produced, or the ECC
// weights are not ordered or exceed what the profile's reader accepts. The host
// treats both as metadata failures with ladders of their own rather than as a
// lost read.
const STATUS_SIZE_MISMATCH: u32 = 4u;
const STATUS_ECC_ORDER: u32 = 5u;

const VERSION_BITS: u32 = 10u;

const PARAM_SIDE_X: u32 = 0u;
const PARAM_SIDE_Y: u32 = 1u;

const RECORD_STATUS: u32 = METADATA_RECORD_STATUS;
const RECORD_SIDE_VERSION_X: u32 = METADATA_RECORD_VERSION_X;
const RECORD_SIDE_VERSION_Y: u32 = METADATA_RECORD_VERSION_Y;
const RECORD_ECL_X: u32 = METADATA_RECORD_ECL_X;
const RECORD_ECL_Y: u32 = METADATA_RECORD_ECL_Y;
const RECORD_MASK: u32 = METADATA_RECORD_MASK;
const RECORD_PART2_SYNDROME: u32 = METADATA_RECORD_SYNDROME_2;
const RECORD_PART2_INITIAL: u32 = METADATA_RECORD_PART2_INITIAL;
const RECORD_PART2_CORRECTIONS: u32 = METADATA_RECORD_PART2_CORRECTIONS;

@group(0) @binding(0) var<storage, read> params: array<u32>;
@group(0) @binding(1) var<storage, read> net: array<u32>;
@group(0) @binding(2) var<storage, read_write> record: array<u32>;
@group(0) @binding(3) var<storage, read> evidence: array<atomic<u32>>;

// message_bit reads one corrected bit. The corrector writes a status word per
// block ahead of the message, and Part II is a single block.
fn message_bit(index: u32) -> u32 {
    return net[1u + index] & 1u;
}

fn message_field(offset: u32, width: u32) -> u32 {
    var value = 0u;
    for (var i = 0u; i < width; i += 1u) {
        value += message_bit(offset + i) << (width - 1u - i);
    }
    return value;
}

@compute @workgroup_size(1)
fn main() {
    if record[RECORD_STATUS] != STATUS_OK {
        return;
    }
    record[RECORD_PART2_SYNDROME] = net[0];
    record[RECORD_PART2_INITIAL] = atomicLoad(&evidence[EVIDENCE_INITIAL]);
    record[RECORD_PART2_CORRECTIONS] = atomicLoad(&evidence[EVIDENCE_CORRECTIONS]);

    let version_x = message_field(0u, VERSION_BITS / 2u) + 1u;
    let version_y = message_field(VERSION_BITS / 2u, VERSION_BITS / 2u) + 1u;
    let ecl_x = message_field(VERSION_BITS, ERROR_CORRECTION_BITS / 2u) + MIN_COL_WEIGHT;
    let ecl_y = message_field(VERSION_BITS + ERROR_CORRECTION_BITS / 2u, ERROR_CORRECTION_BITS / 2u) +
        MIN_ROW_WEIGHT;
    let mask = message_field(VERSION_BITS + ERROR_CORRECTION_BITS, 3u);

    record[RECORD_SIDE_VERSION_X] = version_x;
    record[RECORD_SIDE_VERSION_Y] = version_y;
    record[RECORD_ECL_X] = ecl_x;
    record[RECORD_ECL_Y] = ecl_y;
    record[RECORD_MASK] = mask;

    if version_x * 4u + 17u != params[PARAM_SIDE_X] ||
        version_y * 4u + 17u != params[PARAM_SIDE_Y] {
        record[RECORD_STATUS] = STATUS_SIZE_MISMATCH;
        return;
    }
    if ecl_x >= ecl_y || ecl_y > params[METADATA_PARAM_MAX_ROW_WEIGHT] {
        record[RECORD_STATUS] = STATUS_ECC_ORDER;
    }
}
