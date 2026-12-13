// Packs the host-visible primary result after metadata interpretation and
// payload correction. The correction workspace stores one u32 per bit because
// that is the useful compute shape; the transfer shape is a compact bitset plus
// only the metadata fields and palette bytes the host consumes.

override SIDE_BASE: u32;
override SIDE_STEP: u32;
override MIN_SIDE_VERSION: u32;
override MAX_SIDE_VERSION: u32;
override MIN_SIDE: u32;
override MAX_PAYLOAD_BITS: u32;
override MIN_COL_WEIGHT: u32;
override MAX_BLOCKS: u32;
override RESULT_MAGIC: u32;
override RESULT_VERSION: u32;
override RESULT_HEADER_WORDS: u32;
override RESULT_PAYLOAD: u32;
override RESULT_DESCRIPTOR: u32;
override RESULT_DESCRIPTOR_WORDS: u32;
override EVIDENCE_INITIAL: u32;
override EVIDENCE_HARD_RESIDUAL: u32;
override EVIDENCE_CORRECTIONS: u32;
override EVIDENCE_SOFT_USED: u32;
override EVIDENCE_SOFT_RESIDUAL: u32;
override EVIDENCE_SOFT_ITERATIONS: u32;

const WORKGROUP: u32 = 256u;

const RESULT_META_STATUS: u32 = 2u;
const RESULT_PAYLOAD_STATUS: u32 = 3u;
const RESULT_META_MODULES: u32 = 4u;
const RESULT_NC: u32 = 5u;
const RESULT_COLORS: u32 = 6u;
const RESULT_VERSION_X: u32 = 7u;
const RESULT_VERSION_Y: u32 = 8u;
const RESULT_ECL_X: u32 = 9u;
const RESULT_ECL_Y: u32 = 10u;
const RESULT_MASK: u32 = 11u;
const RESULT_SYNDROME_1: u32 = 12u;
const RESULT_SYNDROME_2: u32 = 13u;
const RESULT_PALETTE_BYTES: u32 = 14u;
const RESULT_NET_BITS: u32 = 15u;
const RESULT_META_PART1_INITIAL: u32 = 16u;
const RESULT_META_PART1_CORRECTIONS: u32 = 17u;
const RESULT_META_PART2_INITIAL: u32 = 18u;
const RESULT_META_PART2_CORRECTIONS: u32 = 19u;
const RESULT_PALETTE_SEPARATION: u32 = 20u;
const RESULT_PALETTE_DISAGREEMENT: u32 = 21u;
const RESULT_FIXED_AGREEMENTS: u32 = 22u;
const RESULT_FIXED_CHECKS: u32 = 23u;
const RESULT_EVIDENCE_FLAGS: u32 = 24u;
const RESULT_PAYLOAD_INITIAL: u32 = 25u;
const RESULT_PAYLOAD_HARD_RESIDUAL: u32 = 26u;
const RESULT_PAYLOAD_CORRECTIONS: u32 = 27u;
const RESULT_PAYLOAD_SOFT_USED: u32 = 28u;
const RESULT_PAYLOAD_SOFT_RESIDUAL: u32 = 29u;
const RESULT_PAYLOAD_SOFT_ITERATIONS: u32 = 30u;
const RESULT_SIDE_X: u32 = 31u;
const RESULT_SIDE_Y: u32 = 32u;
const RESULT_PROFILE: u32 = 33u;
const RESULT_SLOT: u32 = 34u;
const RESULT_GEOMETRY: u32 = 35u;
const RESULT_CORNER: u32 = 36u;
const RESULT_DEGREES: u32 = 37u;
const RESULT_PRINT: u32 = 38u;
const RESULT_DOCKED_POSITION: u32 = 39u;
const RESULT_PATTERNS: u32 = 40u;
const RESULT_SECONDARY_STATE: u32 = 64u;

const SAMPLE_DEST_WIDTH: u32 = 25u;
const SAMPLE_DEST_HEIGHT: u32 = 26u;
const SAMPLE_METADATA_CONTROL: u32 = 27u;
const METADATA_PROFILE_MASK: u32 = 0xffu;
const METADATA_SLOT_SHIFT: u32 = 8u;
const METADATA_BATCH_FLAG: u32 = 0x10000u;
const METADATA_SECONDARY_FLAG: u32 = 0x20000u;
const METADATA_COMPACT_FLAG: u32 = 0x40000u;
const PROFILE_PRE_V2_C: u32 = 4u;
const STATUS_DEFAULT: u32 = 1u;

const CONTROL_GEOMETRY: u32 = 0u;
const CONTROL_CORNER: u32 = 1u;
const CONTROL_DEGREES: u32 = 2u;
const CONTROL_VALID: u32 = 3u;
const CONTROL_PATTERNS: u32 = 4u;
const PATTERN_WORDS: u32 = 24u;
const CONTROL_PRINT: u32 = 28u;
const SECONDARY_ROOT_SLOT: u32 = 1u;
const SECONDARY_INDEX: u32 = 2u;
const SECONDARY_HOST: u32 = 6u;
const SECONDARY_HOST_POSITION: u32 = 7u;
const SECONDARY_PATTERNS: u32 = 16u;

const PAYLOAD_OK: u32 = 0u;
const PAYLOAD_FAILED: u32 = 1u;
const PAYLOAD_REJECTED: u32 = 2u;
const PAYLOAD_INVALID: u32 = 3u;

const RECORD_STATUS: u32 = METADATA_RECORD_STATUS;
const RECORD_MODULES: u32 = METADATA_RECORD_MODULES;
const RECORD_NC: u32 = METADATA_RECORD_NC;
const RECORD_COLORS: u32 = METADATA_RECORD_COLORS;
const RECORD_VERSION_X: u32 = METADATA_RECORD_VERSION_X;
const RECORD_VERSION_Y: u32 = METADATA_RECORD_VERSION_Y;
const RECORD_ECL_X: u32 = METADATA_RECORD_ECL_X;
const RECORD_ECL_Y: u32 = METADATA_RECORD_ECL_Y;
const RECORD_MASK: u32 = METADATA_RECORD_MASK;
const RECORD_DOCKED_POSITION: u32 = METADATA_RECORD_DOCKED_POSITION;
const RECORD_SYNDROME_1: u32 = METADATA_RECORD_SYNDROME_1;
const RECORD_SYNDROME_2: u32 = METADATA_RECORD_SYNDROME_2;
const RECORD_PART1_INITIAL: u32 = METADATA_RECORD_PART1_INITIAL;
const RECORD_PART1_CORRECTIONS: u32 = METADATA_RECORD_PART1_CORRECTIONS;
const RECORD_PALETTE: u32 = METADATA_RECORD_PALETTE;
const RECORD_PART2_INITIAL: u32 = METADATA_RECORD_PART2_INITIAL;
const RECORD_PART2_CORRECTIONS: u32 = METADATA_RECORD_PART2_CORRECTIONS;

const PAYLOAD_ADMISSION: u32 = PAYLOAD_PARAM_ADMISSION;
const PAYLOAD_NET_BITS: u32 = PAYLOAD_PARAM_NET_BITS;
const PAYLOAD_MASK: u32 = PAYLOAD_PARAM_MASK_TYPE;
const PAYLOAD_PALETTE_SEPARATION: u32 = PAYLOAD_PARAM_PALETTE_SEPARATION;
const PAYLOAD_PALETTE_DISAGREEMENT: u32 = PAYLOAD_PARAM_PALETTE_DISAGREEMENT;
const PAYLOAD_FIXED_AGREEMENTS: u32 = PAYLOAD_PARAM_FIXED_AGREEMENTS;
const PAYLOAD_FIXED_CHECKS: u32 = PAYLOAD_PARAM_FIXED_CHECKS;
const PAYLOAD_EVIDENCE_FLAGS: u32 = PAYLOAD_PARAM_EVIDENCE_FLAGS;
const PAYLOAD_WC: u32 = PAYLOAD_PARAM_WC;
const PAYLOAD_WR: u32 = PAYLOAD_PARAM_WR;

const LDPC_BLOCKS: u32 = 4u;

@group(0) @binding(0) var<storage, read> metadata: array<u32>;
@group(0) @binding(1) var<storage, read> payload: array<u32>;
@group(0) @binding(2) var<storage, read> ldpc: array<u32>;
@group(0) @binding(3) var<storage, read> net: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> result: array<u32>;
@group(0) @binding(5) var<storage, read> sample: array<u32>;
@group(0) @binding(6) var<storage, read> control: array<u32>;
@group(0) @binding(7) var<storage, read_write> level_success: array<atomic<u32>>;

var<workgroup> failed: atomic<u32>;
var<workgroup> stream_valid: atomic<u32>;
var<workgroup> stream_bits: atomic<u32>;
var<workgroup> stream_docked: atomic<u32>;

fn palette_bytes(colors: u32, profile: u32) -> u32 {
    let historical = profile >= 3u;
    if colors < select(4u, 2u, historical) || colors > 256u || (colors & (colors - 1u)) != 0u {
        return 0u;
    }
    return colors * select(select(2u, 4u, colors <= 8u), 2u, historical) * 3u;
}

fn net_bit(blocks: u32, index: i32) -> u32 {
    return atomicLoad(&net[blocks + u32(index)]) & 1u;
}

// Pre-v2.0 C stores the child mask and descriptors backwards behind the
// message. Packing strips that trailer once and leaves fixed descriptors for
// the resident breadth-first queue, so neither the host nor a child walk has
// to reinterpret the corrected stream.
fn parse_pre_v2_stream(
    base: u32,
    blocks: u32,
    net_bits: u32,
    secondary: bool,
    host_position: u32,
) -> vec3<u32> {
    for (var at = 0u; at < RESULT_DESCRIPTOR_WORDS; at += 1u) {
        result[base + RESULT_DESCRIPTOR + at] = 0u;
    }
    if net_bits == 0u {
        return vec3<u32>(0u);
    }
    var index = i32(net_bits) - 1;
    while index >= 0 && net_bit(blocks, index) == 0u {
        index -= 1;
    }
    if index < 0 {
        return vec3<u32>(0u);
    }
    index -= 1;

    var docked = 0u;
    for (var position = 0u; position < 4u; position += 1u) {
        if secondary && position == host_position {
            continue;
        }
        if index < 0 {
            return vec3<u32>(0u);
        }
        docked |= net_bit(blocks, index) << (3u - position);
        index -= 1;
    }

    var host_version_x = metadata[RECORD_VERSION_X];
    var host_version_y = metadata[RECORD_VERSION_Y];
    var host_ecl_x = metadata[RECORD_ECL_X];
    var host_ecl_y = metadata[RECORD_ECL_Y];
    if metadata[RECORD_STATUS] == STATUS_DEFAULT {
        let side_x = sample[SAMPLE_DEST_WIDTH];
        let side_y = sample[SAMPLE_DEST_HEIGHT];
        if side_x < MIN_SIDE || side_y < MIN_SIDE {
            return vec3<u32>(0u);
        }
        host_version_x = (side_x - SIDE_BASE) / SIDE_STEP;
        host_version_y = (side_y - SIDE_BASE) / SIDE_STEP;
        host_ecl_x = payload[PAYLOAD_WC];
        host_ecl_y = payload[PAYLOAD_WR];
    }

    for (var position = 0u; position < 4u; position += 1u) {
        if (docked & (8u >> position)) == 0u {
            continue;
        }
        if index < 1 {
            return vec3<u32>(0u);
        }
        let ss = net_bit(blocks, index);
        index -= 1;
        let se = net_bit(blocks, index);
        index -= 1;
        var version_x = host_version_x;
        var version_y = host_version_y;
        var ecl_x = host_ecl_x;
        var ecl_y = host_ecl_y;
        if ss != 0u {
            if index < 4 {
                return vec3<u32>(0u);
            }
            var version = 0u;
            for (var bit = 0u; bit < 5u; bit += 1u) {
                version |= net_bit(blocks, index) << (4u - bit);
                index -= 1;
            }
            version += 1u;
            if position == 2u || position == 3u {
                version_x = version;
            } else {
                version_y = version;
            }
        }
        if se != 0u {
            if index < 5 {
                return vec3<u32>(0u);
            }
            ecl_x = 3u;
            ecl_y = 4u;
            for (var bit = 0u; bit < 3u; bit += 1u) {
                ecl_x += net_bit(blocks, index) << (2u - bit);
                index -= 1;
            }
            for (var bit = 0u; bit < 3u; bit += 1u) {
                ecl_y += net_bit(blocks, index) << (2u - bit);
                index -= 1;
            }
        }
        if version_x < MIN_SIDE_VERSION || version_x > MAX_SIDE_VERSION ||
            version_y < MIN_SIDE_VERSION || version_y > MAX_SIDE_VERSION ||
            ecl_x < MIN_COL_WEIGHT || ecl_x >= ecl_y || ecl_y > MAX_ROW_WEIGHT {
            return vec3<u32>(0u);
        }
        let descriptor = base + RESULT_DESCRIPTOR + position * 5u;
        result[descriptor] = 1u;
        result[descriptor + 1u] = version_x;
        result[descriptor + 2u] = version_y;
        result[descriptor + 3u] = ecl_x;
        result[descriptor + 4u] = ecl_y;
    }
    return vec3<u32>(1u, u32(index + 1), docked);
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) local: vec3<u32>) {
    let lane = local.x;
    let metadata_control = sample[SAMPLE_METADATA_CONTROL];
	let profile = metadata_control & METADATA_PROFILE_MASK;
	let requested_slot = (metadata_control >> METADATA_SLOT_SHIFT) & 0xffu;
	let secondary = (metadata_control & METADATA_SECONDARY_FLAG) != 0u;
	if (secondary && requested_slot >= RESULT_SECONDARY_SLOTS) ||
		(!secondary && requested_slot >= RESULT_BATCH_SLOTS) {
		return;
	}
	let slot = requested_slot;
	let base = select(slot * RESULT_WORDS, RESULT_SECONDARY_BASE + slot * RESULT_WORDS, secondary);
	let batch = (metadata_control & METADATA_BATCH_FLAG) != 0u;
    let colors = metadata[RECORD_COLORS];
    let palette_len = palette_bytes(colors, profile);
    let net_bits = payload[PAYLOAD_NET_BITS];
    let blocks = ldpc[LDPC_BLOCKS];
    let payload_valid = net_bits <= MAX_PAYLOAD_BITS && blocks <= MAX_BLOCKS;

    if lane == 0u {
        atomicStore(&failed, 0u);
        atomicStore(&stream_valid, 0u);
        atomicStore(&stream_bits, 0u);
        atomicStore(&stream_docked, metadata[RECORD_DOCKED_POSITION]);
    }
    workgroupBarrier();
    if lane < blocks && atomicLoad(&net[lane]) != 0u {
        atomicMax(&failed, 1u);
    }
    workgroupBarrier();
    if lane == 0u && payload_valid {
        if profile == PROFILE_PRE_V2_C {
            let host_position = control[CONTROL_SECONDARY_BASE + SECONDARY_HOST_POSITION];
            let parsed = parse_pre_v2_stream(base, blocks, net_bits, secondary, host_position);
            atomicStore(&stream_valid, parsed.x);
            atomicStore(&stream_bits, parsed.y);
            atomicStore(&stream_docked, parsed.z);
        } else {
            atomicStore(&stream_valid, 1u);
            atomicStore(&stream_bits, net_bits);
        }
    }
    workgroupBarrier();
    let packed_bits = atomicLoad(&stream_bits);

    for (var word = lane; word < (palette_len + 3u) / 4u; word += WORKGROUP) {
        var packed = 0u;
        for (var octet = 0u; octet < 4u; octet += 1u) {
            let at = word * 4u + octet;
            if at < palette_len {
                packed |= (metadata[RECORD_PALETTE + at] & 0xffu) << (octet * 8u);
            }
        }
		result[base + RESULT_HEADER_WORDS + word] = packed;
    }
    if atomicLoad(&stream_valid) != 0u {
        for (var word = lane; word < (packed_bits + 31u) / 32u; word += WORKGROUP) {
            var packed = 0u;
            for (var bit = 0u; bit < 32u; bit += 1u) {
                let at = word * 32u + bit;
                if at < packed_bits {
                    packed |= (atomicLoad(&net[blocks + at]) & 1u) << bit;
                }
            }
			result[base + RESULT_PAYLOAD + word] = packed;
        }
    }
    workgroupBarrier();

	if lane == 0u {
	result[base + 0u] = RESULT_MAGIC;
	result[base + 1u] = RESULT_VERSION;
	result[base + RESULT_META_STATUS] = metadata[RECORD_STATUS];
	result[base + RESULT_META_MODULES] = metadata[RECORD_MODULES];
	result[base + RESULT_NC] = metadata[RECORD_NC];
	result[base + RESULT_COLORS] = colors;
	var version_x = metadata[RECORD_VERSION_X];
	var version_y = metadata[RECORD_VERSION_Y];
	var ecl_x = metadata[RECORD_ECL_X];
	var ecl_y = metadata[RECORD_ECL_Y];
	var mask = metadata[RECORD_MASK];
	if profile == PROFILE_PRE_V2_C && metadata[RECORD_STATUS] == STATUS_DEFAULT {
		version_x = (sample[SAMPLE_DEST_WIDTH] - SIDE_BASE) / SIDE_STEP;
		version_y = (sample[SAMPLE_DEST_HEIGHT] - SIDE_BASE) / SIDE_STEP;
		ecl_x = payload[PAYLOAD_WC];
		ecl_y = payload[PAYLOAD_WR];
		mask = payload[PAYLOAD_MASK];
	}
	result[base + RESULT_VERSION_X] = version_x;
	result[base + RESULT_VERSION_Y] = version_y;
	result[base + RESULT_ECL_X] = ecl_x;
	result[base + RESULT_ECL_Y] = ecl_y;
	result[base + RESULT_MASK] = mask;
	result[base + RESULT_SYNDROME_1] = metadata[RECORD_SYNDROME_1];
	result[base + RESULT_SYNDROME_2] = metadata[RECORD_SYNDROME_2];
	result[base + RESULT_PALETTE_BYTES] = palette_len;
	result[base + RESULT_NET_BITS] = select(0u, packed_bits, atomicLoad(&stream_valid) != 0u);
	result[base + RESULT_META_PART1_INITIAL] = metadata[RECORD_PART1_INITIAL];
	result[base + RESULT_META_PART1_CORRECTIONS] = metadata[RECORD_PART1_CORRECTIONS];
	result[base + RESULT_META_PART2_INITIAL] = metadata[RECORD_PART2_INITIAL];
	result[base + RESULT_META_PART2_CORRECTIONS] = metadata[RECORD_PART2_CORRECTIONS];
	result[base + RESULT_PALETTE_SEPARATION] = payload[PAYLOAD_PALETTE_SEPARATION];
	result[base + RESULT_PALETTE_DISAGREEMENT] = payload[PAYLOAD_PALETTE_DISAGREEMENT];
	result[base + RESULT_FIXED_AGREEMENTS] = payload[PAYLOAD_FIXED_AGREEMENTS];
	result[base + RESULT_FIXED_CHECKS] = payload[PAYLOAD_FIXED_CHECKS];
	result[base + RESULT_EVIDENCE_FLAGS] = payload[PAYLOAD_EVIDENCE_FLAGS];
	result[base + RESULT_PAYLOAD_INITIAL] = atomicLoad(&net[EVIDENCE_INITIAL]);
	result[base + RESULT_PAYLOAD_HARD_RESIDUAL] = atomicLoad(&net[EVIDENCE_HARD_RESIDUAL]);
	result[base + RESULT_PAYLOAD_CORRECTIONS] = atomicLoad(&net[EVIDENCE_CORRECTIONS]);
	result[base + RESULT_PAYLOAD_SOFT_USED] = atomicLoad(&net[EVIDENCE_SOFT_USED]);
	result[base + RESULT_PAYLOAD_SOFT_RESIDUAL] = atomicLoad(&net[EVIDENCE_SOFT_RESIDUAL]);
	result[base + RESULT_PAYLOAD_SOFT_ITERATIONS] = atomicLoad(&net[EVIDENCE_SOFT_ITERATIONS]);
	let batch_valid = batch && (secondary || control[CONTROL_VALID] != 0u);
	result[base + RESULT_SIDE_X] = select(0u, sample[SAMPLE_DEST_WIDTH], batch_valid);
	result[base + RESULT_SIDE_Y] = select(0u, sample[SAMPLE_DEST_HEIGHT], batch_valid);
	result[base + RESULT_PROFILE] = metadata_control & METADATA_PROFILE_MASK;
	result[base + RESULT_SLOT] = select(slot, control[CONTROL_SECONDARY_BASE + SECONDARY_ROOT_SLOT], secondary);
	result[base + RESULT_GEOMETRY] = select(
		select(0u, control[CONTROL_GEOMETRY], batch_valid),
		control[CONTROL_SECONDARY_BASE + SECONDARY_INDEX], secondary,
	);
	result[base + RESULT_CORNER] = select(
		select(0u, control[CONTROL_CORNER], batch_valid),
		control[CONTROL_SECONDARY_BASE + SECONDARY_HOST], secondary,
	);
	result[base + RESULT_DEGREES] = select(
		select(0u, control[CONTROL_DEGREES], batch_valid),
		control[CONTROL_SECONDARY_BASE + SECONDARY_HOST_POSITION], secondary,
	);
	result[base + RESULT_PRINT] = select(
		select(0u, control[CONTROL_PRINT], batch_valid), 0u, secondary,
	);
	result[base + RESULT_SECONDARY_STATE] = 0u;
	result[base + RESULT_DOCKED_POSITION] = atomicLoad(&stream_docked);
	if batch_valid {
		for (var word = 0u; word < PATTERN_WORDS; word += 1u) {
			let source = select(
				CONTROL_PATTERNS + word,
				CONTROL_SECONDARY_BASE + SECONDARY_PATTERNS + word,
				secondary,
			);
			result[base + RESULT_PATTERNS + word] = control[source];
		}
	}

    var status = PAYLOAD_OK;
    if !payload_valid || atomicLoad(&stream_valid) == 0u {
        status = PAYLOAD_INVALID;
    } else if payload[PAYLOAD_ADMISSION] != 0u {
        status = PAYLOAD_REJECTED;
    } else if atomicLoad(&failed) != 0u {
        status = PAYLOAD_FAILED;
    }
	result[base + RESULT_PAYLOAD_STATUS] = status;
	if status == PAYLOAD_OK && atomicLoad(&stream_docked) == 0u {
		atomicStore(&level_success[0], 1u);
	}
	}
	workgroupBarrier();

	let compact = (metadata_control & METADATA_COMPACT_FLAG) != 0u;
	let compact_ok = result[RESULT_COMPACT_BASE] == RESULT_MAGIC &&
		result[RESULT_COMPACT_BASE + RESULT_PAYLOAD_STATUS] == PAYLOAD_OK;
	let publish_compact = compact && !compact_ok &&
		(result[base + RESULT_PAYLOAD_STATUS] == PAYLOAD_OK || requested_slot < RESULT_DIRECT_SLOTS);
	if publish_compact {
		for (var word = lane; word < RESULT_WORDS; word += WORKGROUP) {
			result[RESULT_COMPACT_BASE + word] = result[base + word];
		}
	}
}
