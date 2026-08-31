// Selects one retained metadata parity graph and publishes its fixed hard-LDPC
// shape. The current sample chooses the wire family and metadata control word 7
// chooses Part I or Part II, so neither rows nor parameters cross from the host.

const PROFILE_CURRENT_C: u32 = 2u;
const PROFILE_BSI: u32 = 3u;
const PROFILE_PRE_V2_C: u32 = 4u;
const SAMPLE_METADATA_PROFILE: u32 = 27u;
const SAMPLE_METADATA_PROFILE_MASK: u32 = 0xffu;
const METADATA_CORRECTION_PART: u32 = 7u;
const ROW_SET_WORDS: u32 = 512u;

const PARAM_LENGTH: u32 = 0u;
const PARAM_HEIGHT: u32 = 1u;
const PARAM_RANK: u32 = 2u;
const PARAM_NET: u32 = 3u;
const PARAM_BLOCKS: u32 = 4u;
const PARAM_ROW_DEGREE: u32 = 5u;
const PARAM_TAIL_BLOCK: u32 = 6u;
const PARAM_TAIL_LENGTH: u32 = 7u;
const PARAM_TAIL_HEIGHT: u32 = 8u;
const PARAM_TAIL_RANK: u32 = 9u;
const PARAM_TAIL_NET: u32 = 10u;
const PARAM_TAIL_ROW_DEGREE: u32 = 11u;
const PARAM_TAIL_ROW_BASE: u32 = 12u;
const PARAM_ADMISSION: u32 = 13u;
const PARAM_ROW_BASE: u32 = 14u;
const PARAM_WORDS: u32 = 16u;

@group(0) @binding(0) var<storage, read> sample: array<u32>;
@group(0) @binding(1) var<storage, read> metadata: array<u32>;
@group(0) @binding(2) var<storage, read_write> params: array<u32>;
@group(0) @binding(3) var<storage, read> record: array<u32>;

const RECORD_PART3_GROSS: u32 = 1698u;

fn historical_set(length: u32) -> u32 {
    switch length {
        case 12u: { return 4u; }
        case 14u: { return 5u; }
        case 16u: { return 6u; }
        case 18u: { return 7u; }
        case 20u: { return 8u; }
        case 24u: { return 9u; }
        case 28u: { return 10u; }
        case 32u: { return 11u; }
        case 34u: { return 12u; }
        case 36u: { return 13u; }
        case 40u: { return 14u; }
        case 42u: { return 15u; }
        case 44u: { return 16u; }
        case 48u: { return 17u; }
        case 52u: { return 18u; }
        case 60u: { return 19u; }
        default: { return 20u; }
    }
}

@compute @workgroup_size(1)
fn main() {
    for (var word = 0u; word < PARAM_WORDS; word += 1u) {
        params[word] = 0u;
    }
    let part = metadata[METADATA_CORRECTION_PART];
    let profile = sample[SAMPLE_METADATA_PROFILE] & SAMPLE_METADATA_PROFILE_MASK;
    var length = 0u;
    var set = 20u;
    if profile <= PROFILE_CURRENT_C && part <= 1u {
        let part_two = part == 1u;
        let current = profile == PROFILE_CURRENT_C;
        set = select(0u, 2u, current) + select(0u, 1u, part_two);
        length = select(6u, 38u, part_two);
    } else if (profile == PROFILE_BSI || profile == PROFILE_PRE_V2_C) && part <= 2u {
        if part == 0u {
            length = 6u;
            set = 2u;
        } else if part == 1u {
            length = select(12u, 14u, profile == PROFILE_BSI);
            set = historical_set(length);
        } else {
            length = record[RECORD_PART3_GROSS];
            set = historical_set(length);
        }
    }
    params[PARAM_LENGTH] = length;
    params[PARAM_HEIGHT] = length / 2u;
    params[PARAM_RANK] = params[PARAM_HEIGHT];
    params[PARAM_NET] = params[PARAM_HEIGHT];
    params[PARAM_BLOCKS] = 1u;
    params[PARAM_ROW_DEGREE] = select(length / 2u, 4u, length == 6u);
    params[PARAM_TAIL_BLOCK] = 1u;
    params[PARAM_ROW_BASE] = set * ROW_SET_WORDS;
    if length == 0u || set >= 20u {
        params[PARAM_ADMISSION] = 2u;
    }
}
