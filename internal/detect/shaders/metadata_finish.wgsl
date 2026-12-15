// Turns Part II's corrected bits into the symbol's declared shape: the two side
// versions, the two ECC weights and the mask reference.
//
// It exists as its own dispatch because the fields are only readable after the
// correction, and the correction is a dispatch of its own. Reading them on the
// host instead would be a second download, and it would have to happen before
// the payload correction rather than with the result, so no later fusion could
// absorb it.
//
// Where the corrector gave up, the message is decided as a whole instead: every
// legal message prints a known colour on every module, and the one whose colours
// lie closest to the sampled ones wins. One workgroup walks them, and only then.
// Each lane owns a few side versions; what a version and what the other fields
// cost at least rules most pairs out before a whole codeword is summed. The
// costs are integers and equal costs go to the lower message, so this is the
// decision closestPartII takes on the host and not an approximation of it.

override ERROR_CORRECTION_BITS: u32;
override MIN_COL_WEIGHT: u32;
override MIN_ROW_WEIGHT: u32;
override METADATA_PARAM_MAX_ROW_WEIGHT: u32;
override PART2_RANDOM_SHARE: u32;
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
const MASK_BITS: u32 = 3u;
const PART2_LENGTH: u32 = 38u;
const MESSAGE_BITS: u32 = PART2_LENGTH / 2u;
// The codeword repeats the message behind as many parity bits: the version from
// MESSAGE_BITS on, the ECC and mask fields from here on.
const FIELDS_FROM: u32 = MESSAGE_BITS + VERSION_BITS;
const FIELD_BITS: u32 = MESSAGE_BITS - VERSION_BITS;
const FIELDS: u32 = 1u << FIELD_BITS;

const WORKGROUP: u32 = 256u;
const VERSIONS_PER_LANE: u32 = (1u << VERSION_BITS) / WORKGROUP;
const NONE: u32 = 0xffffffffu;
// Part II's modules times the colours of one, at its largest for 256 colours.
const COST_WORDS: u32 = (PART2_LENGTH + 7u) / 8u * 256u;

const PARAM_SIDE_X: u32 = 0u;
const PARAM_SIDE_Y: u32 = 1u;

const RECORD_STATUS: u32 = METADATA_RECORD_STATUS;
const RECORD_COLORS: u32 = METADATA_RECORD_COLORS;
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
@group(0) @binding(4) var<storage, read> bits: array<u32>;

var<workgroup> costs: array<u32, COST_WORDS>;
// The codeword of each ECC and mask message, and what those bits add at least
// in the modules they fill alone; NONE for ECC weights the reader refuses.
var<workgroup> field_word: array<vec2<u32>, FIELDS>;
var<workgroup> field_add: array<u32, FIELDS>;
var<workgroup> lane_best: array<u32, WORKGROUP>;
var<workgroup> lane_second: array<u32, WORKGROUP>;
var<workgroup> lane_message: array<u32, WORKGROUP>;
var<workgroup> limit: u32;
var<workgroup> first_version: u32;
var<workgroup> first_choice: Choice;

// Choice is the cheapest message so far and the cost of its runner-up. It
// starts as the limit with no message.
struct Choice {
    best: u32,
    second: u32,
    message: u32,
}

fn offer(choice: ptr<function, Choice>, cost: u32, message: u32) {
    if cost < (*choice).best || (cost == (*choice).best && message < (*choice).message) {
        (*choice).second = (*choice).best;
        (*choice).best = cost;
        (*choice).message = message;
    } else if cost < (*choice).second && message != (*choice).message {
        (*choice).second = cost;
    }
}

// clear_choice reports a runner-up at least twice as far, which makes the
// decision as certain as satisfied parity checks do.
fn clear_choice(choice: Choice) -> bool {
    return choice.second >= 2u * choice.best && choice.second > choice.best;
}

// horizon is the cost beyond which a message changes nothing: past twice the
// best it cannot blur a clear decision, and a blurred one only a better message
// can still change.
fn horizon(choice: Choice) -> u32 {
    return select(choice.best, 2u * choice.best, choice.second >= 2u * choice.best);
}

// unit_word is the codeword of the message with only the given bit set, its
// first bit on top. The code is linear: XORing these gives any codeword.
fn unit_word(bit: u32) -> vec2<u32> {
    let at = METADATA_PARAM_PART2_WORDS + 2u * bit;
    return vec2<u32>(params[at], params[at + 1u]);
}

fn codeword(message: u32) -> vec2<u32> {
    var word = vec2<u32>(0u);
    for (var rest = message; rest != 0u; rest &= rest - 1u) {
        word ^= unit_word(MESSAGE_BITS - 1u - countTrailingZeros(rest));
    }
    return word;
}

// field reads width bits of a message from offset, its first bit the highest.
fn field(message: u32, offset: u32, width: u32) -> u32 {
    return (message >> (MESSAGE_BITS - offset - width)) & ((1u << width) - 1u);
}

fn column_weight(message: u32) -> u32 {
    return field(message, VERSION_BITS, ERROR_CORRECTION_BITS / 2u) + MIN_COL_WEIGHT;
}

fn row_weight(message: u32) -> u32 {
    return field(message, VERSION_BITS + ERROR_CORRECTION_BITS / 2u, ERROR_CORRECTION_BITS / 2u) +
        MIN_ROW_WEIGHT;
}

// legal reports whether the profile's reader accepts the message's ECC weights.
fn legal(message: u32) -> bool {
    return column_weight(message) < row_weight(message) &&
        row_weight(message) <= params[METADATA_PARAM_MAX_ROW_WEIGHT];
}

// printed is the colour a codeword gives a module: its bits from first on.
fn printed(word: vec2<u32>, first: u32, per_module: u32) -> u32 {
    var top = word.y << (first % 32u);
    if first < 32u {
        top = word.x << first;
        if first != 0u {
            top |= word.y >> (32u - first);
        }
    }
    return top >> (32u - per_module);
}

// least_cost is the cheapest way to print a module that agrees with entry on
// the bits set in known.
fn least_cost(module: u32, colors: u32, entry: u32, known: u32) -> u32 {
    var least = NONE;
    let open = (colors - 1u) & ~known;
    var free = open;
    loop {
        least = min(least, costs[module * colors + ((entry & known) | free)]);
        if free == 0u {
            break;
        }
        free = (free - 1u) & open;
    }
    return least;
}

// version_least is what a codeword with the version's bits costs at least.
fn version_least(word: vec2<u32>, colors: u32, per_module: u32) -> u32 {
    let version = vec2<u32>(((1u << VERSION_BITS) - 1u) << (32u - FIELDS_FROM), 0u);
    var least = 0u;
    for (var first = 0u; first < PART2_LENGTH; first += per_module) {
        least += least_cost(
            first / per_module, colors, printed(word, first, per_module),
            printed(version, first, per_module),
        );
    }
    return least;
}

// try_message offers a version and field pair unless it costs too much to
// matter.
fn try_message(
    choice: ptr<function, Choice>, version: u32, word: vec2<u32>, least: u32, at: u32,
    colors: u32, per_module: u32,
) {
    let beyond = horizon(*choice);
    if field_add[at] == NONE || least + field_add[at] > beyond {
        return;
    }
    var rest = word ^ field_word[at];
    var cost = 0u;
    var base = 0u;
    for (var first = 0u; first < PART2_LENGTH; first += per_module) {
        cost += costs[base + (rest.x >> (32u - per_module))];
        if cost > beyond {
            return;
        }
        base += colors;
        rest = vec2<u32>(
            (rest.x << per_module) | (rest.y >> (32u - per_module)),
            rest.y << per_module,
        );
    }
    offer(choice, cost, (version << FIELD_BITS) | at);
}

// merged_choice folds every lane's choice into the one they all started from.
fn merged_choice(start: Choice) -> Choice {
    var choice = start;
    for (var lane = 0u; lane < WORKGROUP; lane += 1u) {
        offer(&choice, lane_best[lane], lane_message[lane]);
        choice.second = min(choice.second, lane_second[lane]);
    }
    return choice;
}

// corrected_message packs the corrected bits. The corrector writes a status word
// per block ahead of the message, and Part II is a single block.
fn corrected_message() -> u32 {
    var message = 0u;
    for (var bit = 0u; bit < MESSAGE_BITS; bit += 1u) {
        message = (message << 1u) | (net[1u + bit] & 1u);
    }
    return message;
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) local: vec3<u32>) {
    if record[RECORD_STATUS] != STATUS_OK {
        return;
    }
    let lane = local.x;
    let corrected = net[0] == 0u;
    if !corrected {
        let colors = record[RECORD_COLORS];
        let per_module = countTrailingZeros(colors);
        let cost_words = (PART2_LENGTH + per_module - 1u) / per_module * colors;
        var total = 0u;
        for (var at = lane; at < cost_words; at += WORKGROUP) {
            let cost = bits[PART2_LENGTH + at];
            costs[at] = cost;
            total += cost;
        }
        lane_best[lane] = total;
        workgroupBarrier();

        for (var at = lane; at < FIELDS; at += WORKGROUP) {
            field_word[at] = codeword(at);
            var add = NONE;
            if legal(at) {
                add = 0u;
                for (var first = 0u; first < PART2_LENGTH; first += per_module) {
                    if first >= FIELDS_FROM {
                        let module = first / per_module;
                        add += costs[module * colors + printed(field_word[at], first, per_module)] -
                            least_cost(module, colors, 0u, 0u);
                    }
                }
            }
            field_add[at] = add;
        }
        if lane == 0u {
            var sum = 0u;
            for (var other = 0u; other < WORKGROUP; other += 1u) {
                sum += lane_best[other];
            }
            limit = sum / (PART2_RANDOM_SHARE * colors);
        }
        var word: array<vec2<u32>, VERSIONS_PER_LANE>;
        var least: array<u32, VERSIONS_PER_LANE>;
        var cheapest = 0u;
        for (var at = 0u; at < VERSIONS_PER_LANE; at += 1u) {
            word[at] = codeword((lane * VERSIONS_PER_LANE + at) << FIELD_BITS);
            least[at] = version_least(word[at], colors, per_module);
            if least[at] < least[cheapest] {
                cheapest = at;
            }
        }
        lane_second[lane] = least[cheapest];
        lane_message[lane] = lane * VERSIONS_PER_LANE + cheapest;
        workgroupBarrier();

        // The version that can be cheapest goes first, shared by all lanes, as a
        // good message found early rules out most of the others.
        if lane == 0u {
            var at = 0u;
            for (var other = 1u; other < WORKGROUP; other += 1u) {
                if lane_second[other] < lane_second[at] {
                    at = other;
                }
            }
            first_version = lane_message[at];
        }
        workgroupBarrier();
        var choice = Choice(limit, limit, NONE);
        let first_word = codeword(first_version << FIELD_BITS);
        for (var at = lane; at < FIELDS; at += WORKGROUP) {
            try_message(&choice, first_version, first_word, 0u, at, colors, per_module);
        }
        lane_best[lane] = choice.best;
        lane_second[lane] = choice.second;
        lane_message[lane] = choice.message;
        workgroupBarrier();
        if lane == 0u {
            first_choice = merged_choice(Choice(limit, limit, NONE));
        }
        workgroupBarrier();

        choice = first_choice;
        for (var at = 0u; at < VERSIONS_PER_LANE; at += 1u) {
            let version = lane * VERSIONS_PER_LANE + at;
            if version == first_version || least[at] > horizon(choice) {
                continue;
            }
            for (var fields = 0u; fields < FIELDS; fields += 1u) {
                try_message(&choice, version, word[at], least[at], fields, colors, per_module);
            }
        }
        lane_best[lane] = choice.best;
        lane_second[lane] = choice.second;
        lane_message[lane] = choice.message;
        workgroupBarrier();
    }
    if lane != 0u {
        return;
    }

    var message = corrected_message();
    var residual = net[0];
    if !corrected {
        let choice = merged_choice(first_choice);
        if choice.best < limit {
            message = choice.message;
            if clear_choice(choice) {
                residual = 0u;
            }
        }
    }
    record[RECORD_PART2_SYNDROME] = residual;
    record[RECORD_PART2_INITIAL] = atomicLoad(&evidence[EVIDENCE_INITIAL]);
    record[RECORD_PART2_CORRECTIONS] = atomicLoad(&evidence[EVIDENCE_CORRECTIONS]);

    let version_x = field(message, 0u, VERSION_BITS / 2u) + 1u;
    let version_y = field(message, VERSION_BITS / 2u, VERSION_BITS / 2u) + 1u;
    record[RECORD_SIDE_VERSION_X] = version_x;
    record[RECORD_SIDE_VERSION_Y] = version_y;
    record[RECORD_ECL_X] = column_weight(message);
    record[RECORD_ECL_Y] = row_weight(message);
    record[RECORD_MASK] = field(message, VERSION_BITS + ERROR_CORRECTION_BITS, MASK_BITS);

    if version_x * 4u + 17u != params[PARAM_SIDE_X] ||
        version_y * 4u + 17u != params[PARAM_SIDE_Y] {
        record[RECORD_STATUS] = STATUS_SIZE_MISMATCH;
        return;
    }
    if !legal(message) {
        record[RECORD_STATUS] = STATUS_ECC_ORDER;
    }
}
