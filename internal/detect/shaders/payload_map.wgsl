// Builds the data map of a sampled symbol and numbers its data modules, so the
// classification kernel can write each module's bits straight into the codeword
// without the host telling it where they go.
//
// The host walks the whole grid once to reserve function-pattern modules, then
// walks it again appending data modules to a slice, which makes a module's
// position in the codeword an artefact of iteration order. A lane cannot append
// to a slice, so the position is derived instead: the reservation is a scatter
// over alignment-pattern cells, and the column-major numbering the host produces
// by appending is exactly an exclusive prefix sum over the data flags in that
// order. One workgroup owns the whole map because every phase feeds the next and
// a workgroup barrier is the only free way to order them.
//
// The metadata modules are marked by replaying the metadata walk rather than by
// having the host send their positions: the walk is geometry plus the number of
// modules it consumed, and that count is one word in the parameter block.

override MAX_SIDE: u32;
override MIN_COL_WEIGHT: u32;
override SUB_BLOCK_LIMIT: u32;
override LDPC_PARAM_NO_REPAIR: u32;

const WORKGROUP: u32 = 256u;
const NOT_DATA: u32 = 0xffffffffu;

const PARAM_SIDE_X: u32 = PAYLOAD_PARAM_SIDE_X;
const PARAM_SIDE_Y: u32 = PAYLOAD_PARAM_SIDE_Y;
const PARAM_META_MODULES: u32 = PAYLOAD_PARAM_META_MODULES;
const PARAM_COLOR_NUMBER: u32 = PAYLOAD_PARAM_COLOR_NUMBER;
const PARAM_BITS_PER_MODULE: u32 = PAYLOAD_PARAM_BITS_PER_MODULE;
const PARAM_AP_NUM_X: u32 = PAYLOAD_PARAM_AP_NUM_X;
const PARAM_AP_NUM_Y: u32 = PAYLOAD_PARAM_AP_NUM_Y;
const PARAM_GROSS_BITS: u32 = PAYLOAD_PARAM_GROSS_BITS;
const PARAM_SYMBOL_TYPE: u32 = PAYLOAD_PARAM_SYMBOL_TYPE;
const PARAM_AP_POS_X: u32 = PAYLOAD_PARAM_AP_POS_X;
const PARAM_AP_POS_Y: u32 = PAYLOAD_PARAM_AP_POS_Y;
const PARAM_ADMISSION: u32 = PAYLOAD_PARAM_ADMISSION;
const PARAM_DATA_MODULES: u32 = PAYLOAD_PARAM_DATA_MODULES;
const PARAM_NET_BITS: u32 = PAYLOAD_PARAM_NET_BITS;
const PARAM_WC: u32 = PAYLOAD_PARAM_WC;
const PARAM_WR: u32 = PAYLOAD_PARAM_WR;
const PARAM_LAYOUT: u32 = PAYLOAD_PARAM_LAYOUT;

const LAYOUT_BSI: u32 = 1u;

const LDPC_PARAM_LENGTH: u32 = 0u;
const LDPC_PARAM_NET: u32 = 3u;
const LDPC_PARAM_BLOCKS: u32 = 4u;
const LDPC_PARAM_TAIL_BLOCK: u32 = 6u;
const LDPC_PARAM_TAIL_LENGTH: u32 = 7u;
const LDPC_PARAM_TAIL_NET: u32 = 10u;
const LDPC_PARAM_ADMISSION: u32 = 13u;
const LDPC_PARAM_ROW_BASE: u32 = 14u;

const PAYLOAD_WORKGROUP: u32 = 64u;
const PAYLOAD_INDIRECT: u32 = 9u;

@group(0) @binding(0) var<storage, read_write> params: array<u32>;
@group(0) @binding(1) var<storage, read_write> map: array<u32>;
@group(0) @binding(2) var<storage, read_write> ldpc_params: array<u32>;
@group(0) @binding(3) var<storage, read_write> hard_indirect: array<u32>;

var<workgroup> column_total: array<u32, MAX_SIDE>;

fn reject_shape() {
    params[PARAM_ADMISSION] = 2u;
    params[PARAM_GROSS_BITS] = 0u;
    params[PARAM_NET_BITS] = 0u;
    ldpc_params[LDPC_PARAM_BLOCKS] = 0u;
    ldpc_params[LDPC_PARAM_ADMISSION] = 2u;
    ldpc_params[LDPC_PARAM_ROW_BASE] = 0u;
}

// reserve marks one module as a function pattern. Alignment-pattern cells are
// spaced further apart than the two modules a cell reaches, so no two lanes
// address the same module and every write is the same value regardless.
fn reserve(x: i32, y: i32) {
    let side_x = i32(params[PARAM_SIDE_X]);
    let side_y = i32(params[PARAM_SIDE_Y]);
    if x < 0 || y < 0 || x >= side_x || y >= side_y {
        return;
    }
    map[u32(x) * u32(side_y) + u32(y)] = 1u;
}

fn ap_num(side: u32) -> u32 {
    if params[PARAM_LAYOUT] == 0u {
        return 0u;
    }
    return u32(max(i32((side - 7u) / 16u) - 1, 0) + 2);
}

fn ap_position(index: u32, count: u32, side: u32) -> i32 {
    return 3 + i32(f32(index) * f32(side - 7u) / f32(count - 1u));
}

// reserve_cell marks the modules one alignment-pattern cell occupies. The four
// corner cells carry a finder pattern instead, which is two layers deep on a
// primary symbol and one on a secondary.
fn reserve_cell(cell: u32) {
    var ap_x = params[PARAM_AP_NUM_X];
    var ap_y = params[PARAM_AP_NUM_Y];
    if params[PARAM_LAYOUT] != 0u {
        ap_x = ap_num(params[PARAM_SIDE_X]);
        ap_y = ap_num(params[PARAM_SIDE_Y]);
    }
    let j = cell % ap_x;
    let i = cell / ap_x;
    var xo = i32(params[PARAM_AP_POS_X + j]) - 1;
    var yo = i32(params[PARAM_AP_POS_Y + i]) - 1;
    if params[PARAM_LAYOUT] != 0u {
        xo = ap_position(j, ap_x, params[PARAM_SIDE_X]);
        yo = ap_position(i, ap_y, params[PARAM_SIDE_Y]);
    }

    reserve(xo, yo);
    reserve(xo - 1, yo);
    reserve(xo + 1, yo);
    reserve(xo, yo - 1);
    reserve(xo, yo + 1);

    let corner = j == 0u || j == ap_x - 1u;
    let primary = params[PARAM_SYMBOL_TYPE] == 0u;
    if i == 0u && corner {
        reserve(xo - 1, yo - 1);
        reserve(xo + 1, yo + 1);
        if primary {
            reserve(xo - 2, yo - 2);
            reserve(xo - 1, yo - 2);
            reserve(xo, yo - 2);
            reserve(xo - 2, yo - 1);
            reserve(xo - 2, yo);
            reserve(xo + 2, yo + 2);
            reserve(xo + 1, yo + 2);
            reserve(xo, yo + 2);
            reserve(xo + 2, yo + 1);
            reserve(xo + 2, yo);
        }
        return;
    }
    if i == ap_y - 1u && corner {
        reserve(xo + 1, yo - 1);
        reserve(xo - 1, yo + 1);
        if primary {
            reserve(xo + 2, yo - 2);
            reserve(xo + 1, yo - 2);
            reserve(xo, yo - 2);
            reserve(xo + 2, yo - 1);
            reserve(xo + 2, yo);
            reserve(xo - 2, yo + 2);
            reserve(xo - 1, yo + 2);
            reserve(xo, yo + 2);
            reserve(xo - 2, yo + 1);
            reserve(xo - 2, yo);
        }
        return;
    }
    if (i % 2u) == (j % 2u) {
        reserve(xo - 1, yo - 1);
        reserve(xo + 1, yo + 1);
        return;
    }
    reserve(xo + 1, yo - 1);
    reserve(xo - 1, yo + 1);
}

// reserve_metadata replays the primary metadata walk for the number of modules
// the host's interpretation consumed. The walk is a fixed sequence of reflections
// about the symbol's axes, so it is serial by construction and one lane runs it.
fn reserve_metadata() {
    let width = i32(params[PARAM_SIDE_X]);
    let height = i32(params[PARAM_SIDE_Y]);
    let modules = params[PARAM_META_MODULES];
    if params[PARAM_SYMBOL_TYPE] != 0u {
        let host = params[PARAM_AP_NUM_X];
        var x = 0;
        var y = 1;
        for (var taken = 0u; taken < modules; taken += 1u) {
            var xx = x;
            var yy = y;
            switch host {
                case 3u: { xx = width - 1 - x; yy = height - 1 - y; }
                case 0u: { xx = width - 1 - y; yy = x; }
                case 1u: { xx = y; yy = height - 1 - x; }
                default: {}
            }
            reserve(xx, yy);
            let count = taken + 1u;
            if count == 38u {
                x = 2;
                y = 5;
            } else if (count & 1u) != 0u {
                x += 1;
            } else {
                x -= 1;
                y += 1;
            }
        }
        return;
    }
    var x = 6;
    var y = 1;
    for (var taken = 0u; taken < modules; taken += 1u) {
        reserve(x, y);
        let count = i32(taken) + 1;
        let phase = count % 4;
        if phase == 0 || phase == 2 {
            y = height - 1 - y;
        }
        if phase == 1 || phase == 3 {
            x = width - 1 - x;
        }
        if phase == 0 {
            if count <= 20 || (count >= 44 && count <= 68) ||
                (count >= 96 && count <= 124) || (count >= 156 && count <= 172) {
                y += 1;
            } else if (count > 20 && count < 44) || (count > 68 && count < 96) ||
                (count > 124 && count < 156) {
                x -= 1;
            }
        }
        if count == 44 || count == 96 || count == 156 {
            let swap = x;
            x = y;
            y = swap;
        }
    }
}

fn bsi_palette_base(color: u32) -> vec2<i32> {
    switch color % 8u {
        case 0u: { return vec2<i32>(4, 1); }
        case 1u: { return vec2<i32>(4, 2); }
        case 2u: { return vec2<i32>(5, 1); }
        case 3u: { return vec2<i32>(5, 2); }
        case 4u: { return vec2<i32>(2, 4); }
        case 5u: { return vec2<i32>(2, 5); }
        case 6u: { return vec2<i32>(1, 4); }
        default: { return vec2<i32>(1, 5); }
    }
}

// BSI carries its first sixteen palette entries outside the serial metadata
// strip, so their modules are not included in PARAM_META_MODULES.
fn reserve_bsi_primary_palette() {
    if params[PARAM_SYMBOL_TYPE] != 0u || params[PARAM_LAYOUT] != LAYOUT_BSI {
        return;
    }
    let width = i32(params[PARAM_SIDE_X]);
    let height = i32(params[PARAM_SIDE_Y]);
    for (var color = 0u; color < min(params[PARAM_COLOR_NUMBER], 16u); color += 1u) {
        let base = bsi_palette_base(color);
        var first = base;
        if color >= 8u {
            first = vec2<i32>(width - 7 + base.x, base.y);
            if width > height {
                first = vec2<i32>(6 - base.x, height - 7 + base.y);
            }
        }
        var second = vec2<i32>(width - 1 - first.x, height - 7 + first.y);
        if color >= 8u && width > height {
            second.y = first.y - (height - 7);
        }
        reserve(first.x, first.y);
        reserve(second.x, second.y);
    }
}

fn secondary_palette_position(color: u32, available: u32) -> vec2<i32> {
    var index = color;
    if available > 8u && color >= available / 2u {
        index -= available / 2u;
    }
    let column = index / 8u;
    let offset = index % 8u;
    let base = vec2<i32>(4 + i32(column), select(5 + i32(offset), 12 - i32(offset), (column & 1u) != 0u));
    let width = i32(params[PARAM_SIDE_X]);
    let height = i32(params[PARAM_SIDE_Y]);
    let host = params[PARAM_AP_NUM_X];
    var out = base;
    if host == 2u || host == 3u {
        if available > 8u && color >= available / 2u {
            if width > height { out = vec2<i32>(base.y, height - 1 - base.x); }
            else { out = vec2<i32>(width - 1 - base.y, base.x); }
        }
    } else if available <= 8u || color < available / 2u {
        if width > height { out = vec2<i32>(base.y, height - 1 - base.x); }
        else { out = vec2<i32>(width - 1 - base.y, base.x); }
    }
    return out;
}

fn pre_v2_secondary_palette_position(color: u32) -> vec2<i32> {
    let index = color / 2u;
    let column = index / 8u;
    let offset = index % 8u;
    let base = vec2<i32>(4 + i32(column), select(5 + i32(offset), 12 - i32(offset), (column & 1u) != 0u));
    if (color & 1u) == 0u {
        return base;
    }
    let width = i32(params[PARAM_SIDE_X]);
    let height = i32(params[PARAM_SIDE_Y]);
    if width > height {
        return vec2<i32>(base.y, height - 1 - base.x);
    }
    return vec2<i32>(width - 1 - base.y, base.x);
}

fn reserve_secondary_palette() {
    if params[PARAM_SYMBOL_TYPE] == 0u {
        return;
    }
    let available = min(params[PARAM_COLOR_NUMBER], 64u);
    let width = i32(params[PARAM_SIDE_X]);
    let height = i32(params[PARAM_SIDE_Y]);
    let pre_v2 = params[PARAM_META_MODULES] == 0u;
    for (var color = 0u; color < available; color += 1u) {
        let position = select(
            secondary_palette_position(color, available),
            pre_v2_secondary_palette_position(color),
            pre_v2,
        );
        reserve(position.x, position.y);
        reserve(width - 1 - position.x, height - 1 - position.y);
    }
}

// write_payload_shape is the device twin of ecc.HardBlockSplit for message
// codes. The exact data-module count exists only after the column prefix, so
// resolving the split here avoids both a map-count download and a host-selected
// control upload. Matrix rank and sparse row layout are filled by the selected
// matrix builder that follows this fold.
fn write_payload_shape(data_modules: u32) {
    let wc = params[PARAM_WC];
    let wr = params[PARAM_WR];
    let length = data_modules * params[PARAM_BITS_PER_MODULE];
    if data_modules == 0u || wc < MIN_COL_WEIGHT || wc >= wr || wr > MAX_ROW_WEIGHT {
        reject_shape();
        return;
    }
    let gross = wr * (length / wr);
    if gross == 0u {
        reject_shape();
        return;
    }
    let net = gross * (wr - wc) / wr;

    var split = 0u;
    for (var candidate = 1u; candidate < 10000u; candidate += 1u) {
        if gross / candidate < SUB_BLOCK_LIMIT {
            split = candidate;
            break;
        }
    }
    if split == 0u {
        reject_shape();
        return;
    }
    let gross_sub = ((gross / split) / wr) * wr;
    if gross_sub == 0u {
        reject_shape();
        return;
    }
    let net_sub = gross_sub * (wr - wc) / wr;
    let blocks = gross / gross_sub;
    var uniform_blocks = blocks;
    if net_sub * blocks < net {
        uniform_blocks -= 1u;
    }

    params[PARAM_DATA_MODULES] = data_modules;
    params[PARAM_GROSS_BITS] = gross;
    params[PARAM_NET_BITS] = net;
    ldpc_params[LDPC_PARAM_LENGTH] = gross_sub;
    ldpc_params[LDPC_PARAM_NET] = net_sub;
    ldpc_params[LDPC_PARAM_BLOCKS] = blocks;
    ldpc_params[LDPC_PARAM_TAIL_BLOCK] = blocks;
    ldpc_params[LDPC_PARAM_TAIL_LENGTH] = 0u;
    ldpc_params[LDPC_PARAM_TAIL_NET] = 0u;
    // A metadata correction may have withheld the repair; every payload
    // decode permits it.
    ldpc_params[LDPC_PARAM_NO_REPAIR] = 0u;
    if uniform_blocks != blocks {
        let tail = gross - uniform_blocks * gross_sub;
        ldpc_params[LDPC_PARAM_TAIL_BLOCK] = blocks - 1u;
        ldpc_params[LDPC_PARAM_TAIL_LENGTH] = tail;
        ldpc_params[LDPC_PARAM_TAIL_NET] = tail * (wr - wc) / wr;
    }
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) local: vec3<u32>) {
    let lane = local.x;
    let side_x = params[PARAM_SIDE_X];
    let side_y = params[PARAM_SIDE_Y];
    let modules = side_x * side_y;

    for (var at = lane; at < modules; at += WORKGROUP) {
        map[at] = 0u;
    }
    workgroupBarrier();

    var cells = params[PARAM_AP_NUM_X] * params[PARAM_AP_NUM_Y];
    if params[PARAM_LAYOUT] != 0u {
        cells = ap_num(side_x) * ap_num(side_y);
    }
    for (var cell = lane; cell < cells; cell += WORKGROUP) {
        reserve_cell(cell);
    }
    workgroupBarrier();

    if lane == 0u {
        reserve_metadata();
        reserve_bsi_primary_palette();
        reserve_secondary_palette();
    }
    workgroupBarrier();

    // Each column numbers its own data modules; the columns are then offset by
    // the running total of the columns before them, which reproduces the host's
    // column-major append order without any lane knowing that order.
    if lane < side_x {
        var run = 0u;
        for (var y = 0u; y < side_y; y += 1u) {
            let at = lane * side_y + y;
            if map[at] == 0u {
                map[at] = run;
                run += 1u;
            } else {
                map[at] = NOT_DATA;
            }
        }
        column_total[lane] = run;
    }
    workgroupBarrier();

    if lane == 0u {
        var base = 0u;
        for (var column = 0u; column < side_x; column += 1u) {
            let total = column_total[column];
            column_total[column] = base;
            base += total;
        }
        write_payload_shape(base);
        hard_indirect[0] = ldpc_params[LDPC_PARAM_BLOCKS];
        hard_indirect[1] = 1u;
        hard_indirect[2] = 1u;
        hard_indirect[PAYLOAD_INDIRECT + 0u] = select(
            (modules + PAYLOAD_WORKGROUP - 1u) / PAYLOAD_WORKGROUP,
            0u,
            params[PARAM_ADMISSION] == 2u,
        );
        hard_indirect[PAYLOAD_INDIRECT + 1u] = 1u;
        hard_indirect[PAYLOAD_INDIRECT + 2u] = 1u;
    }
    workgroupBarrier();

    if lane < side_x {
        let base = column_total[lane];
        for (var y = 0u; y < side_y; y += 1u) {
            let at = lane * side_y + y;
            if map[at] != NOT_DATA {
                map[at] += base;
            }
        }
    }
}
