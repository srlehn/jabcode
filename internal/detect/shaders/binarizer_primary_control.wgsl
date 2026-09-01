// Derives the ordinary current-family binarizer and row-finder controls from
// the resident level shape. Only the level shape and retained raw-record bound
// are command scalars; no stage-specific parameter block crosses from the host.

const BIN_WIDTH: u32 = 0u;
const BIN_HEIGHT: u32 = 1u;
const BIN_BLOCK_SIZE: u32 = 2u;
const BIN_BLOCKS_X: u32 = 3u;
const BIN_BLOCKS_Y: u32 = 4u;
const BIN_FLAGS: u32 = 5u;
const BIN_SCAN_CAPACITY: u32 = 10u;
const BIN_SCAN_CHANNELS: u32 = 12u;

const BLOCK_DIVISOR: u32 = 24u;
const BLOCK_MIN: u32 = 64u;
const BLOCK_MAX: u32 = 512u;

const CHAIN_CLASSIFY_CURRENT: u32 = 3264u;
const CHAIN_CLASSIFY_BSI: u32 = 1876u;
const CHAIN_CROSS_COLOR_BITS: u32 = 0u;
const CHAIN_COLOR_SOURCE: u32 = 2u;
const CHAIN_ROW_STRIDE_SHIFT: u32 = 8u;
const CHAIN_COMPACT_CAPACITY: u32 = 33268u;

const CANVAS_WORKGROUP_WIDTH: u32 = 8u;
const CANVAS_WORKGROUP_HEIGHT: u32 = 8u;
const PACK_WORKGROUP: u32 = 64u;
const SCAN_WORKGROUP: u32 = 64u;
const CHAIN_WORKGROUP: u32 = 64u;

const INDIRECT_CANVAS: u32 = 0u;
const INDIRECT_BLOCKS: u32 = 3u;
const INDIRECT_PACK: u32 = 6u;
const INDIRECT_SCAN: u32 = 9u;
const INDIRECT_CHAIN: u32 = 12u;
const INDIRECT_BOUNDS: u32 = 15u;

@group(0) @binding(0) var<storage, read_write> binarizer: array<u32>;
@group(0) @binding(1) var<storage, read_write> scan: array<u32>;
@group(0) @binding(2) var<storage, read_write> chain: array<u32>;
@group(0) @binding(3) var<storage, read> success: array<u32>;
@group(0) @binding(4) var<storage, read_write> indirect: array<u32>;

fn ceil_div(value: u32, divisor: u32) -> u32 {
    return (value + divisor - 1u) / divisor;
}

fn command(offset: u32, x: u32, y: u32) {
    indirect[offset] = x;
    indirect[offset + 1u] = y;
    indirect[offset + 2u] = 1u;
}

@compute @workgroup_size(1)
fn main() {
    let width = max(binarizer[BIN_WIDTH], 1u);
    let height = max(binarizer[BIN_HEIGHT], 1u);
    let block_size = clamp(min(width, height) / BLOCK_DIVISOR, BLOCK_MIN, BLOCK_MAX);
    let capacity = binarizer[BIN_SCAN_CAPACITY];

    binarizer[BIN_BLOCK_SIZE] = block_size;
    binarizer[BIN_BLOCKS_X] = (width + block_size - 1u) / block_size;
    binarizer[BIN_BLOCKS_Y] = (height + block_size - 1u) / block_size;
    binarizer[BIN_FLAGS] = 0u;

    scan[0] = width;
    scan[1] = height;
    scan[2] = binarizer[BIN_SCAN_CHANNELS];
    scan[3] = capacity;

    chain[0] = width;
    chain[1] = height;
    chain[2] = capacity;
    chain[3] = CHAIN_COLOR_SOURCE | (1u << CHAIN_ROW_STRIDE_SHIFT);
    chain[4] = CHAIN_CLASSIFY_CURRENT;
    chain[5] = CHAIN_CLASSIFY_BSI;
    chain[6] = CHAIN_CROSS_COLOR_BITS;
    chain[7] = CHAIN_COMPACT_CAPACITY;

    let active = success[0] == 0u;
    let pixels = width * height;
    let canvas_x = select(0u, ceil_div(width, CANVAS_WORKGROUP_WIDTH), active);
    let canvas_y = select(1u, ceil_div(height, CANVAS_WORKGROUP_HEIGHT), active);
    command(INDIRECT_CANVAS, canvas_x, canvas_y);
    command(
        INDIRECT_BLOCKS,
        select(0u, binarizer[BIN_BLOCKS_X], active),
        select(1u, binarizer[BIN_BLOCKS_Y], active),
    );
    command(
        INDIRECT_PACK,
        select(0u, ceil_div(ceil_div(pixels, 8u), PACK_WORKGROUP), active),
        1u,
    );
    command(
        INDIRECT_SCAN,
        select(0u, ceil_div(height, SCAN_WORKGROUP), active),
        1u,
    );
    command(
        INDIRECT_CHAIN,
        select(0u, ceil_div(capacity, CHAIN_WORKGROUP), active),
        1u,
    );
    command(INDIRECT_BOUNDS, select(0u, 1u, active), 1u);
}
