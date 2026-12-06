// The raw-record capacity of one directional region follows the canvas, so a
// full-resolution level of a noisy capture fits as a smaller one does. Go sizes
// the record buffer for the largest canvas a context serves with the same
// expression, so a smaller canvas's regions always fit inside it.

const SCAN_REGION_FLOOR: u32 = 262144u;
const SCAN_PIXELS_PER_RECORD: u32 = 32u;

fn scan_region_capacity(width: u32, height: u32) -> u32 {
    return max(SCAN_REGION_FLOOR, width * height / SCAN_PIXELS_PER_RECORD);
}

