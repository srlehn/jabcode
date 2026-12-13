// Confirms a constructed fourth corner against the balanced pixels around its
// estimate. This is seekMissingFinderPattern, the last of the four outcomes
// estimateMissingPattern tries and the one finder_corner.wgsl leaves open
// because it reads pixels rather than any candidate list.
//
// A box of five estimated modules each way is quantized to black, cyan and
// yellow against its own mean and scanned row by row for the missing type,
// each hit confirmed by the cross-check machines of finder_chain_machines.wgsl,
// which read that quantization through mask_bit_at. The merge of confirmed
// candidates averages into the first match, so its result depends on their
// order: the lanes only find which rows hold one, and lane 0 then rescans
// those rows in order and merges, as the host's single walk does.

override MAX_FINDER_PATTERNS: u32;
override SOURCE_CONSTRUCTED: u32;
override SOURCE_SOUGHT: u32;

const WORKGROUP: u32 = 256u;
// Rows the parallel scan can mark. Lane 0 rescans every row of a taller box
// itself, which is slower and reaches the same merge.
const FLAG_WORDS: u32 = 256u;
const FLAG_ROWS: u32 = FLAG_WORDS * 32u;

const PAT_WORDS: u32 = 6u;
const PAT_TYP: u32 = 0u;
const PAT_DIRECTION: u32 = 1u;
const PAT_X: u32 = 2u;
const PAT_Y: u32 = 3u;
const PAT_MODULE: u32 = 4u;
const PAT_FOUND: u32 = 5u;

const PARAM_WIDTH: u32 = 0u;
const PARAM_HEIGHT: u32 = 1u;

const CORNER_SOURCE: u32 = 0u;
const CORNER_MISS: u32 = 1u;
const CORNER_OK: u32 = 2u;
const CORNER_ALTERNATIVES: u32 = 3u;
const CORNER_PATTERN: u32 = 4u;

const FP0: u32 = 0u;
const FP1: u32 = 1u;
const FP2: u32 = 2u;
const FP3: u32 = 3u;

// The host seek's own constants: its box radius in modules, and the slack its
// cross-checks use whatever the pass.
const SEEK_RADIUS_MODULES: f32 = 5.0;
const SEEK_SLACK: i32 = 3;

@group(0) @binding(0) var<storage, read> params: array<u32>;
@group(0) @binding(1) var<storage, read_write> corner: array<u32>;
@group(0) @binding(2) var<storage, read> balanced_pixels: array<u32>;

// The box the machines walk, under the name they size their image by.
struct SeekBox { width: u32, height: u32 }
var<private> chain_params: SeekBox;
var<private> origin_x: u32;
var<private> origin_y: u32;
var<private> level_width: u32;
// A pixel is black when every channel is below its threshold: the least value
// whose product with the box area reaches the channel's sum, which is the
// host's comparison of value times area against the sum.
var<private> black: vec3<u32>;

var<workgroup> active: bool;
var<workgroup> miss: u32;
var<workgroup> box: vec4<i32>;
var<workgroup> sums: array<u32, 3u * WORKGROUP>;
var<workgroup> thresholds: vec3<u32>;
var<workgroup> row_flags: array<atomic<u32>, FLAG_WORDS>;
var<workgroup> merged_total: u32;
var<workgroup> merged_x: array<f32, MAX_FINDER_PATTERNS>;
var<workgroup> merged_y: array<f32, MAX_FINDER_PATTERNS>;
var<workgroup> merged_ms: array<f32, MAX_FINDER_PATTERNS>;
var<workgroup> merged_found: array<u32, MAX_FINDER_PATTERNS>;
var<workgroup> merged_dir: array<i32, MAX_FINDER_PATTERNS>;

// quantized_bit is the host seek's black, cyan and yellow images read as mask
// bits: black clears every channel, cyan sets green and blue, yellow sets red
// and green.
fn quantized_bit(pixel: u32, channel: u32) -> u32 {
    let r = pixel & 0xffu;
    let g = (pixel >> 8u) & 0xffu;
    let b = (pixel >> 16u) & 0xffu;
    if r < black.x && g < black.y && b < black.z {
        return 0u;
    }
    if r < b {
        return select(1u, 0u, channel == 0u);
    }
    return select(1u, 0u, channel == 2u);
}

// mask_bit_at reads the quantized box, indexed in box coordinates as the
// machines index an image. Out-of-range indexes read as zero.
fn mask_bit_at(pixel: i32, channel: u32) -> u32 {
    if pixel < 0 || u32(pixel) >= chain_params.width * chain_params.height {
        return 0u;
    }
    let x = u32(pixel) % chain_params.width;
    let y = u32(pixel) / chain_params.width;
    let at = (origin_y + y) * level_width + origin_x + x;
    if at >= arrayLength(&balanced_pixels) {
        return 0u;
    }
    return quantized_bit(balanced_pixels[at], channel);
}

// The expected colour bits of the missing type's centre, as the host's expR,
// expG and expB: FP2 sits on yellow, FP3 on cyan, FP0 and FP1 on black.
fn expected_bit(channel: u32) -> u32 {
    if miss == FP2 {
        return select(1u, 0u, channel == 2u);
    }
    if miss == FP3 {
        return select(1u, 0u, channel == 0u);
    }
    return 0u;
}

// 64-bit sums and products as (low, high) words: a box sum can pass 2^32 on a
// large frame, and the threshold compares a product of the same size.
fn add_wide(a: vec2<u32>, b: u32) -> vec2<u32> {
    let low = a.x + b;
    return vec2<u32>(low, a.y + select(0u, 1u, low < a.x));
}

fn mul_wide(a: u32, b: u32) -> vec2<u32> {
    // a is at most 256, so each partial product stays below 2^25.
    let p0 = a * (b & 0xffffu);
    let p1 = a * (b >> 16u);
    let low = p0 + (p1 << 16u);
    return vec2<u32>(low, (p1 >> 16u) + select(0u, 1u, low < p0));
}

fn at_least(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.y > b.y || (a.y == b.y && a.x >= b.x);
}

fn black_threshold(sum: vec2<u32>, area: u32) -> u32 {
    var low = 0u;
    var high = 256u;
    loop {
        if low >= high { break; }
        let mid = (low + high) / 2u;
        if at_least(mul_wide(mid, area), sum) {
            high = mid;
        } else {
            low = mid + 1u;
        }
    }
    return low;
}

struct PatternScan { start: i32, end: i32, skip: i32, ms: f32, center: f32, ok: bool }

// seek_pattern_horizontal is seekPatternHorizontal over one box row of the
// green bits.
fn seek_pattern_horizontal(row: i32, min_x: i32, max_x: i32) -> PatternScan {
    var res = PatternScan(min_x, max_x, 0, 0.0, 0.0, false);
    var cur = 0;
    var sc = array<i32, 5>(0, 0, 0, 0, 0);
    let base = row * i32(chain_params.width);
    for (var j = min_x; j < max_x; j++) {
        if j == min_x {
            sc[cur] = sc[cur] + 1;
            res.start = j;
            continue;
        }
        let prev = mask_bit_at(base + j - 1, 1u);
        let curr = mask_bit_at(base + j, 1u);
        if curr == prev {
            sc[cur] = sc[cur] + 1;
        }
        if curr != prev || j == max_x - 1 {
            if cur < 4 {
                if sc[cur] < 3 {
                    if cur == 0 {
                        sc[cur] = 1;
                        res.start = j;
                    } else {
                        sc[cur - 1] = sc[cur - 1] + sc[cur];
                        sc[cur] = 0;
                        cur = cur - 1;
                        sc[cur] = sc[cur] + 1;
                    }
                } else {
                    cur = cur + 1;
                    sc[cur] = sc[cur] + 1;
                }
            } else {
                if sc[cur] < 3 {
                    sc[cur - 1] = sc[cur - 1] + sc[cur];
                    sc[cur] = 0;
                    cur = cur - 1;
                    sc[cur] = sc[cur] + 1;
                    continue;
                }
                let cross = check_pattern_cross(sc);
                if cross.ok {
                    res.end = j + 1;
                    res.skip = sc[0];
                    res.ms = cross.ms;
                    var end_pos = j;
                    if j == max_x - 1 && curr == prev {
                        end_pos = j + 1;
                    }
                    res.center = f32(end_pos - sc[4] - sc[3]) - f32(sc[2]) / 2.0;
                    res.ok = true;
                    return res;
                }
                res.start = res.start + sc[0];
                for (var k = 0; k < 4; k++) {
                    sc[k] = sc[k + 1];
                }
                sc[4] = 1;
                cur = 4;
            }
        }
    }
    res.end = max_x;
    return res;
}

struct Candidate { ok: bool, x: f32, y: f32, ms: f32, dir: i32 }

fn no_candidate() -> Candidate {
    return Candidate(false, 0.0, 0.0, 0.0, 0);
}

// confirm_pattern is crossCheckPattern for a horizontal hit of the missing type
// with the seek's slack: both of its channels' cross-checks, their agreement,
// the core colour in the third channel and the scan direction.
fn confirm_pattern(c: Candidate) -> Candidate {
    let typ = i32(miss);
    let ms_max = c.ms * 2.0;
    let g = cross_check_pattern_ch(1u, typ, ms_max, c.x, c.y, SEEK_SLACK);
    if !g.ok {
        return no_candidate();
    }
    var other = 2u;
    var core_channel = 0u;
    if miss == FP1 || miss == FP2 {
        other = 0u;
        core_channel = 2u;
    }
    let o = cross_check_pattern_ch(other, typ, ms_max, c.x, c.y, SEEK_SLACK);
    if !o.ok {
        return no_candidate();
    }
    var out = c;
    if other == 0u {
        if !check_module_size2(o.ms, g.ms) {
            return no_candidate();
        }
        out.ms = (o.ms + g.ms) / 2.0;
        out.x = (o.cx + g.cx) / 2.0;
        out.y = (o.cy + g.cy) / 2.0;
    } else {
        if !check_module_size2(g.ms, o.ms) {
            return no_candidate();
        }
        out.ms = (g.ms + o.ms) / 2.0;
        out.x = (g.cx + o.cx) / 2.0;
        out.y = (g.cy + o.cy) / 2.0;
    }
    // Both core colours the host checks here, cyan's red and yellow's blue,
    // are zero.
    for (var d = 0; d < 3; d++) {
        if !cross_check_color(core_channel, 0u, i32(out.ms), i32(out.x), i32(out.y), d, SEEK_SLACK) {
            return no_candidate();
        }
    }
    if o.dcc == 2 || g.dcc == 2 {
        out.dir = 2;
    } else if o.dir + g.dir > 0 {
        out.dir = 1;
    } else {
        out.dir = -1;
    }
    out.ok = true;
    return out;
}

// confirm_hit is the host seek's per-hit test: the hit's colour, a horizontal
// cross-check in the type's second channel, the core colour along the row, and
// then confirm_pattern.
fn confirm_hit(row: i32, ps: PatternScan) -> Candidate {
    let w = i32(chain_params.width);
    let base = row * w;
    if mask_bit_at(base + i32(ps.center), 1u) != expected_bit(1u) {
        return no_candidate();
    }
    var other = 2u;
    var core_channel = 0u;
    if miss == FP1 || miss == FP2 {
        other = 0u;
        core_channel = 2u;
    }
    let h = cross_check_pattern_horizontal(other, ps.ms * 2.0, ps.center, f32(row), SEEK_SLACK);
    if !h.ok {
        return no_candidate();
    }
    if mask_bit_at(base + i32(h.centerx), other) != expected_bit(other) {
        return no_candidate();
    }
    if !cross_check_color(core_channel, 0u, i32(ps.ms), i32(ps.center), row, 0, SEEK_SLACK) {
        return no_candidate();
    }
    var c = no_candidate();
    if other == 0u {
        if !check_module_size2(h.ms, ps.ms) {
            return no_candidate();
        }
        c.x = (h.centerx + ps.center) / 2.0;
        c.ms = (h.ms + ps.ms) / 2.0;
    } else {
        if !check_module_size2(ps.ms, h.ms) {
            return no_candidate();
        }
        c.x = (ps.center + h.centerx) / 2.0;
        c.ms = (ps.ms + h.ms) / 2.0;
    }
    c.y = f32(row);
    return confirm_pattern(c);
}

// save_pattern is saveFinderPattern for a list of one type. It reports whether
// the list is full, the point at which the host stops scanning.
fn save_pattern(c: Candidate) -> bool {
    for (var k = 0u; k < merged_total; k++) {
        let ms = merged_ms[k];
        if merged_found[k] > 0u &&
            abs(c.x - merged_x[k]) <= c.ms && abs(c.y - merged_y[k]) <= c.ms &&
            (abs(c.ms - ms) <= ms || abs(c.ms - ms) <= 1.0) {
            let fc = f32(merged_found[k]);
            merged_x[k] = (fc * merged_x[k] + c.x) / (fc + 1.0);
            merged_y[k] = (fc * merged_y[k] + c.y) / (fc + 1.0);
            merged_ms[k] = (fc * ms + c.ms) / (fc + 1.0);
            merged_found[k] = merged_found[k] + 1u;
            merged_dir[k] = merged_dir[k] + c.dir;
            return merged_total >= MAX_FINDER_PATTERNS - 1u;
        }
    }
    merged_x[merged_total] = c.x;
    merged_y[merged_total] = c.y;
    merged_ms[merged_total] = c.ms;
    merged_found[merged_total] = 1u;
    merged_dir[merged_total] = c.dir;
    merged_total = merged_total + 1u;
    return merged_total >= MAX_FINDER_PATTERNS - 1u;
}

// scan_row walks one box row as the host seek does. Without merge it stops at
// the first confirmed candidate, since the parallel scan only marks the row;
// with merge it saves every one in order and stops when the list is full.
fn scan_row(row: i32, merge: bool) -> bool {
    let w = i32(chain_params.width);
    var startx = 0;
    var endx = w;
    var skip = 0;
    var begin = true;
    var confirmed = false;
    loop {
        if !(begin || (startx < w && endx < w)) { break; }
        begin = false;
        startx = startx + skip;
        endx = w;
        let ps = seek_pattern_horizontal(row, startx, endx);
        startx = ps.start;
        endx = ps.end;
        if !ps.ok {
            continue;
        }
        skip = ps.skip;
        let c = confirm_hit(row, ps);
        if !c.ok {
            continue;
        }
        confirmed = true;
        if !merge {
            return true;
        }
        if save_pattern(c) {
            return true;
        }
    }
    return confirmed;
}

fn row_flagged(row: u32) -> bool {
    if row >= FLAG_ROWS {
        return true;
    }
    return (atomicLoad(&row_flags[row / 32u]) & (1u << (row % 32u))) != 0u;
}

@compute @workgroup_size(WORKGROUP)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let lane = lid.x;
    if lane == 0u {
        active = false;
        merged_total = 0u;
        miss = corner[CORNER_MISS];
        let width = i32(params[PARAM_WIDTH]);
        let height = i32(params[PARAM_HEIGHT]);
        if corner[CORNER_SOURCE] == SOURCE_CONSTRUCTED && corner[CORNER_OK] != 0u && miss < 4u {
            let cx = bitcast<f32>(corner[CORNER_PATTERN + PAT_X]);
            let cy = bitcast<f32>(corner[CORNER_PATTERN + PAT_Y]);
            let radius = bitcast<f32>(corner[CORNER_PATTERN + PAT_MODULE]) * SEEK_RADIUS_MODULES;
            let start_x = max(i32(cx - radius), 0);
            let start_y = max(i32(cy - radius), 0);
            let end_x = min(i32(cx + radius), width - 1);
            let end_y = min(i32(cy + radius), height - 1);
            box = vec4<i32>(start_x, start_y, end_x - start_x, end_y - start_y);
            active = box.z > 0 && box.w > 0;
        }
    }
    for (var word = lane; word < FLAG_WORDS; word += WORKGROUP) {
        atomicStore(&row_flags[word], 0u);
    }
    workgroupBarrier();

    let b = box;
    origin_x = u32(max(b.x, 0));
    origin_y = u32(max(b.y, 0));
    chain_params = SeekBox(u32(max(b.z, 0)), u32(max(b.w, 0)));
    level_width = params[PARAM_WIDTH];
    var sum_r = 0u;
    var sum_g = 0u;
    var sum_b = 0u;
    if active {
        let area = chain_params.width * chain_params.height;
        for (var i = lane; i < area; i += WORKGROUP) {
            let at = (origin_y + i / chain_params.width) * level_width + origin_x + i % chain_params.width;
            var pixel = 0u;
            if at < arrayLength(&balanced_pixels) {
                pixel = balanced_pixels[at];
            }
            sum_r = sum_r + (pixel & 0xffu);
            sum_g = sum_g + ((pixel >> 8u) & 0xffu);
            sum_b = sum_b + ((pixel >> 16u) & 0xffu);
        }
    }
    sums[lane * 3u] = sum_r;
    sums[lane * 3u + 1u] = sum_g;
    sums[lane * 3u + 2u] = sum_b;
    workgroupBarrier();

    if lane == 0u && active {
        var total = array<vec2<u32>, 3>(vec2<u32>(0u), vec2<u32>(0u), vec2<u32>(0u));
        for (var l = 0u; l < WORKGROUP; l++) {
            for (var c = 0u; c < 3u; c++) {
                total[c] = add_wide(total[c], sums[l * 3u + c]);
            }
        }
        let area = chain_params.width * chain_params.height;
        thresholds = vec3<u32>(
            black_threshold(total[0], area),
            black_threshold(total[1], area),
            black_threshold(total[2], area),
        );
    }
    workgroupBarrier();

    black = thresholds;
    if active {
        let rows = min(chain_params.height, FLAG_ROWS);
        for (var row = lane; row < rows; row += WORKGROUP) {
            if scan_row(i32(row), false) {
                atomicOr(&row_flags[row / 32u], 1u << (row % 32u));
            }
        }
    }
    workgroupBarrier();

    if lane == 0u && active {
        for (var row = 0u; row < chain_params.height; row++) {
            if row_flagged(row) && scan_row(i32(row), true) &&
                merged_total >= MAX_FINDER_PATTERNS - 1u {
                break;
            }
        }
        if merged_total > 0u {
            var best = 0u;
            for (var k = 1u; k < merged_total; k++) {
                if merged_found[k] > merged_found[best] {
                    best = k;
                }
            }
            corner[CORNER_SOURCE] = SOURCE_SOUGHT;
            corner[CORNER_ALTERNATIVES] = 0u;
            corner[CORNER_PATTERN + PAT_TYP] = miss;
            corner[CORNER_PATTERN + PAT_DIRECTION] = bitcast<u32>(merged_dir[best]);
            corner[CORNER_PATTERN + PAT_X] = bitcast<u32>(merged_x[best] + f32(origin_x));
            corner[CORNER_PATTERN + PAT_Y] = bitcast<u32>(merged_y[best] + f32(origin_y));
            corner[CORNER_PATTERN + PAT_MODULE] = bitcast<u32>(merged_ms[best]);
            corner[CORNER_PATTERN + PAT_FOUND] = merged_found[best];
        }
    }
}
