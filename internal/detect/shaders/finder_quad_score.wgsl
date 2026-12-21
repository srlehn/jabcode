// ScoreFinderQuad and the geometry it reads, shared by every kernel that judges
// a finder quad, so the device has one geometry contract as the host does.
// A kernel takes it by prepending this source to its own.

override MIN_SIDE: u32;
override MAX_SIDE: u32;

const QUAD_EDGE_TOL: f32 = 1.35;
const QUAD_MODULE_TOL: f32 = 1.6;
const QUAD_CONSISTENCY_TOL: f32 = 1.4;

fn point_distance(ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    return sqrt((ax - bx) * (ax - bx) + (ay - by) * (ay - by));
}

fn infinity() -> f32 {
    return bitcast<f32>(0x7f800000u);
}

// ratio is the larger over the smaller, or infinity when either is
// non-positive, exactly as the host's gates read it.
fn ratio(a: f32, b: f32) -> f32 {
    if a <= 0.0 || b <= 0.0 {
        return infinity();
    }
    return max(a, b) / min(a, b);
}

fn convex(px: array<f32, 4>, py: array<f32, 4>) -> bool {
    var orientation = 0.0;
    for (var i = 0u; i < 4u; i += 1u) {
        let j = (i + 1u) & 3u;
        let k = (i + 2u) & 3u;
        let cross = (px[j] - px[i]) * (py[k] - py[j]) - (py[j] - py[i]) * (px[k] - px[j]);
        if cross == 0.0 {
            return false;
        }
        if i == 0u {
            orientation = cross;
        } else if (cross > 0.0) != (orientation > 0.0) {
            return false;
        }
    }
    return true;
}

fn edge_module_span(ax: f32, ay: f32, ams: f32, bx: f32, by: f32, bms: f32) -> f32 {
    if ams <= 0.0 || bms <= 0.0 {
        return -1.0;
    }
    let d = point_distance(ax, ay, bx, by);
    if d <= 0.0 {
        return -1.0;
    }
    return d / ((ams + bms) / 2.0);
}

// side_size rounds a raw module count to the nearest legal side and reports how
// reliable that rounding is: 1 settled, 0 guessed, -1 no legal side. It is
// arithmetic rather than a table, which is what lets the whole quad score run
// here.
fn side_size(size: i32) -> vec2<i32> {
    var rounded = size;
    var flag = 1;
    switch rounded & 3 {
        case 0: { rounded += 1; }
        case 2: { rounded -= 1; }
        case 3: { rounded -= 2; flag = 0; }
        default: {}
    }
    if rounded < i32(MIN_SIDE) || rounded > i32(MAX_SIDE) {
        return vec2<i32>(-1, -1);
    }
    return vec2<i32>(rounded, flag);
}

fn choose_side_size(a: vec2<i32>, b: vec2<i32>) -> i32 {
    if a.y == -1 && b.y == -1 {
        return -1;
    }
    if a.y == b.y {
        return max(a.x, b.x);
    }
    if a.y > b.y {
        return a.x;
    }
    return b.x;
}

fn side_from_spans(a: f32, b: f32) -> i32 {
    return choose_side_size(side_size(i32(a + 0.5) + 7), side_size(i32(b + 0.5) + 7));
}

// score_quad is ScoreFinderQuad: every geometric gate, then a badness score
// that is zero for an ideal quad. The x component is the score and the y
// component says whether it passed the gates at all.
fn score_quad(px: array<f32, 4>, py: array<f32, 4>, ms: array<f32, 4>) -> vec2<f32> {
    let fail = vec2<f32>(0.0, 0.0);
    if !convex(px, py) {
        return fail;
    }
    let top = point_distance(px[0], py[0], px[1], py[1]);
    let right = point_distance(px[1], py[1], px[2], py[2]);
    let bot = point_distance(px[2], py[2], px[3], py[3]);
    let left = point_distance(px[3], py[3], px[0], py[0]);
    let edge_dev = max(ratio(top, bot), ratio(left, right));
    if edge_dev > QUAD_EDGE_TOL {
        return fail;
    }
    let ms_min = min(min(ms[0], ms[1]), min(ms[2], ms[3]));
    let ms_max = max(max(ms[0], ms[1]), max(ms[2], ms[3]));
    if ms_min <= 0.0 || ms_max / ms_min > QUAD_MODULE_TOL {
        return fail;
    }
    let span_top = edge_module_span(px[0], py[0], ms[0], px[1], py[1], ms[1]);
    let span_right = edge_module_span(px[1], py[1], ms[1], px[2], py[2], ms[2]);
    let span_bottom = edge_module_span(px[3], py[3], ms[3], px[2], py[2], ms[2]);
    let span_left = edge_module_span(px[0], py[0], ms[0], px[3], py[3], ms[3]);
    if min(min(span_top, span_right), min(span_bottom, span_left)) <= 0.0 {
        return fail;
    }
    let side_x = side_from_spans(span_top, span_bottom);
    let side_y = side_from_spans(span_left, span_right);
    if side_x <= 0 || side_y <= 0 {
        return fail;
    }
    // Finder centres sit 3.5 modules inside each edge, so their span is side-7.
    // Each edge uses its own endpoint scales rather than one four-corner mean.
    let want_x = f32(side_x - 7);
    let want_y = f32(side_y - 7);
    let consist = max(
        max(ratio(span_top, want_x), ratio(span_bottom, want_x)),
        max(ratio(span_left, want_y), ratio(span_right, want_y)),
    );
    if consist > QUAD_CONSISTENCY_TOL {
        return fail;
    }
    return vec2<f32>((edge_dev - 1.0) + (ms_max / ms_min - 1.0) + (consist - 1.0), 1.0);
}
