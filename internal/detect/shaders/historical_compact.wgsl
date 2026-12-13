// Packs a historical-only batch into the section the host downloads. The fixed
// batch reserves every attempt and secondary slot at the largest payload; this
// pass moves only the slots the batch filled, each cut to its header, its
// palette and, where correction succeeded, its corrected payload, behind the
// family's own decision. A record that does not fit raises the overflow word
// and ends the section rather than being cut, so the host never takes a
// verdict from part of the candidates.

override RESULT_HEADER_WORDS: u32;
override RESULT_PALETTE_WORDS: u32;
override RESULT_PAYLOAD: u32;

const WORKGROUP: u32 = 256u;
const RECORDS: u32 = RESULT_SECOND_SLOTS + RESULT_SECONDARY_SLOTS;

@group(0) @binding(0) var<storage, read> result: array<u32>;
@group(0) @binding(1) var<storage, read_write> compact: array<u32>;

var<workgroup> record_base: array<u32, RECORDS>;
var<workgroup> record_at: array<u32, RECORDS>;
var<workgroup> record_head: array<u32, RECORDS>;
var<workgroup> record_payload: array<u32, RECORDS>;
var<workgroup> record_count: u32;

// Records number the historical direct slots first, then the secondary pool.
fn slot_base(record: u32) -> u32 {
    if record < RESULT_SECOND_SLOTS {
        return (RESULT_FAMILY_SLOTS + record) * RESULT_WORDS;
    }
    return RESULT_SECONDARY_BASE + (record - RESULT_SECOND_SLOTS) * RESULT_WORDS;
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) local: vec3<u32>) {
    let lane = local.x;
    if lane == 0u {
        var at = COMPACT_HEADER_WORDS + RESULT_BSI_WORDS;
        var count = 0u;
        var overflow = 0u;
        for (var record = 0u; record < RECORDS; record += 1u) {
            let base = slot_base(record);
            if result[base + RESULT_SIDE_X] == 0u && result[base + RESULT_SIDE_Y] == 0u {
                continue;
            }
            let palette = min((result[base + RESULT_PALETTE_BYTES] + 3u) / 4u, RESULT_PALETTE_WORDS);
            // The host reads a payload only where its correction succeeded, and
            // never one behind metadata that failed.
            var payload = 0u;
            if result[base + RESULT_META_STATUS] != META_STATUS_FAILED &&
                result[base + RESULT_PAYLOAD_STATUS] == PAYLOAD_OK {
                payload = min((result[base + RESULT_NET_BITS] + 31u) / 32u, RESULT_PAYLOAD_WORDS);
            }
            let words = COMPACT_RECORD_PREFIX + RESULT_HEADER_WORDS + palette + payload;
            if words > COMPACT_WORDS - at {
                overflow = 1u;
                break;
            }
            compact[at] = record;
            compact[at + 1u] = palette;
            compact[at + 2u] = payload;
            record_base[count] = base;
            record_at[count] = at + COMPACT_RECORD_PREFIX;
            record_head[count] = RESULT_HEADER_WORDS + palette;
            record_payload[count] = payload;
            count += 1u;
            at += words;
        }
        record_count = count;
        compact[0] = count;
        compact[1] = at;
        compact[2] = overflow;
    }
    for (var word = lane; word < RESULT_BSI_WORDS; word += WORKGROUP) {
        compact[COMPACT_HEADER_WORDS + word] = result[RESULT_BSI_STATUS + word];
    }
    workgroupBarrier();
    let count = record_count;
    for (var index = 0u; index < count; index += 1u) {
        let base = record_base[index];
        let at = record_at[index];
        let head = record_head[index];
        let total = head + record_payload[index];
        for (var word = lane; word < total; word += WORKGROUP) {
            var source = base + word;
            if word >= head {
                source = base + RESULT_PAYLOAD + (word - head);
            }
            compact[at + word] = result[source];
        }
    }
}
