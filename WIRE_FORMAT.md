# JAB Code wire format

Reference for the JAB Code wire format as implemented by the C library and this
Go port, with the known ISO and pre-ISO (BSI) deltas. Read this before
re-reading a spec or C source; update it whenever a spec, C-history, or
compatibility fact is checked.

Confidence convention: entries are verified against the current C reference and
this Go port unless marked otherwise. `[ISO]` is from ISO/IEC 23634:2022; `[BSI]`
is from BSI TR-03137 Part 2.

## Baseline

- C reference: github.com/jabcode/jabcode at commit `3b56eef7` (2026-04-17). The
  Go code and golden tests were ported against this lineage. Record whether any
  upstream C change is wire-format relevant before advancing this commit.
- ISO/IEC 23634:2022, the published standard. Clause and table numbers below are
  ISO's.
- Pre-ISO JAB Code spec: BSI TR-03137 **Part 2** (it has a text layer - the cheap
  route into the pre-ISO format). BSI TR-03137 **Part 1** is the Digital Seal
  application document (digital seals over DataMatrix and profile encodings), not
  the JAB Code symbology, so it is not a wire-format source.

## Contract

An untagged `Encoder` writes the ISO target and exports no format
selector. `jabcode_non_iso_encode` adds the public `Profile` type,
`ProfileISO23634`, `ProfileHighColor`, `ProfileBSI`, and `WithProfile`. It
exposes ISO, the ISO-derived high-colour extension, and exact BSI primary and
multi-symbol output. No encoder emits either historical C variant.

Decoding is additive. The reader carries a capability bitmask with ISO always
set; `jabcode_high_color` adds ISO high-colour, `jabcode_bsi` adds BSI, and
`jabcode_legacy` adds both current-C and pre-v2.0 C. `Decode` and ordinary CLI
decode try every compiled capability in fixed order. Forced single-variant
decoding is internal and exposed only through the CLI `--only` debugging flag
and tests. Current-family image preparation, finder detection, and grid
sampling are shared before ISO, high-colour, and current-C wire interpretations
branch. ISO high-colour represents the common ISO base when enabled because
its 4- and 8-colour rules are identical to ISO; successful low-colour results
are labeled ISO without another correction chain. A structurally matching
current-C interpretation reuses neutral module classifications and soft
reliabilities, but applies its own masking, interleaving, LDPC and message
rules. Alignment-pattern samples are shared only when input version, side size
and default-mode state match exactly. The current and BSI/pre-v2.0 physical
signatures are checked inside the same row traversal of each raw, average-RGB,
descreen, or print pass. BSI and pre-v2.0 C then share one geometry and sample
from their common finder result. Seeded decoding retains the finder family and
samples known geometry once instead of re-detecting it. This is one
image-search pipeline, not a full decode replay per variant. Disabled
signature classifiers compile out.

After a primary succeeds, all variants enter one breadth-first docked-symbol
walk. Each secondary inherits the established primary variant; the reader then
copies the host-decoded metadata seed and selects only that variant's
alignment-pattern recognizer, palette layout, data map and payload decoder. The
secondary payload decoder recovers any further docking metadata. Current and
pre-v2.0 C share the geometry calculation, while the pre-v2.0 monochrome-core
pattern recognizer and wire decoder compile only with `jabcode_legacy`.
Untagged decoding has a direct current-family helper with no optional selector.

The tagged historical-C reader handles both current-C and pre-v2.0 C symbols
and traverses their docked secondaries through that shared graph. No encoder
emits the historical C formats. The BSI decoder tag adds exact primary and
docked-secondary decoding. A BSI secondary is resolved inside the common graph
by sampling its cross-edge metadata before completing its geometry; this is a
local staged branch, not another whole-image decode. BSI primary output follows
Annex C module for module.

The ISO variant currently covers the 4-color palette and its fixed pattern and
palette placements, reserved color modes, the Annex F generator, interleaving,
message and metadata LDPC construction, Table 14 to Table 19 mode switches, and
the ISO/IEC 15434, ECI and FNC1 transmitted-data protocols. Annex F leaves the
reduction from `rand()` to a requested range unstated; the deterministic
interpretation used here is documented below.

Robustness changes in detection, sampling, and retry order are allowed when they
do not change clean-case output. Frozen wire format: encoder bit layout, palette
indices, metadata layout, masks, PRNG seeds, interleaving, and LDPC
construction.

## Color palettes

- 8-color palette is the RGB cube: black, blue, green, cyan, red, magenta,
  yellow, white. Matches ISO Table 3 `[ISO]`; no ordering divergence.
- 4-color palette diverges across families. Current C uses black, magenta,
  yellow, cyan (8-color indices `[0, 5, 6, 3]`); ISO Table 4 `[ISO]` orders them
  black, cyan, magenta, yellow; BSI uses blue, green, magenta, yellow. Each
  profile uses its corresponding finder, alignment and embedded-palette indices.
  The additive reader verifies enabled interpretations instead of inferring the
  whole wire format from palette order.
- C: `encoder.h` `jab_default_palette`, `encoder.c` `setDefaultPalette`.
  Go: `internal/palette.Default`, `internal/palette.SetDefault`.

## Color modes above 8

The metadata `Nc` field can name modes for 16/32/64/128/256 colors. Pre-v2.0 C
and BSI read and write them; the current C reference cannot do either soundly,
so current-C interoperability is 4 and 8 colors only.

- ISO/IEC 23634:2022 Table 6 defines only mode 1 (4 colors) and mode 2 (8
  colors); modes 0 and 3-7 are reserved (Annex G is informative only) `[ISO]`.
  Pre-ISO BSI TR-03137 defines modes 3-7 normatively as 16/32/64/128/256 colors
  `[BSI]` (Table 5).
- **Pre-v2.0 C wrote and read 8 to 256 colors.** At `eb79b84` (2019-03-20,
  "synchronized with the version on jabcode.org") and `2ece74e`, a primary
  embeds two palette copies, every color up to 64 in the metadata region from
  color 0, written as pairs `i, i+1, i, i+1`; a secondary places each pair in
  opposite regions at coordinate index `i/2`; 128 and 256 embed 64
  representatives and the reader interpolates the rest. The pre-v2.0 writer and
  reader at `2ece74e` round-trip a primary symbol at each of 8, 16, 32, 64, 128
  and 256 colors, and `jabcode_legacy` decodes those same symbols.
- **Current C (v2.0, `d315eb9` on) keeps the high-color code but cannot use
  it.** `genColorPalette`, the per-mode `fp*_core_color_index` and
  `ap*_core_color_index` tables, palette sizing above 64 and
  `interpolatePalette` are all present, and the layout is four palette copies
  whose placement slots 0 and 1 sit in the finder or alignment cores. Those are
  slots, not palette indices: in an 8-color primary, slots 0 and 1 of the four
  copies carry palette indices (0, 3), (0, 6), (6, 0) and (3, 0). Five defects
  stop it. v2.0.0 itself introduced three. (1)
  `master_palette_placement_index[4][8]` and
  `slave_palette_placement_index[8]` have eight entries, but encoder and
  decoder index them up to `min(color_number, 64)`, past the end from slot 8,
  and no upstream source defines entries from slot 8 on. (2) From 64 colors
  the four primary copies need `4 * (64 - 2) = 248` palette positions, but
  `getNextMetadataModuleInMaster` only reflects coordinates after count 172,
  so its positions repeat from count 176. (3) From 64 colors a secondary needs
  62 entries of `slave_palette_position`, which has 32. The normalized-RGB
  rewrite of module decoding (`6e23bbb`, 2020-01-21) added two more; at
  v2.0.0 `getPaletteThreshold` still had cases for 16 through 256 colors. (4)
  `getPaletteThreshold` now sets thresholds for 4 and 8 colors only, so module
  decoding above 8 reads uninitialized thresholds. (5) The normalized-RGB
  classifier maps colors of one hue to one value: 16-color indices 4, 8 and 12
  are three brightnesses of pure red and normalize alike. Defects 2 to 5 do
  not depend on the placement order, so extending the tables alone would not
  make current-C high color sound.
- **Upstream restricted its writers to 4 and 8.** `9fe0241` (2020-07-23,
  "updated supported color numbers") cut the `jabcodeWriter` check from 2, 4,
  8 ... 256 to 4 and 8, touching only the CLI parser, its error text and its
  help. The public generator at jabcode.org/create already offered only 4 and 8:
  its page script in the Wayback Machine captures `20190917090021` and
  `20210122205052` fills the color dropdown with exactly `[4, 8]`, and the
  capture `20210217204613` shows radio buttons for the same two choices.
- The tagged high-colour profile accepts 4, 8, 16, 32, 64, 128 and 256 colors,
  in a single symbol or a docked cascade alike. Its 4 and 8 modes match ISO;
  above 8 it follows ISO Annex G - two palette copies, every color embedded
  up to 64 (128/256 embed those 64 representatives and interpolate the rest on
  decode), classified in absolute RGB. These higher modes are a
  non-interoperable, digital-only extension (see ARCHITECTURE.md); no other
  decoder reads them.
- This port's current-C decoder also reads a high-color form of the port's own
  making, not a Fraunhofer format: the current-C generator, interleaving, LDPC
  and message controls with the two-copy Annex G palette layout, the v2.0
  shuffle for slots below 8 and the identity above. Reading it needs
  `jabcode_legacy` rather than `jabcode_high_color`. No Fraunhofer release
  writes or reads it, so it is not a compatibility format.
- ISO mode rejects encode modes above 8 and rejects their reserved `Nc` values
  on decode, following normative Table 6 rather than informative Annex G.
- Go: `internal/tables.PrimaryPalettePlacement`,
  `internal/tables.SecondaryPalettePlacement`,
  `internal/decode.ReadColorPaletteInPrimary`,
  `internal/palette.genColorPalette`, validation around `WithColors`.

## Metadata layout

### Current metadata layout (C >= v2.0 and ISO/IEC 23634:2022)

**The metadata layout is shared; the formats are not.** C >= v2.0 and ISO agree
on the layout below (ISO Table 5) `[ISO]`, and diverge in the 4-color palette
order, the PRNG driving interleaving and LDPC, and the message controls, each
covered in its own section. Primary metadata is three parts:

| Part | Content | Raw | Enc | Location |
| ---- | ------- | --- | --- | -------- |
| I | `Nc` module color mode | 3 | 6 | metadata modules |
| II | `V`(10), `E`(6), `MSK`(3) | 19 | 38 | metadata modules |
| III | `S` docked positions | 4 | with data | data stream |

Part I and Part II are optional: a default primary symbol omits them and the
decoder loads defaults (8 colors, mask reference 7, ECC level 3, side version
from the sampled matrix size). `V` holds the horizontal side-version in its
first 5 bits and the vertical in its last 5 (side-version x as `x-1`). Part I is
encoded three-color in black, cyan, and yellow (default-palette indices 0/3/6,
via `tables.NcColorEncode`) - its four modules read as two color-pairs give the 6
encoded bits (ISO Table 7); the rest of the metadata uses all palette colors. The
embedded palette follows Part I.

Part III (`S`) is not in the metadata modules: it is appended at the end of the
data stream in bitwise-reversed order, followed by a flag bit set to binary one,
with any docked secondaries' metadata placed between the message and `S`. That
trailing flag is the start-flag the Go stream parser scans for (and bounds; C's
scan is unbounded on all-zero streams).

- C: `decoder.c` `decodeMaster`, `readColorPaletteInMaster`.
  Go: `internal/spec` (`PrimaryMetadataPart1Length` 6,
  `PrimaryMetadataPart2Length` 38, `PrimaryMetadataPart1ModuleNumber` 4),
  `internal/decode/decsym.go`, `internal/tables.NcColorEncode`.
- The Part I finder-core color-reference retry in Go is a robustness extension;
  it does not change the wire layout.

### Secondary symbols (current)

A docked secondary symbol carries its own three-part metadata (ISO Table 9): Part
I flags `SS` (same shape/size as host) and `SE` (same ECC as host), 2 bits; Part
II `V` (0 or 5 bits) and `E` (0 or 6); Part III `S` (docking of the three free
sides, 3 bits); total 5-16 bits. Parts I and II ride the host symbol's data
stream (ahead of the host's own `S`); Part III rides the secondary's own data
stream. A secondary's first two palette colors come from alignment-pattern
positions rather than finder cores (see Palette placement). Go:
`internal/decode/decoder_secondary.go`. `internal/read/docked.go` owns one
breadth-first traversal and concatenates the corrected symbol data in symbol
index order; build-tagged helpers choose the secondary detector and decoder
from the primary's already established wire variant. The detector shares the
host-relative geometry calculation between current and pre-v2.0 symbols and
changes only the alignment-pattern recognizer.

### Pre-ISO format (C < v2.0 and BSI TR-03137)

Pre-ISO metadata is three-part but variable-length and flag-driven: flags in
Part II (`SS`, `VF`, `SF`) select the lengths of `V`/`E` and signal shape and
docking. `d315eb9` (2019-09-10, "Version 2.0.0 - new metadata structure, new
color palettes, new finder/alignment color combination") replaced it with the
fixed ISO layout above (`V` always 10 bits, `E` 6, no `SS`/`VF`/`SF` flags, `S`
moved to the data stream), so a pre-ISO decoder needs its own metadata walk, not
just different constants.

BSI TR-03137 Part 2 primary metadata (Tables 4-7) `[BSI]`:

| Part | Variables (raw bits) | Raw | Encoded |
| ---- | -------------------- | --- | ------- |
| I | `Nc` (3) | 3 | 6 |
| II | `SS` (1), `VF` (2), `MSK` (3), `SF` (1) | 7 | 14 |
| III | `V` (2-10), `E` (10-16), `S` (0 or 4) | 12-30 | 24-60 |

`V` length depends on `SS`+`VF`, `E` on `VF`, `S` on `SF`. Total 22-40 raw,
44-80 encoded. Secondary metadata is likewise three-part (Tables 8-11): Part I
`SS`/`SE`/`SF` (3 raw), Part II `V` (0/5) and `S` (0/3), Part III `E`
(0 or 10-16); total 3-27 raw, 6-54 encoded. (Part 2's per-table "total length"
rows read 14-42 and 3-30, which disagree with the field sums above and with the
prose in section 3.4; the field sums are the internally consistent figures.)

BSI also encodes Part I `Nc` differently: two-color mode using the palette's
first and last colors (black/white, or blue/yellow in the 4-color mode 001), not
ISO's three-color black/cyan/yellow (BSI 3.4.1.1). A pre-ISO Part I reader
differs in module colors as well as field lengths.

Pre-v2.0 C confirms a three-part walk but does not match BSI field-for-field:
at `2ece74e`, `decodeMaster` reads Part I `Nc` (6 encoded), Part II `SS`+`VF`+`MSK`
(12 encoded, no `SF`), and Part III `V`+`E` (`MASTER_METADATA_PART3_MAX_LENGTH`,
16-32 encoded, no `S`). Full pre-ISO read support therefore means reading the
pre-v2.0 C directly rather than the BSI text alone.

Beyond metadata, `d315eb9` also changed (verified in its `encoder.h` diff): it
introduced the palette-placement tables (`master_palette_placement_index`,
`slave_palette_placement_index` did not exist before it); it changed the
finder-pattern core colors from `{blue, green, magenta, yellow}` (`FP0..3` =
1,2,5,6) to `{black, black, yellow, cyan}` (0,0,6,3), and rewrote the
per-color-mode `fp*_core_color_index` and `ap*_core_color_index` tables. Pre-ISO
alignment patterns use the two palette endpoints (`[BSI]`: U/L last colour
outer with first colour core, X0/X1 the reverse) versus the current cyan/yellow
family. Those endpoints are white/black in 8-colour BSI and yellow/blue in
4-colour BSI. The 8-color default palette cube values are unchanged. So pre-ISO
read support is a broader change than the metadata walk alone.

BSI Part 2 is also inconsistent on data-module encoding: its prose (like the
current format) uses the data value as the palette index directly, but its Table
19 remaps values to colors (0 black, 1 magenta, 2 yellow, 3 cyan, 4 red, 5 green,
6 blue, 7 white) - an order that also differs from its own palette cube (Table
3). The exact BSI implementation follows the prose's identity mapping, matching
the independent BSI-era encoder and reader. The current format is likewise
unambiguous identity (value = palette index).

## Message controls, ECI and FNC1

ISO specifies message controls that differ from the C reference in two places.
The C decoder treats uppercase value 31 plus `11` as end of message, while ISO
Table 15 reads another three-bit switch. The C decoder treats lowercase value 31
plus `11` as its unimplemented FNC1 sentinel, while ISO Table 16 defines a
one-character numeric shift. The current-C and pre-v2.0 C variants preserve
both reference behaviors. The ISO variant follows the tables and also expands
the `https://`, `http://` and `www.` shortcuts.

ISO ECI assignments use the 8-, 16- and 22-bit forms from Table 19. Decode
transmits each assignment as a backslash followed by six decimal digits and
doubles every literal data backslash. The ISO variant models an ECI-capable
reader, so every transmission carries the required Annex H symbology
identifier: `]j1` for an ordinary message, `]j4` for FNC1 before the first
message character, and `]j5` for FNC1 after one initial letter or two initial
digits. The `]j0`, `]j2` and `]j3` modifiers describe an ECI-disabled reader
mode that this API does not expose. An in-mode FNC1 is transmitted as ASCII GS
(29), and EOT ends the FNC1 mode without being transmitted.

The Table 15 ISO/IEC 15434 switch represents the four-byte message header
`[)>RS`, where RS is byte 30, and starts a message-format shift. The next two
data bytes are its decimal format indicator. The JAB EOT control ends the shift
and normally transmits the ISO/IEC 15434 EOT message trailer, byte 4. Formats
`02` and `08` are exclusive whole-message formats that forbid both the RS
format trailer and the EOT message trailer, so their JAB EOT control ends the
shift without transmitting a byte. The decoder does not synthesize format
trailers; required RS bytes remain part of the encoded data. A literal byte 4,
including one inside format `09` binary data, remains data and does not end the
shift.

The ISO route validates the JAB macro boundary and two-digit format indicator,
not the application syntax inside an ISO/IEC 15434 format envelope. A misplaced,
nested, repeated, truncated or unterminated message-format control is rejected,
as is mixing the ISO/IEC 15434 and FNC1 message protocols. Truncated ECI
assignments, reserved switches, invalid FNC1 placement and a missing or stray
EOT are also rejected. The current-C and pre-v2.0 C variants still stop cleanly
at their unimplemented ECI/FNC1 sentinels, matching the reference decoder's
partial-message behavior without indexing beyond the character-size table. The
encoder does not yet expose structured input for emitting ECI, FNC1 or ISO/IEC
15434 controls.

The default character set differs at the spec level: ISO/IEC 23634 (5.3.1)
specifies UTF-8 (ISO/IEC 10646); BSI TR-03137 specifies ISO/IEC 8859-15 (ECI
000017). In **byte mode** this is a documented-semantics delta and not a
byte-stream one: the wire encoding is identical (raw 8-bit values) and the
decoder emits those bytes, leaving the charset to the consumer.

In **mixed mode** it is a byte-stream difference, because Table 13 gives the
transmitted bytes of each character rather than a character name. Values 23 to
31 - the euro and section signs and the seven umlaut letters - are listed there
as UTF-8 sequences (`226,130,172` for the euro sign, `195,132` for A with
diaeresis, and so on), exactly as values 20 to 22 are listed as `44,32`,
`46,32` and `58,32`. The ISO variant transmits those sequences; the current-C,
pre-v2.0 C and BSI variants transmit the single ISO-8859-15 byte the reference
emits (164, 167, 196, 214, 220, 223, 228, 246, 252).

The ISO encoder matches the same nine sequences on the input, so each is one
mixed-mode character of five bits rather than a two- or three-character byte
run, which is what 5.2's "shortest bit stream" asks for. A **lone** ISO-8859-15
byte is not one of these characters under ISO - ISO spends two or three bytes on
each - so `tables.EncodingValue` keeps it out of the mixed mode and it travels
as byte-mode data, unchanged in whatever character set the caller used. Go:
`internal/tables.MixedISOTransmitted`, `MixedISOSequence`.

- C: `decoder.c` `decodeData`. Go: `internal/decode/decoder.go` `DecodeData`
  and `DecodeDataProfile`.

## Palette placement

For 4- and 8-color symbols, both primary and secondary symbols embed four palette
copies. In the primary, each copy's first two colors are read from modules inside
the finder patterns and the rest along the metadata/palette walk. In secondaries,
the first two come from alignment-pattern positions and the rest from fixed
secondary palette positions. Go mirrors the C placement tables here.

Above 8 colors Go follows ISO Annex G instead of the current C tables (which
overflow, see above): **two** palette copies, and all colors up to 64 embedded
in the metadata region (the finder cores are not palette colors 0 and 1 in these
modes); 128/256 embed those 64 representatives and interpolate the rest.
Pre-ISO BSI TR-03137 embeds two palette copies as well (up to 128 reserved
palette modules), a distinct format `[BSI]`, and so does pre-v2.0 C, in pairs
`i, i+1, i, i+1` (see Color modes above 8).

A secondary symbol's palette region is **four regions of 32 modules**, drawn in
ISO/IEC 23634:2022 Figure G.2 `[ISO]` (Figure G.2 is the secondary; G.3 is the
primary). The figure's 0-127 index numbers are a placement order that visits the
four regions round-robin - upper-left, upper-right, lower-right, lower-left - so
each region holds one residue class mod 4, and `SecondaryPalettePosition` is the
within-region order of the upper-left one. G.3 splits those 128 modules into two
palettes of up to 64 colors each, and BSI TR-03137 Part 2 3.4.4 `[BSI]` states
the pairing normatively for the same layout: each color is placed twice in
**diagonally opposite** regions, the palette's first half in one diagonal pair
and its second half in the other. The 4- and 8-color modes instead place four
copies, one per region, which is the placement ISO fixes for the modes it
defines.

- C: `master_palette_placement_index`, `slave_palette_placement_index`,
  `slave_palette_position`, `readColorPaletteInMaster`,
  `readColorPaletteInSlave`.
  Go: `internal/tables.PrimaryPalettePlacement`,
  `internal/tables.SecondaryPalettePlacement`,
  `internal/tables.SecondaryPalettePosition`,
  `internal/decode/paldecode.go`, `internal/decode/decoder_secondary.go`,
  `internal/decode/bsi_primary.go`, `internal/decode/bsi_secondary.go`.

## Finder and alignment patterns

- **Quiet zone**: none required. ISO/IEC 23634 4.3 states explicitly, for
  square and rectangle primary and secondary symbols alike, that no quiet zone
  surrounding the symbol is required (finder cores are colour-structured, not
  margin-dependent) `[ISO]`.
- **Finder patterns**: four, one per corner, each built from square references of
  three one-module layers in two alternating colors (ISO 4.3.7). UL and LL are
  black/cyan, UR and LR are yellow/black; cores are UL/UR black, LR yellow, LL
  cyan - i.e. FP0/FP1 black (0), FP2 yellow (6), FP3 cyan (3) in the default
  palette, scaled for higher color modes per `tables.FPCoreColor`. Go:
  `internal/spec` (`FP0CoreColor`..`FP3CoreColor`), `internal/tables.FPCoreColor`,
  `internal/detect`.
- **Alignment patterns**: present from Side-Version 6 up. Four types: U and L
  have a yellow outer layer with cyan cores (core 3), X0 and X1 a cyan outer
  layer with yellow cores (core 6); higher modes scale per `tables.APNCoreColor`
  (U/L) and `tables.APXCoreColor` (X0/X1). Positions follow ISO Table 2 and are
  ported from the C reference. Go: `internal/tables`, `internal/detect`.

## Masks, PRNG, interleaving, LDPC, side versions

- **Data masks** (ISO Table 22): eight patterns. The mask value `m(x,y)` is XORed
  into the data module's color index, taken mod the color count; only data
  modules are masked. Generators: 0 `x+y`; 1 `x`; 2 `y`; 3 `x/2 + y/3`;
  4 `x/3 + y/2`; 5 `(x+y)/2 + (x+y)/3`; 6 `(x*x*y)%7 + (2*x*x+2*y)%19`;
  7 `(x*y*y)%5 + (2*x+y*y)%13`. Default reference 7; selection minimizes three
  penalty rules (ISO Table 23). Go: `internal/spec.MaskValue`,
  `internal/encode/mask.go`.
- **PRNG**: current C, the Go current-C and pre-v2.0 C variants, and BSI use a
  64-bit LCG
  `s = 6364136223846793005*s + 1`
  with MT-style output tempering (matching BSI Part 2 Annex E), seeded `785465`
  (message LDPC), `38545` (metadata LDPC), `226759` (interleaving). The seeds are
  ISO's too, but the generator is not: ISO/IEC 23634 Annex F specifies the
  ISO/IEC 9899 (ANSI C) `rand` (`next*1103515245 + 12345`, RAND_MAX 32767).
  The ISO variant uses that generator with 32-bit low-word arithmetic for
  interleaving and both LDPC matrix seeds. Annex F requires each permutation
  index to be in `[0,L)` but does not state how to reduce the 32768 possible
  `rand()` results to that range. This implementation retains the reference
  algorithm's scaling interpretation, `floor(rand()/32768*L)`, rather than
  using modulo. The shape is the reference's: `interleave.c` reduces with
  `(jab_float)lcg64_temper() / (jab_float)UINT32_MAX * (length - i)`, so scaling
  by the generator's maximum is what the only existing implementation does, even
  though its generator is not Annex F's. **What ISO does not do is decide it**:
  a reader interoperates with any writer that reduces the same way, but
  conformance to ISO/IEC 23634 alone does not make two implementations agree on
  the interleaved stream, because modulo would conform equally. Go:
  `internal/ecc/random.go`, `ldpc.go`, `interleave.go`.
- **LDPC**: a systematic generator matrix built over GF(2) from the seeded PRNG;
  default ECC level 3 (`wc=4, wr=9`; BSI TR-03137 defaults to level 6). Go:
  `internal/ecc`.
- **Side versions**: 32 sizes, side = `version*4 + 17` modules (21 at v1 to 145
  at v32), with independent horizontal/vertical versions for rectangles. Go:
  `internal/spec.VersionToSize`.

### ISO Annex D example

Annex D and the normative tables disagree. For the example message
`JAB Code 2016!`, informative Table D.1 assigns digit `6` numeric value 5 and
bits `0101`, while normative Table 13 assigns it value 7 and bits `0111`. This
implementation follows Table 13.

Figure D.1 is drawn with the C/BSI generator rather than the Annex F generator,
so it cannot validate the Annex F PRNG or settle its missing range-reduction
rule.

## Go differences that do not change the wire format

Intentional implementation differences, documented in `ARCHITECTURE.md` and at
their code sites:

- Unsupported color counts and invalid parameters return errors instead of
  indexing fixed tables out of bounds.
- Current-C and pre-v2.0 C ECI/FNC1 handling checks the sentinel mode before
  indexing the character-size table, while the ISO variant interprets the
  controls directly; neither path can panic on those mode values.
- The hard-LDPC data path checks the post-correction syndrome and reports failure
  instead of returning a corrupt payload with `err == nil`.
## Pointers

- `ARCHITECTURE.md`: contract and divergence sections (baseline `3b56eef7`).
  Detection and decoder behaviour that does not define the wire format lives
  there, including the primary-retry re-binarization scope and the two C decode
  quirks reproduced deliberately.
