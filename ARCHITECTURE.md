# Architecture

This document gives a high-level map of the codebase for people who want to
modify it. It describes how the pieces fit together and the invariants that hold
across them; it deliberately avoids line numbers and most function names, which
churn. For the *what* and *why* of any single routine, read the code - every
function ported from the reference C library names its counterpart in a
`// Ports ...` comment at the top of its body.

## Overview

`github.com/srlehn/jabcode` is a pure-Go port of [JAB Code][jabcode] (Just
Another Bar Code), the polychrome 2-D matrix symbology standardised as
ISO/IEC 23634:2022. It encodes bytes into a colour matrix image and decodes such
images back into bytes.

The default wire contract targets **ISO/IEC 23634:2022**, a published ISO
standard. It uses the standard's 4-colour palette and placement tables, rejects
reserved colour modes, uses the Annex F generator for interleaving and LDPC,
and interprets the ISO message switches and ECI/FNC1 transmitted-data protocol,
including the ISO/IEC 15434 message shift. Independent validation of the Annex
F range reduction remains before the target can be promoted to verified strict
conformance. The known differences are listed under
[Invariants](#invariants-and-cross-cutting-concerns). On the decode side the
port additionally goes **beyond** the C reference in robustness - it reads
rotated, screen-photographed and colour-cast captures the C reader does not -
without changing the wire format (see [Robustness
extensions](#robustness-extensions-beyond-the-c-reference)).

Optional build tags add decoder variants without changing the encoder default.
The reader carries them as a capability bitmask: ISO is always enabled, and
`jabcode_high_color`, `jabcode_bsi`, and `jabcode_legacy` each add their bit.
`Decode` automatically tries every enabled interpretation. Each raw,
average-RGB, descreen, or print finder pass traverses its prepared image once
and checks every compiled physical finder signature inside that traversal.
The current-family result is sampled once before ISO, high-colour and
current-C wire interpretations branch. ISO and ISO high-colour use one
representative observation because their 4- and 8-colour rules are identical;
a low-colour result is given the ISO identity after correction. When current-C
also needs correction, it reuses matching neutral module classifications and
soft reliability evidence while retaining its own mask, interleave, LDPC and
message rules. Alignment-pattern samples are reused only for exactly matching
interpreted geometry. The BSI/pre-v2.0 result likewise has one shared geometry
and sample. An untagged reader compiles the extra finder classifier and wire
branches out.
`jabcode_legacy` adds the read-only current and pre-v2.0 C-reference families,
including the older metadata, palette and recursive docked-secondary route.
`jabcode_bsi` adds exact BSI TR-03137 primary and docked-secondary decoding,
including the staged cross-edge metadata sample needed before a secondary's
full geometry is known. `jabcode_non_iso_encode` adds exact single- and
multi-symbol BSI output alongside the ISO-derived high-colour output. There is
no historical-C encoder.

The code has a small root package, a dependency-light public encoder package,
a set of internal packages, and thin command-line front ends. The public API
is deliberately small:

- `jabenc.Encoder`, built with `jabenc.New(...Option)`, owns the public write
  path without importing the reader. The root `Encoder` and `NewEncoder`
  facade use the same type and implementation. Options are `WithColors`,
  `WithECCLevel`, `WithModuleSize`, and `WithSymbols`. The
  `jabcode_non_iso_encode` tag adds `Profile`, `ProfileISO23634`,
  `ProfileHighColor`, `ProfileBSI`, and `WithProfile` for selecting ISO,
  ISO-derived high-colour, or BSI output.
- `Decode(image.Image)` - image back to bytes under every compiled decoder
  capability. Forced single-variant decoding remains internal for CLI oracle
  work and tests.
- `DecodeMessage(image.Image)` - the same single read as `Decode`, returning
  raw data, reader transmission, and structured ECI, FNC1, and ISO/IEC 15434
  controls. `Decode` remains the reader-transmission shorthand.
- `Stream`, built with `NewStream()` - bounded `Decode` for one ordered,
  coherent frame sequence from any transport: it carries search hypotheses
  across frames and can
  combine compatible 4- and 8-colour primary evidence without entering the
  exhaustive single-image ladder. It automatically consumes every decoder
  capability compiled into the build through the same integrated finder and
  physical-family sampling graph as single-image decode. `Reset` clears every
  retained search and content state before an unrelated sequence. It is safe
  for concurrent use: concurrent calls decode in parallel, frames are
  numbered as their calls begin, and results complete in any order.
  `SetDecodeRoute` selects `DecodeAuto` (the default), `DecodeGPU`, or
  `DecodeCPU` per stream and clears retained state when the route changes.
  `DecodeGPU` bypasses the automatic frame-size crossover, uses the resident
  device batches for search and correction, and surfaces an unavailable
  device route through `ErrGPUUnavailable`. Docked symbols requiring a host
  walk remain partial on this route.
  `LastReadOnGPU` says whether the GPU read the frame that completed last,
  until a per-frame report replaces it.

Everything else lives under `internal/`.

## Package layout

- **root (`jabcode`)** - public `Decode` (decode.go), `Stream` (stream.go), and
  an encoder facade for applications that need both directions.
- **`jabenc`** - public dependency-light write API and option validation. Its
  dependency graph does not reach the reader, detector, Vulki, or purego.
  `NewOpaquePlan` binds one ISO-family primary version, color count, ECC level,
  module size, exact arbitrary-byte capacity, and fixed geometry to a byte-mode
  encoder.
  `WithSymbols` docks secondaries in it, as the caller lays them out; every
  symbol opens byte runs of its own, so `SymbolCapacities` also says where the
  data is split.
- **`internal/encode`** - the whole write path: data analysis/encoding, module
  placement, masking, multi-symbol cascade, rendering.
- **`internal/core`** - the shared read-path types leaf: pixel `Bitmap`,
  floating-point geometry (`PointF`, `Perspective`), the decoded-symbol
  result types, status codes, per-pixel colour statistics. Imports none of
  the packages below.
- **`internal/detect`** - symbol location: channel balancing, binarization
  (with pitch-estimated descreen retries), finder/alignment detection,
  side-size estimation, perspective sampling,
  the region-of-interest proposer.
- **`internal/decode`** - sampled matrix to message bits: metadata and
  palette decode, module colour classification, demask/deinterleave/LDPC,
  mode decoding, for primary and secondary symbols. Mode decoding creates raw
  data and reader transmission together so raw output never reparses rendered
  escape syntax.
- **`internal/read`** - the coordinator joining the two: region and
  region retries, the detect-then-decode handoff (including the
  alignment-pattern fallback that needs the decoded side version), the
  docked-secondary walk. The coupling between detect and decode is
  orchestration, so it lives here rather than as an import between them.
- **`internal/diag`** - the passive diagnostic renderer behind
  `jabcode decode --diag`; renders the detailed observation trace returned by
  `internal/read` and never invokes a second decode pipeline.
- **`internal/overlay`** - the diagnostic marks, finder quads, the module
  grid and the primitives every other mark uses, drawn through one recipe on
  a host image or recorded as segments the device draws over its own frame.
- **`internal/ecc`** - LDPC construction/encode/decode (hard and soft),
  interleaving, and the fixed-seed PRNG they share.
- **`internal/ldpccatalog`** - the precomputed pivot transcripts the device
  parity-matrix reconstruction replays instead of running an elimination.
  Production embeds the checked-in artifacts, trading roughly 13 MB per
  compiled generator for removing a multi-second first-decode sweep. A
  test-only build regenerates them to prove equivalence.
- **`internal/wire`** - decoder wire variants and their additive capability
  bitmask, plus the separate single-format encoder choice propagated through
  palette, encoding and correction.
- **`internal/palette`** - module colour palette generation for all colour
  counts (4-256).
- **`internal/spec`** - symbol-layout constants and pure layout arithmetic
  (side sizes, metadata walk, mask values).
- **`internal/tables`** - the spec-derived constant tables (alignment
  positions, palette placement, colour-mode parameters, ...).
- **`internal/testutil`** - shared test-fixture access (central `testdata/`).
- **`cmd/jabcode`** - CLI wrapper over `Encoder`, `Decode`, and `diag`;
  `encode` reads payload bytes from stdin unless `--input` is set, `decode`
  writes payload bytes to stdout, and `decode --diag` writes the diagnostic
  report to stderr with optional annotated images under `--diag-out`.
  Both commands take one `--profile` vocabulary: `iso`, `hc`, `current-c`,
  `bsi`, `pre-v2-c`. Encode takes one profile a compiled encoder writes;
  untagged encoding is ISO only, and `jabcode_non_iso_encode` adds `hc`,
  `current-c` and `bsi`. Decode always tries every compiled capability, and
  its `--profile` list restricts the read to a subset of them, for oracle and
  debugging work. The input side stays apart: encode reads payload text from
  `--input` or stdin, decode reads one image path, and one flag name for a
  literal and a path would read alike while behaving differently. Independent
  verification of the ISO Annex F range reduction remains open.

## Bird's-eye view

There are exactly two flows. Read them top to bottom; the file names point at
where each step lives.

### Encode (bytes -> image)

```text
jabenc.New + Options           jabenc/encoder.go
root NewEncoder facade         encoder.go
        |
        v
  analyse + encode data        internal/encode/encode_data.go
        |                      (mode selection, bit stream)
        v
  LDPC error correction        internal/ecc/ldpc.go
        |
        v
  interleave + pad             internal/ecc/interleave.go, random.go
        |
        v
  place modules                internal/encode/matrix.go, nondefault.go
  (data, palettes, metadata)   internal/palette, internal/spec, internal/tables
        |
        v
  data masking                 internal/encode/mask.go
        |
        v
  render bitmap -> image       internal/encode/encode.go
```

For multi-symbol codes (a primary plus docked secondaries) the same steps run
per symbol, orchestrated by `internal/encode/encoder_multi.go`.

### Decode (image -> bytes)

`Decode` searches a resolution pyramid: the frame is converted once and
box-halved into levels down to a shorter-side floor (small frames stay
single-level and behave exactly as a pipeline without a pyramid). One
goroutine per level runs the level's upright read and then, on failure with
finder evidence, the level's region search. The coarsest level also publishes
its detection finding - the finder quad and module side size, in level
coordinates - and a seeded route resumes from that geometry on the finer levels
(`seeded.go`): scale the quad, sample and decode, with no finder search at fine
resolution. When
the coarse route decoded, the seeded route reports success only if its
re-decode agrees byte-for-byte - two scales reading the same bytes through
the LDPC syndrome gate is stronger evidence than either alone; when the
coarse route could only locate (small-module captures), the seeded decode
stands on its own. Results commit in a fixed priority order - the coarsest
upright, the seeded route, the finer uprights (coarsest first), then every
search (coarsest first), never first-done - so the outcome is deterministic
regardless of scheduling; the seeded route reads only the coarsest level's
deterministic finding, and slots that can no longer win are told to quit at
their next stage boundary. Those boundaries run through payload interpretation,
but never through the locate: a cancelled route still publishes the geometry it
found, because that is what the coarsest level feeds to the seeded route, and
withholding it would hand the read to a lower-priority route. Cancellation may
therefore drop payload work, never a finding. Uprights outrank the rest because
they are the
cheap bounded hypothesis, and the seeded route outranks the blind ladders,
which is what frees a locatable capture from waiting on the expensive
full-resolution upright ladder. A large capture rarely needs its full
resolution, so the common case returns in a coarse level's time; each
halving is also a mild low-pass, so coarse levels can read captures whose
full-resolution noise defeats detection.

Native builds contain CPU and Vulkan preprocessing backends. `GOOS=js` targets
use the same reader graph with a WebGPU session when a sufficiently large
frame has a browser GPU, and otherwise use the unchanged CPU fallback. Vulki
and purego are excluded by the built-in operating-system constraint. The split is
intentionally independent of `GOARCH`, so GopherJS targets also select the CPU
files without implying a GopherJS runtime compatibility claim. Regular Go
`js/wasm` is the tested browser execution path.
For a native frame of at least 1024 by 1024 pixels, automatic selection lazily
opens Vulkan once and uses it only when the selected adapter reports a
discrete-GPU device type, or on iOS an integrated one; smaller work,
unavailable Vulkan and CPU
implementations such as llvmpipe use the CPU path. One retained
GPU workspace is leased to a decode and cached for another same-sized call. A
`Stream` keeps its lease and recorded level batches between frames but parks
them: another automatic decode closes a parked stream session instead of
waiting for it, and the stream opens a new one on its next frame, as it does
when the frame size changes. It uploads the finest pyramid image once, derives
every half-resolution level on the device, and runs each upright level's
complete raw, average-RGB, descreen and print finder ladder against one
detector state. The finder row scan runs on the device against the resident
packed masks; routes without a device session keep the CPU scan.
The finder-window RGB reduction writes its three averages straight into the
next binarizer pass's parameter block, so the adaptive retry is one submission
and those thresholds do not make a download-upload round trip. Diagnostics may
still request the three values with their other evidence.

**No device stage is contracted bit for bit against its CPU counterpart.**
Kernels compute in native f32 while the CPU detector uses float64, so a device
tier may decide a threshold case differently, and it may diverge in arithmetic,
sampling or search order where that decodes more or decodes faster. What is
contracted is the outcome: a tier may not change whether a candidate survives,
and the acceptance gate is the capture census, not equality with the CPU
path.

A level's batch runs the chains and the fold on the device. The CPU twin reads
the level instead where there is no device, the kernels have not finished
compiling, or the batch declines. What drives the cost of the CPU twin is the
number of candidate hits the scan produces, because the twin pays for every
rejected one. Each finder family's chain is its own kernel module, and a family
compiled out of the decoder embeds no chain module. The chain kernels compile in
the background at workspace creation to keep the persistent pipeline cache warm;
nothing ever blocks on their compilation.
Scan records, counts and chain outcomes stay on the device. Their buffers are
sized for the canvas, and a region that overflows declines the batch. Resident
geometry, sampling, metadata and payload stages consume their inputs where they
already are. The descreen tier's lattice-pitch autocorrelation also folds on the
device, into the schedule its retries read there.

The pyramid first submits only the current physical family. The primary result
packer publishes a device-only success word when the existing correction path
produces `PayloadOK` and the symbol has no unresolved docked child. Later
current-family levels use that word to zero their histogram, balance,
binarization, row-chain and finder-retry dispatches. A current-only batch scans
only the current family's seek channel, and its final transfer omits the
historical primary and recursive-secondary sections that its graph could not
have populated. When no level's selected attempt reached `PayloadOK`, a
historical pass runs the compiled historical families alone, primary and
recursive-secondary graphs included, over every level whose current batch
weighed its whole retry graph, and downloads its results once more; its graphs
are never recorded on a read the current family corrects. That download is a
packed section a level, not the fixed batch: a device pass moves only the
filled slots, each cut to its header, palette and successfully corrected
payload, behind the family's decision. The section's size is fixed at record
time; when a level's candidates do not fit, the host downloads that level's
whole historical batch, still resident, and reads the family from it rather
than from a cut section. The pass runs beside
the level routes rather than ahead of them. Where the current family located
something, the levels go on to their CPU searches and a historical route reads
the pass's answers; where it located nothing, each level waits for its own
answer, which is then its only evidence. A level whose historical family the
pass did not judge, an unfinished tree or a failed pass, reads that family on
the CPU route from the host's own level image. A level whose current family
corrected without becoming a message is not located again; its historical
family, which no pass recorded, runs in its own resident batch on that level.
LDPC success stops the pass from being recorded but is not a message, so a
level that corrected nothing waits for the corrected levels' final verdicts
and goes on to its historical batch when none of them parsed; a level the pass
left empty likewise waits for the levels it returned attempts for. A device
error, or a batch that declines, restarts the level on the CPU route from the
host's image; nothing is read back from the device to feed it. No message
parser, integrity field or verification pass is added, and the corrected bits
still return in the fixed result batches.

**The transfer contract.** The device decode route owes one host-to-device
upload and one compact device-to-host download per image, with no exemption for
a fallback route, a diagnostic route or initialization. One case may add more:
a read whose whole current pyramid corrected nothing may add the historical
pass's compact download, plus the whole historical batch of a level whose
packed section overflowed. **Every other transfer is a violation of the
contract, not permitted behaviour.** What can still cross is the balanced
image and the packed binary masks, when the host walks a docked secondary. The
masks expand into byte masks only then. Both exist because a host stage still
consumes them, and both disappear when that stage moves onto the device. Treat
them as the remaining work, not as design.
`--diag` on a device level runs the same batched route, with both finder
families in one batch. Behind `--diag` only, it brings back images
that come down to be written, and only those the run writes: each weighed
pass's input and its masks, copied aside on the device inside the batch's
submission, the masks composed there into the threshold picture, and the
finder and grid overlays the device draws over its own frame from segments
the host sends. Each comes down as the picture the sink writes, prepared on
the device: opaque where the frame's fourth byte is not alpha, and reduced
to the sink's size cap as the host reduces its own pictures. The device
digests each one first, and a picture whose digest the read already holds
does not come down again. A text-only `--diag` brings back none of them.
What the
report walks comes down whatever images it writes, as compact records copied
aside in the same submission: each sampled module grid with its sampler
control and alignment search, the finder counters, scans and candidates, the
rejection funnel, and the historical queue's record of each docked secondary
it started, with the metadata it held for it. The grids the queue sampled for
a secondary come down only when the run writes the images read from them.
For directional rejection samples, the device groups raw windows by rejection
type and spatial cell in a bounded table. Each slot chooses a representative
by its scan line and run boundary. Only compact winners are downloaded, and
the report prints them in slot order independently of GPU scheduling.
Routes run concurrently: each leases a route context sized for its
canvas from the workspace pool, owning the parameter buffer, binding sets,
resident binarizer and finder-pass preparer it mutates, while the device, the
read-only retained levels and the compiled kernels are shared. One route's CPU
scan therefore overlaps other routes' device kernels, and a level larger than
the cached contexts gets a context of its own size instead of falling back to
CPU. Contexts are created on demand and reused
under a fixed device-memory budget derived from the adapter's reported size:
admission against the budget is deterministic per request, and host-side
packed-mask scratch has its own byte budget scaled to the frame rather than to
the machine. An admitted request over either budget retires idle contexts
smallest-first and builds the size it needs, or waits for a lease; without
that recycling a read's full-resolution levels silently take the CPU path
while the adapter idles, because the coarse levels claim the budget first with
small canvases. A request with every context leased takes
its CPU route immediately rather than stalling the route ladder, and only
externally exhausted device memory retires every idle and latches the pool as
backpressure. A route that
encounters a genuine GPU error still falls back to the unchanged CPU route.
The CPU-side pyramid levels are lazy behind the device ladder: a consumer
that needs level pixels (ROI proposal, the region reads, the seeded route, CPU
fallbacks) halves the next finer one, byte-identical to the retained level, so
a decode whose routes stay on the device never builds the CPU half-scale chain.

Payload classification produces the resident deinterleaved hard codeword and
hard LDPC corrects all independent sub-blocks in parallel. A one-invocation
verdict stage emits zero-work indirect dispatches when every syndrome passes.
For observations whose metadata is not itself enough to admit correction, the
metadata stage checks the coherence of the palette it read. One resident
workgroup then classifies the format-fixed finder and alignment modules and
gates every payload stage; rejection travels back as failed block verdicts in
the existing compact result, with the evidence the host admits the symbol by.
Only a hard failure launches the soft path: palette entries are reduced in
parallel into per-bit max-log margins, the reverse Tanner adjacency is built
and sorted from the parity rows already on the device, and fixed-point min-sum
retries the failed sub-blocks. Both stages compact into the same message buffer,
so the only payload readback is the corrected message plus its per-block
verdicts. An unsupported device shape declines the batch to the CPU route; a
post-retry syndrome failure is an answered failure the CPU does not repeat.

`Decode` propagates its compiled capability bitmask through every route.
Within a route, every prepared image pass and row traversal happens once for
all compiled physical finder signatures. The located finding records which
physical family owns its quad, and seeded decoding preserves that family
instead of replaying detection. Geometry and finder-grid sampling happen once
per located family. ISO and ISO high-colour collapse to one current-family
observation; current-C remains a separate wire interpretation. Structurally
matching branches share neutral module classifications and soft reliabilities,
but each still applies its own mask, interleave, LDPC and message
interpretation.
Alignment-pattern sampling is cached by input version, side size and default
mode, so equal geometry is sampled once while different interpreted
geometry gets its own authoritative trace. The first successful interpretation
in fixed mask priority wins. Internal oracle helpers supply a one-bit mask and
therefore do not construct sharing caches. Diagnostics attach their trace to
that same single decode and never replay it under another variant.

After primary correction, every format enters one breadth-first docked-symbol
walk in `internal/read/docked.go`. The primary's established wire variant is
inherited by each secondary along with the host-decoded metadata seed. That
variant selects only the irreducible alignment-pattern recognizer, palette,
data-map and payload decoder; the secondary payload decoder recovers any
further docking metadata. Current-family and pre-v2.0 symbols share one
geometry implementation. Untagged builds compile a direct current-family
helper; the BSI-family alignment recognizer is present only when BSI or legacy
support needs it. BSI uses a staged branch inside the same walk: find the two
near alignment patterns, sample and decode the cross-edge metadata, then
locate the far pair and sample the complete secondary. It does not restart
whole-image detection.

Within one level there is one read, not a ladder of them. The finder scan
turns its own scan lines rather than the frame, so an upright read already
covers every orientation the level can present; **no route resamples pixels to
try an angle**. On failure the only remaining whole-frame move is the
per-region retry below.

```text
Decode(img)                    internal/read/read.go, pyramid.go
        |
        v
  resolution pyramid           box-halved levels, one goroutine per level;
  (small frames: one level)    commit order: coarsest upright, seeded route,
        |                      finer uprights, searches
        v  per level:
  upright read                 one full read in one coherent image frame
        |         \            (the coarsest level publishes its finder quad;
        | fail     \           the seeded route re-decodes from it on finer
        |           \          levels and commits on cross-scale agreement -
        |            \         seeded.go)
        |             \ success -> bytes (once higher-priority slots failed)
        v
  finder-evidence bailout      blank/uniform levels stop here
        |
        v
  region-of-interest retry     one upright read per proposed region
```

Inside one `DecodeImage` pass (detection in `internal/detect`, matrix decoding
in `internal/decode`, the handoff in `internal/read`):

```text
  binarize + classify colours  core/bitmap.go, detect/binarizer.go
  (scale-adaptive per-channel  (plus descreen.go / pitch.go retries seeded by
  block-mean thresholds)       an autocorrelation pitch estimate)
        |
        v
  locate finder patterns       detect/detector.go, finderpattern.go,
  (+ recover a missing one)    findprimary.go, detector_recovery.go
        |
        v
  geometric quad consensus     detect/finderquad.go
  (retry when per-type         (exhaustive type-correct 4-tuple search scored
  selection is incoherent)     by convexity, edge agreement, module size)
        |
        v
  locate alignment patterns    detect/detector_ap.go
        |
        v
  perspective + sample grid    core/transform.go, detect/sample.go
        |
        v
  read metadata + palettes     decode/decsym.go, paldecode.go,
  (Part I falls back to        internal/ecc/ldpc_soft.go (finder-core colour
  finder-core references)      references recover Part I under a colour cast)
        |
        v
  demask + deinterleave + LDPC decode/decoder.go, internal/ecc
        |
        v
  decode modes -> message      decode/decoder.go, internal/encode/encode_data.go
        |
        v
  traverse docked symbols      read/docked.go, detect/detector_secondary.go,
  in breadth-first order       decode/decoder_secondary.go or tagged variant
```

As the last resort the read repeats per region of interest (`detect/roi.go`,
joint chroma-variance x gradient-energy tile score). A crop carries no more
resolution than the level it came from - cropping cannot restore pixels a
downscale removed. What it changes is context: binarization thresholds are
computed over the region, and the finder scan sees the symbol without the rest
of the frame's clutter competing for its candidate budget.

## Code map

### Public surface (root package)

- **`encoder.go`** - the `Encoder` type, functional `Option`s, input validation.
- **`profile_non_iso_encode.go`** - the build-tagged public encoder profile
  values and their internal format mapping.
- **`decode.go`** - the package-level `Decode` entry point.
- **`doc.go`** - package documentation.

### `internal/encode`

- **`encode_data.go`** - character analysis and the trellis that chooses the
  cheapest sequence of encoding modes, then emits the raw bit stream.
- **`encode.go`** - the single-symbol pipeline and bitmap -> image rendering,
  including `Render` (matrix + palette ground truth for tests/harness).
- **`bsi_enabled.go`, `bsi_multi.go`, `bsi_disabled.go`** - tagged exact BSI
  primary and docked-secondary encoder, multi-symbol data distribution and its
  untagged seam.
- **`matrix.go`** - module placement: finder/alignment patterns, the
  metadata/palette walk, and the data region.
- **`mask.go`** - the eight data-mask patterns and penalty scoring.
- **`nondefault.go`** - error-correction weight selection and metadata
  building/placement for non-default symbol parameters.
- **`encoder_multi.go`** - multi-symbol cascade: docking geometry, per-symbol
  metadata, data distribution, combined rendering.

### `internal/core`

- **`bitmap.go`** - the raw RGB pixel buffer the read path works on.
- **`transform.go`** - `PointF` and the perspective transform between image
  and module space.
- **`symbol.go`** - `Metadata`, `DecodedSymbol` and the shared status codes.
- **`colorstats.go`** - per-pixel colour statistics shared by binarization
  and palette classification.

### `internal/detect`

- **`binarizer.go`** - white/black-point balancing and per-channel colour
  binarization against a scale-adaptive grid of interpolated block means.
- **`descreen.go`, `pitch.go`** - linear-light low-pass retries sized by a
  per-image autocorrelation estimate of the screen/subpixel lattice pitch.
- **`detector.go`** - the run-length state machines recognising finder-pattern
  cross-sections in a scanline.
- **`finderpattern.go`** - finder-pattern geometry, cross-checks, typing.
- **`findprimary.go`** - assembling four typed finder patterns into a primary
  symbol; interpolating a single missing one.
- **`detector_recovery.go`** - local search for a missing finder pattern.
- **`finderquad.go`** - geometric finder-quad consensus retry.
- **`detector_ap.go`** - alignment-pattern detection and resampling.
- **`detector_secondary.go`** - shared geometry and sampling of docked
  secondary symbols.
- **`pattern_color.go`** - alignment patterns found in the balanced colours near
  their place on a known grid, for pitches where the channel masks lose a
  pattern's one-module core: a current-family secondary's corners, and the
  patterns inside a symbol whose correction failed.
- **`bsi_family_primary.go`, `bsi_family_disabled.go`** - the build-tagged
  BSI/pre-v2.0 primary-finder classifier inside the shared row traversal and
  its compiled-out seam.
- **`pre_v2_c_secondary.go`** - the shared BSI-family alignment-pattern
  recognizer, with the pre-v2.0 tagged entry into the shared docked geometry.
- **`bsi_secondary.go`** - staged BSI secondary geometry: near patterns,
  cross-edge metadata sample, far patterns and complete-symbol sampling.
- **`scale.go`** - the box-halving and bounded-downscale primitives the
  resolution pyramid and the enlarged detection scale share.
- **`roi.go`** - region-of-interest proposals: the tile scoring behind
  `Decode`'s last-resort per-region retry.
- **`sample.go`** - sampling module colours on the established grid.
- **`detectprimary.go`** - `PrimaryDetector` with its observation-only stats
  and the binarization-retry ladder (`LocateFinders`).
- **`sidesize.go`** - side-size estimation from finder-pair distances.

### `internal/decode`

- **`decsym.go`** - symbol metadata decode (Part I/II) and the data-map of
  reserved modules; Part I retries classification against finder-core colour
  references when absolute thresholds fail under a colour cast.
- **`closest_header.go`** - the closest legal Part II message as one decision
  over all its modules, for a part whose own code gave up;
  `metadata_finish.wgsl` takes the same one on the device.
- **`paldecode.go`** - embedded-palette reading, palette-referenced module
  classification, and the finder-core reference synthesis.
- **`decoder.go`** - sampled modules to bits: demask -> deinterleave -> LDPC ->
  mode decode -> message.
- **`decoder_secondary.go`** - secondary-symbol palette reading and decode.
- **`pre_v2_c_primary.go`** - pre-v2.0 C-reference metadata, palette, data-map
  and primary/secondary payload decoding, compiled only with
  `jabcode_legacy`.
- **`bsi_primary.go`** - exact BSI TR-03137 primary metadata, palette,
  data-map and payload decoding, compiled only with `jabcode_bsi`.
- **`bsi_secondary.go`** - exact BSI secondary metadata, oriented palette,
  data-map and payload decoding, compiled only with `jabcode_bsi`.
- **`module_evidence.go`** - a fixed-size cache for neutral payload-module
  classifications and soft reliability evidence shared by compatible
  current-family wire interpretations. Variant-specific correction consumes
  copies and never mutates the retained neutral evidence.

### `internal/read`

- **`read.go`** - `Decode` and `DecodeImage`: the region and
  region-of-interest retries, the detect-then-decode primary handoff with the
  alignment-pattern fallback.
- **`docked.go`, `docked_variant_*.go`** - the one breadth-first
  docked-secondary graph walk, message assembly and build-tagged selection of
  current, BSI or pre-v2.0 secondary rules. The untagged selector is a direct
  current-family call.
- **`pre_v2_c_enabled.go`** - build-tagged read-only pre-v2.0 C-reference
  sampled-matrix interpretation.
- **`bsi_enabled.go`, `bsi_disabled.go`** - build-tag seam for the exact BSI
  sampled primary interpretation. Primary and recursively docked payloads use
  the common graph; BSI-only geometry and wire work remains behind the tag.
- **`historical_enabled.go`, `historical_disabled.go`** - geometry and
  sampling from the integrated detector's BSI/pre-v2.0 finder result. It runs
  once and branches to the enabled sampled-matrix interpretations.
- **`current_family_variants_*.go`** - build-tagged selection of the minimum
  irreducible current-family observations. ISO high-colour represents the ISO
  base when enabled; current-C remains a separate wire correction.
- **`alignment_observation.go`** - exact-geometry reuse of alignment-pattern
  sampling, including cached failures and one trace per actual sample.
- **`diagnostic.go`, `trace.go`** - the observation-only trace seam used by
  `DecodeWithTrace`; the normal and diagnostic entry points share the same
  route selection, sampling, metadata, palette and correction execution.
- **`pyramid.go`** - the resolution pyramid: level construction (one base
  conversion, box-halved levels above a shorter-side floor) and the
  concurrent per-level search with ordered commit (coarsest upright, seeded
  route, finer uprights, searches) and stage-boundary cancellation.
- **`seeded.go`** - the seeded route: re-enter the decode at the coarsest
  level's published finder quad and physical family on a finer level (scale,
  sample, decode - no fine finder search), committing on cross-scale
  byte agreement or, for a locate-only finding, on its own decode.
- **`stream.go`** - `Stream`: deterministic frame-sequence decoding under one
  replay, one upright scan, one carried finer-scale attempt and one host
  correction chain per frame, retried once along the alignment patterns where
  no device batch made that retry on the same quad. If these scans miss and
  have spent no correction, one search around a remembered current-family
  quad can recover a primary obscured by unrelated finder candidates. Its
  docked symbols use the full canvas. Each docked symbol has one alignment
  retry.
  Recent winning quads and unused hypotheses are
  bounded search state; a miss never falls through to the exhaustive
  single-image ladder. One capability mask determines the finder signatures in
  the shared traversal; each physical family is sampled once per quad it
  publishes, and a deterministic cursor schedules only irreducible wire
  corrections across frames. A quad the image rows located is sampled before
  the other scan directions are walked, and they run only when no
  interpretation admits that sample; a single-image read walks them first.
  A stream's finder search runs the raw binarization alone, on the host and
  in its current-family device replays, whose verdict is weighed against that
  pass: no averaged, descreen or print retry, which serve hard single
  captures. Its historical-family replays still run every pass. The internal
  forced-variant constructor uses the same graph.
  `Reset` clears route scheduling, geometry, pending hypotheses, work counters,
  and content evidence; internal oracle streams retain only their forced
  capability. Where a corrected primary's secondaries do not all read at its
  scale, the same frame reads the missing ones on the finer levels under the
  standing primary, at no further correction, and remembers the last level it
  needed. A symbol that corrected is never read again on another scale, nor one
  a device batch's walk already tried on the same canvas. What a batch's
  attempts read of one docked code is joined; attempts that contradict each
  other in any symbol, or lie apart on the canvas, are a miss. An incomplete
  code is an error, a `PartialError` with each corrected symbol's position and
  payload bits. Their meaning is left to the caller, since a code does not say
  how its message was split. On a device, each level a frame scans replays at
  most one batch per finder family, recorded once per session geometry. That one
  batch tries its quad alternatives, its alignment retry and their corrections,
  so a device stream can read a frame the host's single correction misses; a
  batch that reads nothing leaves the host its correction. The current
  family's batch is recorded in parts: a frame submits its raw finder pass
  and first geometry, then the later geometries only where the batch status
  shows the device would run them, one more submission and download, so at
  most two, besides a cache preparation submitted before a part is recorded
  on a fresh context or after a failure on it. The next frame submits the
  later geometries with its head until a frame's result shows they sampled
  nothing. The
  rule that host and device reach the same outcome binds the single-image
  decode, not the stream. After the first
  frame that replays, a goroutine records the session's other level batches,
  so a frame that loses its lock pays only for their device work; it ends
  when the session closes. Concurrent frames share the retained search state
  and the evidence group under one lock, held only to read or write them,
  with a pooled correction inside it; each frame keeps its own work counters
  and canvases. The device session serves one device step at a time, the
  batched read of one level, and stays free during a frame's host work; a
  frame that finds it held scans on the host instead of waiting, which
  costs some reads the device would make but uses idle cores. A reset during
  frames in flight discards their later writes. Called one frame at a time,
  the stream is deterministic as described; concurrent frames depend on
  timing for which state each reads and which holds the device.
- **`evidencegroup.go`** - the separate fixed-anchor content state for 4- and
  8-colour primary symbols: retained immutable observations, reject-only layout and
  wire-variant and spatial compatibility, bounded signed evidence,
  mixed-content rejection, material-change correction scheduling and confirmed
  canonical signatures. Search geometry and content evidence have separate
  lifetimes. Non-ISO variants never enter the ISO evidence accumulator.

The integrated Stream route on the host is:

```text
ordered frame
  -> prepared canvas
  -> one finder-row traversal using compiled signatures
       -> current signature -> one sample -> ISO/high-colour/current-C rules
       -> BSI signature     -> one sample -> BSI/pre-v2.0 rules
  -> deterministic route cursor
  -> at most one payload correction
       -> on failure, one alignment-pattern sample and correction
  -> payload or bounded miss
```

Disabled signatures and their interpretation branches compile out. A transport
only has to supply coherent frames in order; it is not part of the reader.
The image object is also the transport adapter's allocation boundary: validate
untrusted width, height, stride, and byte-count arithmetic and enforce a
dimension cap before constructing it. The in-repository regular-Go
wasm execution gate proves a clean fixed opaque-byte symbol, locked replay,
and a no-symbol frame. Emission is per frame: DecodeMessage returns the
on-screen payload for every frame that decodes and an error otherwise; a
transition frame showing two codes at once never decodes; cross-frame
deduplication, loop-occurrence identity, and whole-message reassembly stay
above this decoder, which takes frame order from the caller's supply order.
Long-loop retained-state boundedness and real changing-code footage validation
remain open Stream work rather than a claim of this platform proof.

### `internal/diag`

- **`diag.go`** - `Diagnose`: runs `read.DecodeWithTraceImages` once, telling
  it which image stages are written, and reports its final payload or error.
- **`diagtrace.go`** - renders the returned route, detector, sampling,
  palette, correction, alignment and secondary observations without rerunning
  any of them.
- **`diagimg.go`** - the per-stage annotated image sink behind `Diagnose`'s
  image-directory mode. It writes a batched device attempt's overlays as the
  device drew them and draws the others through `internal/overlay`. A
  batched attempt reports its passes without the per-pass finder counters a
  host detector records. It shows the untouched input and pyramid levels,
  separate region feature maps, detector retry
  inputs, finder and secondary geometry, warped grids, alignment patterns,
  print-aware channel sample positions, metadata and palette walks, payload
  layout, sampled/classified comparisons and palette swatches. Reserved
  modules that production decode does not classify are classified only while
  rendering their diagnostic image. Multiple real alignment samples receive
  distinct numbered overlays, and reused neutral classification is labeled in
  the trace. Docked traces name the established wire variant, and tagged
  pre-v2.0 secondaries retain their authoritative payload classification from
  the same decode. The sink remains observation only. It encodes pictures
  concurrently, at most one per processor, and a picture equal to an earlier
  one pixel for pixel only once. The files are the bytes a serial run writes.

### `internal/overlay`

- **`overlay.go`** - the finder and grid recipes and their primitives over a
  `Canvas`, which is either a host image or a segment list the device paints
  with `diag_overlay_mark.wgsl` and `diag_overlay_resolve.wgsl`.

### `internal/ecc`

- **`ldpc.go`** - LDPC code construction (Gallager + Gauss-Jordan), encoding,
  hard-decision decoding and read-only syndrome measurement.
  **`ldpc_soft.go`** - min-sum decoding, the update of `ldpc_soft.wgsl`, for
  the single-frame fallback on the device's integer evidence scale, and for
  accumulated signed evidence in any unit.
  **`bitmatrix.go`** - dense GF(2) matrix.
- **`interleave.go`**, **`random.go`** - fixed-seed PRNG-driven (de)interleaving.

### Commands and fixtures

- **`cmd/jabcode`** - CLI with `encode` and `decode` subcommands; diagnostics
  are part of `decode --diag`.
- **`testdata/`** - golden vectors (bit streams, matrices, palettes) checked
  against the C reference, clean C-encoded fixtures, and the detection
  snapshot golden; consumed via `internal/testutil`.

## Invariants and cross-cutting concerns

These hold across the whole module; breaking one is an architectural change, not
a local one.

- **ISO encoding, additive decoding.** A default `Encoder` writes the
  ISO target. An untagged `Decode` accepts only ISO; build tags
  add high-colour, BSI and legacy decoder bits. A read that fails after
  sampling a current-family primary whose colour mode only a left-out variant
  defines, and which that variant interprets with clean metadata, says so in
  its error and names the tag; it never replaces a read. The fixed attempt
  order is ISO,
  high-colour when ISO rejected a reserved colour mode, current C, BSI, then
  pre-v2.0 C. Successful ISO reads never pay a fallback correction chain. The
  verified C-reference baseline is commit `3b56eef7` (2026-04-17). Ported
  functions name their C counterpart in a `// Ports ...` comment.
- **Naming: primary/secondary.** The reference C library calls the two symbol
  roles "master"/"slave"; this port uses **primary**/**secondary** throughout
  (types, functions, files). Comments bridge to the old C names where helpful.
- **Determinism via fixed PRNG seeds.** Interleaving and LDPC matrix
  construction use the standard's fixed seeds (data-stream LDPC, metadata
  LDPC, and interleaving each have their own). The PRNG lives in
  `internal/ecc/random.go`. These seeds are part of the wire format - do not
  change them. The selected profile chooses either the C/BSI generator or the
  ISO Annex F generator; both are deterministic and have separate LDPC cache
  keys.
- **Determinism under concurrency.** Same input, same output, regardless of
  goroutine scheduling: banded pixel loops write disjoint rows,
  concurrent route slots are fixed, and the resolution pyramid commits by
  fixed route priority,
  never first-done. Within one level's search the region retries also run
  concurrently and commit in proposal order through the same fixed-slot
  discipline, so the winning route and the published finding match a
  sequential pass exactly. Every route
  is a pure function of the input - the seeded route reads only the coarsest
  level's deterministic finding, published exactly once. Cancellation hooks
  only bound wasted work - they must never change the committed result.
  One scoping caveat: which backend a route uses is pinned only as far as the
  device cooperates. When the adapter reports its memory size, admission is
  deterministic: a route is refused the GPU only when its worst-case context
  exceeds the fixed pool budget, a pure function of the frame and the device,
  and admitted routes wait rather than fall back. What remains unpinned is
  external: the process-wide workspace is leased to one decode at a time
  (concurrent `Decode` calls race for it), adapters that do not report
  memory keep probe-and-latch admission, and other processes exhausting
  device memory mid-decode still push a route to CPU. A borderline capture
  can therefore in principle resolve differently between runs when
  the device is shared or unsized, even for a single serial `Decode`. Hosts
  without a qualifying GPU are unaffected.
- **Colour-mode scope.** ISO accepts only the normative 4- and 8-colour modes
  and rejects reserved `Nc` values. The tagged high-colour profile is the
  ISO-derived 16- through 256-colour extension. Legacy accepts current-C 4- and
  8-colour symbols only and pre-v2.0 C symbols up to 256 colours; BSI has its
  own specified 4- through 256-colour layouts. Validation happens before
  profile-specific tables are indexed, so malformed input returns an error
  rather than panicking.
- **Never panic on any input.** `Decode` must return an error, not panic, on
  arbitrary images and on hostile/degenerate geometry. The port fixes unsafe
  C patterns rather than mirroring them; a fuzz-style robustness test guards
  this. The guarantee is fail-safe, not resource-bounded: decoding allocates
  working buffers proportional to the input's pixel count (the bitmap and the
  descreen copies), so callers decoding untrusted images should bound
  the image dimensions first.
- **Coordinate and image conventions.** Module coordinates are `image.Point`;
  pixel work uses `image.Image`/`color`; detection geometry uses an internal
  float point type. The encoder returns a paletted image.

### Wire profiles and ISO differences

*4-colour palette order.* The standard (Tables 4/21) orders the four colours
black, cyan, magenta, yellow; the legacy C family uses black, magenta, yellow,
cyan; BSI TR-03137 uses blue, green, magenta, yellow. ISO uses the standard's
order together with its finder, alignment and embedded-palette indices.
Correction and interleaving also differ, so the additive reader verifies each
enabled wire interpretation instead of inferring it from palette order alone.

*More than 8 colours.* The normative standard keeps colour modes beyond 8 as
reserved mode values; ISO/IEC 23634 Annex G (informative) specifies the
16-256-colour palettes and their embedding. Pre-v2.0 C handled these modes; the
current C reference (v2.0 on) cannot, as `WIRE_FORMAT.md` details:
its palette-placement table is sized for eight colours and indexes out of
bounds beyond that (undefined behaviour); its normalized-RGB module classifier
collapses colours that share a hue but differ in brightness, exactly the
intermediate levels a larger palette introduces; and it embeds the palette in
four copies, where Annex G's budget allows only two ("128 modules reserved for
two colour palettes" - informative, and it is BSI TR-03137 Part 2 3.3.8 that
says normatively that two shall be placed). Finder detection, by contrast, is
mode-independent: the finder cores carry the same physical colours in every
mode.

The tagged high-colour profile adds working 16-, 32-, 64-, 128- and
256-colour modes as a deliberate, non-standard ISO-derived extension following
Annex G. ISO rejects those reserved modes. Four structural changes are gated on
the colour count so its 4- and 8-colour paths stay identical to ISO:

- **Two palette copies, not four** (`spec.PaletteCopies`). Four copies of the
  up-to-64 embedded colours (64x4 = 256 placement modules) overflow the primary
  symbol's fixed metadata region - its module walk defines distinct positions only
  to roughly 172 before repeating - whereas two copies (up to 64x2 = 128) fit, as
  Annex G intends ("128 modules reserved for two colour palettes").
- **Every embedded colour in the metadata region, none in the finder**
  (`spec.PaletteFinderColors` returns 0 above 8 colours). The 4/8-colour
  layout carries palette colours 0 and 1 in the
  finder/alignment cores, but those cores are not palette colours 0 and 1 in the
  higher modes, so reading them there corrupts two entries - and, once 128/256
  interpolate from them, several more. Annex G is explicit: "all available colours
  should be included in the embedded colour palettes."
- **Absolute-RGB classification** against the embedded palette, preserving the
  brightness the reference's normalized-RGB match discards (it collapses colours
  that share a hue but differ in brightness - exactly the intermediate levels a
  larger palette introduces).
- **Part I colour-mode marker at each mode's own black/cyan/yellow index**
  (`tables.NcMetadataColorIndex`); the reference's fixed 0/3/6 render as unrelated
  colours in the larger grids, so Part I could not be read back before the palette.

With every embedded colour captured exactly and the interpolation
(`interpolatePalette`, for 128/256) reconstructing the rest from correct anchors,
all counts round-trip across a payload sweep on pixel-exact synthetic input.
Physical robustness shrinks with the palette, at frontal well-lit capture and
maximum ECC: a phone camera photographing a display reads 16 colours reliably
and 32 marginally, the same camera on a laser print reads up to 32, a flatbed
scan reads up to 128, and 256 decodes only pixel-exact digital images. The
limiting mechanism is classification density, not geometry: even on a
geometrically correct grid the data-module error rate crosses what the strongest
LDPC setting corrects, because the higher palettes pack the RGB cube to about
one quantisation step between neighbours and capture noise and illumination
casts then collapse adjacent colours. Treat 64c+ as a lossless synthetic
container or at most scanner-grade codes, not camera-scannable ones. Finder
detection needs no change - the finder
cores carry the same physical colours in every mode. The palette-placement order
is the identity beyond the eight reference-shuffled slots, shared by encoder and
decoder. These codes are not interoperable - no other decoder reads them (the
reference is broken for the reasons above) - so the CLI warns on stderr and
`WithColors` documents it. A docked secondary embeds its palette the way
ISO/IEC 23634:2022 Figure G.2 and BSI TR-03137 Part 2 3.4.4 lay it out: four
regions of 32 modules, each colour placed twice in diagonally opposite regions,
the palette's first half in one diagonal pair and its second half in the other.
That carries the 64 representatives every mode reduces to, so the current family
and BSI both reach 256 colours in a cascade.

*Message controls, ECI and FNC1.* The current-C and pre-v2.0 C variants retain
the reference decoder's partial-message behavior when their unimplemented
ECI/FNC1 sentinel modes are reached. The ISO variant instead follows Tables 14
to 19, including the lowercase numeric shift, URL shortcuts and all three ECI
assignment widths. Its
transmitted data always uses the required Annex H `]jN` identifier, escapes ECI
assignments and literal backslashes, and emits in-mode FNC1 as the ASCII GS
separator. The public encoder accepts validated structured ECI and FNC1
controls by application-data offset; FNC1 separators become GS bytes in
decoded data. Because this variant models an ECI-capable reader, every successful
transmission begins with `]j1`, `]j4` or `]j5`, even when the message contains
no explicit ECI assignment. Malformed, reserved and
unterminated controls reject the route. The ISO/IEC 15434 switch contributes
its `[)>` plus RS message header and stays active until the JAB EOT control.
That control normally contributes the EOT message trailer; formats `02` and
`08` suppress it because ISO/IEC 15434 makes each an exclusive whole-message
format without RS or EOT trailers. This state is separate from and mutually
exclusive with FNC1. It validates macro framing and the decimal format
indicator, not application data inside the format envelope. Structured
controls use byte-mode segments around the control boundaries, while ordinary
data retains the optimized encoder.

*Default byte charset.* ISO/IEC 23634 (5.3.1) interprets byte-mode data as
UTF-8 (ISO/IEC 10646); the pre-ISO BSI TR-03137 specified ISO/IEC 8859-15
(ECI 000017). The byte-mode wire encoding is identical raw 8-bit values either
way, and the decoder emits those bytes unchanged and leaves the charset to the
caller (as the C reference does), so this is a documented-semantics delta, not
a byte-stream one.

*Pseudo-random generator.* Interleaving and LDPC matrix construction are
driven by a seeded PRNG. ISO/IEC 23634 Annex F specifies the ISO/IEC 9899
(ANSI C) `rand` (`next = next*1103515245 + 12345`, RAND_MAX 32767); the
current-C, pre-v2.0 C, and BSI variants use the reference library's 64-bit LCG
(`s = 6364136223846793005*s + 1`) with MT-style output tempering, matching
BSI TR-03137 Annex E. The ISO variant uses the Annex F generator for
interleaving and message and metadata LDPC. Annex F asks for an index in the
current range but does not state the reduction operation; this implementation
uses `floor(rand()/32768*range)`, preserving the reference algorithm's scaling
shape. The generator, range mapping and seeds live in `internal/ecc/random.go`.

### Known divergences from the C reference

Beyond the robustness extensions below, the port differs from the C library
in two deliberate ways:

- **Errors instead of undefined behaviour.** Where C indexes fixed tables
  with unvalidated input (unsupported colour counts, out-of-range ECC levels
  or docked positions), the port validates first and returns an error - the
  never-panic invariant above. The current-C and pre-v2.0 C variants retain the
  reader's ECI/FNC1 partial-message behavior without indexing outside the
  character-size table; the ISO variant interprets those controls as described
  above. The wire format is unaffected. One encoder read changes one module:
  after choosing a non-default mask, C's `placeMasterMetadataPartII` reads
  one bit past the primary metadata, from uninitialized heap memory, into the
  data module after Part II at 4 colours or the last Part II padding bit at 8.
  The port leaves that module as the masked data or zero padding, so the
  reference writer's output can differ from the port's in that one module and
  the reference reader corrects it.
- **Primary-retry re-binarization stays primary-scoped.** When the primary
  symbol needs the second, finder-seeded binarization pass, C overwrites the
  shared channel bitmaps, so its secondary (slave) detection runs on the
  re-binarized channels; the port keeps the swap local and detects
  secondaries on the first-pass channels. Observable only for a multi-symbol
  code whose primary needed the retry.

Two C decode quirks are reproduced deliberately, because they change what the
reference decoder reads rather than what the encoder writes, and a reader that
"fixed" them would disagree with every existing C-produced symbol:

- **Reconstructed secondary alignment pattern `t4`.** Its module-size estimate
  averages `t1` twice and omits `t2`; the position math uses the correct
  parallelogram form, so only the size expression is affected.
- **Secondary palette threshold setup** offsets the palette copy by `i*3`
  rather than `colorNumber*3*i`, which the primary path gets right.

Both are flagged with a "kept identical" comment at their code sites. Everything
else in the current-C variant matches C behaviour. ISO is the default encoder
format and the always-present first decoder capability.

### Robustness extensions beyond the C reference

The decode path deliberately exceeds the C reader's robustness while keeping
its behaviour on clean input byte-identical (the extensions run only on
failure, or reduce to the C behaviour on clean pixels):

- **Scale-adaptive per-channel binarization** - block-mean threshold grid
  derived from image size, replacing the C's coarse fixed-scale average.
- **Descreen retries** - lattice-pitch-estimated low-pass passes for screen
  subpixel/moire damage.
- **Orientation-free finder scanning** - the C reader's finder detection
  collapses beyond roughly 20 degrees of in-plane rotation because it walks
  image rows. This reader turns its scan lines instead of the frame, so one
  upright read covers every orientation and no pixels are resampled to search
  an angle.
- **Geometric finder-quad consensus** - a retry selecting the four finder
  candidates that form a symbol quad when per-type selection is
  incoherent. The device batch runs the full-quad search with the host's
  scorer and tie order (`shaders/finder_consensus.wgsl`) over a copy of its
  resident candidate pool taken when the decision took its quad, the
  candidates the host's pick keeps; in a stream's replay also right after the
  row walk, where a winner stops the turned directions and leaves the family
  unweighed. A repaired quad with an agreed corrected primary keeps its
  readable docked symbols and resumes missing secondaries at finer scales.
  Without a usable read, the host can run its turned scans. The triple
  completion is host-only.
- **Part I metadata recovery via finder-core references** - when absolute
  colour thresholds fail under a display cast, the Nc modules are re-classified
  against references synthesized from the symbol's own finder cores (offset
  from the black cores, per-channel gains from the cyan/yellow cores).
- **Part II as one decision** - the C reader classifies each metadata module
  alone and repairs the bits. Where that fails, every legal Part II message is
  compared as the colours it would print, and the closest one is taken. It
  counts as certain only when the runner-up lies at least twice as far;
  otherwise the symbol goes through the admission of one with failed checks.
- **Region-of-interest retry** - as the last resort the read repeats per
  proposed region (joint chroma-variance x gradient-energy tile score), so
  binarization and the finder scan work against the region's statistics
  instead of the whole frame's.
- **Two-regime module sampling** - small modules keep the C-ported 3x3
  centre kernel; larger modules are averaged over a tent-weighted central
  portion of their warped footprint, which suppresses screen-lattice ripple
  and sensor noise without reading neighbour-module smear at the edges.

Every scale-dependent value in these extensions (descreen kernel, binarization
block size, sampling footprint) is **estimated from the
image**. The one deliberate exception: contamination scales of optics and
codecs (defocus blur, JPEG chroma bleed, demosaicing) are physically fixed in
source pixels no matter how large a module appears, so the sampler's
small-module regime threshold is a pixel constant, with that justification
written at its definition.

## Verification strategy

Correctness is pinned several ways:

- **Golden vectors** under `testdata/` capture intermediate and final outputs
  (bit streams, placed matrices, palettes, interleave/PRNG sequences) and are
  asserted by the unit tests.
- **A C oracle.** During development the reference C library is built and linked
  into small oracle programs that exercise the same inputs, giving bidirectional
  Go-C interop checks (encode in one, decode in the other, both directions).
  These harnesses live outside the published tree; the golden vectors under
  `testdata/` are their committed output, so the C contract stays asserted by
  `go test` alone, without the C toolchain.
- **A detection snapshot test** pins the pre-finder chain on a clean in-memory
  encode, so detector refactors prove Go self-invariance.
- **A degradation regression harness** (`go test -tags jabharness`) encodes
  known payloads, applies seeded degradations (JPEG, blur, cast, noise,
  synthetic screen lattice, rotation), and buckets each run by the pipeline
  stage reached, plus a pre-LDPC module error rate against the encoder's
  ground-truth matrix.
- **The `jabcode decode --diag` diagnostic** runs the authoritative decoder
  once on a real capture and renders its observation trace with full evidence
  dumps for measure-first debugging.

The test files alongside the sources cover round-trips (Go encode -> Go decode),
decoding C-produced vectors, multi-symbol cascades, soft- and hard-decision LDPC,
rotation recovery, and option validation.

## References

- ISO/IEC 23634:2022 - *Information technology - Automatic identification and
  data capture techniques - JAB Code polychrome bar code symbology specification*.
- Reference implementation: [github.com/jabcode/jabcode][jabcode].

[jabcode]: https://github.com/jabcode/jabcode
