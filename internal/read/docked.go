package read

import (
	"bytes"
	"fmt"
	"image"
	"math"
	"slices"

	"github.com/srlehn/jabcode/internal/core"
	"github.com/srlehn/jabcode/internal/decode"
	"github.com/srlehn/jabcode/internal/detect"
	"github.com/srlehn/jabcode/internal/tables"
)

// decodeSymbols finishes a read whose primary symbol is decoded in symbols[0]:
// it traverses every docked secondary once in breadth-first symbol order, then
// assembles and interprets the concatenated bit stream under the established
// wire variant.
func decodeSymbols(balanced func() *core.Bitmap, masks detect.Masks, symbols []core.DecodedSymbol, total int) (data *Message, ok bool) {
	return decodeSymbolsTraced(balanced, masks, symbols, total, nil)
}

func decodeSymbolsTraced(balanced func() *core.Bitmap, masks detect.Masks, symbols []core.DecodedSymbol, total int, detail *DiagnosticAttempt) (data *Message, ok bool) {
	for i := 0; i < total && total < maxSymbolNumber; i++ {
		if !decodeDockedSecondariesTraced(balanced, masks, symbols, i, &total, detail) {
			return nil, false
		}
	}

	return joinSymbols(symbols[:total])
}

// joinSymbols concatenates the decoded bits of all of a code's symbols, then
// interprets them.
func joinSymbols(symbols []core.DecodedSymbol) (*Message, bool) {
	n := 0
	for i := range symbols {
		n += len(symbols[i].Data)
	}
	bits := make([]byte, 0, n)
	for i := range symbols {
		bits = append(bits, symbols[i].Data...)
	}
	message, ok := decode.DecodeMessageVariant(bits, symbols[0].WireVariant)
	if !ok {
		return nil, false
	}
	message.Symbols = symbolInfos(symbols)
	return &message, true
}

// SymbolPart is what one symbol of a docked code carried.
type SymbolPart struct {
	// Position is the symbol's place around the primary as ISO/IEC 23634
	// numbers it, 0 for the primary.
	Position int
	// Bits is the symbol's share of the message's bits, one to an element,
	// without docking metadata. Padding is cut off too where the format marks
	// its start, which BSI TR-03137 does not.
	Bits []byte
}

// Bytes reads the symbol's bits as whole byte runs, which is how an opaque plan
// fills each symbol. ok is false for any other bits.
//
// A code does not say how its message was split. An encoder may cut it anywhere,
// also inside a character, and what follows such a cut can read as bytes nobody
// sent. Use Bytes where the encoder is known to keep byte runs whole, or where
// the bytes themselves can be checked.
func (p SymbolPart) Bytes() (data []byte, ok bool) { return decode.ByteRuns(p.Bits) }

// PartialError reports a docked code of which some symbols did not read. Parts
// holds those that did, in docking order. A symbol docked to one that did not
// read is missing too, since its host describes it.
//
// The bits are corrected ones, but they are no message: nothing here tells how
// many are missing between two parts.
type PartialError struct{ Parts []SymbolPart }

func (e *PartialError) Error() string {
	return fmt.Sprintf("jabcode: only %d symbols of a docked code read", len(e.Parts))
}

// dockedTree is a docked code as far as it has been read. A symbol that has
// corrected stands, so further canvases are read only for those still missing.
type dockedTree struct {
	nodes []dockedNode // the primary first, each host before its secondaries
}

type dockedNode struct {
	symbol core.DecodedSymbol
	at     image.Point // its place in the cascade grid, the primary at the origin
	docked [4]int      // the node docked to each side, 0 for none read
}

func newDockedTree(primary core.DecodedSymbol) *dockedTree {
	return &dockedTree{nodes: []dockedNode{{symbol: primary}}}
}

// dock adds a symbol that read on a host's side and returns its node.
func (t *dockedTree) dock(host, side int, symbol core.DecodedSymbol) int {
	node := len(t.nodes)
	symbol.Index, symbol.HostIndex = node, host
	t.nodes[host].docked[side] = node
	t.nodes = append(t.nodes, dockedNode{symbol: symbol, at: t.nodes[host].at.Add(dockStep[side])})
	return node
}

// read tries every symbol still missing on one canvas, which the positions in
// the tree refer to, and returns how many it tried. It goes on past a symbol
// that does not read: the others may, and what they carry is kept.
func (t *dockedTree) read(balanced func() *core.Bitmap, masks detect.Masks) (tried int) {
	for host := 0; host < len(t.nodes); host++ {
		for side, mask := range dockMasks {
			if t.nodes[host].symbol.Meta.DockedPosition&mask == 0 || t.nodes[host].docked[side] != 0 {
				continue
			}
			if len(t.nodes) >= maxSymbolNumber {
				return tried
			}
			tried++
			var secondary core.DecodedSymbol
			if decodeDockedSecondary(balanced, masks, &t.nodes[host].symbol, &secondary, host, side, len(t.nodes), nil) {
				t.dock(host, side, secondary)
			}
		}
	}
	return tried
}

// complete reports whether every symbol that a host announces has read.
func (t *dockedTree) complete() bool {
	for i := range t.nodes {
		for side, mask := range dockMasks {
			if t.nodes[i].symbol.Meta.DockedPosition&mask != 0 && t.nodes[i].docked[side] == 0 {
				return false
			}
		}
	}
	return true
}

// merge adds to the symbol at host, and to those docked to it, what another
// reading of the same code has below from. It reports false where the two
// corrected one symbol to different contents, or hold more symbols than a code.
func (t *dockedTree) merge(host int, other *dockedTree, from int) bool {
	if !sameCorrection(&t.nodes[host].symbol, &other.nodes[from].symbol) {
		return false
	}
	for side, next := range other.nodes[from].docked {
		if next == 0 {
			continue
		}
		node := t.nodes[host].docked[side]
		if node == 0 {
			if len(t.nodes) >= maxSymbolNumber {
				return false
			}
			node = t.dock(host, side, other.nodes[next].symbol)
		}
		if !t.merge(node, other, next) {
			return false
		}
	}
	return true
}

// scale moves the tree's positions to a canvas larger by these factors.
func (t *dockedTree) scale(sx, sy float64) {
	for i := range t.nodes {
		symbol := &t.nodes[i].symbol
		for k := range symbol.PatternPositions {
			symbol.PatternPositions[k].X *= sx
			symbol.PatternPositions[k].Y *= sy
		}
		symbol.ModuleSize *= (sx + sy) / 2
	}
}

// order returns the nodes in docking order, which is not the order they were
// read in where a later canvas filled a gap.
func (t *dockedTree) order() []*dockedNode {
	ordered := []*dockedNode{&t.nodes[0]}
	for i := 0; i < len(ordered); i++ {
		for _, next := range ordered[i].docked {
			if next != 0 {
				ordered = append(ordered, &t.nodes[next])
			}
		}
	}
	return ordered
}

// message joins a complete tree's symbols.
func (t *dockedTree) message() (*Message, bool) {
	var symbols []core.DecodedSymbol
	for _, node := range t.order() {
		symbols = append(symbols, node.symbol)
	}
	return joinSymbols(symbols)
}

// parts gives each symbol's place and bits.
func (t *dockedTree) parts() []SymbolPart {
	var parts []SymbolPart
	for _, node := range t.order() {
		parts = append(parts, SymbolPart{Position: slices.Index(tables.SymbolPos[:], node.at), Bits: node.symbol.Data})
	}
	return parts
}

// sameCorrection reports whether two readings corrected to the same symbol with
// the same symbols docked to it, wherever on the canvas each was found.
func sameCorrection(a, b *core.DecodedSymbol) bool {
	return a.WireVariant == b.WireVariant && a.SideSize == b.SideSize && a.Meta == b.Meta &&
		a.SecondaryMeta == b.SecondaryMeta && bytes.Equal(a.Data, b.Data)
}

// samePlace reports whether two readings of one canvas found the same printed
// symbol. Two codes can carry equal symbols but cannot overlap, so their centers
// are at least a side apart.
func samePlace(a, b *core.DecodedSymbol) bool {
	var dx, dy float64
	for i := range a.PatternPositions {
		dx += (a.PatternPositions[i].X - b.PatternPositions[i].X) / 4
		dy += (a.PatternPositions[i].Y - b.PatternPositions[i].Y) / 4
	}
	return math.Hypot(dx, dy) < min(a.ModuleSize, b.ModuleSize)*float64(min(a.SideSize.X, a.SideSize.Y))/2
}

// mergeDockedAttempts joins what the attempts of a device batch read of one
// docked code, since one can read a symbol that another missed. The geometry is
// that of the attempt that read most. ok is false where any two contradict each
// other in a symbol or are not of one code: no order among the batch's slots says
// which of them to believe. Places are compared pair by pair, since each of two
// can lie near a third and not near the other.
func mergeDockedAttempts(attempts []dockedAttempt) (merged dockedAttempt, ok bool) {
	if len(attempts) == 0 {
		return dockedAttempt{}, false
	}
	for i := range attempts {
		for j := range i {
			if !samePlace(&attempts[i].tree.nodes[0].symbol, &attempts[j].tree.nodes[0].symbol) {
				return dockedAttempt{}, false
			}
		}
	}
	merged = slices.MaxFunc(attempts, func(a, b dockedAttempt) int { return len(a.tree.nodes) - len(b.tree.nodes) })
	for _, next := range attempts {
		if next.tree != merged.tree && !merged.tree.merge(0, next.tree, 0) {
			return dockedAttempt{}, false
		}
	}
	return merged, true
}

// dockedBatch is what the host's reading of docked secondaries found and cost
// over all attempts of one device batch.
type dockedBatch struct {
	deviceOnly   bool // preserve what the resident batch read without host pixel access
	incomplete   []dockedAttempt
	contradicted bool // attempts gave whole messages that contradict each other
	tried        int  // secondaries, those of complete and discarded attempts too
}

// dockedAttempt is a device attempt whose primary corrected and whose
// secondaries did not all read.
type dockedAttempt struct {
	tree    *dockedTree
	attempt detect.PrimaryBatchAttempt
}

// dockStep is the cascade grid step from a host to the symbol docked on each
// side, in the side order of decode.SymbolInfo.Side.
var dockStep = [4]image.Point{{0, -1}, {0, 1}, {-1, 0}, {1, 0}}

// dockMasks are the bits of core.Metadata.DockedPosition in the same order.
var dockMasks = [4]int{0x08, 0x04, 0x02, 0x01}

// symbolInfos describes symbols laid out in the breadth-first docking order
// every assembler concatenates bits in. Each secondary's host and side come from
// the host's dock mask, which every route sets, rather than from per-secondary
// fields that only some routes fill.
func symbolInfos(symbols []core.DecodedSymbol) []decode.SymbolInfo {
	if len(symbols) == 0 {
		return nil
	}
	infos := []decode.SymbolInfo{{Host: -1, Side: -1, Modules: symbols[0].SideSize, Meta: symbols[0].Meta}}
	grid := []image.Point{{}}
	for host := 0; host < len(infos); host++ {
		for side, mask := range dockMasks {
			if symbols[host].Meta.DockedPosition&mask == 0 || len(infos) == len(symbols) {
				continue
			}
			next := symbols[len(infos)]
			at := grid[host].Add(dockStep[side])
			grid = append(grid, at)
			infos = append(infos, decode.SymbolInfo{
				Host: host, Side: side, Position: slices.Index(tables.SymbolPos[:], at),
				Modules: next.SideSize, Meta: next.Meta,
			})
		}
	}
	return infos
}

// decodeDockedSecondaries detects and decodes every secondary symbol docked to
// a host symbol. The host's established wire variant selects the one compiled
// physical-pattern and wire decoder needed by each secondary.
func decodeDockedSecondaries(balanced func() *core.Bitmap, masks detect.Masks, symbols []core.DecodedSymbol, hostIndex int, total *int) bool {
	return decodeDockedSecondariesTraced(balanced, masks, symbols, hostIndex, total, nil)
}

// balanced is called only once a secondary is actually docked, because
// locating one in the frame is the only part of a read that still needs the
// whole balanced image; a code without secondaries never asks for it.
func decodeDockedSecondariesTraced(balanced func() *core.Bitmap, masks detect.Masks, symbols []core.DecodedSymbol, hostIndex int, total *int, detail *DiagnosticAttempt) bool {
	// Ports decodeDockedSlaves in detector.c.
	for side, mask := range dockMasks {
		if symbols[hostIndex].Meta.DockedPosition&mask == 0 || *total >= maxSymbolNumber {
			continue
		}
		if !decodeDockedSecondary(balanced, masks, &symbols[hostIndex], &symbols[*total], hostIndex, side, *total, detail) {
			return false
		}
		(*total)++
	}
	return true
}

// decodeDockedSecondary reads the secondary docked to one side of a host.
func decodeDockedSecondary(balanced func() *core.Bitmap, masks detect.Masks, host, secondary *core.DecodedSymbol, hostIndex, side, index int, detail *DiagnosticAttempt) bool {
	// An unavailable image stays unavailable rather than short-circuiting
	// here, so a secondary that cannot be read still records why.
	var bm *core.Bitmap
	if balanced != nil {
		bm = balanced()
	}

	*secondary = core.DecodedSymbol{
		WireVariant: host.WireVariant,
		Index:       index,
		HostIndex:   hostIndex,
		Meta:        host.SecondaryMeta[side],
	}
	var classification decode.ModuleClassificationTrace
	var classificationTrace *decode.ModuleClassificationTrace
	if detail != nil {
		classificationTrace = &classification
	}
	matrix, metadataMatrix, result := decodeVariantDockedSecondary(
		bm, masks, host, secondary, side, classificationTrace,
	)
	appendDockedSecondaryTrace(detail, hostIndex, side, secondary, matrix, metadataMatrix, result, classification)
	return result > 0
}

func decodeCurrentDockedSecondary(bm *core.Bitmap, masks detect.Masks, host, secondary *core.DecodedSymbol, dockedPosition int, trace *decode.ModuleClassificationTrace) (*core.Bitmap, int) {
	matrix := detect.DetectSecondary(bm, masks, host, secondary, dockedPosition)
	if matrix == nil {
		return nil, core.Failure
	}
	located := *secondary
	result := decode.DecodeSecondaryTraced(matrix, secondary, trace)
	if result > 0 {
		return matrix, result
	}
	// A retry that fails too leaves the first sample's outcome and trace.
	var retried *decode.ModuleClassificationTrace
	if trace != nil {
		retried = new(decode.ModuleClassificationTrace)
	}
	aligned := detect.SampleByPatternsInColor(bm, &located)
	if aligned == nil || decode.DecodeSecondaryTraced(aligned, &located, retried) <= 0 {
		return matrix, result
	}
	*secondary = located
	if trace != nil {
		*trace = *retried
	}
	return aligned, core.Success
}

func appendDockedSecondaryTrace(detail *DiagnosticAttempt, hostIndex, dockedPosition int, secondary *core.DecodedSymbol, matrix, metadataMatrix *core.Bitmap, result int, classification decode.ModuleClassificationTrace) {
	if detail == nil {
		return
	}
	secondaryTrace := DiagnosticSecondary{
		HostIndex: hostIndex, DockedPosition: dockedPosition, Matrix: matrix, MetadataMatrix: metadataMatrix,
		Result: result, Symbol: cloneDecodedSymbol(secondary), Classification: classification,
	}
	if matrix != nil {
		patterns := make([]detect.FinderPattern, 4)
		for i := range patterns {
			patterns[i] = detect.FinderPattern{
				Typ: i, Center: secondary.PatternPositions[i],
				ModuleSize: secondary.ModuleSize, FoundCount: 1,
			}
		}
		secondaryTrace.Side = secondary.SideSize
		secondaryTrace.Transform = core.PerspectiveTransform(
			patterns[0].Center, patterns[1].Center,
			patterns[2].Center, patterns[3].Center, secondary.SideSize,
		)
		secondaryTrace.HasTransform = true
		secondaryTrace.Patterns = patterns
	}
	detail.Secondaries = append(detail.Secondaries, secondaryTrace)
}
