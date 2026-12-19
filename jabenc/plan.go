package jabenc

import (
	"errors"
	"fmt"
	"image"
	"slices"

	"github.com/srlehn/jabcode/internal/encode"
	"github.com/srlehn/jabcode/internal/spec"
	"github.com/srlehn/jabcode/internal/wire"
)

// OpaquePlan is an immutable encoder plan of fixed symbols for arbitrary bytes.
// It uses byte mode for the entire message, so Capacity is independent of the
// byte values and every accepted payload has identical geometry.
type OpaquePlan struct {
	cfg        encode.Config
	version    image.Point
	modules    image.Point
	capacities []int
}

// NewOpaquePlan creates a fixed byte-mode plan. version contains the primary
// symbol's horizontal and vertical side versions, each in the range 1..32.
// Options may select colors, module size, ECC and an ISO-family profile, and
// WithSymbols may dock secondary symbols to the primary, whose version must then
// be the one given here. ECC level 0 resolves to the standard default level for
// the primary and to its host's for a secondary. BSI output is not an
// opaque-plan format.
func NewOpaquePlan(version image.Point, opts ...Option) (*OpaquePlan, error) {
	if version.X < 1 || version.X > 32 || version.Y < 1 || version.Y > 32 {
		return nil, fmt.Errorf("jabcode: invalid opaque-plan version %dx%d (valid: 1..32 per side)", version.X, version.Y)
	}
	e := New(opts...)
	if err := e.validate(); err != nil {
		return nil, err
	}
	if e.format != wire.EncodeISO23634 && e.format != wire.EncodeISOHighColor {
		return nil, errors.New("jabcode: opaque plans require an ISO-family encoding profile")
	}
	positions, versions, eccLevels := []int{0}, []image.Point{version}, []int{0}
	if e.symbolPositions != nil {
		positions, versions, eccLevels = slices.Clone(e.symbolPositions), slices.Clone(e.symbolVersions), slices.Clone(e.symbolECCLevels)
	}
	primary := slices.Index(positions, 0)
	if primary < 0 || versions[primary] != version {
		return nil, fmt.Errorf("jabcode: WithSymbols needs a primary symbol of the plan's version %dx%d", version.X, version.Y)
	}
	if eccLevels[primary] == 0 {
		eccLevels[primary] = e.eccLevel
	}
	if eccLevels[primary] == 0 {
		eccLevels[primary] = spec.DefaultECCLevel
	}
	cfg := encode.Config{
		Colors:          e.colors,
		ModuleSize:      e.moduleSize,
		ECCLevel:        eccLevels[primary],
		Format:          e.format,
		Opaque:          true,
		SymbolNumber:    len(positions),
		SymbolPositions: positions,
		SymbolVersions:  versions,
		SymbolECCLevels: eccLevels,
	}
	capacities, modules, err := encode.OpaqueLayout(cfg)
	if err != nil {
		return nil, err
	}
	return &OpaquePlan{cfg: cfg, version: version, modules: modules, capacities: capacities}, nil
}

// Colors returns the fixed number of module colors.
func (p *OpaquePlan) Colors() int { return p.cfg.Colors }

// Version returns the primary symbol's fixed horizontal and vertical side
// versions.
func (p *OpaquePlan) Version() image.Point { return p.version }

// ECCLevel returns the primary symbol's resolved, fixed error-correction level.
func (p *OpaquePlan) ECCLevel() int { return p.cfg.ECCLevel }

// ModuleSize returns the side length of one rendered module in pixels.
func (p *OpaquePlan) ModuleSize() int { return p.cfg.ModuleSize }

// ModuleDimensions returns the fixed code dimensions in modules.
func (p *OpaquePlan) ModuleDimensions() image.Point { return p.modules }

// ImageDimensions returns the fixed rendered dimensions in pixels.
func (p *OpaquePlan) ImageDimensions() image.Point { return p.modules.Mul(p.cfg.ModuleSize) }

// Capacity returns the exact number of arbitrary bytes that fit this plan.
func (p *OpaquePlan) Capacity() int {
	total := 0
	for _, capacity := range p.capacities {
		total += capacity
	}
	return total
}

// SymbolCapacities returns the exact number of bytes each symbol carries, in
// docking order: the primary, then every symbol's own secondaries in turn, above,
// below, left and right of it. Encode fills each symbol before the next, so these
// are also where its data is split.
func (p *OpaquePlan) SymbolCapacities() []int { return slices.Clone(p.capacities) }

// Encode renders data according to the fixed plan. Empty messages are rejected
// explicitly. A payload longer than Capacity returns an error without invoking
// the encoder.
func (p *OpaquePlan) Encode(data []byte) (image.Image, error) {
	if p == nil {
		return nil, errors.New("jabcode: nil opaque plan")
	}
	if len(data) == 0 {
		return nil, errors.New("jabcode: opaque plans do not encode empty payloads")
	}
	if capacity := p.Capacity(); len(data) > capacity {
		return nil, fmt.Errorf("jabcode: opaque payload is %d bytes; the plan's capacity is %d", len(data), capacity)
	}
	return encode.Run(p.cfg, data)
}
