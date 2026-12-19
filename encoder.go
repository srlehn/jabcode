package jabcode

import (
	"image"

	"github.com/srlehn/jabcode/jabenc"
)

// Encoder encodes data into a JAB Code. Configure it with the With* options;
// NewEncoder defaults to the ISO/IEC 23634 format, 8 colors,
// module size 12 and the default ECC level.
type Encoder = jabenc.Encoder

// Option configures an Encoder.
type Option = jabenc.Option

// ControlKind identifies a structured encoder control.
type ControlKind = jabenc.ControlKind

// Control places a structured encoder control relative to application data.
type Control = jabenc.Control

const (
	ControlECI           = jabenc.ControlECI
	ControlFNC1Start     = jabenc.ControlFNC1Start
	ControlFNC1Separator = jabenc.ControlFNC1Separator
	ControlFNC1End       = jabenc.ControlFNC1End
)

// OpaquePlan is an immutable byte-mode encoder plan of fixed symbols.
type OpaquePlan = jabenc.OpaquePlan

// WithColors sets the number of module colors.
//
// The default ISO encoder accepts 4 or 8 colors, as does the current-C
// profile. More-than-8-color output requires jabcode_non_iso_encode and the
// high-color or BSI profile. Those denser modes
// have materially lower physical capture robustness; see jabenc.WithColors
// for the measured limits.
func WithColors(n int) Option {
	return jabenc.WithColors(n)
}

// WithModuleSize sets the side length, in pixels, of each module.
func WithModuleSize(px int) Option {
	return jabenc.WithModuleSize(px)
}

// WithECCLevel sets the error-correction level (0..10); 0 selects the default.
func WithECCLevel(level int) Option {
	return jabenc.WithECCLevel(level)
}

// WithControls adds structured ECI and FNC1 controls to the encoded message.
func WithControls(controls []Control) Option {
	return jabenc.WithControls(controls)
}

// WithSymbols configures a fixed primary or a multi-symbol code. Each slice is
// indexed by symbol, with the primary first.
func WithSymbols(positions []int, versions []image.Point, eccLevels []int) Option {
	return jabenc.WithSymbols(positions, versions, eccLevels)
}

// NewEncoder returns an Encoder configured by opts.
func NewEncoder(opts ...Option) *Encoder {
	return jabenc.New(opts...)
}

// NewOpaquePlan creates a plan of fixed symbols, one unless WithSymbols docks
// more, whose reported capacities are exact for arbitrary byte values.
func NewOpaquePlan(version image.Point, opts ...Option) (*OpaquePlan, error) {
	return jabenc.NewOpaquePlan(version, opts...)
}
