package core

import "image"

// PrimaryMetadata is a primary symbol's metadata as a device batch resolves it:
// the colour mode, the embedded palette and the shape the symbol declares.
type PrimaryMetadata struct {
	// Defaulted reports that part I did not resolve a colour mode and the
	// symbol is to be read under default metadata, which is a ladder the host
	// owns rather than a failure.
	Defaulted bool

	// Rejected reports that the symbol declared a shape its own sample
	// contradicts: a side version that is not the sampled side, or ECC weights
	// out of order. The fields below still carry what was read, because a
	// caller's alignment-pattern retry uses the declared version.
	Rejected bool

	NC             int
	Colors         int
	SideVersion    image.Point
	ECL            image.Point
	MaskType       int
	DockedPosition int
	Palette        []byte
}

// PrimaryDeviceResult is the only host-visible output of a resident primary
// decode: interpreted metadata and corrected message bits. Locate, sampling,
// classification and correction workspaces remain device-owned. PayloadOK false
// is an answered decode failure, not a decline.
type PrimaryDeviceResult struct {
	Metadata            PrimaryMetadata
	Payload             []byte
	PayloadOK           bool
	Evidence            PrimaryEvidence
	Secondaries         []DecodedSymbol
	SecondariesComplete bool
}
