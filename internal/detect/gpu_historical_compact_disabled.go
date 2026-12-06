//go:build !jabcode_bsi && !jabcode_legacy && !js

package detect

import (
	"fmt"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/wire"
)

// This build has no historical family, so there is no historical-only batch
// to pack.
const (
	gpuHistoricalCompactWords = 0
	gpuHistoricalCompactBytes = 0
)

type gpuHistoricalCompactUse struct {
	Records  int
	Words    int
	Overflow bool
}

func gpuHistoricalCompactShaderSource(int) string { return "" }

func (resident *gpuResidentBinarizer) recordHistoricalCompact(*vulki.Recorder) error {
	return fmt.Errorf("jabcode: this build has no historical family to pack")
}

func (*gpuResidentBinarizer) historicalFamily([]byte, []wire.Variant) (PrimaryBatchSecondFamily, gpuHistoricalCompactUse, error) {
	return PrimaryBatchSecondFamily{}, gpuHistoricalCompactUse{}, nil
}
