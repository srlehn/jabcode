package ecc

import (
	"math"
	"math/rand"
	"slices"
	"testing"
)

// TestDecodeLDPCSoft checks the soft-decision decoder on a clean codeword and on
// one with a single flipped bit the reliabilities distrust, at every position.
func TestDecodeLDPCSoft(t *testing.T) {
	const Pn, wc, wr = 100, 4, 9
	in := make([]byte, Pn)
	for i := range in {
		in[i] = ldpcInputBit(i)
	}
	codeword := EncodeLDPC(in, wc, wr)
	for flip := -1; flip < len(codeword); flip++ {
		hard := slices.Clone(codeword)
		rel := slices.Repeat([]float64{1}, len(codeword))
		if flip >= 0 {
			hard[flip] ^= 1
			rel[flip] = 1.0 / 16
		}
		if dec, ok := DecodeLDPCSoft(rel, hard, wc, wr); !ok || !slices.Equal(dec, in) {
			t.Fatalf("flip %d: ok %v, recovered the wrong message", flip, ok)
		}
	}
}

// noisyCodeword sends a message over a Gaussian channel strong enough that
// bit flipping gives up, and returns it with the received hard decisions and
// their reliabilities.
func noisyCodeword(t *testing.T) (in, hard []byte, rel []float64, wc, wr int) {
	t.Helper()
	const pn, sigma, strongest = 3000, 0.62, 4
	wc, wr = 4, 9
	in = make([]byte, pn)
	for i := range in {
		in[i] = ldpcInputBit(i)
	}
	rng := rand.New(rand.NewSource(3))
	hard = EncodeLDPC(in, wc, wr)
	rel = make([]float64, len(hard))
	for i, bit := range hard {
		received := 1 - 2*float64(bit) + sigma*rng.NormFloat64()
		rel[i] = math.Abs(received) / strongest
		hard[i] = 0
		if received < 0 {
			hard[i] = 1
		}
	}
	if _, ok := DecodeLDPCHard(hard, wc, wr); ok {
		t.Fatal("bit flipping reads the codeword; the test needs the soft decoder")
	}
	return in, hard, rel, wc, wr
}

// TestDecodeLDPCSoftOutliers makes some right bits stand out far: neither one
// nor a third of them may drown the evidence of the rest.
func TestDecodeLDPCSoftOutliers(t *testing.T) {
	in, hard, rel, wc, wr := noisyCodeword(t)
	codeword := EncodeLDPC(in, wc, wr)
	for _, every := range []int{len(rel), 3} {
		strong := slices.Clone(rel)
		for i := range strong {
			strong[i] /= 100
			if i%every == 0 && hard[i] == codeword[i] {
				strong[i] = 1
			}
		}
		if dec, ok := DecodeLDPCSoft(strong, slices.Clone(hard), wc, wr); !ok || !slices.Equal(dec, in) {
			t.Errorf("every %d: ok %v, message not recovered", every, ok)
		}
	}
}

// TestDecodeLDPCSoftUndecidedBits gives wrong bits no evidence at all, as a
// module halfway between two colours does, whatever value they should have.
func TestDecodeLDPCSoftUndecidedBits(t *testing.T) {
	in, hard, rel, wc, wr := noisyCodeword(t)
	undecided := 0
	for i, bit := range EncodeLDPC(in, wc, wr) {
		if hard[i] != bit && rel[i] < 0.025 {
			rel[i] = 0
			undecided++
		}
	}
	if undecided < 10 {
		t.Fatalf("only %d undecided bits", undecided)
	}
	if dec, ok := DecodeLDPCSoft(rel, hard, wc, wr); !ok || !slices.Equal(dec, in) {
		t.Fatalf("%d undecided bits: ok %v, message not recovered", undecided, ok)
	}
}

// TestDecodeLDPCSoftKeepsHardCorrection gives one sub-block a single wrong bit
// and no evidence to find it by, beside sub-blocks that need theirs: what hard
// correction repairs is not left to the evidence.
func TestDecodeLDPCSoftKeepsHardCorrection(t *testing.T) {
	in, hard, rel, wc, wr := noisyCodeword(t)
	first := HardBlockSplit(len(hard), wc, wr).GrossSub
	copy(hard[:first], EncodeLDPC(in, wc, wr))
	hard[17] ^= 1
	clear(rel[:first])
	if dec, ok := DecodeLDPCSoft(rel, hard, wc, wr); !ok || !slices.Equal(dec, in) {
		t.Fatalf("ok %v, message not recovered", ok)
	}
}

// TestDecodeLDPCSoftRefusesNoEvidence pins that a codeword without any evidence
// is refused: every parity check accepts the all-zero word.
func TestDecodeLDPCSoftRefusesNoEvidence(t *testing.T) {
	_, hard, rel, wc, wr := noisyCodeword(t)
	if _, ok := DecodeLDPCSoft(make([]float64, len(rel)), hard, wc, wr); ok {
		t.Fatal("a codeword without evidence was read")
	}
}

// TestDecodeLDPCSigned exercises the additive-evidence entry directly. Its
// input is already a signed channel value, positive for zero and negative for
// one, so the decoder must neither infer a scale from unrelated positions nor
// mutate the retained evidence supplied by an accumulator.
func TestDecodeLDPCSigned(t *testing.T) {
	const Pn, wc, wr = 100, 4, 9
	in := make([]byte, Pn)
	for i := range in {
		in[i] = ldpcInputBit(i)
	}
	codeword := EncodeLDPC(in, wc, wr)
	llr := make([]float64, len(codeword))
	for i, bit := range codeword {
		llr[i] = 4
		if bit != 0 {
			llr[i] = -4
		}
	}
	// One low-confidence wrong bit forces the correction while the rest of the
	// signed channel remains trustworthy.
	llr[17] = -llr[17] / 32
	wantInput := slices.Clone(llr)

	dec, ok := DecodeLDPCSigned(llr, wc, wr)
	if !ok {
		t.Fatal("signed decoder rejected a correctable codeword")
	}
	if !slices.Equal(dec, in) {
		t.Fatal("signed decoder recovered the wrong message")
	}
	for i := range llr {
		if math.Float64bits(llr[i]) != math.Float64bits(wantInput[i]) {
			t.Fatalf("signed decoder mutated input at %d", i)
		}
	}
}

// TestDecodeLDPCSignedAnyUnit scales one codeword's evidence: pooled evidence
// grows with the frames behind it, and its size says nothing about the channel.
func TestDecodeLDPCSignedAnyUnit(t *testing.T) {
	in, hard, rel, wc, wr := noisyCodeword(t)
	for _, unit := range []float64{1e-6, 1e-2, 1, 1e3} {
		signed := make([]float64, len(rel))
		for i, r := range rel {
			signed[i] = r * unit
			if hard[i] != 0 {
				signed[i] = -signed[i]
			}
		}
		if dec, ok := DecodeLDPCSigned(signed, wc, wr); !ok || !slices.Equal(dec, in) {
			t.Errorf("unit %g: ok %v, message not recovered", unit, ok)
		}
	}
}

func TestDecodeLDPCSignedSubBlocks(t *testing.T) {
	const pn, wc, wr = 3000, 4, 9
	in := make([]byte, pn)
	for i := range in {
		in[i] = ldpcInputBit(i)
	}
	codeword := EncodeLDPC(in, wc, wr)
	llr := make([]float64, len(codeword))
	for i, bit := range codeword {
		llr[i] = 4
		if bit != 0 {
			llr[i] = -4
		}
	}
	// The 5400-bit gross codeword splits into three independently decoded
	// blocks. Give every block one low-confidence wrong bit.
	for _, i := range []int{17, 1817, 3617} {
		llr[i] = -llr[i] / 32
	}
	wantInput := slices.Clone(llr)

	dec, ok := DecodeLDPCSigned(llr, wc, wr)
	if !ok || !slices.Equal(dec, in) {
		t.Fatal("signed decoder failed the multi-block codeword")
	}
	for i := range llr {
		if math.Float64bits(llr[i]) != math.Float64bits(wantInput[i]) {
			t.Fatalf("signed multi-block decoder mutated input at %d", i)
		}
	}
}

func TestLDPCSyndromeWeightIsReadOnly(t *testing.T) {
	const pn, wc, wr = 100, 4, 9
	in := make([]byte, pn)
	for i := range in {
		in[i] = ldpcInputBit(i)
	}
	codeword := EncodeLDPC(in, wc, wr)
	clean := slices.Clone(codeword)
	bad, checks, valid := LDPCSyndromeWeight(codeword, wc, wr)
	if !valid || bad != 0 || checks == 0 {
		t.Fatalf("clean syndrome = %d/%d, valid=%v", bad, checks, valid)
	}
	if !slices.Equal(codeword, clean) {
		t.Fatal("clean syndrome measurement mutated the codeword")
	}

	codeword[17] ^= 1
	corrupt := slices.Clone(codeword)
	bad, checks, valid = LDPCSyndromeWeight(codeword, wc, wr)
	if !valid || bad == 0 || checks == 0 {
		t.Fatalf("corrupt syndrome = %d/%d, valid=%v", bad, checks, valid)
	}
	if !slices.Equal(codeword, corrupt) {
		t.Fatal("corrupt syndrome measurement mutated the codeword")
	}
}
