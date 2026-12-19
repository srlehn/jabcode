package jabcode_test

import (
	"bytes"
	"image"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/srlehn/jabcode"
	"github.com/srlehn/jabcode/internal/tables"
)

// dockedGrid arranges a primary of the middle column and row among secondaries
// that fill the rest of the grid, each side given in versions.
func dockedGrid(columns, rows []int) (version image.Point, positions []int, versions []image.Point) {
	for y, height := range rows {
		for x, width := range columns {
			at := image.Pt(x-len(columns)/2, y-len(rows)/2)
			if at == (image.Point{}) {
				version = image.Pt(width, height)
			}
			positions = append(positions, slices.Index(tables.SymbolPos[:], at))
			versions = append(versions, image.Pt(width, height))
		}
	}
	return version, positions, versions
}

// TestOpaquePlanWithDockedSymbolsReadsBack reads plans of docked layouts back at
// full capacity and with a payload that ends inside the primary, which leaves
// every secondary empty. Positions come in reading order, so the primary is not
// first.
func TestOpaquePlanWithDockedSymbolsReadsBack(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	for _, test := range []struct {
		name          string
		columns, rows []int
		colors        int
		secondaryECC  int
		modules       image.Point
	}{
		{"grid", []int{10, 27, 10}, []int{4, 13, 4}, 8, 0, image.Pt(239, 135)},
		{"grid of 4 colors", []int{3, 8, 3}, []int{4, 12, 4}, 4, 0, image.Pt(107, 131)},
		{"row", []int{6, 18, 6}, []int{10}, 8, 0, image.Pt(171, 57)},
		{"column of stronger secondaries", []int{10}, []int{6, 18, 6}, 8, 6, image.Pt(57, 171)},
	} {
		t.Run(test.name, func(t *testing.T) {
			version, positions, versions := dockedGrid(test.columns, test.rows)
			eccLevels := make([]int, len(positions))
			for i, position := range positions {
				if position != 0 {
					eccLevels[i] = test.secondaryECC
				}
			}
			plan, err := jabcode.NewOpaquePlan(version, jabcode.WithSymbols(positions, versions, eccLevels),
				jabcode.WithColors(test.colors), jabcode.WithModuleSize(6))
			if err != nil {
				t.Fatal(err)
			}
			if plan.ModuleDimensions() != test.modules || plan.Version() != version {
				t.Fatalf("the code is %v modules with a primary of version %v, want %v and %v",
					plan.ModuleDimensions(), plan.Version(), test.modules, version)
			}
			capacities := plan.SymbolCapacities()
			if len(capacities) != len(positions) {
				t.Fatalf("%d symbols, want %d", len(capacities), len(positions))
			}
			for _, length := range []int{plan.Capacity(), capacities[0] / 2} {
				payload := make([]byte, length)
				for i := range payload {
					payload[i] = byte(rng.Uint32())
				}
				img, err := plan.Encode(payload)
				if err != nil {
					t.Fatal(err)
				}
				if got := img.Bounds().Size(); got != plan.ImageDimensions() {
					t.Fatalf("image is %v, want %v", got, plan.ImageDimensions())
				}
				message, err := jabcode.DecodeMessage(img)
				if err != nil {
					t.Fatalf("%d of %d bytes: %v", length, plan.Capacity(), err)
				}
				if !bytes.Equal(message.Data, payload) {
					t.Fatalf("%d of %d bytes read back as %d other bytes", length, plan.Capacity(), len(message.Data))
				}
			}
		})
	}
}

func TestOpaquePlanRejectsSymbolsWithoutItsPrimary(t *testing.T) {
	small, wide := image.Pt(4, 4), image.Pt(6, 4)
	for name, plan := range map[string]jabcode.Option{
		"another version": jabcode.WithSymbols([]int{0, 4}, []image.Point{wide, small}, []int{0, 0}),
		"no primary":      jabcode.WithSymbols([]int{3, 4}, []image.Point{small, small}, []int{0, 0}),
	} {
		if _, err := jabcode.NewOpaquePlan(small, plan); err == nil {
			t.Errorf("%s was accepted", name)
		}
	}
}
