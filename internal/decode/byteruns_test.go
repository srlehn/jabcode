package decode

import (
	"bytes"
	"slices"
	"testing"
)

// TestByteRuns gives whole runs, which read, and bits that only begin like one or
// are no bits at all, which must not.
func TestByteRuns(t *testing.T) {
	bits := func(value, n int) (out []byte) {
		for i := n - 1; i >= 0; i-- {
			out = append(out, byte(value>>i&1))
		}
		return out
	}
	short := slices.Concat(bits(124, 7), bits(1, 4), bits(0xa5, 8))
	long := slices.Concat(bits(124, 7), bits(0, 4), bits(0, 13), bytes.Repeat(bits(0x5c, 8), 16))
	for _, test := range []struct {
		name string
		bits []byte
		want []byte
		ok   bool
	}{
		{"nothing", nil, nil, true},
		{"two runs", slices.Concat(short, long), append([]byte{0xa5}, bytes.Repeat([]byte{0x5c}, 16)...), true},
		{"another mode", bits(1, 5), nil, false},
		{"a run cut short", short[:len(short)-1], nil, false},
		{"bits after a run", append(slices.Clone(short), 0), nil, false},
		{"an element of 2", slices.Concat(short[:11], []byte{2, 0, 0, 0, 0, 0, 0, 0}), nil, false},
	} {
		if data, ok := ByteRuns(test.bits); ok != test.ok || !bytes.Equal(data, test.want) {
			t.Errorf("%s: %x, %t, want %x, %t", test.name, data, ok, test.want, test.ok)
		}
	}
}
