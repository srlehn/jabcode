package decode

import "slices"

// ByteRuns reads bits that consist of whole byte runs entered from upper mode
// and nothing else. ok is false for any other bits, and where an element is
// neither 0 nor 1. It checks the form alone: bits cut out of a longer message can
// have it by chance.
func ByteRuns(bits []byte) (data []byte, ok bool) {
	if slices.ContainsFunc(bits, func(bit byte) bool { return bit > 1 }) {
		return nil, false
	}
	const shift, shiftBits = 124, 7 // upper mode's switch to byte mode
	for i := 0; i < len(bits); {
		value, n := readData(bits, i, shiftBits)
		if n < shiftBits || value != shift {
			return nil, false
		}
		i += shiftBits
		length, n := readData(bits, i, 4)
		if n < 4 {
			return nil, false
		}
		i += 4
		if length == 0 {
			if length, n = readData(bits, i, 13); n < 13 {
				return nil, false
			}
			i += 13
			length += 15 + 1
		}
		if len(bits)-i < length*8 {
			return nil, false
		}
		for range length {
			value, _ := readData(bits, i, 8)
			data = append(data, byte(value))
			i += 8
		}
	}
	return data, true
}
