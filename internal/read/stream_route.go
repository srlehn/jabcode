package read

import (
	"errors"
	"fmt"
)

type DecodeRoute uint8

const (
	DecodeAuto DecodeRoute = iota
	DecodeGPU
	DecodeCPU
)

var ErrGPUUnavailable = errors.New("jabcode: GPU decode unavailable")

var (
	errStreamReset       = errors.New("stream reset during frame")
	errStreamGPUBusy     = errors.New("stream device is busy")
	errStreamGPUDisabled = errors.New("device routes are disabled")
)

func (s *Stream) SetDecodeRoute(route DecodeRoute) error {
	if route > DecodeCPU {
		return fmt.Errorf("jabcode: invalid decode route %d", route)
	}
	s.mu.Lock()
	if s.decodeRoute == route {
		s.mu.Unlock()
		return nil
	}
	s.decodeRoute = route
	session := s.resetLocked()
	s.mu.Unlock()
	if session != nil {
		_ = session.Close()
	}
	return nil
}
