//go:build !js

package detect

import (
	"encoding/binary"
	"math"

	"github.com/srlehn/vulki"
)

// averagePixelValue averages the balanced image around the given finders, as
// the batch's average-RGB retry does around the ones it selected, and reads
// the result where that retry leaves it, in the binarizer's parameters.
func (preparer *gpuFinderPassPreparer) averagePixelValue(fps []FinderPattern) ([3]float32, error) {
	var average [3]float32
	recorder, err := preparer.device.NewRecorder()
	if err != nil {
		return average, err
	}
	defer recorder.Close()
	params := gpuFinderAverageParams(preparer.width, preparer.height, fps)
	if err := recordGPUUpdate(
		recorder, "upload.finder_average_params", preparer.averageParams, 0, params[:],
	); err != nil {
		return average, err
	}
	if err := recorder.Dispatch(
		preparer.averageKernel, preparer.averageBindings, vulki.Workgroups{X: 4, Y: 1, Z: 1},
	); err != nil {
		return average, err
	}
	if err := recorder.Barrier(preparer.averagePartials); err != nil {
		return average, err
	}
	if err := recorder.Dispatch(
		preparer.averageReduceKernel, preparer.averageReduceBindings, vulki.Workgroups{X: 1, Y: 1, Z: 1},
	); err != nil {
		return average, err
	}
	thresholds := preparer.resident.binarizer.params
	if err := recorder.Barrier(thresholds); err != nil {
		return average, err
	}
	result := make([]byte, len(average)*4)
	if err := recorder.Download(thresholds, gpuBinarizerFixedThresholdOffset, result); err != nil {
		return average, err
	}
	if err := submitAndWait(recorder); err != nil {
		return average, err
	}
	for channel := range average {
		average[channel] = math.Float32frombits(binary.LittleEndian.Uint32(result[channel*4:]))
	}
	return average, nil
}

func gpuFinderAverageParams(width, height int, fps []FinderPattern) [gpuFinderAverageParamsSize]byte {
	var params [gpuFinderAverageParamsSize]byte
	binary.LittleEndian.PutUint32(params[0:], uint32(width))
	binary.LittleEndian.PutUint32(params[4:], uint32(height))
	for index := range 4 {
		if index >= len(fps) || fps[index].FoundCount <= 0 {
			continue
		}
		radius := fps[index].ModuleSize * 4
		startX := max(int(fps[index].Center.X-radius), 0)
		startY := max(int(fps[index].Center.Y-radius), 0)
		endX := min(int(fps[index].Center.X+radius), width-1)
		endY := min(int(fps[index].Center.Y+radius), height-1)
		offset := (2 + index*4) * 4
		binary.LittleEndian.PutUint32(params[offset+0:], uint32(startX))
		binary.LittleEndian.PutUint32(params[offset+4:], uint32(startY))
		binary.LittleEndian.PutUint32(params[offset+8:], uint32(endX))
		binary.LittleEndian.PutUint32(params[offset+12:], uint32(endY))
	}
	return params
}

// descreen low-passes the balanced image into descreenFiltered at the given
// radii, as the batch's descreen and print retries do at the scheduled ones.
func (preparer *gpuFinderPassPreparer) descreen(rx, ry int) error {
	if err := preparer.ensureDescreen(); err != nil {
		return err
	}
	var params [gpuDescreenParamsSize]byte
	for at, value := range []int{preparer.width, preparer.height, rx, ry} {
		binary.LittleEndian.PutUint32(params[at*4:], uint32(value))
	}
	recorder, err := preparer.device.NewRecorder()
	if err != nil {
		return err
	}
	defer recorder.Close()
	if err := recordGPUUpdate(
		recorder, "upload.descreen_params", preparer.descreenParams, 0, params[:],
	); err != nil {
		return err
	}
	groups := gpuCanvasWorkgroups(preparer.width, preparer.height)
	if err := recorder.Dispatch(preparer.descreenHorizontal, preparer.descreenHBindings, groups); err != nil {
		return err
	}
	if err := recorder.Barrier(preparer.descreenLinear); err != nil {
		return err
	}
	if err := recorder.Dispatch(preparer.descreenVertical, preparer.descreenVBindings, groups); err != nil {
		return err
	}
	return submitAndWait(recorder)
}

// pitchACF reduces the balanced image to its two per-axis autocorrelation
// curves, which the batch's schedule kernel reads the lattice pitch from.
func (preparer *gpuFinderPassPreparer) pitchACF() (rows, columns []float64, err error) {
	if err := preparer.ensurePitchLag(); err != nil {
		return nil, nil, err
	}
	maxLag := max(2, min(preparer.width, preparer.height)/8)
	recorder, err := preparer.device.NewRecorder()
	if err != nil {
		return nil, nil, err
	}
	defer recorder.Close()
	samples := uint32((gpuPitchSampleCount(preparer.width, preparer.height) + 63) / 64)
	for _, stage := range []struct {
		kernel   *vulki.Kernel
		bindings *vulki.BindingSet
		groups   uint32
		output   *vulki.Buffer
	}{
		{preparer.pitchKernel, preparer.pitchBindings, samples, preparer.pitchSamples},
		{preparer.pitchLagSumsKernel, preparer.pitchLagSumsBindings, 1, preparer.pitchLagSums},
		{preparer.pitchLagCenterKernel, preparer.pitchLagCenterBindings, samples, preparer.pitchLagCentered},
		{preparer.pitchLagACFKernel, preparer.pitchLagACFBindings,
			uint32((2*(maxLag+1) + 63) / 64), preparer.pitchLagACF},
	} {
		if err := recorder.Dispatch(
			stage.kernel, stage.bindings, vulki.Workgroups{X: stage.groups, Y: 1, Z: 1},
		); err != nil {
			return nil, nil, err
		}
		if err := recorder.Barrier(stage.output); err != nil {
			return nil, nil, err
		}
	}
	curves := make([]byte, 2*(maxLag+1)*4)
	if err := recorder.Download(preparer.pitchLagACF, 0, curves); err != nil {
		return nil, nil, err
	}
	if err := submitAndWait(recorder); err != nil {
		return nil, nil, err
	}
	values := make([]float64, 2*(maxLag+1))
	for at := range values {
		values[at] = float64(math.Float32frombits(binary.LittleEndian.Uint32(curves[at*4:])))
	}
	return values[:maxLag+1], values[maxLag+1:], nil
}
