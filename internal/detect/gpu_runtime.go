//go:build !js

package detect

import (
	"errors"
	"fmt"
	"runtime"
	"sync"

	"github.com/srlehn/vulki"

	"github.com/srlehn/jabcode/internal/phaseprobe"
)

// automaticGPUMinPixels is the smallest measured workload with a demonstrated
// end-to-end preprocessing win on the reference discrete GPU. Smaller images
// stay on the CPU without initializing Vulkan. This is a scheduling crossover,
// not an image-processing scale.
const automaticGPUMinPixels = 1024 * 1024

var automaticGPUDevices = newGPUDeviceCache(vulki.Open)

type gpuDeviceCache struct {
	once sync.Once
	open func() (*vulki.Device, error)

	device *vulki.Device
	err    error
}

func newGPUDeviceCache(open func() (*vulki.Device, error)) *gpuDeviceCache {
	return &gpuDeviceCache{open: open}
}

// deviceFor returns the process-wide borrowed device for a workload large
// enough to benefit. Discovery is lazy and attempted at most once; callers
// transparently use their CPU route when no device is returned.
func (cache *gpuDeviceCache) deviceFor(width, height int) (*vulki.Device, error) {
	if !automaticGPUWorkload(width, height) {
		return nil, nil
	}
	return cache.discover()
}

func (cache *gpuDeviceCache) discover() (*vulki.Device, error) {
	if cache == nil {
		return nil, fmt.Errorf("jabcode: automatic GPU device cache is unavailable")
	}
	cache.once.Do(func() {
		if cache.open == nil {
			cache.err = fmt.Errorf("jabcode: automatic GPU device opener is unavailable")
			return
		}
		phaseprobe.Mark("device.open.start")
		device, err := cache.open()
		phaseprobe.Markf("device.open.end", "error=%t", err != nil)
		if err != nil {
			cache.err = fmt.Errorf("jabcode: open automatic GPU device: %w", err)
			return
		}
		if !automaticGPUAdapter(device.Info(), runtime.GOOS) {
			info := device.Info()
			cache.err = fmt.Errorf(
				"jabcode: Vulkan adapter %q has unsupported automatic device type %d",
				info.AdapterName,
				info.DeviceType,
			)
			_ = device.Close()
			return
		}
		cache.device = device
	})
	if cache.device == nil || cache.device.Closed() {
		return nil, cache.err
	}
	// A sticky device fault (a lost device, an unfenced submission) makes
	// every later lease fail anyway; gate here so new decodes go straight to
	// their CPU route instead of probing a sick device per route.
	if err := cache.device.Err(); err != nil {
		return nil, fmt.Errorf("jabcode: automatic GPU device is unavailable: %w", err)
	}
	return cache.device, nil
}

// WarmAutomaticGPUDecode prepares the automatic decode route for a frame of
// this geometry and returns immediately. Opening a Vulkan device, compiling the
// kernel set and building the size-matched workspace all happen on the critical
// path of a single-shot read otherwise, and none of them need the image - only
// the pixel upload does. A caller that knows the frame size before it has
// decoded the image can therefore overlap all of it; the route's own
// acquisition joins this preparation rather than repeating it. A caller that
// never reaches a device route has spent one goroutine, and a frame below the
// automatic threshold still never initializes Vulkan.
func WarmAutomaticGPUDecode(width, height, levelCount int) {
	automaticGPUDecode.warm(width, height, levelCount)
}

// WaitAutomaticGPUDecodeWarm blocks until an in-flight warm-up has published
// its workspace. A read never needs this - the route joins the preparation
// itself - but a caller measuring a decode does: without it the device's
// one-time transfers land inside whatever window the measurement opened, and
// the per-image cost cannot be told from the session's.
func WaitAutomaticGPUDecodeWarm() {
	automaticGPUDecode.awaitPrepared()
}

func automaticGPUWorkload(width, height int) bool {
	if width <= 0 || height <= 0 {
		return false
	}
	return uint64(width)*uint64(height) >= automaticGPUMinPixels
}

// automaticGPUAdapter admits a discrete adapter on every system, and on iOS
// also the integrated GPU, the only kind an iPhone or iPad has.
func automaticGPUAdapter(info vulki.DeviceInfo, goos string) bool {
	switch info.DeviceType {
	case vulki.DeviceTypeDiscreteGPU:
		return true
	case vulki.DeviceTypeIntegratedGPU:
		return goos == "ios"
	}
	return false
}

// AutomaticGPURouteAvailable reports why the automatic device route cannot
// engage for an image of this size, or nil when it can.
//
// vulki.Open answers a different question. It succeeds on a software adapter,
// and outside iOS on an integrated one, which the route then declines, so a
// caller that probes only for Vulkan concludes the device route is live where
// it is not. Callers asserting on device work ask here instead of restating the
// route's rule and drifting from it.
//
// Answering is not free and not read-only: it runs the route's own lazy
// discovery, so on an eligible machine the process-wide device is opened here
// if it was not open already and stays open for the rest of the process,
// exactly as the first eligible decode would have left it.
func AutomaticGPURouteAvailable(width, height int) error {
	return automaticGPUDecode.routeAvailable(width, height)
}

func (runtime *gpuDecodeRuntime) routeAvailable(width, height int) error {
	if runtime == nil || runtime.devices == nil {
		return errors.New("jabcode: the automatic GPU decode runtime is unavailable")
	}
	if gpuRoutesDisabled.Load() {
		return errors.New("jabcode: the automatic GPU routes are disabled")
	}
	if !automaticGPUWorkload(width, height) {
		return fmt.Errorf(
			"jabcode: %dx%d is below the automatic GPU route's %d pixel threshold",
			width, height, automaticGPUMinPixels,
		)
	}
	device, err := runtime.devices.deviceFor(width, height)
	if err != nil {
		return err
	}
	if device == nil {
		return fmt.Errorf("jabcode: no automatic GPU device for %dx%d", width, height)
	}
	return nil
}
