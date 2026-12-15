//go:build !js

package detect

import (
	"errors"
	"testing"

	"github.com/srlehn/vulki"
)

func TestGPUDeviceCacheSkipsSmallWorkload(t *testing.T) {
	openCalls := 0
	cache := newGPUDeviceCache(func() (*vulki.Device, error) {
		openCalls++
		return nil, errors.New("must not open")
	})
	device, err := cache.deviceFor(1023, 1024)
	if err != nil || device != nil {
		t.Fatalf("small workload device = %v, error = %v; want CPU fallback", device, err)
	}
	if openCalls != 0 {
		t.Fatalf("small workload opened Vulkan %d times", openCalls)
	}
}

func TestGPUDeviceCacheCachesUnavailableDevice(t *testing.T) {
	openCalls := 0
	wantErr := errors.New("Vulkan unavailable")
	cache := newGPUDeviceCache(func() (*vulki.Device, error) {
		openCalls++
		return nil, wantErr
	})
	for range 2 {
		device, err := cache.deviceFor(1024, 1024)
		if device != nil {
			t.Fatalf("unavailable device = %v, want CPU fallback", device)
		}
		if !errors.Is(err, wantErr) {
			t.Fatalf("unavailable device error = %v, want %v", err, wantErr)
		}
	}
	if openCalls != 1 {
		t.Fatalf("unavailable device opened Vulkan %d times, want once", openCalls)
	}
}

func TestAutomaticGPUAdapterClassification(t *testing.T) {
	for _, test := range []struct {
		name       string
		deviceType vulki.DeviceType
		goos       string
		want       bool
	}{
		{name: "other", deviceType: vulki.DeviceTypeOther, goos: "linux"},
		{name: "integrated", deviceType: vulki.DeviceTypeIntegratedGPU, goos: "linux"},
		{name: "integrated on macOS", deviceType: vulki.DeviceTypeIntegratedGPU, goos: "darwin"},
		{name: "integrated on iOS", deviceType: vulki.DeviceTypeIntegratedGPU, goos: "ios", want: true},
		{name: "discrete", deviceType: vulki.DeviceTypeDiscreteGPU, goos: "linux", want: true},
		{name: "virtual", deviceType: vulki.DeviceTypeVirtualGPU, goos: "linux"},
		{name: "virtual on iOS", deviceType: vulki.DeviceTypeVirtualGPU, goos: "ios"},
		{name: "CPU", deviceType: vulki.DeviceTypeCPU, goos: "linux"},
		{name: "CPU on iOS", deviceType: vulki.DeviceTypeCPU, goos: "ios"},
	} {
		t.Run(test.name, func(t *testing.T) {
			got := automaticGPUAdapter(vulki.DeviceInfo{DeviceType: test.deviceType}, test.goos)
			if got != test.want {
				t.Fatalf("automaticGPUAdapter(%d, %q) = %v, want %v",
					test.deviceType, test.goos, got, test.want)
			}
		})
	}
}

// TestAutomaticGPURouteAvailableGates pins the reasons the route declines
// without needing any particular adapter present, so a machine with no Vulkan
// at all still checks that each gate is consulted and that the cheap ones are
// consulted first.
func TestAutomaticGPURouteAvailableGates(t *testing.T) {
	openCalls := 0
	runtime := newGPUDecodeRuntime(newGPUDeviceCache(func() (*vulki.Device, error) {
		openCalls++
		return nil, errors.New("no adapter")
	}))

	if err := runtime.routeAvailable(1023, 1024); err == nil {
		t.Fatal("routeAvailable below the pixel threshold = nil, want a reason")
	}
	if openCalls != 0 {
		t.Fatalf("a below-threshold query opened Vulkan %d times", openCalls)
	}

	SetGPURoutesDisabled(true)
	if err := runtime.routeAvailable(1024, 1024); err == nil {
		t.Fatal("routeAvailable with the routes disabled = nil, want a reason")
	}
	SetGPURoutesDisabled(false)
	if openCalls != 0 {
		t.Fatalf("a disabled-route query opened Vulkan %d times", openCalls)
	}

	if err := runtime.routeAvailable(1024, 1024); err == nil {
		t.Fatal("routeAvailable without an adapter = nil, want a reason")
	}
	if openCalls != 1 {
		t.Fatalf("an eligible query opened Vulkan %d times, want once", openCalls)
	}

	if err := (*gpuDecodeRuntime)(nil).routeAvailable(1024, 1024); err == nil {
		t.Fatal("routeAvailable on no runtime = nil, want a reason")
	}
}
