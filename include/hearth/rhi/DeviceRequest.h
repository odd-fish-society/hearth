#pragma once

// Asking for a device, the same way on every backend. A device arrives
// through a callback: the Vulkan device is made and handed over before
// RequestDevice returns; the WebGPU one arrives from the browser's event
// loop, once the thread that asked has returned to it (so a web program
// asks and returns, and starts its frames in the callback). A program that
// starts its rendering in the callback runs the same on both.
//
//     rhi::DeviceRequest request;
//     request.Window = window;
//     rhi::RequestDevice(request, [](std::unique_ptr<rhi::Device> device) {
//         if (!device)
//             return; // the reason is logged
//         StartRendering(std::move(device));
//     });
//
// RequestDevice is defined by the backend the platform builds (Vulkan
// natively, WebGPU on the web); the device's thread is the thread that
// asked.

#include "hearth/rhi/Device.h"
#include "hearth/rhi/GpuFrameDebugData.h"

#include <functional>
#include <memory>
#include <string>

namespace hearth::platform { class Window; }

namespace hearth::rhi {

	struct DeviceRequest
	{
		// Vulkan: a window of the platform the device will present to (its
		// instance extensions come from it); null for a device that only
		// renders offscreen.
		hearth::platform::Window* Window = nullptr;
		// WebGPU: the canvas the device presents to (a CSS selector).
		std::string Canvas = "#canvas";
		// The names the device reports (Vulkan's instance; drivers may key
		// on them).
		std::string ApplicationName = "Hearth";
		std::string EngineName = "Hearth";
		// Where the driver pipeline cache persists (empty: it does not;
		// Vulkan only).
		std::string PipelineCacheFile;
#if defined(HEARTH_GPU_DEBUG)
		// Set before the device exists, so its first messages and timings
		// reach them (the frame debug sink is Vulkan's only).
		GpuTimingSink* TimingSink = nullptr;
		GpuFrameDebugSink* FrameDebugSink = nullptr;
#endif
	};

	// The device, or null when none could be had (the reason is logged; a
	// Vulkan device that fails to be made ends the program, as its own
	// creation always has).
	using DeviceReady = std::function<void(std::unique_ptr<Device> device)>;

	void RequestDevice(const DeviceRequest& request, DeviceReady ready);

} // namespace hearth::rhi
