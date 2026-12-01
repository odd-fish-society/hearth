#include "hearth/rhi/DeviceRequest.h"

#include "hearth/rhi/webgpu/WebGpuDevice.h"

namespace hearth::rhi {

	void RequestDevice(const DeviceRequest& request, DeviceReady ready)
	{
#if defined(HEARTH_GPU_DEBUG)
		GpuTimingSink* timingSink = request.TimingSink;
#endif
		webgpu::RequestDevice(request.Canvas.c_str(), [ready = std::move(ready)
#if defined(HEARTH_GPU_DEBUG)
			, timingSink
#endif
		](std::unique_ptr<webgpu::WebGpuDevice> device) {
#if defined(HEARTH_GPU_DEBUG)
			if (device)
				device->SetGpuTimingSink(timingSink);
#endif
			ready(std::move(device));
		});
	}

} // namespace hearth::rhi
