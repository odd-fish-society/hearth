#include "hearth/rhi/DeviceRequest.h"

#include "hearth/rhi/vulkan/VulkanRhiDevice.h"

namespace hearth::rhi {

	void RequestDevice(const DeviceRequest& request, DeviceReady ready)
	{
		auto device = std::make_unique<VulkanRhiDevice>();
		device->GetVulkan()->SetApplicationInfo(request.ApplicationName, request.EngineName);
		device->SetPipelineCacheFile(request.PipelineCacheFile);
#if defined(HEARTH_GPU_DEBUG)
		// Before the instance: its chained messenger reports through the sink.
		device->GetVulkan()->SetGpuFrameDebugSink(request.FrameDebugSink);
		device->GetVulkan()->SetGpuTimingSink(request.TimingSink);
#endif
		device->EnsureDevice(request.Window);
		ready(std::move(device));
	}

} // namespace hearth::rhi
