#include "hearth/rhi/webgpu/CanvasPresenter.h"

#include "hearth/rhi/webgpu/WebGpuDevice.h"

#include "hearth/Assert.h"
#include "hearth/Log.h"

#include <emscripten/html5.h>

namespace hearth::rhi::webgpu {

	HEARTH_LOG_CATEGORY(LogWebGpu)

	CanvasPresenter::CanvasPresenter(WebGpuDevice& device) : m_Device(device), m_Surface(device.GetCanvasSurface())
	{
		HEARTH_ASSERT(m_Surface, "a CanvasPresenter needs a device requested with a canvas");
		if (!m_Surface)
		{
			HEARTH_LOG_ERROR(LogWebGpu, "the device was requested without a canvas: nothing to present to");
			return;
		}
		WGPUSurfaceCapabilities caps = WGPU_SURFACE_CAPABILITIES_INIT;
		if (wgpuSurfaceGetCapabilities(m_Surface, device.GetAdapter(), &caps) == WGPUStatus_Success && caps.formatCount > 0)
		{
			// The first is the browser's preferred format.
			m_WgpuFormat = caps.formats[0];
			wgpuSurfaceCapabilitiesFreeMembers(caps);
		}
		else
		{
			m_WgpuFormat = WGPUTextureFormat_BGRA8Unorm;
		}
		m_Format = m_WgpuFormat == WGPUTextureFormat_RGBA8Unorm ? Format::R8G8B8A8_UNORM : Format::B8G8R8A8_UNORM;
		m_Target = device.AdoptExternalImage(nullptr);
	}

	CanvasPresenter::~CanvasPresenter()
	{
		EndFrame();
		if (IsValid(m_Target))
			m_Device.DestroyTexture(m_Target);
		if (m_Configured)
			wgpuSurfaceUnconfigure(m_Surface);
	}

	bool CanvasPresenter::BeginFrame()
	{
		if (!m_Surface)
			return false;
		HEARTH_ASSERT(!m_Texture, "BeginFrame twice without EndFrame");
		EndFrame();
		// The canvas's drawing buffer, which the platform sizes.
		int width = 0, height = 0;
		emscripten_get_canvas_element_size(m_Device.CanvasSelector().c_str(), &width, &height);
		if (width <= 0 || height <= 0)
			return false;
		if (!m_Configured || (uint32_t)width != m_Width || (uint32_t)height != m_Height)
		{
			WGPUSurfaceConfiguration config = WGPU_SURFACE_CONFIGURATION_INIT;
			config.device = m_Device.GetDevice();
			config.format = m_WgpuFormat;
			config.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc;
			config.width = (uint32_t)width;
			config.height = (uint32_t)height;
			config.alphaMode = WGPUCompositeAlphaMode_Opaque;
			config.presentMode = WGPUPresentMode_Fifo;
			wgpuSurfaceConfigure(m_Surface, &config);
			m_Configured = true;
			m_Width = (uint32_t)width;
			m_Height = (uint32_t)height;
		}
		WGPUSurfaceTexture current = WGPU_SURFACE_TEXTURE_INIT;
		wgpuSurfaceGetCurrentTexture(m_Surface, &current);
		if (!current.texture || (current.status != WGPUSurfaceGetCurrentTextureStatus_SuccessOptimal
			&& current.status != WGPUSurfaceGetCurrentTextureStatus_SuccessSuboptimal))
		{
			HEARTH_LOG_WARN(LogWebGpu, "the canvas gave no texture this frame (status {})", (int)current.status);
			if (current.texture)
				wgpuTextureRelease(current.texture);
			m_Configured = false;
			return false;
		}
		m_Texture = current.texture;
		m_Device.RetargetAdoptedTexture(m_Target, m_Texture);
		return true;
	}

	void CanvasPresenter::EndFrame()
	{
		if (!m_Texture)
			return;
		m_Device.RetargetAdoptedTexture(m_Target, nullptr);
		wgpuTextureRelease(m_Texture);
		m_Texture = nullptr;
	}

} // namespace hearth::rhi::webgpu
