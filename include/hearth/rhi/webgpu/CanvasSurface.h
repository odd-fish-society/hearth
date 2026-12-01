#pragma once

// A canvas's texture of the frame on WebGPU. Each frame takes the canvas's
// texture, hands it out as a render target under one handle, and lets it
// go; the browser shows it when the frame returns to the event loop (there
// is no present call to make, and nothing waits for one). WebGpuPresenter
// draws its frames into it; a program recording by hand uses it directly:
//
//     webgpu::CanvasSurface surface(*device);
//     // each frame (an emscripten_set_main_loop callback):
//     if (surface.BeginFrame())
//     {
//         rhi::AttachmentDesc target;
//         target.Colors[0] = surface.Target();
//         list.BeginRendering({ &target, 1 });
//         ...
//         device->Submit(queue, lists, {}, {});
//         surface.EndFrame();
//     }

#include "hearth/rhi/Format.h"
#include "hearth/rhi/Types.h"

#include <webgpu/webgpu.h>

#include <cstdint>

namespace hearth::rhi::webgpu {

	class WebGpuDevice;

	class CanvasSurface
	{
	public:
		// On the canvas surface the device was requested with. The format is
		// the browser's preferred canvas format (BGRA8 or RGBA8).
		explicit CanvasSurface(WebGpuDevice& device);
		~CanvasSurface();
		CanvasSurface(const CanvasSurface&) = delete;
		CanvasSurface& operator=(const CanvasSurface&) = delete;

		// Starts a frame: configures the surface at the canvas's
		// drawing-buffer size when that changed, then takes its texture.
		// False when there is nothing to draw into this frame (a zero-sized
		// canvas, a surface that could not give a texture): skip drawing.
		bool BeginFrame();
		// The canvas's texture of the frame, between BeginFrame and
		// EndFrame (one handle for every frame).
		TextureHandle Target() const { return m_Target; }
		Format TargetFormat() const { return m_Format; }
		uint32_t Width() const { return m_Width; }
		uint32_t Height() const { return m_Height; }
		// Ends the frame: the texture is let go, to be shown when the frame
		// returns to the browser. Call after the frame's last Submit.
		void EndFrame();

	private:
		WebGpuDevice& m_Device;
		WGPUSurface m_Surface = nullptr;
		WGPUTextureFormat m_WgpuFormat = WGPUTextureFormat_Undefined;
		Format m_Format = Format::Undefined;
		TextureHandle m_Target;
		WGPUTexture m_Texture = nullptr;
		uint32_t m_Width = 0, m_Height = 0;
		bool m_Configured = false;
	};

} // namespace hearth::rhi::webgpu
