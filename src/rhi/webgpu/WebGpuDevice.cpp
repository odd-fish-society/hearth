#include "hearth/rhi/webgpu/WebGpuDevice.h"

#include "Notices.h"

#include "hearth/Assert.h"
#include "hearth/Log.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <string_view>

namespace hearth::rhi::webgpu {

	HEARTH_LOG_CATEGORY(LogWebGpu)

	namespace detail {

		void NoteBindlessUnsupported()
		{
			static std::once_flag logged;
			std::call_once(logged, []() {
				HEARTH_LOG_WARN(LogWebGpu, "bindless texture sampling is unsupported on WebGPU: bindless indices are handed out, "
					"but BindGlobalSet binds nothing and no shader can sample through them");
			});
		}

	} // namespace detail

	namespace {

		std::string_view View(WGPUStringView text)
		{
			if (!text.data)
				return {};
			return text.length == WGPU_STRLEN ? std::string_view(text.data) : std::string_view(text.data, text.length);
		}

		WGPUStringView Label(const char* text)
		{
			WGPUStringView view = WGPU_STRING_VIEW_INIT;
			if (text)
			{
				view.data = text;
				view.length = std::strlen(text);
			}
			return view;
		}

		void LogOnce(std::once_flag& flag, const char* what)
		{
			std::call_once(flag, [what]() { HEARTH_LOG_WARN(LogWebGpu, "{} is not supported on WebGPU", what); });
		}

		// Formats WebGPU has without an optional feature; Undefined for the
		// rest.
		WGPUTextureViewDimension ToWgpuViewDimension(TextureDimension dimension)
		{
			switch (dimension)
			{
			case TextureDimension::Cube: return WGPUTextureViewDimension_Cube;
			case TextureDimension::Texture2DArray: return WGPUTextureViewDimension_2DArray;
			case TextureDimension::CubeArray: return WGPUTextureViewDimension_CubeArray;
			case TextureDimension::Texture3D: return WGPUTextureViewDimension_3D;
			default: return WGPUTextureViewDimension_2D;
			}
		}

		WGPUTextureFormat ToWgpu(Format format)
		{
			switch (format)
			{
			case Format::B8G8R8A8_UNORM: return WGPUTextureFormat_BGRA8Unorm;
			case Format::B8G8R8A8_SRGB: return WGPUTextureFormat_BGRA8UnormSrgb;
			case Format::R8G8B8A8_UNORM: return WGPUTextureFormat_RGBA8Unorm;
			case Format::R8G8B8A8_SRGB: return WGPUTextureFormat_RGBA8UnormSrgb;
			case Format::R8_UNORM: return WGPUTextureFormat_R8Unorm;
			case Format::D32_SFLOAT: return WGPUTextureFormat_Depth32Float;
			case Format::R16G16B16A16_SFLOAT: return WGPUTextureFormat_RGBA16Float;
			case Format::R16G16_SFLOAT: return WGPUTextureFormat_RG16Float;
			case Format::R32_SFLOAT: return WGPUTextureFormat_R32Float;
			case Format::R32G32_SFLOAT: return WGPUTextureFormat_RG32Float;
			case Format::R32G32B32A32_SFLOAT: return WGPUTextureFormat_RGBA32Float;
			case Format::R16G16_UNORM: return WGPUTextureFormat_RG16Unorm; // texture-formats-tier1
			case Format::BC7_UNORM: return WGPUTextureFormat_BC7RGBAUnorm; // texture-compression-bc
			case Format::BC7_SRGB: return WGPUTextureFormat_BC7RGBAUnormSrgb;
			case Format::BC5_UNORM: return WGPUTextureFormat_BC5RGUnorm;
			case Format::BC4_UNORM: return WGPUTextureFormat_BC4RUnorm;
			case Format::ASTC_4x4_UNORM: return WGPUTextureFormat_ASTC4x4Unorm; // texture-compression-astc
			case Format::ASTC_4x4_SRGB: return WGPUTextureFormat_ASTC4x4UnormSrgb;
			default: return WGPUTextureFormat_Undefined;
			}
		}

		Format FromWgpu(WGPUTextureFormat format)
		{
			switch (format)
			{
			case WGPUTextureFormat_BGRA8Unorm: return Format::B8G8R8A8_UNORM;
			case WGPUTextureFormat_BGRA8UnormSrgb: return Format::B8G8R8A8_SRGB;
			case WGPUTextureFormat_RGBA8Unorm: return Format::R8G8B8A8_UNORM;
			case WGPUTextureFormat_RGBA8UnormSrgb: return Format::R8G8B8A8_SRGB;
			case WGPUTextureFormat_R8Unorm: return Format::R8_UNORM;
			case WGPUTextureFormat_Depth32Float: return Format::D32_SFLOAT;
			case WGPUTextureFormat_RGBA16Float: return Format::R16G16B16A16_SFLOAT;
			case WGPUTextureFormat_RG16Float: return Format::R16G16_SFLOAT;
			case WGPUTextureFormat_R32Float: return Format::R32_SFLOAT;
			case WGPUTextureFormat_RG32Float: return Format::R32G32_SFLOAT;
			case WGPUTextureFormat_RGBA32Float: return Format::R32G32B32A32_SFLOAT;
			case WGPUTextureFormat_RG16Unorm: return Format::R16G16_UNORM;
			case WGPUTextureFormat_BC7RGBAUnorm: return Format::BC7_UNORM;
			case WGPUTextureFormat_BC7RGBAUnormSrgb: return Format::BC7_SRGB;
			case WGPUTextureFormat_BC5RGUnorm: return Format::BC5_UNORM;
			case WGPUTextureFormat_BC4RUnorm: return Format::BC4_UNORM;
			case WGPUTextureFormat_ASTC4x4Unorm: return Format::ASTC_4x4_UNORM;
			case WGPUTextureFormat_ASTC4x4UnormSrgb: return Format::ASTC_4x4_SRGB;
			default: return Format::Undefined;
			}
		}

		bool IsDepthFormat(Format format) { return format == Format::D32_SFLOAT; }

		// The texels a copy of `size` texels at a level's edge covers: WebGPU
		// counts a compressed level in whole blocks, past its own size when
		// that is not a multiple of four.
		uint32_t WholeBlocks(uint32_t size, uint32_t block) { return (size + block - 1) / block * block; }

		WGPUVertexFormat ToVertexFormat(Format format)
		{
			switch (format)
			{
			case Format::R32_SFLOAT: return WGPUVertexFormat_Float32;
			case Format::R32_UINT: return WGPUVertexFormat_Uint32;
			case Format::R32G32_SFLOAT: return WGPUVertexFormat_Float32x2;
			case Format::R32G32B32_SFLOAT: return WGPUVertexFormat_Float32x3;
			case Format::R32G32B32A32_SFLOAT: return WGPUVertexFormat_Float32x4;
			case Format::R8G8B8A8_UNORM: return WGPUVertexFormat_Unorm8x4;
			case Format::R16G16_SFLOAT: return WGPUVertexFormat_Float16x2;
			case Format::R16G16B16A16_SFLOAT: return WGPUVertexFormat_Float16x4;
			case Format::R16G16_UNORM: return WGPUVertexFormat_Unorm16x2;
			default: return WGPUVertexFormat(0);
			}
		}

		WGPUCompareFunction ToWgpu(CompareOp op)
		{
			switch (op)
			{
			case CompareOp::Never: return WGPUCompareFunction_Never;
			case CompareOp::Less: return WGPUCompareFunction_Less;
			case CompareOp::LessOrEqual: return WGPUCompareFunction_LessEqual;
			case CompareOp::Equal: return WGPUCompareFunction_Equal;
			case CompareOp::GreaterOrEqual: return WGPUCompareFunction_GreaterEqual;
			case CompareOp::Greater: return WGPUCompareFunction_Greater;
			case CompareOp::Always: return WGPUCompareFunction_Always;
			}
			return WGPUCompareFunction_Always;
		}

		WGPUBlendFactor ToWgpu(BlendFactor factor)
		{
			switch (factor)
			{
			case BlendFactor::Zero: return WGPUBlendFactor_Zero;
			case BlendFactor::One: return WGPUBlendFactor_One;
			case BlendFactor::SrcAlpha: return WGPUBlendFactor_SrcAlpha;
			case BlendFactor::OneMinusSrcAlpha: return WGPUBlendFactor_OneMinusSrcAlpha;
			}
			return WGPUBlendFactor_One;
		}

		bool IsSrgb(Format format) { return format == Format::B8G8R8A8_SRGB || format == Format::R8G8B8A8_SRGB; }

		float SrgbToLinear(float c) { return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f); }
		float LinearToSrgb(float c) { return c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f; }

		// The next level of an 8-bit, 4-channel image: a 2x2 box filter
		// (the edge texel repeated on an odd size), averaged in linear light
		// for an sRGB format, as Vulkan's blit chain filters.
		std::vector<uint8_t> HalveRgba8(const std::vector<uint8_t>& level, uint32_t width, uint32_t height, bool srgb)
		{
			const uint32_t w = std::max(width / 2, 1u), h = std::max(height / 2, 1u);
			std::vector<uint8_t> out((size_t)w * h * 4);
			for (uint32_t y = 0; y < h; ++y)
			{
				for (uint32_t x = 0; x < w; ++x)
				{
					const uint32_t x0 = std::min(x * 2, width - 1), x1 = std::min(x * 2 + 1, width - 1);
					const uint32_t y0 = std::min(y * 2, height - 1), y1 = std::min(y * 2 + 1, height - 1);
					for (uint32_t c = 0; c < 4; ++c)
					{
						const uint8_t s[4] = {
							level[((size_t)y0 * width + x0) * 4 + c], level[((size_t)y0 * width + x1) * 4 + c],
							level[((size_t)y1 * width + x0) * 4 + c], level[((size_t)y1 * width + x1) * 4 + c],
						};
						float value = 0.0f;
						if (srgb && c < 3)
						{
							for (uint8_t v : s)
								value += SrgbToLinear(v / 255.0f);
							value = LinearToSrgb(value / 4.0f) * 255.0f;
						}
						else
						{
							value = (s[0] + s[1] + s[2] + s[3]) / 4.0f;
						}
						out[((size_t)y * w + x) * 4 + c] = (uint8_t)std::clamp(std::lround(value), 0l, 255l);
					}
				}
			}
			return out;
		}

		std::once_flag s_SpirvNotice, s_InvalidateNotice, s_SwapchainNotice, s_Rg16Notice;

	} // namespace

	// The timeline outlives the device: a completion still on its way when
	// the device goes holds its own reference.
	struct WebGpuDevice::Timeline
	{
		std::atomic<uint64_t> Submitted{ 0 };
		std::atomic<uint64_t> Completed{ 0 };
		std::mutex Mutex;
		std::condition_variable Done;

		void Complete(uint64_t value)
		{
			{
				std::lock_guard lock(Mutex);
				if (value > Completed.load(std::memory_order_relaxed))
					Completed.store(value, std::memory_order_release);
			}
			Done.notify_all();
		}
	};

	// A Submit's replay state: Vulkan's command-buffer state (the bound
	// pipeline, buffers, viewport and push block persist across render
	// passes) on WebGPU's encoders (where each pass starts empty).
	struct WebGpuDevice::Replay
	{
		WGPUCommandEncoder Encoder = nullptr;
		WGPURenderPassEncoder RenderPass = nullptr;
		WGPUComputePassEncoder ComputePass = nullptr;
		uint32_t TargetWidth = 0, TargetHeight = 0;

		PipelineHandle Pipeline;
		BufferHandle VertexBuffer, IndexBuffer;
		uint64_t VertexOffset = 0, IndexOffset = 0;
		bool HasViewport = false, HasScissor = false;
		cmd::SetViewport Viewport{};
		cmd::SetScissor Scissor{};

		// What the open pass has been given.
		bool PipelineSet = false, VertexSet = false, IndexSet = false, PushSet = false;
		// The last SetResources since the pipeline was bound (copied: a
		// draw in a later list of the submit may use them).
		bool HasResources = false;
		std::vector<cmd::ResourceBinding> Resources;
		std::vector<cmd::ResourceSetEntry> Entries;
		WGPUBindGroup Group0 = nullptr; // what the open pass has at group 0

		// The labels open, innermost last: where each was pushed (its group
		// closes with that pass), and a timed one's queries.
		enum class Level : uint8_t { Encoder, RenderPass, ComputePass };
		struct OpenLabel
		{
			std::string Name;
			Level At = Level::Encoder;
			bool Timed = false, Closed = false;
			int32_t Begin = -1, End = -1;
		};
		std::vector<OpenLabel> Labels;
		SubmitTiming* Timing = nullptr;
		// The open pass's timestamp writes (-1: none).
		int32_t PassBegin = -1, PassEnd = -1;

		uint8_t Push[WebGpuCommandList::kMaxPushConstantBytes] = {};
		bool PushChanged = true;
		uint32_t PushOffset = 0;
		std::vector<uint8_t>* PushData = nullptr;
		uint32_t PushStride = 256;
	};

	// ---- Creation ---------------------------------------------------------------

	namespace {

		struct DeviceRequest
		{
			DeviceCallback Done;
			std::string Selector;
			WGPUInstance Instance = nullptr;
			WGPUSurface Surface = nullptr;
			WGPUAdapter Adapter = nullptr;
			std::shared_ptr<void> Timeline;
		};

		void FailRequest(DeviceRequest* request, std::string_view why)
		{
			HEARTH_LOG_ERROR(LogWebGpu, "no WebGPU device: {}", why);
			if (request->Adapter)
				wgpuAdapterRelease(request->Adapter);
			if (request->Surface)
				wgpuSurfaceRelease(request->Surface);
			if (request->Instance)
				wgpuInstanceRelease(request->Instance);
			DeviceCallback done = std::move(request->Done);
			delete request;
			done(nullptr);
		}

		void OnUncapturedError(WGPUDevice const*, WGPUErrorType type, WGPUStringView message, void*, void*)
		{
			const char* kind = type == WGPUErrorType_Validation ? "validation" : type == WGPUErrorType_OutOfMemory ? "out of memory"
				: type == WGPUErrorType_Internal ? "internal" : "unknown";
			HEARTH_LOG_ERROR(LogWebGpu, "WebGPU {} error: {}", kind, View(message));
		}

	} // namespace

	void RequestDevice(const char* canvasSelector, DeviceCallback done)
	{
		using Timeline = WebGpuDevice::Timeline;
		auto* request = new DeviceRequest();
		request->Done = std::move(done);
		request->Instance = wgpuCreateInstance(nullptr);
		if (!request->Instance)
		{
			FailRequest(request, "the browser has no WebGPU (navigator.gpu)");
			return;
		}
		if (canvasSelector)
		{
			request->Selector = canvasSelector;
			WGPUEmscriptenSurfaceSourceCanvasHTMLSelector source = WGPU_EMSCRIPTEN_SURFACE_SOURCE_CANVAS_HTML_SELECTOR_INIT;
			source.selector = Label(canvasSelector);
			WGPUSurfaceDescriptor surfaceDesc = WGPU_SURFACE_DESCRIPTOR_INIT;
			surfaceDesc.nextInChain = &source.chain;
			request->Surface = wgpuInstanceCreateSurface(request->Instance, &surfaceDesc);
			if (!request->Surface)
			{
				FailRequest(request, "no surface on the canvas");
				return;
			}
		}

		WGPURequestAdapterOptions options = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
		options.featureLevel = WGPUFeatureLevel_Core;
		options.compatibleSurface = request->Surface;
		WGPURequestAdapterCallbackInfo adapterInfo = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
		adapterInfo.mode = WGPUCallbackMode_AllowSpontaneous;
		adapterInfo.userdata1 = request;
		adapterInfo.callback = [](WGPURequestAdapterStatus status, WGPUAdapter adapter, WGPUStringView message, void* userdata, void*) {
			auto* request = static_cast<DeviceRequest*>(userdata);
			if (status != WGPURequestAdapterStatus_Success || !adapter)
			{
				FailRequest(request, std::string("no adapter: ") + std::string(View(message)));
				return;
			}
			request->Adapter = adapter;

			WGPUDeviceDescriptor deviceDesc = WGPU_DEVICE_DESCRIPTOR_INIT;
			deviceDesc.label = Label("Hearth WebGPU device");
			// Everything the adapter allows (a pipeline's resource layout is
			// held to these, not to WebGPU's defaults).
			WGPULimits limits = WGPU_LIMITS_INIT;
			if (wgpuAdapterGetLimits(adapter, &limits) == WGPUStatus_Success)
				deviceDesc.requiredLimits = &limits;
			// The optional features the RHI uses, when the adapter has them:
			// rg16unorm render targets, GPU timing, and the compressed
			// texture families (an adapter has BC, ASTC or both).
			constexpr WGPUFeatureName kWanted[] = { WGPUFeatureName_TextureFormatsTier1, WGPUFeatureName_TimestampQuery,
				WGPUFeatureName_TextureCompressionBC, WGPUFeatureName_TextureCompressionASTC };
			WGPUFeatureName features[std::size(kWanted)];
			size_t featureCount = 0;
			for (WGPUFeatureName feature : kWanted)
				if (wgpuAdapterHasFeature(adapter, feature))
					features[featureCount++] = feature;
			deviceDesc.requiredFeatureCount = featureCount;
			deviceDesc.requiredFeatures = features;
			deviceDesc.uncapturedErrorCallbackInfo.callback = OnUncapturedError;
			// A lost device never reports its work done: the loss ends every
			// wait on the timeline, which the device takes over.
			auto* lostTimeline = new std::shared_ptr<Timeline>(std::make_shared<Timeline>());
			request->Timeline = *lostTimeline;
			deviceDesc.deviceLostCallbackInfo.mode = WGPUCallbackMode_AllowSpontaneous;
			deviceDesc.deviceLostCallbackInfo.userdata1 = lostTimeline;
			deviceDesc.deviceLostCallbackInfo.callback = [](WGPUDevice const*, WGPUDeviceLostReason reason, WGPUStringView message, void* userdata, void*) {
				std::unique_ptr<std::shared_ptr<Timeline>> timeline(static_cast<std::shared_ptr<Timeline>*>(userdata));
				(*timeline)->Complete((*timeline)->Submitted.load(std::memory_order_acquire));
				// Destroyed is the device's own end; anything else is the GPU's.
				if (reason != WGPUDeviceLostReason_Destroyed && reason != WGPUDeviceLostReason_CallbackCancelled)
					HEARTH_LOG_ERROR(LogWebGpu, "the WebGPU device was lost ({}): {}", (int)reason, View(message));
			};
			WGPURequestDeviceCallbackInfo deviceInfo = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
			deviceInfo.mode = WGPUCallbackMode_AllowSpontaneous;
			deviceInfo.userdata1 = request;
			deviceInfo.callback = [](WGPURequestDeviceStatus status, WGPUDevice device, WGPUStringView message, void* userdata, void*) {
				auto* request = static_cast<DeviceRequest*>(userdata);
				if (status != WGPURequestDeviceStatus_Success || !device)
				{
					FailRequest(request, std::string("the adapter gave no device: ") + std::string(View(message)));
					return;
				}
				std::unique_ptr<WebGpuDevice> created(new WebGpuDevice(request->Instance, request->Adapter, device, request->Surface, std::move(request->Selector),
					std::static_pointer_cast<Timeline>(request->Timeline)));
				DeviceCallback done = std::move(request->Done);
				delete request;
				done(std::move(created));
			};
			wgpuAdapterRequestDevice(adapter, &deviceDesc, deviceInfo);
		};
		wgpuInstanceRequestAdapter(request->Instance, &options, adapterInfo);
	}

	WebGpuDevice::WebGpuDevice(WGPUInstance instance, WGPUAdapter adapter, WGPUDevice device, WGPUSurface surface, std::string canvasSelector,
		std::shared_ptr<Timeline> timeline)
		: m_Instance(instance), m_Adapter(adapter), m_Device(device), m_Surface(surface), m_CanvasSelector(std::move(canvasSelector)), m_Thread(std::this_thread::get_id()),
		  m_Timeline(std::move(timeline))
	{
		m_Queue = wgpuDeviceGetQueue(m_Device);
		// Which adapter the browser gave: a CPU one (SwiftShader) draws the
		// same frames far slower, and a check that needs the GPU reads this.
		WGPUAdapterInfo info = WGPU_ADAPTER_INFO_INIT;
		if (wgpuAdapterGetInfo(m_Adapter, &info) == WGPUStatus_Success)
		{
			const char* type = info.adapterType == WGPUAdapterType_DiscreteGPU ? "a discrete GPU"
				: info.adapterType == WGPUAdapterType_IntegratedGPU			? "an integrated GPU"
				: info.adapterType == WGPUAdapterType_CPU					? "a CPU"
																				: "an unknown kind";
			m_AdapterDescription = std::string(View(info.vendor)) + " " + std::string(View(info.architecture));
			if (info.device.length > 0)
				m_AdapterDescription += " " + std::string(View(info.device));
			m_AdapterDescription += std::string(" (") + type + ")";
			HEARTH_LOG_INFO(LogWebGpu, "WebGPU adapter: vendor '{}', architecture '{}', device '{}' ({})", View(info.vendor), View(info.architecture),
				View(info.device), type);
			wgpuAdapterInfoFreeMembers(info);
		}
		m_Limits = WGPU_LIMITS_INIT;
		wgpuDeviceGetLimits(m_Device, &m_Limits);
		m_TextureFormatsTier1 = wgpuDeviceHasFeature(m_Device, WGPUFeatureName_TextureFormatsTier1);
		m_TextureCompressionBc = wgpuDeviceHasFeature(m_Device, WGPUFeatureName_TextureCompressionBC);
		m_TextureCompressionAstc = wgpuDeviceHasFeature(m_Device, WGPUFeatureName_TextureCompressionASTC);
		m_TimestampQuery = wgpuDeviceHasFeature(m_Device, WGPUFeatureName_TimestampQuery);
		HEARTH_LOG_INFO(LogWebGpu, "WebGPU features: texture-formats-tier1 {}, timestamp-query {}, texture-compression-bc {}, texture-compression-astc {}",
			m_TextureFormatsTier1 ? "yes" : "no", m_TimestampQuery ? "yes" : "no", m_TextureCompressionBc ? "yes" : "no", m_TextureCompressionAstc ? "yes" : "no");
		m_PushAlignment = std::max<uint32_t>(m_Limits.minStorageBufferOffsetAlignment, WebGpuCommandList::kMaxPushConstantBytes);

		WGPUBindGroupLayoutDescriptor emptyDesc = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
		emptyDesc.label = Label("Hearth empty group 0");
		m_EmptyLayout = wgpuDeviceCreateBindGroupLayout(m_Device, &emptyDesc);
		WGPUBindGroupDescriptor emptyGroup = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
		emptyGroup.layout = m_EmptyLayout;
		m_EmptyGroup = wgpuDeviceCreateBindGroup(m_Device, &emptyGroup);

		for (int compute = 0; compute < 2; ++compute)
		{
			WGPUBindGroupLayoutEntry entry = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
			entry.binding = 0;
			entry.visibility = compute ? WGPUShaderStage_Compute : (WGPUShaderStage_Vertex | WGPUShaderStage_Fragment);
			entry.buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
			entry.buffer.hasDynamicOffset = true;
			WGPUBindGroupLayoutDescriptor layoutDesc = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
			layoutDesc.label = Label(compute ? "Hearth push constants (compute)" : "Hearth push constants");
			layoutDesc.entryCount = 1;
			layoutDesc.entries = &entry;
			m_PushLayout[compute] = wgpuDeviceCreateBindGroupLayout(m_Device, &layoutDesc);
		}
		EnsurePushCapacity(64ull * m_PushAlignment);
	}

	WebGpuDevice::~WebGpuDevice()
	{
		for (auto& [key, group] : m_ResourceGroups)
			wgpuBindGroupRelease(group);
		for (auto& [key, sampler] : m_DefaultSamplers)
			wgpuSamplerRelease(sampler);
		for (auto& [key, layout] : m_GroupLayouts)
			if (layout)
				wgpuBindGroupLayoutRelease(layout);
		m_Buffers.ForEach([](BufferEntry& entry) {
			wgpuBufferDestroy(entry.Buffer);
			wgpuBufferRelease(entry.Buffer);
			if (entry.Edges)
			{
				wgpuBufferDestroy(entry.Edges);
				wgpuBufferRelease(entry.Edges);
			}
		});
		m_Textures.ForEach([](TextureEntry& entry) {
			if (entry.OwnsDefaultSampler && entry.DefaultSampler)
				wgpuSamplerRelease(entry.DefaultSampler);
			if (entry.View)
				wgpuTextureViewRelease(entry.View);
			if (entry.StorageView)
				wgpuTextureViewRelease(entry.StorageView);
			if (entry.Owned && entry.Texture)
			{
				wgpuTextureDestroy(entry.Texture);
				wgpuTextureRelease(entry.Texture);
			}
		});
		m_Samplers.ForEach([](SamplerEntry& entry) { wgpuSamplerRelease(entry.Sampler); });
		m_Shaders.ForEach([](ShaderEntry& entry) { wgpuShaderModuleRelease(entry.Module); });
		m_Pipelines.ForEach([](PipelineEntry& entry) {
			if (entry.Render)
				wgpuRenderPipelineRelease(entry.Render);
			if (entry.Compute)
				wgpuComputePipelineRelease(entry.Compute);
		});
		for (int i = 0; i < 2; ++i)
		{
			if (m_PushGroup[i])
				wgpuBindGroupRelease(m_PushGroup[i]);
			wgpuBindGroupLayoutRelease(m_PushLayout[i]);
		}
		if (m_PushBuffer)
		{
			wgpuBufferDestroy(m_PushBuffer);
			wgpuBufferRelease(m_PushBuffer);
		}
		if (m_SequenceEdges)
		{
			wgpuBufferDestroy(m_SequenceEdges);
			wgpuBufferRelease(m_SequenceEdges);
		}
		if (m_DepthCopyPipeline)
			wgpuRenderPipelineRelease(m_DepthCopyPipeline);
		if (m_DepthCopyLayout)
			wgpuBindGroupLayoutRelease(m_DepthCopyLayout);
		for (auto& [key, pipeline] : m_AreaClearPipelines)
			wgpuRenderPipelineRelease(pipeline);
		if (m_AreaClearLayout)
			wgpuBindGroupLayoutRelease(m_AreaClearLayout);
		wgpuBindGroupRelease(m_EmptyGroup);
		wgpuBindGroupLayoutRelease(m_EmptyLayout);
		wgpuQueueRelease(m_Queue);
		wgpuDeviceDestroy(m_Device);
		wgpuDeviceRelease(m_Device);
		if (m_Surface)
			wgpuSurfaceRelease(m_Surface);
		wgpuAdapterRelease(m_Adapter);
		wgpuInstanceRelease(m_Instance);
	}

	void WebGpuDevice::AssertDeviceThread(const char* what) const
	{
		(void)what;
		HEARTH_ASSERT(IsDeviceThread(), std::string(what) + " off the WebGPU device's thread (WebGPU objects belong to the thread that made the device)");
	}

	// ---- Buffers ----------------------------------------------------------------

	BufferHandle WebGpuDevice::CreateBuffer(const BufferDesc& desc, const char* debugName)
	{
		AssertDeviceThread("CreateBuffer");
		HEARTH_ASSERT(desc.Usage != BufferUsage::None, "a buffer needs a usage");
		// Every buffer is written through the queue and may be copied from,
		// but a readback destination: a mappable buffer allows nothing else.
		const bool readback = HasUsage(desc.Usage, BufferUsage::Readback);
		HEARTH_ASSERT(!readback || desc.Usage == (BufferUsage::Readback | BufferUsage::TransferDst) || desc.Usage == BufferUsage::Readback,
			"a Readback buffer is a copy destination only (WebGPU's mappable buffers allow nothing else)");
		WGPUBufferUsage usage = readback ? WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst
										 : WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc;
		if (HasUsage(desc.Usage, BufferUsage::Vertex))
			usage |= WGPUBufferUsage_Vertex;
		if (HasUsage(desc.Usage, BufferUsage::Index))
			usage |= WGPUBufferUsage_Index;
		if (HasUsage(desc.Usage, BufferUsage::Storage))
			usage |= WGPUBufferUsage_Storage;
		if (HasUsage(desc.Usage, BufferUsage::Indirect))
			usage |= WGPUBufferUsage_Indirect;
		WGPUBufferDescriptor bufferDesc = WGPU_BUFFER_DESCRIPTOR_INIT;
		bufferDesc.label = Label(debugName);
		bufferDesc.usage = usage;
		bufferDesc.size = (desc.Size + 3) & ~3ull;
		BufferEntry entry;
		entry.Buffer = wgpuDeviceCreateBuffer(m_Device, &bufferDesc);
		entry.Size = desc.Size;
		entry.Storage = HasUsage(desc.Usage, BufferUsage::Storage);
		entry.Indirect = HasUsage(desc.Usage, BufferUsage::Indirect);
		entry.Readback = readback;
		// A line pipeline draws an index buffer's edges, built from a copy.
		if (HasUsage(desc.Usage, BufferUsage::Index))
			entry.Shadow.resize((size_t)desc.Size, 0);
		if (!entry.Buffer)
		{
			HEARTH_LOG_ERROR(LogWebGpu, "buffer '{}' ({} bytes) was not created", debugName ? debugName : "", desc.Size);
			return {};
		}
		return m_Buffers.Add<BufferHandle>(entry);
	}

	void WebGpuDevice::DestroyBuffer(BufferHandle handle)
	{
		AssertDeviceThread("DestroyBuffer");
		BufferEntry* entry = m_Buffers.Get(handle);
		HEARTH_ASSERT(entry && !entry->Retiring, "destroying an invalid/stale RHI buffer");
		if (!entry || entry->Retiring)
			return;
		entry->Retiring = true;
		m_Retired.push_back({ Retired::Kind::Buffer, handle, LastSubmittedValue() + 1 });
	}

	void WebGpuDevice::SetBufferData(BufferHandle handle, const void* data, uint64_t size, uint64_t offset)
	{
		// Off the device's thread (a record worker) the bytes wait for the
		// device thread's next submit: WebGPU's queue is the device thread's.
		if (!IsDeviceThread())
		{
			PendingBufferWrite write;
			write.Handle = handle;
			write.Offset = offset;
			write.Bytes.assign(static_cast<const uint8_t*>(data), static_cast<const uint8_t*>(data) + size);
			std::lock_guard lock(m_PendingWritesMutex);
			m_PendingWrites.push_back(std::move(write));
			return;
		}
		// The queued writes were called first, so they land first.
		ApplyPendingBufferWrites();
		WriteBuffer(handle, data, size, offset);
	}

	void WebGpuDevice::ApplyPendingBufferWrites()
	{
		std::vector<PendingBufferWrite> writes;
		{
			std::lock_guard lock(m_PendingWritesMutex);
			writes.swap(m_PendingWrites);
		}
		for (const PendingBufferWrite& write : writes)
			WriteBuffer(write.Handle, write.Bytes.data(), write.Bytes.size(), write.Offset);
	}

	void WebGpuDevice::WriteBuffer(BufferHandle handle, const void* data, uint64_t size, uint64_t offset)
	{
		BufferEntry* entry = m_Buffers.Get(handle);
		if (!entry || entry->Retiring)
		{
			HEARTH_LOG_ERROR(LogWebGpu, "SetBufferData on an invalid or destroyed buffer");
			return;
		}
		if ((size % 4) != 0 || (offset % 4) != 0)
		{
			HEARTH_LOG_ERROR(LogWebGpu, "SetBufferData of {} bytes at {}: WebGPU writes 4-byte multiples only - not written", size, offset);
			return;
		}
		if (offset + size > entry->Size + 3)
		{
			HEARTH_LOG_ERROR(LogWebGpu, "SetBufferData past the buffer's {} bytes - not written", entry->Size);
			return;
		}
		wgpuQueueWriteBuffer(m_Queue, entry->Buffer, offset, data, (size_t)size);
		if (!entry->Shadow.empty())
		{
			std::memcpy(entry->Shadow.data() + offset, data, (size_t)std::min<uint64_t>(size, entry->Shadow.size() - offset));
			++entry->Version;
		}
	}

	WGPUBuffer WebGpuDevice::EdgesOf(BufferEntry& entry)
	{
		if (entry.Edges && entry.EdgesVersion == entry.Version)
			return entry.Edges;
		if (entry.Edges)
		{
			wgpuBufferDestroy(entry.Edges);
			wgpuBufferRelease(entry.Edges);
		}
		const size_t triangles = entry.Shadow.size() / (3 * sizeof(uint32_t));
		const auto* indices = reinterpret_cast<const uint32_t*>(entry.Shadow.data());
		std::vector<uint32_t> edges(std::max<size_t>(triangles, 1) * 6, 0);
		for (size_t t = 0; t < triangles; ++t)
		{
			const uint32_t a = indices[3 * t], b = indices[3 * t + 1], c = indices[3 * t + 2];
			const uint32_t edge[6] = { a, b, b, c, c, a };
			std::memcpy(&edges[6 * t], edge, sizeof edge);
		}
		WGPUBufferDescriptor desc = WGPU_BUFFER_DESCRIPTOR_INIT;
		desc.label = Label("Hearth line edges");
		desc.usage = WGPUBufferUsage_Index | WGPUBufferUsage_CopyDst;
		desc.size = edges.size() * sizeof(uint32_t);
		entry.Edges = wgpuDeviceCreateBuffer(m_Device, &desc);
		wgpuQueueWriteBuffer(m_Queue, entry.Edges, 0, edges.data(), desc.size);
		entry.EdgesVersion = entry.Version;
		return entry.Edges;
	}

	WGPUBuffer WebGpuDevice::SequenceEdges(uint32_t vertices)
	{
		if (m_SequenceEdges && m_SequenceVertices >= vertices)
			return m_SequenceEdges;
		if (m_SequenceEdges)
		{
			wgpuBufferDestroy(m_SequenceEdges);
			wgpuBufferRelease(m_SequenceEdges);
		}
		m_SequenceVertices = std::max(vertices, 2 * m_SequenceVertices);
		m_SequenceVertices += (3 - m_SequenceVertices % 3) % 3;
		std::vector<uint32_t> edges((size_t)m_SequenceVertices * 2);
		for (uint32_t t = 0; t < m_SequenceVertices / 3; ++t)
		{
			const uint32_t a = 3 * t, edge[6] = { a, a + 1, a + 1, a + 2, a + 2, a };
			std::memcpy(&edges[6 * t], edge, sizeof edge);
		}
		WGPUBufferDescriptor desc = WGPU_BUFFER_DESCRIPTOR_INIT;
		desc.label = Label("Hearth sequential line edges");
		desc.usage = WGPUBufferUsage_Index | WGPUBufferUsage_CopyDst;
		desc.size = edges.size() * sizeof(uint32_t);
		m_SequenceEdges = wgpuDeviceCreateBuffer(m_Device, &desc);
		wgpuQueueWriteBuffer(m_Queue, m_SequenceEdges, 0, edges.data(), desc.size);
		return m_SequenceEdges;
	}

	void WebGpuDevice::UploadBufferViaStaging(BufferHandle handle, const void* data, uint64_t size)
	{
		SetBufferData(handle, data, size, 0);
	}

	uint32_t WebGpuDevice::GetBindlessIndex(BufferHandle)
	{
		return ~0u;
	}

	// ---- Textures ---------------------------------------------------------------

	uint32_t WebGpuDevice::AllocateBindlessIndex()
	{
		if (!m_FreeBindless.empty())
		{
			const uint32_t index = m_FreeBindless.back();
			m_FreeBindless.pop_back();
			return index;
		}
		return m_NextBindless++;
	}

	void WebGpuDevice::WriteTextureLevels(WGPUTexture texture, Format format, uint32_t width, uint32_t height,
		const std::vector<std::vector<uint8_t>>& levels)
	{
		const FormatBlock block = BlockOf(format);
		for (uint32_t mip = 0; mip < levels.size(); ++mip)
		{
			const uint32_t w = std::max(width >> mip, 1u), h = std::max(height >> mip, 1u);
			const uint64_t expected = block.LevelBytes(w, h);
			if (levels[mip].size() < expected)
			{
				HEARTH_LOG_ERROR(LogWebGpu, "texture level {} holds {} bytes of the {} a {}x{} level needs - not written", mip, levels[mip].size(), expected, w, h);
				continue;
			}
			WGPUTexelCopyTextureInfo dst = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
			dst.texture = texture;
			dst.mipLevel = mip;
			WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
			layout.bytesPerRow = (uint32_t)block.RowBytes(w);
			layout.rowsPerImage = block.Rows(h);
			const WGPUExtent3D size{ WholeBlocks(w, block.Width), WholeBlocks(h, block.Height), 1 };
			wgpuQueueWriteTexture(m_Queue, &dst, levels[mip].data(), (size_t)expected, &layout, &size);
		}
	}

	TextureHandle WebGpuDevice::CreateTexture(const TextureDesc& desc, const void* initialData, uint64_t dataSize, const char* debugName)
	{
		AssertDeviceThread("CreateTexture");
		const bool colourTarget = HasUsage(desc.Usage, TextureUsage::ColorTarget);
		const bool depthTarget = HasUsage(desc.Usage, TextureUsage::DepthTarget);
		HEARTH_ASSERT(!(colourTarget && depthTarget), "a render target is colour or depth, not both");
		const WGPUTextureFormat format = ToWgpu(desc.PixelFormat);
		if (format == WGPUTextureFormat_Undefined || !SupportsFormat(desc.PixelFormat, desc.Usage))
		{
			if (desc.PixelFormat == Format::R16G16_UNORM && !m_TextureFormatsTier1)
				LogOnce(s_Rg16Notice, "R16G16_UNORM (the adapter has no texture-formats-tier1)");
			HEARTH_LOG_ERROR(LogWebGpu, "texture '{}': format {} cannot be made for usage {:#x} on this adapter - not created", debugName ? debugName : "",
				(uint32_t)desc.PixelFormat, (uint32_t)desc.Usage);
			return {};
		}
		if (const FormatBlock block = BlockOf(desc.PixelFormat); desc.Width % block.Width != 0 || desc.Height % block.Height != 0)
		{
			HEARTH_LOG_ERROR(LogWebGpu, "texture '{}': WebGPU makes a block-compressed texture only in whole {}x{} blocks, not {}x{} - not created",
				debugName ? debugName : "", block.Width, block.Height, desc.Width, desc.Height);
			return {};
		}
		const uint32_t mips = std::max(desc.MipLevels, 1u);
		WGPUTextureDescriptor textureDesc = WGPU_TEXTURE_DESCRIPTOR_INIT;
		textureDesc.label = Label(debugName);
		// Sampled always (the binding a slot names); uploads land through a
		// copy.
		textureDesc.usage = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst;
		if (HasUsage(desc.Usage, TextureUsage::CopySrc))
			textureDesc.usage |= WGPUTextureUsage_CopySrc;
		if (colourTarget || depthTarget)
			textureDesc.usage |= WGPUTextureUsage_RenderAttachment;
		if (HasUsage(desc.Usage, TextureUsage::Storage))
			textureDesc.usage |= WGPUTextureUsage_StorageBinding;
		HEARTH_ASSERT(!desc.Cube || (desc.Width == desc.Height && !depthTarget), "a cube is a square colour texture");
		HEARTH_ASSERT(desc.ArrayLayers >= 1, "a texture has at least one layer");
		HEARTH_ASSERT(desc.Depth >= 1, "a texture has at least one slice");
		const bool volume = desc.Depth > 1;
		HEARTH_ASSERT(!volume || (!desc.Cube && desc.ArrayLayers == 1 && !colourTarget && !depthTarget),
			"a 3D texture is one sampled volume: no cube, no array, no attachment");
		HEARTH_ASSERT(!volume || !initialData, "a 3D texture's levels are written with SetTextureSubresource");
		const uint32_t layers = volume ? 1u : desc.Layers();
		textureDesc.dimension = volume ? WGPUTextureDimension_3D : WGPUTextureDimension_2D;
		textureDesc.size = { desc.Width, desc.Height, volume ? desc.Depth : layers };
		textureDesc.format = format;
		textureDesc.mipLevelCount = mips;
		TextureEntry entry;
		entry.Texture = wgpuDeviceCreateTexture(m_Device, &textureDesc);
		if (!entry.Texture)
		{
			HEARTH_LOG_ERROR(LogWebGpu, "texture '{}' was not created", debugName ? debugName : "");
			return {};
		}
		// The default view is the whole texture.
		entry.Dimension = volume ? TextureDimension::Texture3D
			: desc.Cube ? (desc.ArrayLayers > 1 ? TextureDimension::CubeArray : TextureDimension::Cube)
			: (desc.ArrayLayers > 1 ? TextureDimension::Texture2DArray : TextureDimension::Texture2D);
		WGPUTextureViewDescriptor viewDesc = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
		viewDesc.dimension = ToWgpuViewDimension(entry.Dimension);
		viewDesc.arrayLayerCount = layers;
		entry.View = wgpuTextureCreateView(entry.Texture, &viewDesc);
		if (HasUsage(desc.Usage, TextureUsage::Storage)
			&& (entry.Dimension == TextureDimension::Texture2D || entry.Dimension == TextureDimension::Texture3D))
		{
			WGPUTextureViewDescriptor storageDesc = viewDesc;
			storageDesc.mipLevelCount = 1;
			storageDesc.arrayLayerCount = 1;
			entry.StorageView = wgpuTextureCreateView(entry.Texture, &storageDesc);
		}
		entry.Layers = layers;
		entry.Width = desc.Width;
		entry.Height = desc.Height;
		entry.Depth = volume ? desc.Depth : 1u;
		entry.MipLevels = mips;
		entry.PixelFormat = desc.PixelFormat;
		entry.Owned = true;
		entry.BindlessIndex = AllocateBindlessIndex();
		// The Vulkan descriptor's sampler: a single level filters as the
		// desc says, depth never, a mip chain, a cube, an array or a volume
		// linearly through its levels; all clamp.
		entry.DefaultLinear = !depthTarget && (mips > 1 || desc.Cube || desc.ArrayLayers > 1 || volume || desc.Sampler == SamplerKind::Linear);
		entry.DefaultSampler = DefaultSampler(entry.DefaultLinear, false, mips > 1);

		if (initialData && dataSize > 0)
		{
			std::vector<std::vector<uint8_t>> levels;
			levels.emplace_back(static_cast<const uint8_t*>(initialData), static_cast<const uint8_t*>(initialData) + dataSize);
			if (mips > 1)
			{
				const bool rgba8 = desc.PixelFormat == Format::R8G8B8A8_UNORM || desc.PixelFormat == Format::R8G8B8A8_SRGB
					|| desc.PixelFormat == Format::B8G8R8A8_UNORM || desc.PixelFormat == Format::B8G8R8A8_SRGB;
				if (rgba8)
				{
					for (uint32_t mip = 1; mip < mips; ++mip)
						levels.push_back(HalveRgba8(levels.back(), std::max(desc.Width >> (mip - 1), 1u), std::max(desc.Height >> (mip - 1), 1u), IsSrgb(desc.PixelFormat)));
				}
				else
				{
					HEARTH_LOG_ERROR(LogWebGpu, "texture '{}': mips are generated for 8-bit RGBA/BGRA formats only - levels 1..{} left unwritten",
						debugName ? debugName : "", mips - 1);
				}
			}
			WriteTextureLevels(entry.Texture, desc.PixelFormat, desc.Width, desc.Height, levels);
		}
		return m_Textures.Add<TextureHandle>(entry);
	}

	TextureHandle WebGpuDevice::CreateTextureFromBakedMips(uint32_t width, uint32_t height,
		const std::vector<std::vector<uint8_t>>& mipLevels, Format format, const char* debugName, uint32_t firstMipCount)
	{
		if (firstMipCount > 0 && firstMipCount < mipLevels.size())
		{
			if (IsBlockCompressed(format))
			{
				HEARTH_LOG_ERROR(LogWebGpu, "texture '{}': a block-compressed chain uploads whole, not its {} coarsest levels - not created",
					debugName ? debugName : "", firstMipCount);
				return {};
			}
			// The resident prefix, and each finer level the finest resident
			// one repeated (every texel of a level is a 2x2 block of the next
			// finer one), so every level holds valid texels.
			const uint32_t texelBytes = TexelBytes(format);
			std::vector<std::vector<uint8_t>> filled = mipLevels;
			for (size_t level = mipLevels.size() - firstMipCount; level-- > 0;)
			{
				const uint32_t w = std::max(width >> level, 1u), h = std::max(height >> level, 1u);
				const uint32_t cw = std::max(width >> (level + 1), 1u), ch = std::max(height >> (level + 1), 1u);
				const std::vector<uint8_t>& coarse = filled[level + 1];
				std::vector<uint8_t>& fine = filled[level];
				fine.assign((size_t)w * h * texelBytes, 0);
				for (uint32_t y = 0; y < h; ++y)
					for (uint32_t x = 0; x < w; ++x)
						std::memcpy(&fine[((size_t)y * w + x) * texelBytes],
							&coarse[((size_t)std::min(y / 2, ch - 1) * cw + std::min(x / 2, cw - 1)) * texelBytes], texelBytes);
			}
			return CreateTextureFromBakedMips(width, height, filled, format, debugName, 0);
		}
		AssertDeviceThread("CreateTextureFromBakedMips");
		const uint32_t fullChain = (uint32_t)std::bit_width(std::max(width, height));
		if (mipLevels.size() > fullChain)
		{
			HEARTH_LOG_ERROR(LogWebGpu, "texture '{}': {} levels for a {}x{} texture (a full chain is {}) - not created",
				debugName ? debugName : "", mipLevels.size(), width, height, fullChain);
			return {};
		}
		TextureDesc desc;
		desc.PixelFormat = format;
		desc.Width = width;
		desc.Height = height;
		desc.MipLevels = (uint32_t)std::max<size_t>(mipLevels.size(), 1);
		const TextureHandle handle = CreateTexture(desc, nullptr, 0, debugName);
		if (TextureEntry* entry = m_Textures.Get(handle))
		{
			WriteTextureLevels(entry->Texture, entry->PixelFormat, width, height, mipLevels);
			// A material texture: trilinear, anisotropic and repeating.
			entry->DefaultLinear = true;
			entry->DefaultSampler = DefaultSampler(true, true, true);
		}
		return handle;
	}

	TextureHandle WebGpuDevice::CreateTextureFromNativeImage(void* nativeImage, uint32_t width, uint32_t height, Format format)
	{
		AssertDeviceThread("CreateTextureFromNativeImage");
		HEARTH_ASSERT(nativeImage, "wrapping a null texture");
		TextureEntry entry;
		entry.Texture = static_cast<WGPUTexture>(nativeImage);
		entry.View = wgpuTextureCreateView(entry.Texture, nullptr);
		entry.Width = width;
		entry.Height = height;
		entry.PixelFormat = format;
		entry.BindlessIndex = AllocateBindlessIndex();
		entry.DefaultLinear = true;
		entry.DefaultSampler = DefaultSampler(true, false, false);
		return m_Textures.Add<TextureHandle>(entry);
	}

	TextureHandle WebGpuDevice::AdoptExternalImage(void* nativeImage)
	{
		AssertDeviceThread("AdoptExternalImage");
		const TextureHandle handle = m_Textures.Add<TextureHandle>(TextureEntry{});
		if (nativeImage)
			RetargetAdoptedTexture(handle, static_cast<WGPUTexture>(nativeImage));
		return handle;
	}

	void WebGpuDevice::RetargetAdoptedTexture(TextureHandle handle, WGPUTexture texture)
	{
		AssertDeviceThread("RetargetAdoptedTexture");
		TextureEntry* entry = m_Textures.Get(handle);
		HEARTH_ASSERT(entry && !entry->Owned, "retargeting a texture the device owns");
		if (!entry || entry->Owned)
			return;
		ForgetResourceGroups(entry->View);
		if (entry->View)
			wgpuTextureViewRelease(entry->View);
		entry->Texture = texture;
		entry->View = texture ? wgpuTextureCreateView(texture, nullptr) : nullptr;
		entry->Width = texture ? wgpuTextureGetWidth(texture) : 0;
		entry->Height = texture ? wgpuTextureGetHeight(texture) : 0;
		entry->PixelFormat = texture ? FromWgpu(wgpuTextureGetFormat(texture)) : Format::Undefined;
	}

	void WebGpuDevice::DestroyTexture(TextureHandle handle)
	{
		AssertDeviceThread("DestroyTexture");
		TextureEntry* entry = m_Textures.Get(handle);
		HEARTH_ASSERT(entry && !entry->Retiring, "destroying an invalid/stale RHI texture");
		if (!entry || entry->Retiring)
			return;
		HEARTH_ASSERT(entry->ViewCount == 0, "a texture destroyed before its views");
		entry->Retiring = true;
		if (TextureEntry* parent = IsValid(entry->Parent) ? m_Textures.Get(entry->Parent) : nullptr)
			--parent->ViewCount;
		m_Retired.push_back({ Retired::Kind::Texture, handle, LastSubmittedValue() + 1 });
	}

	TextureHandle WebGpuDevice::CreateTextureView(TextureHandle texture, const TextureViewDesc& desc, const char* debugName)
	{
		AssertDeviceThread("CreateTextureView");
		TextureEntry* parent = m_Textures.Get(texture);
		HEARTH_ASSERT(parent && parent->Owned && !parent->Retiring, "a view is of a live texture the device made");
		if (!parent || !parent->Owned || parent->Retiring)
			return {};
		const bool parentCube = parent->Dimension == TextureDimension::Cube || parent->Dimension == TextureDimension::CubeArray;
		// A 3D texture is seen as a volume only (WebGPU has no 2D view of a
		// 3D texture's slices).
		const bool volume = parent->Dimension == TextureDimension::Texture3D;
		bool shapeOk = false;
		switch (desc.Dimension)
		{
		case TextureDimension::Texture2D: shapeOk = !volume && desc.LayerCount == 1; break;
		case TextureDimension::Texture2DArray: shapeOk = !volume; break;
		case TextureDimension::Cube: shapeOk = parentCube && desc.BaseLayer % 6 == 0 && desc.LayerCount == 6; break;
		case TextureDimension::CubeArray: shapeOk = parentCube && desc.BaseLayer % 6 == 0 && desc.LayerCount % 6 == 0; break;
		case TextureDimension::Texture3D: shapeOk = volume && desc.BaseLayer == 0 && desc.LayerCount == 1; break;
		}
		const bool inRange = desc.MipCount >= 1 && desc.BaseMip + desc.MipCount <= parent->MipLevels && desc.LayerCount >= 1
			&& desc.BaseLayer + desc.LayerCount <= parent->Layers && shapeOk;
		HEARTH_ASSERT(inRange, "a view's mips and layers lie inside its texture (a cube view is six faces of a cube from a multiple of six, a cube "
							   "array's a multiple of six, a 2D view one layer, a 3D texture's view 3D)");
		if (!inRange)
		{
			HEARTH_LOG_ERROR(LogWebGpu, "texture view '{}' refused: mips {}+{}, layers {}+{} of a texture of {} mips and {} layers", debugName ? debugName : "",
				desc.BaseMip, desc.MipCount, desc.BaseLayer, desc.LayerCount, parent->MipLevels, parent->Layers);
			return {};
		}
		WGPUTextureViewDescriptor viewDesc = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
		viewDesc.label = Label(debugName);
		viewDesc.dimension = ToWgpuViewDimension(desc.Dimension);
		viewDesc.baseMipLevel = desc.BaseMip;
		viewDesc.mipLevelCount = desc.MipCount;
		viewDesc.baseArrayLayer = desc.BaseLayer;
		viewDesc.arrayLayerCount = desc.LayerCount;
		TextureEntry entry;
		entry.Texture = parent->Texture;
		entry.View = wgpuTextureCreateView(parent->Texture, &viewDesc);
		if (!entry.View)
		{
			HEARTH_LOG_ERROR(LogWebGpu, "texture view '{}' was not created", debugName ? debugName : "");
			return {};
		}
		entry.Width = std::max(parent->Width >> desc.BaseMip, 1u);
		entry.Height = std::max(parent->Height >> desc.BaseMip, 1u);
		entry.Depth = volume ? std::max(parent->Depth >> desc.BaseMip, 1u) : 1u;
		entry.MipLevels = desc.MipCount;
		entry.Layers = desc.LayerCount;
		entry.PixelFormat = parent->PixelFormat;
		entry.Dimension = desc.Dimension;
		entry.BaseMip = desc.BaseMip;
		entry.BaseLayer = desc.BaseLayer;
		entry.Owned = false;
		entry.BindlessIndex = AllocateBindlessIndex();
		// A view samples through its image's levels; depth never filters.
		entry.DefaultLinear = parent->PixelFormat != Format::D32_SFLOAT;
		entry.DefaultSampler = DefaultSampler(entry.DefaultLinear, false, true);
		entry.Parent = texture;
		++parent->ViewCount;
		return m_Textures.Add<TextureHandle>(entry);
	}

	void WebGpuDevice::SetTextureSubresource(TextureHandle handle, uint32_t mip, uint32_t layer, const void* data, uint64_t size)
	{
		AssertDeviceThread("SetTextureSubresource");
		const TextureEntry* entry = m_Textures.Get(handle);
		HEARTH_ASSERT(entry && entry->Owned, "SetTextureSubresource on a texture the device did not make (or a view)");
		if (!entry || !entry->Owned)
			return;
		const uint32_t width = std::max(entry->Width >> mip, 1u);
		const uint32_t height = std::max(entry->Height >> mip, 1u);
		// A 3D texture's level is written whole: every slice, in order.
		const uint32_t slices = std::max(entry->Depth >> mip, 1u);
		const FormatBlock block = BlockOf(entry->PixelFormat);
		const uint64_t levelBytes = IsDepthFormat(entry->PixelFormat) ? 0 : block.LevelBytes(width, height, slices);
		if (mip >= entry->MipLevels || layer >= entry->Layers || levelBytes == 0 || size != levelBytes)
		{
			HEARTH_LOG_ERROR(LogWebGpu, "SetTextureSubresource refused: mip {} layer {}, {} bytes (the level is {}x{}x{}, {} bytes, {} mips, {} layers)",
				mip, layer, size, width, height, slices, levelBytes, entry->MipLevels, entry->Layers);
			return;
		}
		WGPUTexelCopyTextureInfo destination = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
		destination.texture = entry->Texture;
		destination.mipLevel = mip;
		destination.origin = { 0, 0, layer };
		WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
		layout.bytesPerRow = (uint32_t)block.RowBytes(width);
		layout.rowsPerImage = block.Rows(height);
		const WGPUExtent3D extent{ WholeBlocks(width, block.Width), WholeBlocks(height, block.Height), slices };
		wgpuQueueWriteTexture(m_Queue, &destination, data, (size_t)size, &layout, &extent);
	}

	void WebGpuDevice::SetTextureRegion(TextureHandle handle, uint32_t mip, uint32_t layer, uint32_t x, uint32_t y, uint32_t width, uint32_t height,
		const void* data, uint64_t size)
	{
		AssertDeviceThread("SetTextureRegion");
		const TextureEntry* entry = m_Textures.Get(handle);
		HEARTH_ASSERT(entry && entry->Owned, "SetTextureRegion on a texture the device did not make (or a view)");
		if (!entry || !entry->Owned)
			return;
		const uint32_t levelWidth = std::max(entry->Width >> mip, 1u);
		const uint32_t levelHeight = std::max(entry->Height >> mip, 1u);
		const FormatBlock block = BlockOf(entry->PixelFormat);
		if (mip >= entry->MipLevels || layer >= entry->Layers || entry->Depth > 1 || block.Bytes == 0 || IsDepthFormat(entry->PixelFormat)
			|| !block.HoldsRegion(levelWidth, levelHeight, x, y, width, height) || size != block.LevelBytes(width, height))
		{
			HEARTH_LOG_ERROR(LogWebGpu, "SetTextureRegion refused: mip {} layer {}, {}x{} at ({}, {}), {} bytes (the level is {}x{} in {}x{} blocks of {} bytes, {} mips, {} layers, depth {})",
				mip, layer, width, height, x, y, size, levelWidth, levelHeight, block.Width, block.Height, block.Bytes, entry->MipLevels, entry->Layers, entry->Depth);
			return;
		}
		// The queue's write takes rows at any pitch (the 256-byte rule is
		// a buffer copy's), so the tight rows go as they are.
		WGPUTexelCopyTextureInfo destination = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
		destination.texture = entry->Texture;
		destination.mipLevel = mip;
		destination.origin = { x, y, layer };
		WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
		layout.bytesPerRow = (uint32_t)block.RowBytes(width);
		layout.rowsPerImage = block.Rows(height);
		const WGPUExtent3D extent{ WholeBlocks(width, block.Width), WholeBlocks(height, block.Height), 1 };
		wgpuQueueWriteTexture(m_Queue, &destination, data, (size_t)size, &layout, &extent);
	}

	void WebGpuDevice::SetTextureData(TextureHandle handle, const void* data, uint64_t size)
	{
		AssertDeviceThread("SetTextureData");
		TextureEntry* entry = m_Textures.Get(handle);
		if (!entry || !entry->Texture)
		{
			HEARTH_LOG_ERROR(LogWebGpu, "SetTextureData on an invalid texture");
			return;
		}
		std::vector<std::vector<uint8_t>> levels(1);
		levels[0].assign(static_cast<const uint8_t*>(data), static_cast<const uint8_t*>(data) + size);
		WriteTextureLevels(entry->Texture, entry->PixelFormat, entry->Width, entry->Height, levels);
	}

	void WebGpuDevice::UpdateTextureBakedMips(TextureHandle handle, const std::vector<std::vector<uint8_t>>& mipLevels)
	{
		AssertDeviceThread("UpdateTextureBakedMips");
		TextureEntry* entry = m_Textures.Get(handle);
		if (!entry || !entry->Texture)
		{
			HEARTH_LOG_ERROR(LogWebGpu, "UpdateTextureBakedMips on an invalid texture");
			return;
		}
		if (mipLevels.size() > entry->MipLevels)
			HEARTH_LOG_ERROR(LogWebGpu, "{} levels for a texture of {}: the extra levels are dropped", mipLevels.size(), entry->MipLevels);
		const std::vector<std::vector<uint8_t>> levels(mipLevels.begin(), mipLevels.begin() + std::min<size_t>(mipLevels.size(), entry->MipLevels));
		WriteTextureLevels(entry->Texture, entry->PixelFormat, entry->Width, entry->Height, levels);
	}

	void WebGpuDevice::UploadTextureMip(TextureHandle handle, uint32_t mip, const std::vector<uint8_t>& pixels)
	{
		AssertDeviceThread("UploadTextureMip");
		SetTextureSubresource(handle, mip, 0, pixels.data(), pixels.size());
	}

	void WebGpuDevice::CopyTextureLevels(TextureHandle src, uint32_t srcMip, TextureHandle dst, uint32_t dstMip, uint32_t mipCount)
	{
		AssertDeviceThread("CopyTextureLevels");
		const TextureEntry* from = m_Textures.Get(src);
		const TextureEntry* to = m_Textures.Get(dst);
		const char* refusal = nullptr;
		if (!from || !to || !from->Owned || !to->Owned || from->Retiring || to->Retiring || from == to)
			refusal = "two different textures the device made";
		else if (from->PixelFormat != to->PixelFormat || IsDepthFormat(from->PixelFormat) || from->Layers != to->Layers)
			refusal = "colour textures of one format and one number of layers";
		else if (from->Dimension == TextureDimension::Texture3D || to->Dimension == TextureDimension::Texture3D)
			refusal = "no 3D texture";
		else if (!(wgpuTextureGetUsage(from->Texture) & WGPUTextureUsage_CopySrc))
			refusal = "a source made with CopySrc";
		else if (mipCount == 0 || srcMip + mipCount > from->MipLevels || dstMip + mipCount > to->MipLevels)
			refusal = "levels both have";
		else
			for (uint32_t i = 0; i < mipCount && !refusal; ++i)
				if (std::max(from->Width >> (srcMip + i), 1u) != std::max(to->Width >> (dstMip + i), 1u)
					|| std::max(from->Height >> (srcMip + i), 1u) != std::max(to->Height >> (dstMip + i), 1u))
					refusal = "levels of the same size";
		if (refusal)
		{
			HEARTH_LOG_ERROR(LogWebGpu, "CopyTextureLevels refused ({} levels, {} to {}): it takes {}", mipCount, srcMip, dstMip, refusal);
			return;
		}
		const FormatBlock block = BlockOf(from->PixelFormat);
		WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(m_Device, nullptr);
		for (uint32_t i = 0; i < mipCount; ++i)
		{
			WGPUTexelCopyTextureInfo source = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
			source.texture = from->Texture;
			source.mipLevel = srcMip + i;
			WGPUTexelCopyTextureInfo destination = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
			destination.texture = to->Texture;
			destination.mipLevel = dstMip + i;
			const WGPUExtent3D size{ WholeBlocks(std::max(from->Width >> (srcMip + i), 1u), block.Width),
				WholeBlocks(std::max(from->Height >> (srcMip + i), 1u), block.Height), from->Layers };
			wgpuCommandEncoderCopyTextureToTexture(encoder, &source, &destination, &size);
		}
		// The queue runs its writes and submissions in call order.
		WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
		wgpuCommandEncoderRelease(encoder);
		wgpuQueueSubmit(m_Queue, 1, &commands);
		wgpuCommandBufferRelease(commands);
	}

	void WebGpuDevice::SetTextureSampler(TextureHandle texture, SamplerHandle sampler, TextureState)
	{
		AssertDeviceThread("SetTextureSampler");
		TextureEntry* entry = m_Textures.Get(texture);
		const SamplerEntry* samplerEntry = m_Samplers.Get(sampler);
		HEARTH_ASSERT(entry && samplerEntry, "SetTextureSampler on a dead texture or sampler");
		if (!entry || !samplerEntry)
			return;
		wgpuSamplerAddRef(samplerEntry->Sampler);
		if (entry->OwnsDefaultSampler && entry->DefaultSampler)
			wgpuSamplerRelease(entry->DefaultSampler);
		entry->DefaultSampler = samplerEntry->Sampler;
		entry->DefaultLinear = samplerEntry->Linear;
		entry->DefaultCompare = samplerEntry->Compare;
		entry->OwnsDefaultSampler = true;
	}

	uint32_t WebGpuDevice::GetBindlessIndex(TextureHandle handle)
	{
		detail::NoteBindlessUnsupported();
		const TextureEntry* entry = m_Textures.Get(handle);
		return entry ? entry->BindlessIndex : ~0u;
	}

	WGPUSampler WebGpuDevice::DefaultSampler(bool linear, bool repeat, bool mipmaps)
	{
		const uint32_t key = (linear ? 1u : 0u) | (repeat ? 2u : 0u) | (mipmaps ? 4u : 0u);
		WGPUSampler& sampler = m_DefaultSamplers[key];
		if (!sampler)
		{
			WGPUSamplerDescriptor desc = WGPU_SAMPLER_DESCRIPTOR_INIT;
			desc.label = Label("Hearth default sampler");
			const WGPUAddressMode address = repeat ? WGPUAddressMode_Repeat : WGPUAddressMode_ClampToEdge;
			desc.addressModeU = desc.addressModeV = desc.addressModeW = address;
			desc.magFilter = desc.minFilter = linear ? WGPUFilterMode_Linear : WGPUFilterMode_Nearest;
			desc.mipmapFilter = linear && mipmaps ? WGPUMipmapFilterMode_Linear : WGPUMipmapFilterMode_Nearest;
			// Without mipmaps a sampler reads level 0 only.
			desc.lodMaxClamp = mipmaps ? 32.0f : 0.0f;
			desc.maxAnisotropy = linear && repeat && mipmaps ? 16 : 1;
			sampler = wgpuDeviceCreateSampler(m_Device, &desc);
		}
		return sampler;
	}

	uint32_t WebGpuDevice::ResourceSetCapacity(const ResourceSlot& slot)
	{
		return slot.Capacity;
	}

	uint32_t WebGpuDevice::ResourceSetEntry(TextureHandle, SamplerHandle, uint32_t position)
	{
		return position;
	}

	bool WebGpuDevice::SupportsFormat(Format format, TextureUsage usage) const
	{
		// WebGPU's format table: which formats render, store and copy (every
		// one here samples).
		bool render = true, storage = false, copyDst = true;
		switch (format)
		{
		case Format::R8G8B8A8_UNORM:
		case Format::R16G16B16A16_SFLOAT:
		case Format::R32_SFLOAT:
		case Format::R32G32_SFLOAT:
		case Format::R32G32B32A32_SFLOAT: storage = true; break;
		case Format::R8G8B8A8_SRGB:
		case Format::B8G8R8A8_UNORM:
		case Format::B8G8R8A8_SRGB:
		case Format::R8_UNORM:
		case Format::R16G16_SFLOAT: break;
		case Format::R16G16_UNORM:
			if (!m_TextureFormatsTier1)
				return false;
			storage = true;
			break;
		case Format::BC7_UNORM:
		case Format::BC7_SRGB:
		case Format::BC5_UNORM:
		case Format::BC4_UNORM:
			if (!m_TextureCompressionBc)
				return false;
			render = false;
			break;
		case Format::ASTC_4x4_UNORM:
		case Format::ASTC_4x4_SRGB:
			if (!m_TextureCompressionAstc)
				return false;
			render = false;
			break;
		case Format::D32_SFLOAT:
			// A depth texture takes no queue upload (a texture-to-texture
			// copy, whole, still lands).
			copyDst = true;
			break;
		default: return false;
		}
		const bool depth = format == Format::D32_SFLOAT;
		if (HasUsage(usage, TextureUsage::ColorTarget) && (!render || depth))
			return false;
		if (HasUsage(usage, TextureUsage::DepthTarget) && !depth)
			return false;
		if (HasUsage(usage, TextureUsage::Storage) && !storage)
			return false;
		if (HasUsage(usage, TextureUsage::CopyDst) && !copyDst)
			return false;
		return true;
	}

	DeviceLimits WebGpuDevice::GetLimits() const
	{
		DeviceLimits limits;
		limits.SampledTexturesPerStage = m_Limits.maxSampledTexturesPerShaderStage;
		limits.SamplersPerStage = m_Limits.maxSamplersPerShaderStage;
		limits.StorageBuffersPerStage = m_Limits.maxStorageBuffersPerShaderStage;
		limits.StorageTexturesPerStage = m_Limits.maxStorageTexturesPerShaderStage;
		limits.PushConstantBytes = WebGpuCommandList::kMaxPushConstantBytes;
		limits.CopyRowPitchAlignment = 256;
		limits.LineFill = true;
		return limits;
	}

	WGPUTexture WebGpuDevice::GetTexture(TextureHandle handle) const
	{
		const TextureEntry* entry = m_Textures.Get(handle);
		return entry ? entry->Texture : nullptr;
	}

	WGPUTextureView WebGpuDevice::GetTextureView(TextureHandle handle) const
	{
		const TextureEntry* entry = m_Textures.Get(handle);
		return entry ? entry->View : nullptr;
	}

	// ---- Samplers ---------------------------------------------------------------

	SamplerHandle WebGpuDevice::CreateSampler(const SamplerDesc& desc, const char* debugName)
	{
		AssertDeviceThread("CreateSampler");
		WGPUSamplerDescriptor samplerDesc = WGPU_SAMPLER_DESCRIPTOR_INIT;
		samplerDesc.label = Label(debugName);
		const WGPUAddressMode address = desc.Repeat ? WGPUAddressMode_Repeat : WGPUAddressMode_ClampToEdge;
		samplerDesc.addressModeU = samplerDesc.addressModeV = samplerDesc.addressModeW = address;
		samplerDesc.magFilter = samplerDesc.minFilter = desc.Linear ? WGPUFilterMode_Linear : WGPUFilterMode_Nearest;
		samplerDesc.mipmapFilter = desc.Linear ? WGPUMipmapFilterMode_Linear : WGPUMipmapFilterMode_Nearest;
		// WebGPU filters anisotropically only with every filter linear.
		samplerDesc.maxAnisotropy = desc.Anisotropy && desc.Linear ? 16 : 1;
		if (desc.CompareEnable)
			samplerDesc.compare = ToWgpu(desc.Compare);
		SamplerEntry entry;
		entry.Sampler = wgpuDeviceCreateSampler(m_Device, &samplerDesc);
		entry.Linear = desc.Linear;
		entry.Compare = desc.CompareEnable;
		return entry.Sampler ? m_Samplers.Add<SamplerHandle>(entry) : SamplerHandle{};
	}

	void WebGpuDevice::DestroySampler(SamplerHandle handle)
	{
		AssertDeviceThread("DestroySampler");
		if (SamplerEntry* sampler = m_Samplers.Get(handle))
		{
			// The browser keeps a sampler alive while submitted work uses it.
			ForgetResourceGroups(sampler->Sampler);
			wgpuSamplerRelease(sampler->Sampler);
			m_Samplers.Free(handle);
		}
	}

	// ---- Shaders and pipelines ----------------------------------------------------

	ShaderHandle WebGpuDevice::CreateShader(std::span<const uint32_t>, ShaderStage, const char* debugName, const ShaderIdentity*)
	{
		LogOnce(s_SpirvNotice, "a SPIR-V shader (CreateShaderFromDesc with WGSL is the WebGPU form)");
		HEARTH_LOG_ERROR(LogWebGpu, "shader '{}' refused: WebGPU takes WGSL only", debugName ? debugName : "");
		return {};
	}

	ShaderHandle WebGpuDevice::CreateShaderFromDesc(const ShaderDesc& desc)
	{
		AssertDeviceThread("CreateShaderFromDesc");
		if (desc.Wgsl.empty())
			return CreateShader(desc.Spirv, desc.Stage, desc.DebugName, desc.Identity);
		WGPUShaderSourceWGSL source = WGPU_SHADER_SOURCE_WGSL_INIT;
		source.code = { desc.Wgsl.data(), desc.Wgsl.size() };
		WGPUShaderModuleDescriptor moduleDesc = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
		moduleDesc.nextInChain = &source.chain;
		moduleDesc.label = Label(desc.DebugName);
		ShaderEntry entry;
		entry.Module = wgpuDeviceCreateShaderModule(m_Device, &moduleDesc);
		entry.Stage = desc.Stage;
		entry.Name = desc.DebugName ? desc.DebugName : "";
		entry.Wgsl = std::string(desc.Wgsl);
		if (!entry.Module)
		{
			HEARTH_LOG_ERROR(LogWebGpu, "shader '{}' was not created", entry.Name);
			return {};
		}
		return m_Shaders.Add<ShaderHandle>(std::move(entry));
	}

	void WebGpuDevice::DestroyShader(ShaderHandle handle)
	{
		AssertDeviceThread("DestroyShader");
		if (ShaderEntry* entry = m_Shaders.Get(handle))
		{
			wgpuShaderModuleRelease(entry->Module);
			m_Shaders.Free(handle);
		}
	}

	Device::ShaderReloadResult WebGpuDevice::ReloadShader(std::string_view name, const ShaderDesc& code)
	{
		AssertDeviceThread("ReloadShader");
		ShaderReloadResult result;
		if (code.Wgsl.empty())
		{
			result.Refusal = "a WebGPU reload takes WGSL";
			return result;
		}
		// The shaders whose code changes take a new module; the old ones
		// are released once their pipelines are rebuilt.
		std::vector<ShaderHandle> changed;
		std::vector<WGPUShaderModule> oldModules;
		m_Shaders.ForEachHandle<ShaderHandle>([&](ShaderHandle handle, ShaderEntry& entry) {
			if (entry.Name != name)
				return;
			++result.Matched;
			if (entry.Wgsl == code.Wgsl)
				return;
			WGPUShaderSourceWGSL source = WGPU_SHADER_SOURCE_WGSL_INIT;
			source.code = { code.Wgsl.data(), code.Wgsl.size() };
			WGPUShaderModuleDescriptor moduleDesc = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
			moduleDesc.nextInChain = &source.chain;
			moduleDesc.label = Label(entry.Name.c_str());
			WGPUShaderModule module = wgpuDeviceCreateShaderModule(m_Device, &moduleDesc);
			if (!module)
				return;
			oldModules.push_back(entry.Module);
			entry.Module = module;
			entry.Wgsl = std::string(code.Wgsl);
			changed.push_back(handle);
			++result.Shaders;
		});
		const auto uses = [&changed](ShaderHandle shader) {
			return std::any_of(changed.begin(), changed.end(), [&](ShaderHandle h) { return h.Index == shader.Index && h.Generation == shader.Generation; });
		};
		// Each pipeline baking one is made again from its source, and the
		// new object moves into the old handle's entry.
		std::vector<PipelineHandle> rebuild;
		m_Pipelines.ForEachHandle<PipelineHandle>([&](PipelineHandle handle, PipelineEntry& entry) {
			if (!entry.Source)
				return;
			const bool bakes = entry.Source->Compute ? uses(entry.Source->ComputeDesc.ComputeShader)
													 : uses(entry.Source->Render.VertexShader) || uses(entry.Source->Render.FragmentShader);
			if (bakes)
				rebuild.push_back(handle);
		});
		for (const PipelineHandle handle : rebuild)
		{
			const std::shared_ptr<PipelineSource> source = m_Pipelines.Get(handle)->Source;
			const PipelineHandle fresh = source->Compute ? CreateComputePipeline(source->ComputeDesc, source->Name.c_str())
														 : CreatePipeline(source->Render, source->Name.c_str());
			PipelineEntry* made = m_Pipelines.Get(fresh);
			if (!made)
			{
				HEARTH_LOG_ERROR(LogWebGpu, "pipeline '{}' did not rebuild with the reloaded '{}': it keeps its old shader", source->Name, name);
				continue;
			}
			PipelineEntry& old = *m_Pipelines.Get(handle);
			std::swap(old.Render, made->Render);
			std::swap(old.Compute, made->Compute);
			DestroyPipeline(fresh); // releases the old objects, now in the fresh entry
			++result.Pipelines;
		}
		for (WGPUShaderModule module : oldModules)
			wgpuShaderModuleRelease(module);
		return result;
	}

	std::shared_ptr<WebGpuDevice::PipelineSource> WebGpuDevice::KeepSource(const PipelineStateDesc* render, const ComputePipelineDesc* compute,
		const char* debugName)
	{
		auto source = std::make_shared<PipelineSource>();
		source->Name = debugName ? debugName : "";
		const ResourceLayout& resources = render ? render->Resources : compute->Resources;
		for (const ResourceSlot& slot : resources.Slots)
			source->SlotNames.emplace_back(slot.Name ? slot.Name : "");
		for (size_t i = 0; i < resources.Slots.size(); ++i)
		{
			ResourceSlot slot = resources.Slots[i];
			slot.Name = source->SlotNames[i].c_str();
			source->Slots.push_back(slot);
		}
		if (render)
		{
			source->Render = *render;
			source->Attributes.assign(render->VertexAttributes.begin(), render->VertexAttributes.end());
			source->Render.VertexAttributes = source->Attributes;
			source->Render.Resources.Slots = source->Slots;
		}
		else
		{
			source->Compute = true;
			source->ComputeDesc = *compute;
			source->ComputeDesc.Resources.Slots = source->Slots;
		}
		return source;
	}

	void WebGpuDevice::InvalidatePipelines(const ShaderSourceId&)
	{
		LogOnce(s_InvalidateNotice, "InvalidatePipelines (pipelines are not cached by source)");
	}

	WGPUPipelineLayout WebGpuDevice::MakePipelineLayout(bool compute, uint32_t pushConstantSize, WGPUBindGroupLayout group0)
	{
		WGPUBindGroupLayout layouts[2] = { group0, m_PushLayout[compute ? 1 : 0] };
		WGPUPipelineLayoutDescriptor layoutDesc = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
		layoutDesc.bindGroupLayoutCount = pushConstantSize > 0 ? 2 : 1;
		layoutDesc.bindGroupLayouts = layouts;
		return wgpuDeviceCreatePipelineLayout(m_Device, &layoutDesc);
	}

	std::string WebGpuDevice::GroupLayout::Key() const
	{
		std::string key(1, Compute ? 'c' : 'g');
		for (const ResourceSlot& slot : Slots)
		{
			const uint32_t fields[4] = { (uint32_t)slot.Kind, (uint32_t)slot.Dimension, slot.Capacity, (uint32_t)slot.StorageFormat };
			key.append(reinterpret_cast<const char*>(fields), sizeof(fields));
		}
		return key;
	}

	namespace {

		const char* KindName(ResourceKind kind)
		{
			switch (kind)
			{
			case ResourceKind::Texture: return "Texture";
			case ResourceKind::TextureUnfilterable: return "TextureUnfilterable";
			case ResourceKind::ShadowTexture: return "ShadowTexture";
			case ResourceKind::Buffer: return "Buffer";
			case ResourceKind::BufferRW: return "BufferRW";
			case ResourceKind::TextureSet: return "TextureSet";
			case ResourceKind::AccelerationStructure: return "AccelerationStructure";
			case ResourceKind::StorageTexture: return "StorageTexture";
			}
			return "?";
		}

		bool IsBufferKind(ResourceKind kind) { return kind == ResourceKind::Buffer || kind == ResourceKind::BufferRW; }

	} // namespace

	WGPUBindGroupLayout WebGpuDevice::Group0Layout(const GroupLayout& layout)
	{
		if (layout.Empty())
			return m_EmptyLayout;
		WGPUBindGroupLayout& cached = m_GroupLayouts[layout.Key()];
		if (cached)
			return cached;
		const WGPUShaderStage shared = layout.Compute ? WGPUShaderStage_Compute : WGPUShaderStage_Vertex | WGPUShaderStage_Fragment;
		std::vector<WGPUBindGroupLayoutEntry> entries;
		for (const ResourceSlot& slot : layout.Slots)
		{
			if (IsBufferKind(slot.Kind))
			{
				WGPUBindGroupLayoutEntry buffer = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
				buffer.binding = (uint32_t)entries.size();
				// A vertex stage cannot write storage.
				buffer.visibility = slot.Kind == ResourceKind::BufferRW && !layout.Compute ? WGPUShaderStage_Fragment : shared;
				buffer.buffer.type = slot.Kind == ResourceKind::BufferRW ? WGPUBufferBindingType_Storage : WGPUBufferBindingType_ReadOnlyStorage;
				entries.push_back(buffer);
				continue;
			}
			if (slot.Kind == ResourceKind::StorageTexture)
			{
				WGPUBindGroupLayoutEntry storage = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
				storage.binding = (uint32_t)entries.size();
				// A vertex stage cannot write storage.
				storage.visibility = layout.Compute ? WGPUShaderStage_Compute : WGPUShaderStage_Fragment;
				storage.storageTexture.access = WGPUStorageTextureAccess_WriteOnly;
				storage.storageTexture.format = ToWgpu(slot.StorageFormat);
				storage.storageTexture.viewDimension = ToWgpuViewDimension(slot.Dimension);
				entries.push_back(storage);
				continue;
			}
			const uint32_t pairs = slot.Kind == ResourceKind::TextureSet ? slot.Capacity : 1u;
			for (uint32_t pair = 0; pair < pairs; ++pair)
			{
				WGPUBindGroupLayoutEntry texture = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
				texture.binding = (uint32_t)entries.size();
				texture.visibility = shared;
				texture.texture.viewDimension = ToWgpuViewDimension(slot.Dimension);
				WGPUBindGroupLayoutEntry sampler = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
				sampler.binding = texture.binding + 1;
				sampler.visibility = shared;
				switch (slot.Kind)
				{
				case ResourceKind::TextureUnfilterable:
					texture.texture.sampleType = WGPUTextureSampleType_UnfilterableFloat;
					sampler.sampler.type = WGPUSamplerBindingType_NonFiltering;
					break;
				case ResourceKind::ShadowTexture:
					texture.texture.sampleType = WGPUTextureSampleType_Depth;
					sampler.sampler.type = WGPUSamplerBindingType_Comparison;
					break;
				default:
					texture.texture.sampleType = WGPUTextureSampleType_Float;
					sampler.sampler.type = WGPUSamplerBindingType_Filtering;
					break;
				}
				entries.push_back(texture);
				entries.push_back(sampler);
			}
		}
		WGPUBindGroupLayoutDescriptor layoutDesc = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
		layoutDesc.label = Label("Hearth group 0");
		layoutDesc.entryCount = entries.size();
		layoutDesc.entries = entries.data();
		cached = wgpuDeviceCreateBindGroupLayout(m_Device, &layoutDesc);
		return cached;
	}

	WGPUBindGroup WebGpuDevice::MakeGroup0(const GroupLayout& layout, std::span<const cmd::ResourceBinding> bindings,
		std::span<const cmd::ResourceSetEntry> entries)
	{
		if (bindings.size() != layout.Slots.size())
		{
			HEARTH_LOG_ERROR(LogWebGpu, "a draw or dispatch whose pipeline declares {} resource slots has {} bound - skipped", layout.Slots.size(),
				bindings.size());
			return nullptr;
		}
		const WGPUBindGroupLayout groupLayout = Group0Layout(layout);
		std::vector<const void*> key;
		key.push_back(groupLayout);
		std::vector<WGPUBindGroupEntry> groupEntries;
		const auto fail = [&](size_t slot, const std::string& why) {
			HEARTH_LOG_ERROR(LogWebGpu, "resource slot {} ('{}', {}): {} - skipped", slot, layout.Names[slot], KindName(layout.Slots[slot].Kind), why);
			return nullptr;
		};
		// One texture pair: what each slot kind accepts - its texture formats
		// and dimension, and a sampler that compares exactly for a shadow
		// slot and never filters for an unfilterable one.
		const auto addPair = [&](size_t slotIndex, ResourceKind kind, TextureDimension dimension, TextureHandle textureHandle,
								 SamplerHandle samplerHandle) -> std::string {
			const TextureEntry* texture = m_Textures.Get(textureHandle);
			if (!texture || !texture->View)
				return "the texture is not live";
			WGPUSampler wgpuSampler = texture->DefaultSampler;
			bool linear = texture->DefaultLinear, compare = texture->DefaultCompare;
			if (IsValid(samplerHandle))
			{
				const SamplerEntry* sampler = m_Samplers.Get(samplerHandle);
				if (!sampler)
					return "the sampler is not live";
				wgpuSampler = sampler->Sampler;
				linear = sampler->Linear;
				compare = sampler->Compare;
			}
			else if (kind == ResourceKind::ShadowTexture && !compare)
			{
				return "a shadow slot needs a comparison sampler";
			}
			if (!wgpuSampler)
				return "the texture has no sampler of its own";
			const bool depth = IsDepthFormat(texture->PixelFormat);
			bool formatOk = true, samplerOk = true;
			switch (kind)
			{
			case ResourceKind::TextureUnfilterable:
				samplerOk = !compare && !linear;
				break;
			case ResourceKind::ShadowTexture:
				formatOk = depth;
				samplerOk = compare;
				break;
			default:
				formatOk = !depth && IsFilterableFormat(texture->PixelFormat);
				samplerOk = !compare;
				break;
			}
			if (!formatOk)
				return "a texture of format " + std::to_string((uint32_t)texture->PixelFormat) + " does not suit the slot";
			if (texture->Dimension != dimension)
				return std::string("a ") + DimensionName(texture->Dimension) + " texture on a " + DimensionName(dimension) + " slot";
			if (!samplerOk)
				return std::string("a ") + (linear ? "linear" : "nearest") + (compare ? " comparison" : "") + " sampler does not suit the slot";
			key.push_back(texture->View);
			key.push_back(wgpuSampler);
			WGPUBindGroupEntry view = WGPU_BIND_GROUP_ENTRY_INIT;
			view.binding = (uint32_t)groupEntries.size();
			view.textureView = texture->View;
			groupEntries.push_back(view);
			WGPUBindGroupEntry sampler = WGPU_BIND_GROUP_ENTRY_INIT;
			sampler.binding = view.binding + 1;
			sampler.sampler = wgpuSampler;
			groupEntries.push_back(sampler);
			(void)slotIndex;
			return {};
		};
		for (size_t i = 0; i < layout.Slots.size(); ++i)
		{
			const ResourceSlot& slot = layout.Slots[i];
			const cmd::ResourceBinding& binding = bindings[i];
			if (IsBufferKind(slot.Kind))
			{
				const BufferEntry* buffer = m_Buffers.Get(binding.Buffer);
				if (!buffer || buffer->Retiring)
					return fail(i, "the buffer is not live");
				if (!buffer->Storage)
					return fail(i, "the buffer was made without BufferUsage::Storage");
				key.push_back(buffer->Buffer);
				WGPUBindGroupEntry entry = WGPU_BIND_GROUP_ENTRY_INIT;
				entry.binding = (uint32_t)groupEntries.size();
				entry.buffer = buffer->Buffer;
				entry.offset = 0;
				entry.size = (buffer->Size + 3) & ~3ull;
				groupEntries.push_back(entry);
				continue;
			}
			if (slot.Kind == ResourceKind::StorageTexture)
			{
				const TextureEntry* texture = m_Textures.Get(binding.Texture);
				if (!texture || !texture->View)
					return fail(i, "the texture is not live");
				if (!texture->StorageView)
					return fail(i, "the texture was made without TextureUsage::Storage (or is neither 2D nor 3D)");
				if (texture->Dimension != slot.Dimension)
					return fail(i, std::string("a ") + DimensionName(texture->Dimension) + " texture on a " + DimensionName(slot.Dimension) + " storage slot");
				if (texture->PixelFormat != slot.StorageFormat)
					return fail(i, "a texture of format " + std::to_string((uint32_t)texture->PixelFormat) + " on a storage slot of format "
						+ std::to_string((uint32_t)slot.StorageFormat));
				key.push_back(texture->StorageView);
				WGPUBindGroupEntry entry = WGPU_BIND_GROUP_ENTRY_INIT;
				entry.binding = (uint32_t)groupEntries.size();
				entry.textureView = texture->StorageView;
				groupEntries.push_back(entry);
				continue;
			}
			if (slot.Kind == ResourceKind::TextureSet)
			{
				if (binding.EntryCount == 0)
					return fail(i, "the set has no entries");
				if (binding.EntryCount > slot.Capacity)
					return fail(i, std::to_string(binding.EntryCount) + " entries for a set of " + std::to_string(slot.Capacity));
				// Every pair must be bound: the unused ones repeat the first.
				for (uint32_t e = 0; e < slot.Capacity; ++e)
				{
					const cmd::ResourceSetEntry& entry = entries[binding.FirstEntry + (e < binding.EntryCount ? e : 0)];
					const std::string why = addPair(i, ResourceKind::Texture, slot.Dimension, entry.Texture, entry.Sampler);
					if (!why.empty())
						return fail(i, "entry " + std::to_string(e) + ": " + why);
				}
				continue;
			}
			const std::string why = addPair(i, slot.Kind, slot.Dimension, binding.Texture, binding.Sampler);
			if (!why.empty())
				return fail(i, why);
		}
		auto it = m_ResourceGroups.find(key);
		if (it != m_ResourceGroups.end())
			return it->second;
		WGPUBindGroupDescriptor groupDesc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
		groupDesc.layout = groupLayout;
		groupDesc.entryCount = groupEntries.size();
		groupDesc.entries = groupEntries.data();
		WGPUBindGroup group = wgpuDeviceCreateBindGroup(m_Device, &groupDesc);
		m_ResourceGroups.emplace(std::move(key), group);
		return group;
	}

	void WebGpuDevice::ForgetResourceGroups(const void* object)
	{
		if (!object)
			return;
		for (auto it = m_ResourceGroups.begin(); it != m_ResourceGroups.end();)
		{
			if (std::find(it->first.begin() + 1, it->first.end(), object) != it->first.end())
			{
				wgpuBindGroupRelease(it->second);
				it = m_ResourceGroups.erase(it);
			}
			else
			{
				++it;
			}
		}
	}

	bool WebGpuDevice::MakeGroupLayout(const ResourceLayout& resources, bool compute, const char* debugName, GroupLayout& layout) const
	{
		layout.Compute = compute;
		uint32_t textures = 0, buffers = 0, storageTextures = 0;
		for (const ResourceSlot& slot : resources.Slots)
		{
			ResourceSlot copy = slot;
			copy.Name = nullptr;
			layout.Slots.push_back(copy);
			layout.Names.emplace_back(slot.Name ? slot.Name : "");
			if (IsBufferKind(slot.Kind))
				++buffers;
			else if (slot.Kind == ResourceKind::StorageTexture)
				++storageTextures;
			else
				textures += slot.Kind == ResourceKind::TextureSet ? slot.Capacity : 1u;
			if (slot.Kind == ResourceKind::StorageTexture
				&& (ToWgpu(slot.StorageFormat) == WGPUTextureFormat_Undefined || !SupportsFormat(slot.StorageFormat, TextureUsage::Storage)
					|| (slot.Dimension != TextureDimension::Texture2D && slot.Dimension != TextureDimension::Texture3D)))
			{
				HEARTH_LOG_ERROR(LogWebGpu, "pipeline '{}' refused: storage slot '{}' writes format {} as a {} texture (2D or 3D, a storage format)",
					debugName ? debugName : "", layout.Names.back(), (uint32_t)slot.StorageFormat, DimensionName(slot.Dimension));
				return false;
			}
			if (slot.Kind == ResourceKind::TextureSet && slot.Capacity == 0)
			{
				HEARTH_LOG_ERROR(LogWebGpu, "pipeline '{}' refused: set slot '{}' has no capacity", debugName ? debugName : "", layout.Names.back());
				return false;
			}
			// WebGPU traces no rays.
			if (slot.Kind == ResourceKind::AccelerationStructure)
			{
				HEARTH_LOG_ERROR(LogWebGpu, "pipeline '{}' refused: slot '{}' is an acceleration structure (WebGPU has no ray queries)", debugName ? debugName : "",
					layout.Names.back());
				return false;
			}
		}
		if (storageTextures > m_Limits.maxStorageTexturesPerShaderStage)
		{
			HEARTH_LOG_ERROR(LogWebGpu, "pipeline '{}' refused: {} storage textures (the adapter's per-stage limit: {})", debugName ? debugName : "",
				storageTextures, m_Limits.maxStorageTexturesPerShaderStage);
			return false;
		}
		if (textures > m_Limits.maxSampledTexturesPerShaderStage || textures > m_Limits.maxSamplersPerShaderStage
			|| buffers > m_Limits.maxStorageBuffersPerShaderStage)
		{
			HEARTH_LOG_ERROR(LogWebGpu, "pipeline '{}' refused: {} textures and {} storage buffers (the adapter's per-stage limits: {} textures, {} samplers, {} buffers)",
				debugName ? debugName : "", textures, buffers, m_Limits.maxSampledTexturesPerShaderStage, m_Limits.maxSamplersPerShaderStage,
				m_Limits.maxStorageBuffersPerShaderStage);
			return false;
		}
		return true;
	}

	PipelineHandle WebGpuDevice::CreatePipeline(const PipelineStateDesc& desc, const char* debugName)
	{
		AssertDeviceThread("CreatePipeline");
		GroupLayout group0;
		if (!MakeGroupLayout(desc.Resources, false, debugName, group0))
			return {};
		const char* name = debugName ? debugName : "";
		const ShaderEntry* vertex = m_Shaders.Get(desc.VertexShader);
		const ShaderEntry* fragment = m_Shaders.Get(desc.FragmentShader);
		if (!vertex)
		{
			HEARTH_LOG_ERROR(LogWebGpu, "pipeline '{}' refused: no vertex shader", name);
			return {};
		}
		if (desc.PushConstantSize > WebGpuCommandList::kMaxPushConstantBytes)
		{
			HEARTH_LOG_ERROR(LogWebGpu, "pipeline '{}' refused: {} bytes of push constants (WebGPU's block is {})", name, desc.PushConstantSize, WebGpuCommandList::kMaxPushConstantBytes);
			return {};
		}

		std::vector<WGPUVertexAttribute> attributes;
		for (const PipelineStateDesc::Attribute& attribute : desc.VertexAttributes)
		{
			WGPUVertexAttribute a = WGPU_VERTEX_ATTRIBUTE_INIT;
			a.format = ToVertexFormat(attribute.PixelFormat);
			a.offset = attribute.Offset;
			a.shaderLocation = attribute.Location;
			if (a.format == WGPUVertexFormat(0))
			{
				HEARTH_LOG_ERROR(LogWebGpu, "pipeline '{}' refused: vertex format {} has no WebGPU equivalent", name, (uint32_t)attribute.PixelFormat);
				return {};
			}
			attributes.push_back(a);
		}
		WGPUVertexBufferLayout vertexLayout = WGPU_VERTEX_BUFFER_LAYOUT_INIT;
		vertexLayout.stepMode = WGPUVertexStepMode_Vertex;
		vertexLayout.arrayStride = desc.VertexStride;
		vertexLayout.attributeCount = attributes.size();
		vertexLayout.attributes = attributes.data();

		WGPURenderPipelineDescriptor pipelineDesc = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
		pipelineDesc.label = Label(debugName);
		pipelineDesc.layout = MakePipelineLayout(false, desc.PushConstantSize, Group0Layout(group0));
		pipelineDesc.vertex.module = vertex->Module;
		pipelineDesc.vertex.bufferCount = attributes.empty() ? 0 : 1;
		pipelineDesc.vertex.buffers = &vertexLayout;
		pipelineDesc.primitive.topology = WGPUPrimitiveTopology_TriangleList;
		pipelineDesc.primitive.frontFace = WGPUFrontFace_CCW;
		pipelineDesc.primitive.cullMode = WGPUCullMode_None;
		// WebGPU has no line fill mode: a line pipeline draws a line list of
		// each triangle's edges (the device builds the edge indices).
		if (desc.PolygonMode == PolygonFillMode::Line)
			pipelineDesc.primitive.topology = WGPUPrimitiveTopology_LineList;

		WGPUDepthStencilState depth = WGPU_DEPTH_STENCIL_STATE_INIT;
		if (desc.DepthAttachmentFormat != Format::Undefined)
		{
			depth.format = ToWgpu(desc.DepthAttachmentFormat);
			depth.depthWriteEnabled = desc.DepthWriteEnable ? WGPUOptionalBool_True : WGPUOptionalBool_False;
			depth.depthCompare = desc.DepthTestEnable ? ToWgpu(desc.DepthCompareOp) : WGPUCompareFunction_Always;
			if (desc.DepthBiasEnable)
			{
				depth.depthBias = (int32_t)std::lround(desc.DepthBiasConstantFactor);
				depth.depthBiasSlopeScale = desc.DepthBiasSlopeFactor;
			}
			pipelineDesc.depthStencil = &depth;
		}

		WGPUBlendState blend{};
		blend.color = { WGPUBlendOperation_Add, ToWgpu(desc.ColorBlendSrc), ToWgpu(desc.ColorBlendDst) };
		blend.alpha = desc.PreserveDestinationAlpha
			? WGPUBlendComponent{ WGPUBlendOperation_Add, WGPUBlendFactor_Zero, WGPUBlendFactor_One }
			: WGPUBlendComponent{ WGPUBlendOperation_Add, ToWgpu(desc.AlphaBlendSrc), ToWgpu(desc.AlphaBlendDst) };
		WGPUColorTargetState targets[PipelineStateDesc::kMaxColorAttachments];
		const uint32_t colourCount = std::min(desc.ColorAttachmentCount, PipelineStateDesc::kMaxColorAttachments);
		for (uint32_t i = 0; i < colourCount; ++i)
		{
			targets[i] = WGPU_COLOR_TARGET_STATE_INIT;
			targets[i].format = ToWgpu(desc.ColorAttachmentFormats[i]);
			targets[i].blend = desc.EnableBlend ? &blend : nullptr;
			if (targets[i].format == WGPUTextureFormat_Undefined || !SupportsFormat(desc.ColorAttachmentFormats[i], TextureUsage::ColorTarget))
			{
				HEARTH_LOG_ERROR(LogWebGpu, "pipeline '{}' refused: colour attachment {} format {} is not a render target format on this adapter", name, i,
					(uint32_t)desc.ColorAttachmentFormats[i]);
				wgpuPipelineLayoutRelease(pipelineDesc.layout);
				return {};
			}
		}
		WGPUFragmentState fragmentState = WGPU_FRAGMENT_STATE_INIT;
		if (fragment)
		{
			fragmentState.module = fragment->Module;
			fragmentState.targetCount = colourCount;
			fragmentState.targets = targets;
			pipelineDesc.fragment = &fragmentState;
		}

		PipelineEntry entry;
		entry.Lines = desc.PolygonMode == PolygonFillMode::Line;
		entry.Render = wgpuDeviceCreateRenderPipeline(m_Device, &pipelineDesc);
		entry.PushConstantSize = desc.PushConstantSize;
		entry.Group0 = std::move(group0);
		wgpuPipelineLayoutRelease(pipelineDesc.layout);
		if (!entry.Render)
		{
			HEARTH_LOG_ERROR(LogWebGpu, "pipeline '{}' was not created", name);
			return {};
		}
		entry.Source = KeepSource(&desc, nullptr, debugName);
		return m_Pipelines.Add<PipelineHandle>(entry);
	}

	PipelineHandle WebGpuDevice::CreateComputePipeline(const ComputePipelineDesc& desc, const char* debugName)
	{
		AssertDeviceThread("CreateComputePipeline");
		const ShaderEntry* shader = m_Shaders.Get(desc.ComputeShader);
		if (!shader)
		{
			HEARTH_LOG_ERROR(LogWebGpu, "compute pipeline '{}' refused: no shader", debugName ? debugName : "");
			return {};
		}
		if (desc.PushConstantSize > WebGpuCommandList::kMaxPushConstantBytes)
		{
			HEARTH_LOG_ERROR(LogWebGpu, "compute pipeline '{}' refused: {} bytes of push constants (WebGPU's block is {})", debugName ? debugName : "",
				desc.PushConstantSize, WebGpuCommandList::kMaxPushConstantBytes);
			return {};
		}
		GroupLayout group0;
		if (!MakeGroupLayout(desc.Resources, true, debugName, group0))
			return {};
		WGPUComputePipelineDescriptor pipelineDesc = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
		pipelineDesc.label = Label(debugName);
		pipelineDesc.layout = MakePipelineLayout(true, desc.PushConstantSize, Group0Layout(group0));
		pipelineDesc.compute.module = shader->Module;
		PipelineEntry entry;
		entry.Compute = wgpuDeviceCreateComputePipeline(m_Device, &pipelineDesc);
		entry.PushConstantSize = desc.PushConstantSize;
		entry.Group0 = std::move(group0);
		wgpuPipelineLayoutRelease(pipelineDesc.layout);
		if (!entry.Compute)
			return {};
		entry.Source = KeepSource(nullptr, &desc, debugName);
		return m_Pipelines.Add<PipelineHandle>(entry);
	}

	void WebGpuDevice::DestroyPipeline(PipelineHandle handle)
	{
		AssertDeviceThread("DestroyPipeline");
		if (PipelineEntry* entry = m_Pipelines.Get(handle))
		{
			if (entry->Render)
				wgpuRenderPipelineRelease(entry->Render);
			if (entry->Compute)
				wgpuComputePipelineRelease(entry->Compute);
			m_Pipelines.Free(handle);
		}
	}

	// ---- Command lists ------------------------------------------------------------

	CommandListHandle WebGpuDevice::CreateCommandList(QueueHandle, uint32_t)
	{
		return CreateFrameCommandList(0);
	}

	CommandListHandle WebGpuDevice::CreateFrameCommandList(uint32_t frameSlot)
	{
		std::lock_guard lock(m_ListsMutex);
		return m_Lists.Add<CommandListHandle>(std::make_unique<WebGpuCommandList>(frameSlot));
	}

	void WebGpuDevice::DestroyCommandList(CommandListHandle handle)
	{
		std::lock_guard lock(m_ListsMutex);
		HEARTH_ASSERT(m_Lists.Get(handle), "destroying an invalid/stale RHI command list");
		if (m_Lists.Get(handle))
			m_Lists.Free(handle);
	}

	CommandList* WebGpuDevice::GetCommandList(CommandListHandle handle)
	{
		std::lock_guard lock(m_ListsMutex);
		std::unique_ptr<WebGpuCommandList>* list = m_Lists.Get(handle);
		return list ? list->get() : nullptr;
	}

	QueueHandle WebGpuDevice::GetQueue(QueueKind)
	{
		// One queue, as on Vulkan.
		QueueHandle queue;
		queue.Index = 0;
		return queue;
	}

	// ---- Submit -------------------------------------------------------------------

	void WebGpuDevice::EnsurePushCapacity(uint64_t bytes)
	{
		if (bytes <= m_PushCapacity)
			return;
		uint64_t capacity = std::max<uint64_t>(m_PushCapacity, 64ull * m_PushAlignment);
		while (capacity < bytes)
			capacity *= 2;
		if (m_PushBuffer)
		{
			wgpuBufferDestroy(m_PushBuffer);
			wgpuBufferRelease(m_PushBuffer);
		}
		WGPUBufferDescriptor bufferDesc = WGPU_BUFFER_DESCRIPTOR_INIT;
		bufferDesc.label = Label("Hearth push constants");
		bufferDesc.usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst;
		bufferDesc.size = capacity;
		m_PushBuffer = wgpuDeviceCreateBuffer(m_Device, &bufferDesc);
		m_PushCapacity = capacity;
		for (int i = 0; i < 2; ++i)
		{
			if (m_PushGroup[i])
				wgpuBindGroupRelease(m_PushGroup[i]);
			WGPUBindGroupEntry entry = WGPU_BIND_GROUP_ENTRY_INIT;
			entry.binding = 0;
			entry.buffer = m_PushBuffer;
			entry.offset = 0;
			entry.size = WebGpuCommandList::kMaxPushConstantBytes;
			WGPUBindGroupDescriptor groupDesc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
			groupDesc.layout = m_PushLayout[i];
			groupDesc.entryCount = 1;
			groupDesc.entries = &entry;
			m_PushGroup[i] = wgpuDeviceCreateBindGroup(m_Device, &groupDesc);
		}
	}

	void WebGpuDevice::ReplayList(Replay& r, const WebGpuCommandList& list)
	{
		// A pass's debug groups close before it ends.
		const auto closeGroups = [&r](Replay::Level level) {
			for (auto it = r.Labels.rbegin(); it != r.Labels.rend(); ++it)
			{
				if (it->At != level || it->Closed)
					continue;
				if (level == Replay::Level::RenderPass)
					wgpuRenderPassEncoderPopDebugGroup(r.RenderPass);
				else
					wgpuComputePassEncoderPopDebugGroup(r.ComputePass);
				it->Closed = true;
			}
		};
		// A pass that opens inside a timed label writes its start and end
		// times; every open timed label spans it.
		WGPUPassTimestampWrites passTimes = WGPU_PASS_TIMESTAMP_WRITES_INIT;
		const auto timePass = [&r, &passTimes]() -> const WGPUPassTimestampWrites* {
			r.PassBegin = r.PassEnd = -1;
			const bool timed = std::any_of(r.Labels.begin(), r.Labels.end(), [](const Replay::OpenLabel& label) { return label.Timed; });
			if (!timed || !r.Timing || !r.Timing->Queries || r.Timing->Used + 2 > r.Timing->Capacity)
				return nullptr;
			r.PassBegin = (int32_t)r.Timing->Used;
			r.PassEnd = r.PassBegin + 1;
			r.Timing->Used += 2;
			for (Replay::OpenLabel& label : r.Labels)
			{
				if (!label.Timed)
					continue;
				if (label.Begin < 0)
					label.Begin = r.PassBegin;
				label.End = r.PassEnd;
			}
			passTimes.querySet = r.Timing->Queries;
			passTimes.beginningOfPassWriteIndex = (uint32_t)r.PassBegin;
			passTimes.endOfPassWriteIndex = (uint32_t)r.PassEnd;
			return &passTimes;
		};
		const auto endPasses = [&r, &closeGroups]() {
			if (r.ComputePass)
			{
				closeGroups(Replay::Level::ComputePass);
				r.PassBegin = r.PassEnd = -1;
				wgpuComputePassEncoderEnd(r.ComputePass);
				wgpuComputePassEncoderRelease(r.ComputePass);
				r.ComputePass = nullptr;
			}
		};
		const auto pushOffset = [&r](const PipelineEntry& pipeline) -> bool {
			if (pipeline.PushConstantSize == 0)
				return false;
			if (r.PushChanged)
			{
				r.PushOffset = (uint32_t)r.PushData->size();
				r.PushData->insert(r.PushData->end(), r.Push, r.Push + WebGpuCommandList::kMaxPushConstantBytes);
				r.PushData->resize(r.PushOffset + r.PushStride, 0);
				r.PushChanged = false;
				r.PushSet = false;
			}
			return !r.PushSet;
		};
		const auto prepareDraw = [&](bool indexed) -> bool {
			if (!r.RenderPass)
			{
				HEARTH_LOG_ERROR(LogWebGpu, "a draw outside BeginRendering - skipped");
				return false;
			}
			const PipelineEntry* pipeline = m_Pipelines.Get(r.Pipeline);
			if (!pipeline || !pipeline->Render)
			{
				HEARTH_LOG_ERROR(LogWebGpu, "a draw with no graphics pipeline bound - skipped");
				return false;
			}
			if (!r.PipelineSet)
			{
				wgpuRenderPassEncoderSetPipeline(r.RenderPass, pipeline->Render);
				r.PipelineSet = true;
			}
			if (!r.VertexSet && IsValid(r.VertexBuffer))
			{
				if (const BufferEntry* vb = m_Buffers.Get(r.VertexBuffer))
					wgpuRenderPassEncoderSetVertexBuffer(r.RenderPass, 0, vb->Buffer, r.VertexOffset, WGPU_WHOLE_SIZE);
				r.VertexSet = true;
			}
			if (indexed && !r.IndexSet)
			{
				const BufferEntry* ib = m_Buffers.Get(r.IndexBuffer);
				if (!ib)
				{
					HEARTH_LOG_ERROR(LogWebGpu, "an indexed draw with no index buffer bound - skipped");
					return false;
				}
				wgpuRenderPassEncoderSetIndexBuffer(r.RenderPass, ib->Buffer, WGPUIndexFormat_Uint32, r.IndexOffset, WGPU_WHOLE_SIZE);
				r.IndexSet = true;
			}
			WGPUBindGroup group0 = m_EmptyGroup;
			if (!pipeline->Group0.Empty())
			{
				group0 = MakeGroup0(pipeline->Group0, r.Resources, r.Entries);
				if (!group0)
					return false;
			}
			if (group0 != r.Group0)
			{
				wgpuRenderPassEncoderSetBindGroup(r.RenderPass, 0, group0, 0, nullptr);
				r.Group0 = group0;
			}
			if (pushOffset(*pipeline))
			{
				wgpuRenderPassEncoderSetBindGroup(r.RenderPass, 1, m_PushGroup[0], 1, &r.PushOffset);
				r.PushSet = true;
			}
			return true;
		};
		// The compute pass's state for a dispatch: the bindings, the pipeline,
		// the push constants (a compute pass opened when none is).
		const auto prepareDispatch = [&]() -> bool {
			const PipelineEntry* pipeline = m_Pipelines.Get(r.Pipeline);
			if (r.RenderPass || !pipeline || !pipeline->Compute)
			{
				HEARTH_LOG_ERROR(LogWebGpu, "a dispatch {} - skipped", r.RenderPass ? "inside BeginRendering" : "with no compute pipeline bound");
				return false;
			}
			WGPUBindGroup group0 = m_EmptyGroup;
			if (!pipeline->Group0.Empty())
			{
				group0 = MakeGroup0(pipeline->Group0, r.Resources, r.Entries);
				if (!group0)
					return false;
			}
			if (!r.ComputePass)
			{
				WGPUComputePassDescriptor passDesc = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT;
				passDesc.timestampWrites = timePass();
				r.ComputePass = wgpuCommandEncoderBeginComputePass(r.Encoder, &passDesc);
				r.PushSet = false;
			}
			wgpuComputePassEncoderSetBindGroup(r.ComputePass, 0, group0, 0, nullptr);
			wgpuComputePassEncoderSetPipeline(r.ComputePass, pipeline->Compute);
			if (pushOffset(*pipeline))
			{
				wgpuComputePassEncoderSetBindGroup(r.ComputePass, 1, m_PushGroup[1], 1, &r.PushOffset);
				r.PushSet = true;
			}
			return true;
		};
		// An indirect call's argument buffer: live, made with
		// BufferUsage::Indirect, the arguments inside it at an aligned offset.
		const auto indirectArguments = [&](BufferHandle handle, uint64_t offset, uint64_t size) -> const BufferEntry* {
			const BufferEntry* arguments = m_Buffers.Get(handle);
			if (!arguments || !arguments->Indirect || offset % 4 != 0 || offset + size > arguments->Size)
			{
				HEARTH_LOG_ERROR(LogWebGpu, "an indirect call {} - skipped", !arguments ? "whose argument buffer is not live"
					: !arguments->Indirect ? "whose argument buffer was made without BufferUsage::Indirect"
					: "whose arguments are misaligned or past the buffer's end");
				return nullptr;
			}
			return arguments;
		};
		// A line pipeline draws edges it builds from counts the CPU knows,
		// which an indirect draw's are not.
		const auto notLines = [&]() -> bool {
			const PipelineEntry* pipeline = m_Pipelines.Get(r.Pipeline);
			if (pipeline && pipeline->Lines)
			{
				HEARTH_LOG_ERROR(LogWebGpu, "an indirect draw with a line-fill pipeline (its edges need the counts on the CPU) - skipped");
				return false;
			}
			return true;
		};

		const std::vector<uint8_t>& bytes = list.Bytes();
		for (const cmd::Command& command : list.Commands())
		{
			if (const auto* c = std::get_if<cmd::BeginRendering>(&command))
			{
				endPasses();
				if (r.RenderPass)
				{
					HEARTH_LOG_ERROR(LogWebGpu, "BeginRendering inside a render pass - the open pass is ended first");
					closeGroups(Replay::Level::RenderPass);
					wgpuRenderPassEncoderEnd(r.RenderPass);
					wgpuRenderPassEncoderRelease(r.RenderPass);
					r.RenderPass = nullptr;
				}
				WGPURenderPassColorAttachment colours[AttachmentDesc::kMaxColorAttachments];
				uint32_t colourCount = 0;
				r.TargetWidth = r.TargetHeight = 0;
				// What the pass clears, decided once the target's size is
				// known: a render area smaller than the target loads and
				// draws its clear instead.
				bool clearColour[AttachmentDesc::kMaxColorAttachments] = {};
				for (uint32_t i = 0; i < c->ColorCount; ++i)
				{
					const TextureEntry* texture = m_Textures.Get(c->Colors[i]);
					if (!texture || !texture->View)
					{
						HEARTH_LOG_ERROR(LogWebGpu, "BeginRendering: colour attachment {} is not a live texture - left out", i);
						continue;
					}
					WGPURenderPassColorAttachment& colour = colours[colourCount++];
					colour = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
					colour.view = texture->View;
					clearColour[colourCount - 1] = c->ClearColor[i];
					colour.loadOp = c->ClearColor[i] ? WGPULoadOp_Clear : WGPULoadOp_Load;
					colour.storeOp = c->StoreColor[i] ? WGPUStoreOp_Store : WGPUStoreOp_Discard;
					colour.clearValue = { c->ClearValues[i][0], c->ClearValues[i][1], c->ClearValues[i][2], c->ClearValues[i][3] };
					if (r.TargetWidth == 0)
					{
						r.TargetWidth = texture->Width;
						r.TargetHeight = texture->Height;
					}
				}
				WGPURenderPassDepthStencilAttachment depth = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
				bool hasDepth = false;
				if (IsValid(c->Depth))
				{
					const TextureEntry* texture = m_Textures.Get(c->Depth);
					if (texture && texture->View)
					{
						hasDepth = true;
						depth.view = texture->View;
						if (c->DepthReadOnly)
						{
							depth.depthReadOnly = true;
							depth.depthClearValue = c->DepthClearValue; // unused, but the browser reads it
						}
						else
						{
							depth.depthLoadOp = c->ClearDepth ? WGPULoadOp_Clear : WGPULoadOp_Load;
							depth.depthStoreOp = c->StoreDepth ? WGPUStoreOp_Store : WGPUStoreOp_Discard;
							depth.depthClearValue = c->DepthClearValue;
						}
						if (r.TargetWidth == 0)
						{
							r.TargetWidth = texture->Width;
							r.TargetHeight = texture->Height;
						}
					}
					else
					{
						HEARTH_LOG_ERROR(LogWebGpu, "BeginRendering: the depth attachment is not a live texture - left out");
					}
				}
				const bool partial = c->AreaWidth != 0 && c->AreaHeight != 0
					&& (c->AreaX != 0 || c->AreaY != 0 || c->AreaWidth < r.TargetWidth || c->AreaHeight < r.TargetHeight);
				const bool clearDepth = hasDepth && !c->DepthReadOnly && c->ClearDepth;
				if (partial)
				{
					for (uint32_t i = 0; i < colourCount; ++i)
						colours[i].loadOp = WGPULoadOp_Load;
					if (clearDepth)
						depth.depthLoadOp = WGPULoadOp_Load;
				}
				WGPURenderPassDescriptor passDesc = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
				passDesc.colorAttachmentCount = colourCount;
				passDesc.colorAttachments = colours;
				passDesc.depthStencilAttachment = hasDepth ? &depth : nullptr;
				passDesc.timestampWrites = timePass();
				r.RenderPass = wgpuCommandEncoderBeginRenderPass(r.Encoder, &passDesc);
				r.PipelineSet = r.VertexSet = r.IndexSet = r.PushSet = false;
				if (partial)
					ReplayAreaClear(r, *c, clearColour, clearDepth);
				wgpuRenderPassEncoderSetBindGroup(r.RenderPass, 0, m_EmptyGroup, 0, nullptr);
				r.Group0 = m_EmptyGroup;
				if (r.HasViewport)
				{
					const cmd::SetViewport& v = r.Viewport;
					wgpuRenderPassEncoderSetViewport(r.RenderPass, v.X, v.Y, v.Width, v.Height, v.MinDepth, v.MaxDepth);
				}
				if (r.HasScissor)
				{
					const cmd::SetScissor s = r.Scissor;
					const uint32_t x = (uint32_t)std::clamp<int64_t>(s.X, 0, r.TargetWidth), y = (uint32_t)std::clamp<int64_t>(s.Y, 0, r.TargetHeight);
					wgpuRenderPassEncoderSetScissorRect(r.RenderPass, x, y, std::min(s.Width, r.TargetWidth - x), std::min(s.Height, r.TargetHeight - y));
				}
			}
			else if (std::holds_alternative<cmd::EndRendering>(command))
			{
				if (r.RenderPass)
				{
					closeGroups(Replay::Level::RenderPass);
					r.PassBegin = r.PassEnd = -1;
					wgpuRenderPassEncoderEnd(r.RenderPass);
					wgpuRenderPassEncoderRelease(r.RenderPass);
					r.RenderPass = nullptr;
				}
			}
			else if (const auto* c = std::get_if<cmd::SetViewport>(&command))
			{
				r.Viewport = *c;
				// Vulkan's y-up viewport (negative height, y at the bottom
				// edge) is WebGPU's ordinary one.
				if (r.Viewport.Height < 0.0f)
				{
					r.Viewport.Y += r.Viewport.Height;
					r.Viewport.Height = -r.Viewport.Height;
				}
				r.HasViewport = true;
				if (r.RenderPass)
				{
					const cmd::SetViewport& v = r.Viewport;
					wgpuRenderPassEncoderSetViewport(r.RenderPass, v.X, v.Y, v.Width, v.Height, v.MinDepth, v.MaxDepth);
				}
			}
			else if (const auto* c = std::get_if<cmd::SetScissor>(&command))
			{
				r.Scissor = *c;
				r.HasScissor = true;
				if (r.RenderPass)
				{
					// WebGPU refuses a scissor past the target, which Vulkan
					// clips.
					const uint32_t x = (uint32_t)std::clamp<int64_t>(c->X, 0, r.TargetWidth), y = (uint32_t)std::clamp<int64_t>(c->Y, 0, r.TargetHeight);
					wgpuRenderPassEncoderSetScissorRect(r.RenderPass, x, y, std::min(c->Width, r.TargetWidth - x), std::min(c->Height, r.TargetHeight - y));
				}
			}
			else if (const auto* c = std::get_if<cmd::BindPipeline>(&command))
			{
				r.Pipeline = c->Pipeline;
				r.PipelineSet = false;
				r.PushSet = false;
				// A pipeline's resources are set after it is bound.
				r.Resources.clear();
				r.Entries.clear();
			}
			else if (const auto* c = std::get_if<cmd::PushConstants>(&command))
			{
				std::memcpy(r.Push + c->Offset, bytes.data() + c->DataOffset, c->Size);
				r.PushChanged = true;
			}
			else if (const auto* c = std::get_if<cmd::SetResources>(&command))
			{
				// Copied with their set entries renumbered from 0.
				r.Resources.assign(list.Resources().begin() + c->First, list.Resources().begin() + c->First + c->Count);
				r.Entries.clear();
				for (cmd::ResourceBinding& binding : r.Resources)
				{
					const uint32_t first = (uint32_t)r.Entries.size();
					r.Entries.insert(r.Entries.end(), list.SetEntries().begin() + binding.FirstEntry,
						list.SetEntries().begin() + binding.FirstEntry + binding.EntryCount);
					binding.FirstEntry = first;
				}
			}
			else if (const auto* c = std::get_if<cmd::BindVertexBuffer>(&command))
			{
				r.VertexBuffer = c->Buffer;
				r.VertexOffset = c->Offset;
				r.VertexSet = false;
			}
			else if (const auto* c = std::get_if<cmd::BindIndexBuffer>(&command))
			{
				r.IndexBuffer = c->Buffer;
				r.IndexOffset = c->Offset;
				r.IndexSet = false;
			}
			else if (const auto* c = std::get_if<cmd::Draw>(&command))
			{
				const PipelineEntry* pipeline = m_Pipelines.Get(r.Pipeline);
				if (pipeline && pipeline->Lines)
				{
					// The sequential triangles' edges, from the first vertex.
					if (!prepareDraw(false))
						continue;
					wgpuRenderPassEncoderSetIndexBuffer(r.RenderPass, SequenceEdges(c->VertexCount), WGPUIndexFormat_Uint32, 0, WGPU_WHOLE_SIZE);
					r.IndexSet = false;
					wgpuRenderPassEncoderDrawIndexed(r.RenderPass, 2 * c->VertexCount, c->InstanceCount, 0, (int32_t)c->FirstVertex, c->FirstInstance);
				}
				else if (prepareDraw(false))
				{
					wgpuRenderPassEncoderDraw(r.RenderPass, c->VertexCount, c->InstanceCount, c->FirstVertex, c->FirstInstance);
				}
			}
			else if (const auto* c = std::get_if<cmd::DrawIndexed>(&command))
			{
				const PipelineEntry* pipeline = m_Pipelines.Get(r.Pipeline);
				if (pipeline && pipeline->Lines)
				{
					// The bound index buffer's edges: six indices a triangle.
					BufferEntry* ib = m_Buffers.Get(r.IndexBuffer);
					if (!ib || ib->Shadow.empty())
					{
						HEARTH_LOG_ERROR(LogWebGpu, "a line-fill indexed draw with no index buffer (made with BufferUsage::Index) bound - skipped");
						continue;
					}
					if (!prepareDraw(false))
						continue;
					wgpuRenderPassEncoderSetIndexBuffer(r.RenderPass, EdgesOf(*ib), WGPUIndexFormat_Uint32, 2 * r.IndexOffset, WGPU_WHOLE_SIZE);
					r.IndexSet = false;
					wgpuRenderPassEncoderDrawIndexed(r.RenderPass, 2 * c->IndexCount, c->InstanceCount, 2 * c->FirstIndex, c->VertexOffset, c->FirstInstance);
				}
				else if (prepareDraw(true))
				{
					wgpuRenderPassEncoderDrawIndexed(r.RenderPass, c->IndexCount, c->InstanceCount, c->FirstIndex, c->VertexOffset, c->FirstInstance);
				}
			}
			else if (const auto* c = std::get_if<cmd::Dispatch>(&command))
			{
				if (prepareDispatch())
					wgpuComputePassEncoderDispatchWorkgroups(r.ComputePass, c->X, c->Y, c->Z);
			}
			else if (const auto* c = std::get_if<cmd::DispatchIndirect>(&command))
			{
				const BufferEntry* arguments = indirectArguments(c->Arguments, c->Offset, 12);
				if (arguments && prepareDispatch())
					wgpuComputePassEncoderDispatchWorkgroupsIndirect(r.ComputePass, arguments->Buffer, c->Offset);
			}
			else if (const auto* c = std::get_if<cmd::DrawIndirect>(&command))
			{
				const BufferEntry* arguments = indirectArguments(c->Arguments, c->Offset, 16);
				if (arguments && notLines() && prepareDraw(false))
					wgpuRenderPassEncoderDrawIndirect(r.RenderPass, arguments->Buffer, c->Offset);
			}
			else if (const auto* c = std::get_if<cmd::DrawIndexedIndirect>(&command))
			{
				const BufferEntry* arguments = indirectArguments(c->Arguments, c->Offset, 20);
				if (arguments && notLines() && prepareDraw(true))
					wgpuRenderPassEncoderDrawIndexedIndirect(r.RenderPass, arguments->Buffer, c->Offset);
			}
			else if (const auto* c = std::get_if<cmd::CopyBufferToBuffer>(&command))
			{
				endPasses();
				const BufferEntry* src = m_Buffers.Get(c->Src);
				const BufferEntry* dst = m_Buffers.Get(c->Dst);
				if (r.RenderPass || !src || !dst || (c->SrcOffset | c->DstOffset | c->Size) % 4 != 0)
				{
					HEARTH_LOG_ERROR(LogWebGpu, "CopyBufferToBuffer refused: {}", r.RenderPass ? "inside BeginRendering"
						: (!src || !dst) ? "a buffer is not live" : "WebGPU copies 4-byte-aligned offsets and sizes only");
					continue;
				}
				wgpuCommandEncoderCopyBufferToBuffer(r.Encoder, src->Buffer, c->SrcOffset, dst->Buffer, c->DstOffset, c->Size);
			}
			else if (const auto* c = std::get_if<cmd::CopyBufferToTexture>(&command))
			{
				endPasses();
				const BufferEntry* src = m_Buffers.Get(c->Src);
				const TextureEntry* dst = m_Textures.Get(c->Dst);
				const FormatBlock block = dst ? BlockOf(dst->PixelFormat) : FormatBlock{};
				const uint32_t rowBytes = (uint32_t)block.RowBytes(c->Width);
				const bool volume = dst && dst->Dimension == TextureDimension::Texture3D;
				if (r.RenderPass || !src || !dst || !dst->Texture || volume || rowBytes == 0 || rowBytes % 256 != 0)
				{
					HEARTH_LOG_ERROR(LogWebGpu, "CopyBufferToTexture refused: {}", r.RenderPass ? "inside BeginRendering"
						: (!src || !dst || !dst->Texture) ? "the buffer or texture is not live"
						: volume ? "a 3D texture is written with SetTextureSubresource" : "WebGPU needs 256-byte-aligned rows");
					continue;
				}
				WGPUTexelCopyBufferInfo from = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
				from.buffer = src->Buffer;
				from.layout.bytesPerRow = rowBytes;
				from.layout.rowsPerImage = block.Rows(c->Height);
				WGPUTexelCopyTextureInfo to = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
				to.texture = dst->Texture;
				const WGPUExtent3D size{ WholeBlocks(c->Width, block.Width), WholeBlocks(c->Height, block.Height), 1 };
				wgpuCommandEncoderCopyBufferToTexture(r.Encoder, &from, &to, &size);
			}
			else if (const auto* c = std::get_if<cmd::BeginLabel>(&command))
			{
				Replay::OpenLabel label;
				label.Name.assign(reinterpret_cast<const char*>(bytes.data()) + c->NameOffset, c->NameSize);
				label.Timed = c->Timed;
				const WGPUStringView name{ label.Name.data(), label.Name.size() };
				if (r.RenderPass)
				{
					label.At = Replay::Level::RenderPass;
					wgpuRenderPassEncoderPushDebugGroup(r.RenderPass, name);
				}
				else if (r.ComputePass)
				{
					label.At = Replay::Level::ComputePass;
					wgpuComputePassEncoderPushDebugGroup(r.ComputePass, name);
				}
				else
				{
					wgpuCommandEncoderPushDebugGroup(r.Encoder, name);
				}
				// Begun inside a timed pass: it times that pass.
				if (label.Timed && r.PassBegin >= 0)
				{
					label.Begin = r.PassBegin;
					label.End = r.PassEnd;
				}
				r.Labels.push_back(std::move(label));
			}
			else if (std::holds_alternative<cmd::EndLabel>(command))
			{
				if (r.Labels.empty())
				{
					HEARTH_LOG_ERROR(LogWebGpu, "EndLabel with no label open - ignored");
					continue;
				}
				// A dispatch leaves its compute pass open for the next one; a
				// label begun outside it ends outside it, so the pass ends first.
				if (r.Labels.back().At == Replay::Level::Encoder)
					endPasses();
				Replay::OpenLabel label = std::move(r.Labels.back());
				r.Labels.pop_back();
				if (!label.Closed)
				{
					if (label.At == Replay::Level::RenderPass)
						wgpuRenderPassEncoderPopDebugGroup(r.RenderPass);
					else if (label.At == Replay::Level::ComputePass)
						wgpuComputePassEncoderPopDebugGroup(r.ComputePass);
					else
						wgpuCommandEncoderPopDebugGroup(r.Encoder);
				}
				if (label.Timed && label.Begin >= 0 && r.Timing)
					r.Timing->Ranges.push_back({ std::move(label.Name), (uint32_t)label.Begin, (uint32_t)label.End });
			}
			else if (const auto* c = std::get_if<cmd::CopyTexture>(&command))
			{
				endPasses();
				const TextureEntry* src = m_Textures.Get(c->Src);
				const TextureEntry* dst = m_Textures.Get(c->Dst);
				const bool volume = (src && src->Dimension == TextureDimension::Texture3D) || (dst && dst->Dimension == TextureDimension::Texture3D);
				if (r.RenderPass || !src || !dst || !src->Texture || !dst->Texture || volume || src->PixelFormat != dst->PixelFormat)
				{
					HEARTH_LOG_ERROR(LogWebGpu, "CopyTexture refused: {}", r.RenderPass ? "inside BeginRendering"
						: (!src || !dst || !src->Texture || !dst->Texture) ? "a texture is not live"
						: volume ? "a 3D texture is not copied" : "the formats differ");
					continue;
				}
				const TextureCopy& copy = c->Copy;
				const uint32_t srcWidth = std::max(src->Width >> copy.SrcMip, 1u), srcHeight = std::max(src->Height >> copy.SrcMip, 1u);
				const uint32_t dstWidth = std::max(dst->Width >> copy.DstMip, 1u), dstHeight = std::max(dst->Height >> copy.DstMip, 1u);
				const uint32_t width = copy.Width ? copy.Width : srcWidth, height = copy.Height ? copy.Height : srcHeight;
				const bool whole = copy.SrcX == 0 && copy.SrcY == 0 && copy.DstX == 0 && copy.DstY == 0 && width == srcWidth && height == srcHeight
					&& width == dstWidth && height == dstHeight;
				if (IsDepthFormat(src->PixelFormat) && !whole)
				{
					ReplayDepthCopy(r.Encoder, *src, *dst, copy);
					continue;
				}
				WGPUTexelCopyTextureInfo from = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
				from.texture = src->Texture;
				from.mipLevel = src->BaseMip + copy.SrcMip;
				from.origin = { copy.SrcX, copy.SrcY, src->BaseLayer + copy.SrcLayer };
				WGPUTexelCopyTextureInfo to = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
				to.texture = dst->Texture;
				to.mipLevel = dst->BaseMip + copy.DstMip;
				to.origin = { copy.DstX, copy.DstY, dst->BaseLayer + copy.DstLayer };
				const FormatBlock block = BlockOf(src->PixelFormat);
				const WGPUExtent3D size{ WholeBlocks(width, block.Width), WholeBlocks(height, block.Height), copy.LayerCount };
				wgpuCommandEncoderCopyTextureToTexture(r.Encoder, &from, &to, &size);
			}
			else if (const auto* c = std::get_if<cmd::CopyTextureToBuffer>(&command))
			{
				endPasses();
				const TextureEntry* src = m_Textures.Get(c->Src);
				const BufferEntry* dst = m_Buffers.Get(c->Dst);
				const FormatBlock block = src ? BlockOf(src->PixelFormat) : FormatBlock{};
				const uint32_t texelRow = (uint32_t)block.RowBytes(c->Width);
				const uint32_t rowBytes = c->RowPitch ? c->RowPitch : texelRow;
				const bool volume = src && src->Dimension == TextureDimension::Texture3D;
				const bool depthOk = volume ? c->Depth >= 1 && c->Depth <= src->Depth : c->Depth == 1;
				if (r.RenderPass || !src || !src->Texture || !dst || !depthOk || texelRow == 0 || rowBytes < texelRow || rowBytes % 256 != 0)
				{
					HEARTH_LOG_ERROR(LogWebGpu, "CopyTextureToBuffer refused: {}", r.RenderPass ? "inside BeginRendering"
						: (!src || !src->Texture || !dst) ? "the texture or buffer is not live"
						: !depthOk ? "a slice count past the texture's depth (or not 1 for a 2D texture)" : "WebGPU needs 256-byte-aligned rows (CopyRowPitch)");
					continue;
				}
				WGPUTexelCopyTextureInfo from = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
				from.texture = src->Texture;
				WGPUTexelCopyBufferInfo to = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
				to.buffer = dst->Buffer;
				to.layout.bytesPerRow = rowBytes;
				to.layout.rowsPerImage = block.Rows(c->Height);
				const WGPUExtent3D size{ WholeBlocks(c->Width, block.Width), WholeBlocks(c->Height, block.Height), c->Depth };
				wgpuCommandEncoderCopyTextureToBuffer(r.Encoder, &from, &to, &size);
			}
		}
		endPasses();
		if (r.RenderPass)
		{
			HEARTH_LOG_ERROR(LogWebGpu, "a command list ended inside BeginRendering - the pass is ended for it");
			closeGroups(Replay::Level::RenderPass);
			wgpuRenderPassEncoderEnd(r.RenderPass);
			wgpuRenderPassEncoderRelease(r.RenderPass);
			r.RenderPass = nullptr;
		}
		// A label left open closes with its list (as its Vulkan command
		// buffer's would have to).
		if (!r.Labels.empty())
		{
			HEARTH_LOG_ERROR(LogWebGpu, "a command list ended with {} label(s) open - closed for it", r.Labels.size());
			for (auto it = r.Labels.rbegin(); it != r.Labels.rend(); ++it)
				if (it->At == Replay::Level::Encoder)
					wgpuCommandEncoderPopDebugGroup(r.Encoder);
			r.Labels.clear();
		}
	}

	void WebGpuDevice::ReplayAreaClear(Replay& r, const cmd::BeginRendering& begin, const bool* clearColour, bool clearDepth)
	{
		// The attachments' formats and what is written, as the pipeline's
		// key: a full-screen triangle scissored to the area, the colours
		// written from a uniform, the depth through frag_depth.
		std::vector<WGPUTextureFormat> formats;
		std::string key;
		for (uint32_t i = 0; i < begin.ColorCount; ++i)
		{
			const TextureEntry* texture = m_Textures.Get(begin.Colors[i]);
			if (!texture || !texture->View)
				continue;
			formats.push_back(ToWgpu(texture->PixelFormat));
			key += std::to_string((uint32_t)formats.back()) + (clearColour[formats.size() - 1] ? "w," : "-,");
		}
		const bool hasDepth = IsValid(begin.Depth) && m_Textures.Get(begin.Depth);
		key += hasDepth ? (clearDepth ? "dw" : "d-") : "";
		if (!m_AreaClearLayout)
		{
			WGPUBindGroupLayoutEntry entry = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
			entry.binding = 0;
			entry.visibility = WGPUShaderStage_Fragment;
			entry.buffer.type = WGPUBufferBindingType_Uniform;
			WGPUBindGroupLayoutDescriptor layoutDesc = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
			layoutDesc.label = Label("Hearth area clear");
			layoutDesc.entryCount = 1;
			layoutDesc.entries = &entry;
			m_AreaClearLayout = wgpuDeviceCreateBindGroupLayout(m_Device, &layoutDesc);
		}
		WGPURenderPipeline& pipeline = m_AreaClearPipelines[key];
		if (!pipeline)
		{
			std::string wgsl = R"(
struct Clear { colours : array<vec4f, 8>, depth : vec4f };
@group(0) @binding(0) var<uniform> clear : Clear;

@vertex fn vs(@builtin(vertex_index) i : u32) -> @builtin(position) vec4f {
	let corner = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
	return vec4f(corner * 2.0 - 1.0, 0.0, 1.0);
}

struct Out {
)";
			for (size_t i = 0; i < formats.size(); ++i)
				wgsl += "\t@location(" + std::to_string(i) + ") c" + std::to_string(i) + " : vec4f,\n";
			if (hasDepth)
				wgsl += "\t@builtin(frag_depth) depth : f32,\n";
			if (formats.empty() && !hasDepth)
				return;
			wgsl += "};\n\n@fragment fn fs() -> Out {\n\tvar out : Out;\n";
			for (size_t i = 0; i < formats.size(); ++i)
				wgsl += "\tout.c" + std::to_string(i) + " = clear.colours[" + std::to_string(i) + "];\n";
			if (hasDepth)
				wgsl += "\tout.depth = clear.depth.x;\n";
			wgsl += "\treturn out;\n}\n";
			WGPUShaderSourceWGSL source = WGPU_SHADER_SOURCE_WGSL_INIT;
			source.code = { wgsl.c_str(), WGPU_STRLEN };
			WGPUShaderModuleDescriptor moduleDesc = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
			moduleDesc.nextInChain = &source.chain;
			moduleDesc.label = Label("Hearth area clear");
			WGPUShaderModule module = wgpuDeviceCreateShaderModule(m_Device, &moduleDesc);
			WGPUPipelineLayoutDescriptor pipelineLayoutDesc = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
			pipelineLayoutDesc.bindGroupLayoutCount = 1;
			pipelineLayoutDesc.bindGroupLayouts = &m_AreaClearLayout;
			WGPUPipelineLayout pipelineLayout = wgpuDeviceCreatePipelineLayout(m_Device, &pipelineLayoutDesc);
			std::vector<WGPUColorTargetState> targets(formats.size(), WGPU_COLOR_TARGET_STATE_INIT);
			for (size_t i = 0; i < formats.size(); ++i)
			{
				targets[i].format = formats[i];
				targets[i].writeMask = clearColour[i] ? WGPUColorWriteMask_All : WGPUColorWriteMask_None;
			}
			WGPUFragmentState fragment = WGPU_FRAGMENT_STATE_INIT;
			fragment.module = module;
			fragment.targetCount = targets.size();
			fragment.targets = targets.data();
			WGPUDepthStencilState depth = WGPU_DEPTH_STENCIL_STATE_INIT;
			depth.format = WGPUTextureFormat_Depth32Float;
			depth.depthWriteEnabled = clearDepth ? WGPUOptionalBool_True : WGPUOptionalBool_False;
			depth.depthCompare = WGPUCompareFunction_Always;
			WGPURenderPipelineDescriptor pipelineDesc = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
			pipelineDesc.label = Label("Hearth area clear");
			pipelineDesc.layout = pipelineLayout;
			pipelineDesc.vertex.module = module;
			pipelineDesc.primitive.topology = WGPUPrimitiveTopology_TriangleList;
			pipelineDesc.depthStencil = hasDepth ? &depth : nullptr;
			pipelineDesc.fragment = &fragment;
			pipeline = wgpuDeviceCreateRenderPipeline(m_Device, &pipelineDesc);
			wgpuPipelineLayoutRelease(pipelineLayout);
			wgpuShaderModuleRelease(module);
		}
		float values[9][4] = {};
		for (uint32_t i = 0; i < begin.ColorCount && i < 8; ++i)
			std::memcpy(values[i], begin.ClearValues[i], sizeof(values[i]));
		values[8][0] = begin.DepthClearValue;
		WGPUBufferDescriptor bufferDesc = WGPU_BUFFER_DESCRIPTOR_INIT;
		bufferDesc.label = Label("Hearth area clear values");
		bufferDesc.usage = WGPUBufferUsage_Uniform;
		bufferDesc.size = sizeof values;
		bufferDesc.mappedAtCreation = true;
		WGPUBuffer buffer = wgpuDeviceCreateBuffer(m_Device, &bufferDesc);
		std::memcpy(wgpuBufferGetMappedRange(buffer, 0, sizeof values), values, sizeof values);
		wgpuBufferUnmap(buffer);
		WGPUBindGroupEntry entry = WGPU_BIND_GROUP_ENTRY_INIT;
		entry.binding = 0;
		entry.buffer = buffer;
		entry.size = sizeof values;
		WGPUBindGroupDescriptor groupDesc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
		groupDesc.layout = m_AreaClearLayout;
		groupDesc.entryCount = 1;
		groupDesc.entries = &entry;
		WGPUBindGroup group = wgpuDeviceCreateBindGroup(m_Device, &groupDesc);
		const uint32_t x = std::min(begin.AreaX, r.TargetWidth), y = std::min(begin.AreaY, r.TargetHeight);
		wgpuRenderPassEncoderSetPipeline(r.RenderPass, pipeline);
		wgpuRenderPassEncoderSetBindGroup(r.RenderPass, 0, group, 0, nullptr);
		wgpuRenderPassEncoderSetViewport(r.RenderPass, 0.0f, 0.0f, (float)r.TargetWidth, (float)r.TargetHeight, 0.0f, 1.0f);
		wgpuRenderPassEncoderSetScissorRect(r.RenderPass, x, y, std::min(begin.AreaWidth, r.TargetWidth - x), std::min(begin.AreaHeight, r.TargetHeight - y));
		wgpuRenderPassEncoderDraw(r.RenderPass, 3, 1, 0, 0);
		// The pass's own draws set their state again (the scissor back to the
		// whole target unless one is set).
		wgpuRenderPassEncoderSetScissorRect(r.RenderPass, 0, 0, r.TargetWidth, r.TargetHeight);
		wgpuBindGroupRelease(group);
		wgpuBufferRelease(buffer);
	}

	void WebGpuDevice::ReplayDepthCopy(WGPUCommandEncoder encoder, const TextureEntry& src, const TextureEntry& dst, const TextureCopy& copy)
	{
		if (!m_DepthCopyPipeline)
		{
			// A full-screen triangle; the fragment loads the source texel
			// at its own position shifted by (source - destination) and
			// writes it as its depth.
			constexpr const char* kDepthCopy = R"(
@group(0) @binding(0) var source : texture_2d<f32>;
@group(0) @binding(1) var<uniform> shift : vec4i;

@vertex fn vs(@builtin(vertex_index) i : u32) -> @builtin(position) vec4f {
	let corner = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
	return vec4f(corner * 2.0 - 1.0, 0.0, 1.0);
}

@fragment fn fs(@builtin(position) at : vec4f) -> @builtin(frag_depth) f32 {
	return textureLoad(source, vec2i(at.xy) + shift.xy, 0).r;
}
)";
			WGPUShaderSourceWGSL source = WGPU_SHADER_SOURCE_WGSL_INIT;
			source.code = { kDepthCopy, WGPU_STRLEN };
			WGPUShaderModuleDescriptor moduleDesc = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
			moduleDesc.nextInChain = &source.chain;
			moduleDesc.label = Label("Hearth depth copy");
			WGPUShaderModule module = wgpuDeviceCreateShaderModule(m_Device, &moduleDesc);
			WGPUBindGroupLayoutEntry entries[2] = { WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT, WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT };
			entries[0].binding = 0;
			entries[0].visibility = WGPUShaderStage_Fragment;
			entries[0].texture.sampleType = WGPUTextureSampleType_UnfilterableFloat;
			entries[0].texture.viewDimension = WGPUTextureViewDimension_2D;
			entries[1].binding = 1;
			entries[1].visibility = WGPUShaderStage_Fragment;
			entries[1].buffer.type = WGPUBufferBindingType_Uniform;
			WGPUBindGroupLayoutDescriptor layoutDesc = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
			layoutDesc.label = Label("Hearth depth copy");
			layoutDesc.entryCount = 2;
			layoutDesc.entries = entries;
			m_DepthCopyLayout = wgpuDeviceCreateBindGroupLayout(m_Device, &layoutDesc);
			WGPUPipelineLayoutDescriptor pipelineLayoutDesc = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
			pipelineLayoutDesc.bindGroupLayoutCount = 1;
			pipelineLayoutDesc.bindGroupLayouts = &m_DepthCopyLayout;
			WGPUPipelineLayout pipelineLayout = wgpuDeviceCreatePipelineLayout(m_Device, &pipelineLayoutDesc);
			WGPUDepthStencilState depth = WGPU_DEPTH_STENCIL_STATE_INIT;
			depth.format = WGPUTextureFormat_Depth32Float;
			depth.depthWriteEnabled = WGPUOptionalBool_True;
			depth.depthCompare = WGPUCompareFunction_Always;
			WGPUFragmentState fragment = WGPU_FRAGMENT_STATE_INIT;
			fragment.module = module;
			WGPURenderPipelineDescriptor pipelineDesc = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
			pipelineDesc.label = Label("Hearth depth copy");
			pipelineDesc.layout = pipelineLayout;
			pipelineDesc.vertex.module = module;
			pipelineDesc.primitive.topology = WGPUPrimitiveTopology_TriangleList;
			pipelineDesc.depthStencil = &depth;
			pipelineDesc.fragment = &fragment;
			m_DepthCopyPipeline = wgpuDeviceCreateRenderPipeline(m_Device, &pipelineDesc);
			wgpuPipelineLayoutRelease(pipelineLayout);
			wgpuShaderModuleRelease(module);
		}
		const uint32_t srcWidth = std::max(src.Width >> copy.SrcMip, 1u), srcHeight = std::max(src.Height >> copy.SrcMip, 1u);
		const uint32_t width = copy.Width ? copy.Width : srcWidth, height = copy.Height ? copy.Height : srcHeight;
		const int32_t shift[4] = { (int32_t)copy.SrcX - (int32_t)copy.DstX, (int32_t)copy.SrcY - (int32_t)copy.DstY, 0, 0 };
		WGPUBufferDescriptor bufferDesc = WGPU_BUFFER_DESCRIPTOR_INIT;
		bufferDesc.label = Label("Hearth depth copy shift");
		bufferDesc.usage = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst;
		bufferDesc.size = sizeof shift;
		bufferDesc.mappedAtCreation = true;
		WGPUBuffer shiftBuffer = wgpuDeviceCreateBuffer(m_Device, &bufferDesc);
		std::memcpy(wgpuBufferGetMappedRange(shiftBuffer, 0, sizeof shift), shift, sizeof shift);
		wgpuBufferUnmap(shiftBuffer);
		for (uint32_t layer = 0; layer < copy.LayerCount; ++layer)
		{
			WGPUTextureViewDescriptor sourceDesc = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
			sourceDesc.dimension = WGPUTextureViewDimension_2D;
			sourceDesc.baseMipLevel = src.BaseMip + copy.SrcMip;
			sourceDesc.mipLevelCount = 1;
			sourceDesc.baseArrayLayer = src.BaseLayer + copy.SrcLayer + layer;
			sourceDesc.arrayLayerCount = 1;
			sourceDesc.aspect = WGPUTextureAspect_DepthOnly;
			WGPUTextureView sourceView = wgpuTextureCreateView(src.Texture, &sourceDesc);
			WGPUTextureViewDescriptor targetDesc = sourceDesc;
			targetDesc.baseMipLevel = dst.BaseMip + copy.DstMip;
			targetDesc.baseArrayLayer = dst.BaseLayer + copy.DstLayer + layer;
			targetDesc.aspect = WGPUTextureAspect_All;
			WGPUTextureView targetView = wgpuTextureCreateView(dst.Texture, &targetDesc);
			WGPUBindGroupEntry groupEntries[2] = { WGPU_BIND_GROUP_ENTRY_INIT, WGPU_BIND_GROUP_ENTRY_INIT };
			groupEntries[0].binding = 0;
			groupEntries[0].textureView = sourceView;
			groupEntries[1].binding = 1;
			groupEntries[1].buffer = shiftBuffer;
			groupEntries[1].size = sizeof shift;
			WGPUBindGroupDescriptor groupDesc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
			groupDesc.layout = m_DepthCopyLayout;
			groupDesc.entryCount = 2;
			groupDesc.entries = groupEntries;
			WGPUBindGroup group = wgpuDeviceCreateBindGroup(m_Device, &groupDesc);
			WGPURenderPassDepthStencilAttachment depth = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
			depth.view = targetView;
			depth.depthLoadOp = WGPULoadOp_Load;
			depth.depthStoreOp = WGPUStoreOp_Store;
			depth.depthClearValue = 1.0f; // unused with Load, but the browser reads it
			WGPURenderPassDescriptor passDesc = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
			passDesc.label = Label("Hearth depth copy");
			passDesc.depthStencilAttachment = &depth;
			WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(encoder, &passDesc);
			wgpuRenderPassEncoderSetPipeline(pass, m_DepthCopyPipeline);
			wgpuRenderPassEncoderSetBindGroup(pass, 0, group, 0, nullptr);
			wgpuRenderPassEncoderSetScissorRect(pass, copy.DstX, copy.DstY, width, height);
			wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
			wgpuRenderPassEncoderEnd(pass);
			wgpuRenderPassEncoderRelease(pass);
			wgpuBindGroupRelease(group);
			wgpuTextureViewRelease(sourceView);
			wgpuTextureViewRelease(targetView);
		}
		wgpuBufferRelease(shiftBuffer);
	}

	uint64_t WebGpuDevice::Submit(QueueHandle, std::span<const CommandListHandle> commandLists,
		std::span<const TimelineWait> waits, std::span<const TimelineSignal> signals)
	{
		AssertDeviceThread("Submit");
		// The record workers' buffer writes, ahead of the work that reads them.
		ApplyPendingBufferWrites();
		FreeRetired();
		const uint64_t last = LastSubmittedValue();
		// One queue: a wait for submitted work is its order already.
		for (const TimelineWait& wait : waits)
			if (wait.Value > last)
				HEARTH_LOG_ERROR(LogWebGpu, "Submit waits for timeline value {}, never submitted (the last is {}): not waited", wait.Value, last);
		uint64_t value = last + 1;
		for (const TimelineSignal& signal : signals)
			value = std::max(value, signal.Value);

		std::vector<const WebGpuCommandList*> lists;
		uint64_t work = 0;
		uint32_t passes = 0;
		bool timedLabels = false;
		{
			std::lock_guard lock(m_ListsMutex);
			for (const CommandListHandle handle : commandLists)
			{
				std::unique_ptr<WebGpuCommandList>* list = m_Lists.Get(handle);
				if (!list)
				{
					HEARTH_LOG_ERROR(LogWebGpu, "Submit of an invalid command list - left out");
					continue;
				}
				lists.push_back(list->get());
				work += (*list)->WorkCount();
				for (const cmd::Command& command : (*list)->Commands())
				{
					passes += std::holds_alternative<cmd::BeginRendering>(command) || std::holds_alternative<cmd::Dispatch>(command)
						|| std::holds_alternative<cmd::DispatchIndirect>(command) ? 1u : 0u;
					if (const auto* label = std::get_if<cmd::BeginLabel>(&command))
						timedLabels = timedLabels || label->Timed;
				}
			}
		}
		const uint32_t stride = m_PushAlignment;
		EnsurePushCapacity((work + 1) * stride);

		// The submit's timestamps: two a pass, when a timed label can use
		// them (WebGPU's query sets hold at most 4096).
		SubmitTiming timing;
#if defined(HEARTH_GPU_DEBUG)
		if (m_TimestampQuery && m_TimingSink && timedLabels && passes > 0)
		{
			timing.Capacity = std::min(2u * passes, 4096u);
			WGPUQuerySetDescriptor queryDesc = WGPU_QUERY_SET_DESCRIPTOR_INIT;
			queryDesc.label = Label("Hearth pass timestamps");
			queryDesc.type = WGPUQueryType_Timestamp;
			queryDesc.count = timing.Capacity;
			timing.Queries = wgpuDeviceCreateQuerySet(m_Device, &queryDesc);
		}
#else
		(void)timedLabels;
		(void)passes;
#endif

		std::vector<uint8_t> pushData;
		WGPUCommandEncoderDescriptor encoderDesc = WGPU_COMMAND_ENCODER_DESCRIPTOR_INIT;
		WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(m_Device, &encoderDesc);
		for (const WebGpuCommandList* list : lists)
		{
			// Each list starts from nothing bound, as a Vulkan command buffer
			// does.
			Replay replay;
			replay.Encoder = encoder;
			replay.PushData = &pushData;
			replay.PushStride = stride;
			replay.Timing = &timing;
			ReplayList(replay, *list);
		}
		// The timestamps resolve into a buffer the read maps once the work
		// is done.
		WGPUBuffer timingRead = nullptr;
		if (timing.Queries && !timing.Ranges.empty())
		{
			WGPUBufferDescriptor bufferDesc = WGPU_BUFFER_DESCRIPTOR_INIT;
			bufferDesc.label = Label("Hearth pass timestamps (resolved)");
			bufferDesc.usage = WGPUBufferUsage_QueryResolve | WGPUBufferUsage_CopySrc;
			bufferDesc.size = (uint64_t)timing.Used * sizeof(uint64_t);
			WGPUBuffer resolved = wgpuDeviceCreateBuffer(m_Device, &bufferDesc);
			bufferDesc.label = Label("Hearth pass timestamps (read)");
			bufferDesc.usage = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
			timingRead = wgpuDeviceCreateBuffer(m_Device, &bufferDesc);
			wgpuCommandEncoderResolveQuerySet(encoder, timing.Queries, 0, timing.Used, resolved, 0);
			wgpuCommandEncoderCopyBufferToBuffer(encoder, resolved, 0, timingRead, 0, bufferDesc.size);
			wgpuBufferRelease(resolved);
		}
		WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
		wgpuCommandEncoderRelease(encoder);
		// Queue order: the write lands before the commands that read it.
		if (!pushData.empty())
			wgpuQueueWriteBuffer(m_Queue, m_PushBuffer, 0, pushData.data(), pushData.size());
		wgpuQueueSubmit(m_Queue, 1, &commands);
		wgpuCommandBufferRelease(commands);
		if (timing.Queries)
			wgpuQuerySetRelease(timing.Queries);
		if (timingRead)
			ReportTiming(timing, timingRead);

		m_Timeline->Submitted.store(value, std::memory_order_release);
		WGPUQueueWorkDoneCallbackInfo doneInfo = WGPU_QUEUE_WORK_DONE_CALLBACK_INFO_INIT;
		doneInfo.mode = WGPUCallbackMode_AllowSpontaneous;
		doneInfo.userdata1 = new std::shared_ptr<Timeline>(m_Timeline);
		doneInfo.userdata2 = reinterpret_cast<void*>(static_cast<uintptr_t>(value));
		doneInfo.callback = [](WGPUQueueWorkDoneStatus status, WGPUStringView message, void* userdata1, void* userdata2) {
			std::unique_ptr<std::shared_ptr<Timeline>> timeline(static_cast<std::shared_ptr<Timeline>*>(userdata1));
			const uint64_t done = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(userdata2));
			// A cancelled or failed wait still ends: its work will never be
			// reported.
			if (status != WGPUQueueWorkDoneStatus_Success && status != WGPUQueueWorkDoneStatus_CallbackCancelled)
				HEARTH_LOG_WARN(LogWebGpu, "the queue's work for value {} ended with status {}: {}", done, (int)status, View(message));
			(*timeline)->Complete(done);
		};
		wgpuQueueOnSubmittedWorkDone(m_Queue, doneInfo);
		return value;
	}

	void WebGpuDevice::ReportTiming(SubmitTiming& timing, WGPUBuffer resolved)
	{
#if defined(HEARTH_GPU_DEBUG)
		struct Read
		{
			GpuTimingSink* Sink = nullptr;
			WGPUBuffer Buffer = nullptr;
			uint32_t Count = 0, FrameIndex = 0;
			std::vector<SubmitTiming::Range> Ranges;
		};
		auto* read = new Read{ m_TimingSink, resolved, timing.Used, m_TimingSink->CurrentFrameIndex(), std::move(timing.Ranges) };
		WGPUBufferMapCallbackInfo mapInfo = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
		mapInfo.mode = WGPUCallbackMode_AllowSpontaneous;
		mapInfo.userdata1 = read;
		mapInfo.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void* userdata, void*) {
			std::unique_ptr<Read> read(static_cast<Read*>(userdata));
			if (status == WGPUMapAsyncStatus_Success)
			{
				const auto* stamps = static_cast<const uint64_t*>(wgpuBufferGetConstMappedRange(read->Buffer, 0, read->Count * sizeof(uint64_t)));
				if (stamps)
					for (const SubmitTiming::Range& range : read->Ranges)
						if (stamps[range.End] >= stamps[range.Begin])
							read->Sink->GpuPassPair(stamps[range.Begin], stamps[range.End], read->FrameIndex, range.Name.c_str(), false);
				wgpuBufferUnmap(read->Buffer);
			}
			wgpuBufferRelease(read->Buffer);
		};
		wgpuBufferMapAsync(read->Buffer, WGPUMapMode_Read, 0, (size_t)read->Count * sizeof(uint64_t), mapInfo);
#else
		(void)timing;
		wgpuBufferRelease(resolved);
#endif
	}

	uint64_t WebGpuDevice::LastSubmittedValue() const { return m_Timeline->Submitted.load(std::memory_order_acquire); }
	uint64_t WebGpuDevice::CompletedValue() const { return m_Timeline->Completed.load(std::memory_order_acquire); }

	void WebGpuDevice::FreeRetired()
	{
		const uint64_t completed = CompletedValue();
		auto keep = std::remove_if(m_Retired.begin(), m_Retired.end(), [&](const Retired& retired) {
			if (retired.AfterValue > completed)
				return false;
			if (retired.What == Retired::Kind::Buffer)
			{
				if (BufferEntry* entry = m_Buffers.Get(retired.Which))
				{
					ForgetResourceGroups(entry->Buffer);
					wgpuBufferDestroy(entry->Buffer);
					wgpuBufferRelease(entry->Buffer);
					if (entry->Edges)
					{
						wgpuBufferDestroy(entry->Edges);
						wgpuBufferRelease(entry->Edges);
					}
					m_Buffers.Free(retired.Which);
				}
			}
			else if (TextureEntry* entry = m_Textures.Get(retired.Which))
			{
				ForgetResourceGroups(entry->View);
				if (entry->View)
					wgpuTextureViewRelease(entry->View);
				if (entry->StorageView)
				{
					ForgetResourceGroups(entry->StorageView);
					wgpuTextureViewRelease(entry->StorageView);
				}
				if (entry->Owned && entry->Texture)
				{
					wgpuTextureDestroy(entry->Texture);
					wgpuTextureRelease(entry->Texture);
				}
				if (entry->OwnsDefaultSampler && entry->DefaultSampler)
					wgpuSamplerRelease(entry->DefaultSampler);
				if (entry->BindlessIndex != ~0u)
					m_FreeBindless.push_back(entry->BindlessIndex);
				m_Textures.Free(retired.Which);
			}
			return true;
		});
		m_Retired.erase(keep, m_Retired.end());
	}

	void WebGpuDevice::WaitIdle()
	{
		if (IsDeviceThread())
			return;
		const uint64_t target = LastSubmittedValue();
		std::unique_lock lock(m_Timeline->Mutex);
		m_Timeline->Done.wait(lock, [&]() { return m_Timeline->Completed.load(std::memory_order_acquire) >= target; });
	}

	void WebGpuDevice::Poll()
	{
		// Moved out first: a callback may start another read.
		std::vector<std::function<void()>> refused = std::move(m_RefusedReads);
		m_RefusedReads.clear();
		for (const std::function<void()>& deliver : refused)
			deliver();
	}

	void WebGpuDevice::ReadTextureAsync(TextureHandle handle, TextureState, TextureReadCallback done)
	{
		AssertDeviceThread("ReadTextureAsync");
		const TextureEntry* entry = m_Textures.Get(handle);
		const FormatBlock block = entry ? BlockOf(entry->PixelFormat) : FormatBlock{};
		if (!entry || !entry->Texture || block.Bytes == 0 || (IsValid(entry->Parent) && entry->Dimension != TextureDimension::Texture2D)
			|| entry->Dimension == TextureDimension::Texture3D)
		{
			HEARTH_LOG_ERROR(LogWebGpu, "ReadTextureAsync of an invalid texture, one of an unknown format, a view that is not 2D, or a 3D texture");
			m_RefusedReads.push_back([done = std::move(done)] { done(false, {}, 0, 0); });
			return;
		}
		struct Read
		{
			TextureReadCallback Done;
			WGPUBuffer Buffer = nullptr;
			uint32_t Width = 0, Height = 0, Rows = 0, RowBytes = 0, AlignedRow = 0;
		};
		auto* read = new Read{ std::move(done), nullptr, entry->Width, entry->Height, block.Rows(entry->Height), (uint32_t)block.RowBytes(entry->Width), 0 };
		read->AlignedRow = (read->RowBytes + 255) & ~255u;

		WGPUBufferDescriptor bufferDesc = WGPU_BUFFER_DESCRIPTOR_INIT;
		bufferDesc.label = Label("Hearth texture read");
		bufferDesc.usage = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
		bufferDesc.size = (uint64_t)read->AlignedRow * read->Rows;
		read->Buffer = wgpuDeviceCreateBuffer(m_Device, &bufferDesc);

		WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(m_Device, nullptr);
		WGPUTexelCopyTextureInfo from = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
		from.texture = entry->Texture;
		from.mipLevel = entry->BaseMip;
		from.origin = { 0, 0, entry->BaseLayer };
		if (IsDepthFormat(entry->PixelFormat))
			from.aspect = WGPUTextureAspect_DepthOnly;
		WGPUTexelCopyBufferInfo to = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
		to.buffer = read->Buffer;
		to.layout.bytesPerRow = read->AlignedRow;
		to.layout.rowsPerImage = read->Rows;
		const WGPUExtent3D size{ WholeBlocks(read->Width, block.Width), WholeBlocks(read->Height, block.Height), 1 };
		wgpuCommandEncoderCopyTextureToBuffer(encoder, &from, &to, &size);
		WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
		wgpuCommandEncoderRelease(encoder);
		wgpuQueueSubmit(m_Queue, 1, &commands);
		wgpuCommandBufferRelease(commands);

		WGPUBufferMapCallbackInfo mapInfo = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
		mapInfo.mode = WGPUCallbackMode_AllowSpontaneous;
		mapInfo.userdata1 = read;
		mapInfo.callback = [](WGPUMapAsyncStatus status, WGPUStringView message, void* userdata, void*) {
			std::unique_ptr<Read> read(static_cast<Read*>(userdata));
			std::vector<uint8_t> pixels;
			bool ok = status == WGPUMapAsyncStatus_Success;
			if (ok)
			{
				const auto* mapped = static_cast<const uint8_t*>(wgpuBufferGetConstMappedRange(read->Buffer, 0, (size_t)read->AlignedRow * read->Rows));
				ok = mapped != nullptr;
				if (ok)
				{
					pixels.resize((size_t)read->RowBytes * read->Rows);
					for (uint32_t y = 0; y < read->Rows; ++y)
						std::memcpy(pixels.data() + (size_t)y * read->RowBytes, mapped + (size_t)y * read->AlignedRow, read->RowBytes);
				}
				wgpuBufferUnmap(read->Buffer);
			}
			else
			{
				// The device's teardown cancels the reads still in flight:
				// the caller hears of it (ok = false), nothing went wrong.
				if (status == WGPUMapAsyncStatus_Aborted || status == WGPUMapAsyncStatus_CallbackCancelled)
					HEARTH_LOG_INFO(LogWebGpu, "a texture read was cancelled: {}", View(message));
				else
					HEARTH_LOG_ERROR(LogWebGpu, "a texture read failed (status {}): {}", (int)status, View(message));
			}
			wgpuBufferRelease(read->Buffer);
			read->Done(ok, std::move(pixels), read->Width, read->Height);
		};
		wgpuBufferMapAsync(read->Buffer, WGPUMapMode_Read, 0, (size_t)read->AlignedRow * read->Rows, mapInfo);
	}

	void WebGpuDevice::ReadBufferAsync(BufferHandle handle, uint64_t offset, uint64_t size, BufferReadCallback done)
	{
		AssertDeviceThread("ReadBufferAsync");
		const BufferEntry* entry = m_Buffers.Get(handle);
		// WebGPU copies buffers in 4-byte steps: the read covers the aligned
		// range and hands back the bytes asked for.
		const uint64_t begin = offset & ~3ull;
		const uint64_t end = (offset + size + 3) & ~3ull;
		if (!entry || entry->Retiring || size == 0 || end > ((entry->Size + 3) & ~3ull))
		{
			HEARTH_LOG_ERROR(LogWebGpu, "ReadBufferAsync of an invalid buffer, or a range past its end");
			m_RefusedReads.push_back([done = std::move(done)] { done(false, {}); });
			return;
		}
		if (entry->Readback)
		{
			// Mapped where it lies: mapping offsets are 8-byte aligned.
			struct Direct
			{
				BufferReadCallback Done;
				WGPUBuffer Buffer = nullptr;
				uint64_t Skip = 0, Size = 0, Mapped = 0;
			};
			const uint64_t mapBegin = offset & ~7ull;
			auto* read = new Direct{ std::move(done), entry->Buffer, offset - mapBegin, size, end - mapBegin };
			wgpuBufferAddRef(read->Buffer);
			WGPUBufferMapCallbackInfo mapInfo = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
			mapInfo.mode = WGPUCallbackMode_AllowSpontaneous;
			mapInfo.userdata1 = read;
			mapInfo.userdata2 = reinterpret_cast<void*>((uintptr_t)mapBegin);
			mapInfo.callback = [](WGPUMapAsyncStatus status, WGPUStringView message, void* userdata, void* at) {
				std::unique_ptr<Direct> read(static_cast<Direct*>(userdata));
				std::vector<uint8_t> bytes;
				bool ok = status == WGPUMapAsyncStatus_Success;
				if (ok)
				{
					const auto* mapped = static_cast<const uint8_t*>(
						wgpuBufferGetConstMappedRange(read->Buffer, (size_t)reinterpret_cast<uintptr_t>(at), (size_t)read->Mapped));
					ok = mapped != nullptr;
					if (ok)
						bytes.assign(mapped + read->Skip, mapped + read->Skip + read->Size);
					wgpuBufferUnmap(read->Buffer);
				}
				else
				{
					HEARTH_LOG_ERROR(LogWebGpu, "a readback buffer's map failed (status {}): {}", (int)status, View(message));
				}
				wgpuBufferRelease(read->Buffer);
				read->Done(ok, std::move(bytes));
			};
			wgpuBufferMapAsync(read->Buffer, WGPUMapMode_Read, (size_t)mapBegin, (size_t)read->Mapped, mapInfo);
			return;
		}
		struct Read
		{
			BufferReadCallback Done;
			WGPUBuffer Buffer = nullptr;
			uint64_t Skip = 0, Size = 0, Mapped = 0;
		};
		auto* read = new Read{ std::move(done), nullptr, offset - begin, size, end - begin };
		WGPUBufferDescriptor bufferDesc = WGPU_BUFFER_DESCRIPTOR_INIT;
		bufferDesc.label = Label("Hearth buffer read");
		bufferDesc.usage = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
		bufferDesc.size = read->Mapped;
		read->Buffer = wgpuDeviceCreateBuffer(m_Device, &bufferDesc);
		WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(m_Device, nullptr);
		wgpuCommandEncoderCopyBufferToBuffer(encoder, entry->Buffer, begin, read->Buffer, 0, read->Mapped);
		WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
		wgpuCommandEncoderRelease(encoder);
		wgpuQueueSubmit(m_Queue, 1, &commands);
		wgpuCommandBufferRelease(commands);
		WGPUBufferMapCallbackInfo mapInfo = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
		mapInfo.mode = WGPUCallbackMode_AllowSpontaneous;
		mapInfo.userdata1 = read;
		mapInfo.callback = [](WGPUMapAsyncStatus status, WGPUStringView message, void* userdata, void*) {
			std::unique_ptr<Read> read(static_cast<Read*>(userdata));
			std::vector<uint8_t> bytes;
			bool ok = status == WGPUMapAsyncStatus_Success;
			if (ok)
			{
				const auto* mapped = static_cast<const uint8_t*>(wgpuBufferGetConstMappedRange(read->Buffer, 0, (size_t)read->Mapped));
				ok = mapped != nullptr;
				if (ok)
					bytes.assign(mapped + read->Skip, mapped + read->Skip + read->Size);
				wgpuBufferUnmap(read->Buffer);
			}
			else
			{
				// The device's teardown cancels the reads still in flight.
				if (status == WGPUMapAsyncStatus_Aborted || status == WGPUMapAsyncStatus_CallbackCancelled)
					HEARTH_LOG_INFO(LogWebGpu, "a buffer read was cancelled: {}", View(message));
				else
					HEARTH_LOG_ERROR(LogWebGpu, "a buffer read failed (status {}): {}", (int)status, View(message));
			}
			wgpuBufferRelease(read->Buffer);
			read->Done(ok, std::move(bytes));
		};
		wgpuBufferMapAsync(read->Buffer, WGPUMapMode_Read, 0, (size_t)read->Mapped, mapInfo);
	}

	SwapchainHandle WebGpuDevice::CreateSwapchain(void*)
	{
		LogOnce(s_SwapchainNotice, "CreateSwapchain (a canvas presents through webgpu::WebGpuPresenter or webgpu::CanvasSurface)");
		return {};
	}

	void WebGpuDevice::DestroySwapchain(SwapchainHandle) {}

} // namespace hearth::rhi::webgpu
