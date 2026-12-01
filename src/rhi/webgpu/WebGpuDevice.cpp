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
			default: return Format::Undefined;
			}
		}

		uint32_t BytesPerPixel(Format format)
		{
			switch (format)
			{
			case Format::R8_UNORM: return 1;
			case Format::R16G16_SFLOAT:
			case Format::R16G16_UNORM:
			case Format::R32_SFLOAT:
			case Format::D32_SFLOAT:
			case Format::B8G8R8A8_UNORM:
			case Format::B8G8R8A8_SRGB:
			case Format::R8G8B8A8_UNORM:
			case Format::R8G8B8A8_SRGB: return 4;
			case Format::R16G16B16A16_SFLOAT:
			case Format::R32G32_SFLOAT: return 8;
			case Format::R32G32B32_SFLOAT: return 12;
			case Format::R32G32B32A32_SFLOAT: return 16;
			case Format::Undefined: return 0;
			}
			return 0;
		}

		WGPUVertexFormat ToVertexFormat(Format format)
		{
			switch (format)
			{
			case Format::R32_SFLOAT: return WGPUVertexFormat_Float32;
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

		std::once_flag s_SpirvNotice, s_ReloadNotice, s_InvalidateNotice, s_SwapchainNotice, s_LineNotice, s_Rg16Notice;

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
			HEARTH_LOG_INFO(LogWebGpu, "WebGPU adapter: vendor '{}', architecture '{}', device '{}' ({})", View(info.vendor), View(info.architecture),
				View(info.device), type);
			wgpuAdapterInfoFreeMembers(info);
		}
		m_Limits = WGPU_LIMITS_INIT;
		wgpuDeviceGetLimits(m_Device, &m_Limits);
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
		});
		m_Textures.ForEach([](TextureEntry& entry) {
			if (entry.View)
				wgpuTextureViewRelease(entry.View);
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
		// Every buffer is written through the queue and may be copied from.
		WGPUBufferUsage usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc;
		if (HasUsage(desc.Usage, BufferUsage::Vertex))
			usage |= WGPUBufferUsage_Vertex;
		if (HasUsage(desc.Usage, BufferUsage::Index))
			usage |= WGPUBufferUsage_Index;
		if (HasUsage(desc.Usage, BufferUsage::Storage))
			usage |= WGPUBufferUsage_Storage;
		WGPUBufferDescriptor bufferDesc = WGPU_BUFFER_DESCRIPTOR_INIT;
		bufferDesc.label = Label(debugName);
		bufferDesc.usage = usage;
		bufferDesc.size = (desc.Size + 3) & ~3ull;
		BufferEntry entry;
		entry.Buffer = wgpuDeviceCreateBuffer(m_Device, &bufferDesc);
		entry.Size = desc.Size;
		entry.Storage = HasUsage(desc.Usage, BufferUsage::Storage);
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
		AssertDeviceThread("SetBufferData");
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
		const uint32_t bpp = BytesPerPixel(format);
		for (uint32_t mip = 0; mip < levels.size(); ++mip)
		{
			const uint32_t w = std::max(width >> mip, 1u), h = std::max(height >> mip, 1u);
			const uint64_t expected = (uint64_t)w * h * bpp;
			if (levels[mip].size() < expected)
			{
				HEARTH_LOG_ERROR(LogWebGpu, "texture level {} holds {} bytes of the {} a {}x{} level needs - not written", mip, levels[mip].size(), expected, w, h);
				continue;
			}
			WGPUTexelCopyTextureInfo dst = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
			dst.texture = texture;
			dst.mipLevel = mip;
			WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
			layout.bytesPerRow = w * bpp;
			layout.rowsPerImage = h;
			const WGPUExtent3D size{ w, h, 1 };
			wgpuQueueWriteTexture(m_Queue, &dst, levels[mip].data(), (size_t)expected, &layout, &size);
		}
	}

	TextureHandle WebGpuDevice::CreateTexture(const TextureDesc& desc, const void* initialData, uint64_t dataSize, const char* debugName)
	{
		AssertDeviceThread("CreateTexture");
		HEARTH_ASSERT(!(desc.RenderTarget && desc.DepthTarget), "a render target is colour or depth, not both");
		const WGPUTextureFormat format = ToWgpu(desc.PixelFormat);
		if (format == WGPUTextureFormat_Undefined)
		{
			if (desc.PixelFormat == Format::R16G16_UNORM)
				LogOnce(s_Rg16Notice, "R16G16_UNORM (a core-WebGPU texture format)");
			HEARTH_LOG_ERROR(LogWebGpu, "texture '{}': format {} has no WebGPU equivalent - not created", debugName ? debugName : "", (uint32_t)desc.PixelFormat);
			return {};
		}
		const uint32_t mips = std::max(desc.MipLevels, 1u);
		WGPUTextureDescriptor textureDesc = WGPU_TEXTURE_DESCRIPTOR_INIT;
		textureDesc.label = Label(debugName);
		textureDesc.usage = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst | WGPUTextureUsage_CopySrc;
		if (desc.RenderTarget || desc.DepthTarget)
			textureDesc.usage |= WGPUTextureUsage_RenderAttachment;
		HEARTH_ASSERT(!desc.Cube || (desc.Width == desc.Height && !desc.DepthTarget), "a cube is a square colour texture");
		const uint32_t layers = desc.Cube ? 6u : 1u;
		textureDesc.size = { desc.Width, desc.Height, layers };
		textureDesc.format = format;
		textureDesc.mipLevelCount = mips;
		TextureEntry entry;
		entry.Texture = wgpuDeviceCreateTexture(m_Device, &textureDesc);
		if (!entry.Texture)
		{
			HEARTH_LOG_ERROR(LogWebGpu, "texture '{}' was not created", debugName ? debugName : "");
			return {};
		}
		if (desc.Cube)
		{
			WGPUTextureViewDescriptor viewDesc = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
			viewDesc.dimension = WGPUTextureViewDimension_Cube;
			viewDesc.arrayLayerCount = 6;
			entry.View = wgpuTextureCreateView(entry.Texture, &viewDesc);
			entry.Dimension = TextureDimension::Cube;
		}
		else
		{
			entry.View = wgpuTextureCreateView(entry.Texture, nullptr);
		}
		entry.Layers = layers;
		entry.Width = desc.Width;
		entry.Height = desc.Height;
		entry.MipLevels = mips;
		entry.PixelFormat = desc.PixelFormat;
		entry.Owned = true;
		entry.BindlessIndex = AllocateBindlessIndex();
		// The Vulkan descriptor's sampler: a single level filters as the
		// desc says, depth never, a mip chain or a cube linearly through its
		// levels; all clamp.
		entry.DefaultLinear = !desc.DepthTarget && (mips > 1 || desc.Cube || desc.Sampler == SamplerKind::Linear);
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
		const std::vector<std::vector<uint8_t>>& mipLevels, const char* debugName)
	{
		return CreateTextureFromBakedMips(width, height, mipLevels, Format::R8G8B8A8_UNORM, debugName);
	}

	TextureHandle WebGpuDevice::CreateTextureFromBakedMips(uint32_t width, uint32_t height,
		const std::vector<std::vector<uint8_t>>& mipLevels, Format format, const char* debugName)
	{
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
		const bool cube = desc.Dimension == TextureDimension::Cube;
		const bool inRange = desc.MipCount >= 1 && desc.BaseMip + desc.MipCount <= parent->MipLevels && desc.LayerCount >= 1
			&& desc.BaseLayer + desc.LayerCount <= parent->Layers && (!cube || (parent->Layers == 6 && desc.BaseLayer == 0 && desc.LayerCount == 6))
			&& (cube || desc.LayerCount == 1);
		HEARTH_ASSERT(inRange, "a view's mips and layers lie inside its texture (a cube view is all six faces, a 2D view one)");
		if (!inRange)
		{
			HEARTH_LOG_ERROR(LogWebGpu, "texture view '{}' refused: mips {}+{}, layers {}+{} of a texture of {} mips and {} layers", debugName ? debugName : "",
				desc.BaseMip, desc.MipCount, desc.BaseLayer, desc.LayerCount, parent->MipLevels, parent->Layers);
			return {};
		}
		WGPUTextureViewDescriptor viewDesc = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
		viewDesc.label = Label(debugName);
		viewDesc.dimension = cube ? WGPUTextureViewDimension_Cube : WGPUTextureViewDimension_2D;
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
		const uint32_t texelBytes = TexelBytes(entry->PixelFormat);
		if (mip >= entry->MipLevels || layer >= entry->Layers || texelBytes == 0 || size != (uint64_t)width * height * texelBytes)
		{
			HEARTH_LOG_ERROR(LogWebGpu, "SetTextureSubresource refused: mip {} layer {}, {} bytes (the level is {}x{} of {}-byte texels, {} mips, {} layers)",
				mip, layer, size, width, height, texelBytes, entry->MipLevels, entry->Layers);
			return;
		}
		WGPUTexelCopyTextureInfo destination = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
		destination.texture = entry->Texture;
		destination.mipLevel = mip;
		destination.origin = { 0, 0, layer };
		WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
		layout.bytesPerRow = width * texelBytes;
		layout.rowsPerImage = height;
		const WGPUExtent3D extent{ width, height, 1 };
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

	DeviceLimits WebGpuDevice::GetLimits() const
	{
		DeviceLimits limits;
		limits.SampledTexturesPerStage = m_Limits.maxSampledTexturesPerShaderStage;
		limits.SamplersPerStage = m_Limits.maxSamplersPerShaderStage;
		limits.StorageBuffersPerStage = m_Limits.maxStorageBuffersPerShaderStage;
		limits.PushConstantBytes = WebGpuCommandList::kMaxPushConstantBytes;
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

	Device::ShaderReloadResult WebGpuDevice::ReloadShader(std::string_view, std::span<const uint32_t>)
	{
		LogOnce(s_ReloadNotice, "shader reload");
		ShaderReloadResult result;
		result.Refusal = "shader reload is not supported on WebGPU";
		return result;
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
			const uint32_t fields[3] = { (uint32_t)slot.Kind, (uint32_t)slot.Dimension, slot.Capacity };
			key.append(reinterpret_cast<const char*>(fields), sizeof(fields));
		}
		return key;
	}

	namespace {

		bool IsDepthFormat(Format format)
		{
			return format == Format::D32_SFLOAT;
		}

		// The colour formats core WebGPU cannot filter.
		bool IsUnfilterableFormat(Format format)
		{
			switch (format)
			{
			case Format::R32_SFLOAT:
			case Format::R32G32_SFLOAT:
			case Format::R32G32B32A32_SFLOAT:
				return true;
			default:
				return false;
			}
		}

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
			}
			return "?";
		}

		bool IsBufferKind(ResourceKind kind) { return kind == ResourceKind::Buffer || kind == ResourceKind::BufferRW; }

		// A slot's bindings in group 0.
		uint32_t BindingCount(const ResourceSlot& slot)
		{
			return IsBufferKind(slot.Kind) ? 1u : slot.Kind == ResourceKind::TextureSet ? 2u * slot.Capacity : 2u;
		}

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
			const uint32_t pairs = slot.Kind == ResourceKind::TextureSet ? slot.Capacity : 1u;
			for (uint32_t pair = 0; pair < pairs; ++pair)
			{
				WGPUBindGroupLayoutEntry texture = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
				texture.binding = (uint32_t)entries.size();
				texture.visibility = shared;
				texture.texture.viewDimension = slot.Dimension == TextureDimension::Cube ? WGPUTextureViewDimension_Cube : WGPUTextureViewDimension_2D;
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
			bool linear = texture->DefaultLinear, compare = false;
			if (IsValid(samplerHandle))
			{
				const SamplerEntry* sampler = m_Samplers.Get(samplerHandle);
				if (!sampler)
					return "the sampler is not live";
				wgpuSampler = sampler->Sampler;
				linear = sampler->Linear;
				compare = sampler->Compare;
			}
			else if (kind == ResourceKind::ShadowTexture)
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
				formatOk = !depth && !IsUnfilterableFormat(texture->PixelFormat);
				samplerOk = !compare;
				break;
			}
			if (!formatOk)
				return "a texture of format " + std::to_string((uint32_t)texture->PixelFormat) + " does not suit the slot";
			if (texture->Dimension != dimension)
				return std::string("a ") + (texture->Dimension == TextureDimension::Cube ? "cube" : "2D") + " texture on a "
					+ (dimension == TextureDimension::Cube ? "cube" : "2D") + " slot";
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
		uint32_t textures = 0, buffers = 0;
		for (const ResourceSlot& slot : resources.Slots)
		{
			ResourceSlot copy = slot;
			copy.Name = nullptr;
			layout.Slots.push_back(copy);
			layout.Names.emplace_back(slot.Name ? slot.Name : "");
			if (IsBufferKind(slot.Kind))
				++buffers;
			else
				textures += slot.Kind == ResourceKind::TextureSet ? slot.Capacity : 1u;
			if (slot.Kind == ResourceKind::TextureSet && slot.Capacity == 0)
			{
				HEARTH_LOG_ERROR(LogWebGpu, "pipeline '{}' refused: set slot '{}' has no capacity", debugName ? debugName : "", layout.Names.back());
				return false;
			}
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
		if (desc.PolygonMode == PolygonFillMode::Line)
		{
			LogOnce(s_LineNotice, "line fill mode (wireframe pipelines draw filled)");
			HEARTH_LOG_WARN(LogWebGpu, "pipeline '{}' draws filled: WebGPU has no line fill mode", name);
		}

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
			: WGPUBlendComponent{ WGPUBlendOperation_Add, WGPUBlendFactor_One, WGPUBlendFactor_Zero };
		WGPUColorTargetState targets[PipelineStateDesc::kMaxColorAttachments];
		const uint32_t colourCount = std::min(desc.ColorAttachmentCount, PipelineStateDesc::kMaxColorAttachments);
		for (uint32_t i = 0; i < colourCount; ++i)
		{
			targets[i] = WGPU_COLOR_TARGET_STATE_INIT;
			targets[i].format = ToWgpu(desc.ColorAttachmentFormats[i]);
			targets[i].blend = desc.EnableBlend ? &blend : nullptr;
			if (targets[i].format == WGPUTextureFormat_Undefined)
			{
				HEARTH_LOG_ERROR(LogWebGpu, "pipeline '{}' refused: colour attachment {} format {} has no WebGPU equivalent", name, i, (uint32_t)desc.ColorAttachmentFormats[i]);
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
		entry.Render = wgpuDeviceCreateRenderPipeline(m_Device, &pipelineDesc);
		entry.PushConstantSize = desc.PushConstantSize;
		entry.Group0 = std::move(group0);
		wgpuPipelineLayoutRelease(pipelineDesc.layout);
		if (!entry.Render)
		{
			HEARTH_LOG_ERROR(LogWebGpu, "pipeline '{}' was not created", name);
			return {};
		}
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
		return entry.Compute ? m_Pipelines.Add<PipelineHandle>(entry) : PipelineHandle{};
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
		std::lock_guard lock(m_ListsMutex);
		return m_Lists.Add<CommandListHandle>(std::make_unique<WebGpuCommandList>());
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
		const auto endPasses = [&r]() {
			if (r.ComputePass)
			{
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

		const std::vector<uint8_t>& bytes = list.Bytes();
		for (const cmd::Command& command : list.Commands())
		{
			if (const auto* c = std::get_if<cmd::BeginRendering>(&command))
			{
				endPasses();
				if (r.RenderPass)
				{
					HEARTH_LOG_ERROR(LogWebGpu, "BeginRendering inside a render pass - the open pass is ended first");
					wgpuRenderPassEncoderEnd(r.RenderPass);
					wgpuRenderPassEncoderRelease(r.RenderPass);
					r.RenderPass = nullptr;
				}
				WGPURenderPassColorAttachment colours[AttachmentDesc::kMaxColorAttachments];
				uint32_t colourCount = 0;
				r.TargetWidth = r.TargetHeight = 0;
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
					colour.loadOp = c->ClearColor[i] ? WGPULoadOp_Clear : WGPULoadOp_Load;
					colour.storeOp = WGPUStoreOp_Store;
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
						}
						else
						{
							depth.depthLoadOp = c->ClearDepth ? WGPULoadOp_Clear : WGPULoadOp_Load;
							depth.depthStoreOp = WGPUStoreOp_Store;
							depth.depthClearValue = 1.0f;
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
				WGPURenderPassDescriptor passDesc = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
				passDesc.colorAttachmentCount = colourCount;
				passDesc.colorAttachments = colours;
				passDesc.depthStencilAttachment = hasDepth ? &depth : nullptr;
				r.RenderPass = wgpuCommandEncoderBeginRenderPass(r.Encoder, &passDesc);
				r.PipelineSet = r.VertexSet = r.IndexSet = r.PushSet = false;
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
				if (prepareDraw(false))
					wgpuRenderPassEncoderDraw(r.RenderPass, c->VertexCount, c->InstanceCount, c->FirstVertex, c->FirstInstance);
			}
			else if (const auto* c = std::get_if<cmd::DrawIndexed>(&command))
			{
				if (prepareDraw(true))
					wgpuRenderPassEncoderDrawIndexed(r.RenderPass, c->IndexCount, c->InstanceCount, c->FirstIndex, c->VertexOffset, c->FirstInstance);
			}
			else if (const auto* c = std::get_if<cmd::Dispatch>(&command))
			{
				const PipelineEntry* pipeline = m_Pipelines.Get(r.Pipeline);
				if (r.RenderPass || !pipeline || !pipeline->Compute)
				{
					HEARTH_LOG_ERROR(LogWebGpu, "a dispatch {} - skipped", r.RenderPass ? "inside BeginRendering" : "with no compute pipeline bound");
					continue;
				}
				WGPUBindGroup group0 = m_EmptyGroup;
				if (!pipeline->Group0.Empty())
				{
					group0 = MakeGroup0(pipeline->Group0, r.Resources, r.Entries);
					if (!group0)
						continue;
				}
				if (!r.ComputePass)
				{
					r.ComputePass = wgpuCommandEncoderBeginComputePass(r.Encoder, nullptr);
					r.PushSet = false;
				}
				wgpuComputePassEncoderSetBindGroup(r.ComputePass, 0, group0, 0, nullptr);
				wgpuComputePassEncoderSetPipeline(r.ComputePass, pipeline->Compute);
				if (pushOffset(*pipeline))
				{
					wgpuComputePassEncoderSetBindGroup(r.ComputePass, 1, m_PushGroup[1], 1, &r.PushOffset);
					r.PushSet = true;
				}
				wgpuComputePassEncoderDispatchWorkgroups(r.ComputePass, c->X, c->Y, c->Z);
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
				const uint32_t rowBytes = c->Width * (dst ? BytesPerPixel(dst->PixelFormat) : 0);
				if (r.RenderPass || !src || !dst || !dst->Texture || rowBytes == 0 || rowBytes % 256 != 0)
				{
					HEARTH_LOG_ERROR(LogWebGpu, "CopyBufferToTexture refused: {}", r.RenderPass ? "inside BeginRendering"
						: (!src || !dst || !dst->Texture) ? "the buffer or texture is not live" : "WebGPU needs 256-byte-aligned rows");
					continue;
				}
				WGPUTexelCopyBufferInfo from = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
				from.buffer = src->Buffer;
				from.layout.bytesPerRow = rowBytes;
				from.layout.rowsPerImage = c->Height;
				WGPUTexelCopyTextureInfo to = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
				to.texture = dst->Texture;
				const WGPUExtent3D size{ c->Width, c->Height, 1 };
				wgpuCommandEncoderCopyBufferToTexture(r.Encoder, &from, &to, &size);
			}
			else if (const auto* c = std::get_if<cmd::CopyTextureToBuffer>(&command))
			{
				endPasses();
				const TextureEntry* src = m_Textures.Get(c->Src);
				const BufferEntry* dst = m_Buffers.Get(c->Dst);
				const uint32_t rowBytes = c->Width * (src ? BytesPerPixel(src->PixelFormat) : 0);
				if (r.RenderPass || !src || !src->Texture || !dst || rowBytes == 0 || rowBytes % 256 != 0)
				{
					HEARTH_LOG_ERROR(LogWebGpu, "CopyTextureToBuffer refused: {}", r.RenderPass ? "inside BeginRendering"
						: (!src || !src->Texture || !dst) ? "the texture or buffer is not live" : "WebGPU needs 256-byte-aligned rows");
					continue;
				}
				WGPUTexelCopyTextureInfo from = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
				from.texture = src->Texture;
				WGPUTexelCopyBufferInfo to = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
				to.buffer = dst->Buffer;
				to.layout.bytesPerRow = rowBytes;
				to.layout.rowsPerImage = c->Height;
				const WGPUExtent3D size{ c->Width, c->Height, 1 };
				wgpuCommandEncoderCopyTextureToBuffer(r.Encoder, &from, &to, &size);
			}
		}
		endPasses();
		if (r.RenderPass)
		{
			HEARTH_LOG_ERROR(LogWebGpu, "a command list ended inside BeginRendering - the pass is ended for it");
			wgpuRenderPassEncoderEnd(r.RenderPass);
			wgpuRenderPassEncoderRelease(r.RenderPass);
			r.RenderPass = nullptr;
		}
	}

	uint64_t WebGpuDevice::Submit(QueueHandle, std::span<const CommandListHandle> commandLists,
		std::span<const TimelineWait> waits, std::span<const TimelineSignal> signals)
	{
		AssertDeviceThread("Submit");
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
			}
		}
		const uint32_t stride = m_PushAlignment;
		EnsurePushCapacity((work + 1) * stride);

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
			ReplayList(replay, *list);
		}
		WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
		wgpuCommandEncoderRelease(encoder);
		// Queue order: the write lands before the commands that read it.
		if (!pushData.empty())
			wgpuQueueWriteBuffer(m_Queue, m_PushBuffer, 0, pushData.data(), pushData.size());
		wgpuQueueSubmit(m_Queue, 1, &commands);
		wgpuCommandBufferRelease(commands);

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
					m_Buffers.Free(retired.Which);
				}
			}
			else if (TextureEntry* entry = m_Textures.Get(retired.Which))
			{
				ForgetResourceGroups(entry->View);
				if (entry->View)
					wgpuTextureViewRelease(entry->View);
				if (entry->Owned && entry->Texture)
				{
					wgpuTextureDestroy(entry->Texture);
					wgpuTextureRelease(entry->Texture);
				}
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

	void WebGpuDevice::ReadTextureAsync(TextureHandle handle, ReadCallback done)
	{
		AssertDeviceThread("ReadTextureAsync");
		const TextureEntry* entry = m_Textures.Get(handle);
		const uint32_t bpp = entry ? BytesPerPixel(entry->PixelFormat) : 0;
		if (!entry || !entry->Texture || bpp == 0 || (IsValid(entry->Parent) && entry->Dimension == TextureDimension::Cube))
		{
			HEARTH_LOG_ERROR(LogWebGpu, "ReadTextureAsync of an invalid texture, one of an unknown format, or a cube view");
			done(false, {}, 0, 0);
			return;
		}
		struct Read
		{
			ReadCallback Done;
			WGPUBuffer Buffer = nullptr;
			uint32_t Width = 0, Height = 0, RowBytes = 0, AlignedRow = 0;
		};
		auto* read = new Read{ std::move(done), nullptr, entry->Width, entry->Height, entry->Width * bpp, 0 };
		read->AlignedRow = (read->RowBytes + 255) & ~255u;

		WGPUBufferDescriptor bufferDesc = WGPU_BUFFER_DESCRIPTOR_INIT;
		bufferDesc.label = Label("Hearth texture read");
		bufferDesc.usage = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
		bufferDesc.size = (uint64_t)read->AlignedRow * read->Height;
		read->Buffer = wgpuDeviceCreateBuffer(m_Device, &bufferDesc);

		WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(m_Device, nullptr);
		WGPUTexelCopyTextureInfo from = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
		from.texture = entry->Texture;
		from.mipLevel = entry->BaseMip;
		from.origin = { 0, 0, entry->BaseLayer };
		WGPUTexelCopyBufferInfo to = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
		to.buffer = read->Buffer;
		to.layout.bytesPerRow = read->AlignedRow;
		to.layout.rowsPerImage = read->Height;
		const WGPUExtent3D size{ read->Width, read->Height, 1 };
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
				const auto* mapped = static_cast<const uint8_t*>(wgpuBufferGetConstMappedRange(read->Buffer, 0, (size_t)read->AlignedRow * read->Height));
				ok = mapped != nullptr;
				if (ok)
				{
					pixels.resize((size_t)read->RowBytes * read->Height);
					for (uint32_t y = 0; y < read->Height; ++y)
						std::memcpy(pixels.data() + (size_t)y * read->RowBytes, mapped + (size_t)y * read->AlignedRow, read->RowBytes);
				}
				wgpuBufferUnmap(read->Buffer);
			}
			else
			{
				HEARTH_LOG_ERROR(LogWebGpu, "a texture read failed (status {}): {}", (int)status, View(message));
			}
			wgpuBufferRelease(read->Buffer);
			read->Done(ok, std::move(pixels), read->Width, read->Height);
		};
		wgpuBufferMapAsync(read->Buffer, WGPUMapMode_Read, 0, (size_t)read->AlignedRow * read->Height, mapInfo);
	}

	SwapchainHandle WebGpuDevice::CreateSwapchain(void*)
	{
		LogOnce(s_SwapchainNotice, "CreateSwapchain (a canvas presents through webgpu::CanvasPresenter)");
		return {};
	}

	void WebGpuDevice::DestroySwapchain(SwapchainHandle) {}

} // namespace hearth::rhi::webgpu
