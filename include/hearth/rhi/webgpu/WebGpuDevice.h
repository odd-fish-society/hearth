#pragma once

// The WebGPU device (a web build's GPU layer), over webgpu.h.
//
// WebGPU objects belong to the JS thread that made them, and the adapter and
// device arrive asynchronously, once that thread has returned to the
// browser's event loop. So a program asks for its device and returns:
//
//     int main()
//     {
//         hearth::rhi::webgpu::RequestDevice("#canvas", [](std::unique_ptr<hearth::rhi::webgpu::WebGpuDevice> device) {
//             if (!device)
//                 return; // the reason is logged
//             StartFrames(std::move(device)); // emscripten_set_main_loop(...)
//         });
//         return 0; // the runtime stays alive (-sEXIT_RUNTIME=0, the default)
//     }
//
// The thread that asked is the device's thread: every create, destroy and
// Submit runs there. Command lists record on any thread (into a CPU stream
// the Submit replays).
//
// What WebGPU cannot do the device says once in the log rather than
// pretending: bindless (indices are handed out, BindGlobalSet does nothing,
// nothing can sample a texture through it), shader reload, SPIR-V shaders
// (CreateShaderFromDesc with WGSL is the way), swapchains (CanvasPresenter
// is), labels, timestamps and dynamic depth bias.
//
// The timeline: each Submit signals the next value, and a value completes
// when the queue reports its work done (wgpuQueueOnSubmittedWorkDone, a
// callback from the browser's event loop) or the device is lost. A wait for
// a value already submitted is the queue's own order (a no-op); a wait for
// one never submitted is an error. WaitIdle never blocks
// the device's thread - nothing completes until that thread returns to the
// browser - so there it returns at once; on another thread it blocks until
// the last submitted value completes.

#include "hearth/rhi/Device.h"
#include "hearth/rhi/webgpu/WebGpuCommandList.h"

#include <webgpu/webgpu.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace hearth::rhi::webgpu {

	class WebGpuDevice;

	using DeviceCallback = std::function<void(std::unique_ptr<WebGpuDevice> device)>;

	// Asks the browser for an adapter and a device, and for a surface on the
	// canvas `canvasSelector` (a CSS selector, "#canvas"; null for none),
	// then calls `done` on this thread with the device - or null, with the
	// reason logged. Returns at once.
	void RequestDevice(const char* canvasSelector, DeviceCallback done);

	// What a texture pair of a pipeline's group 0 holds (BindingLayout).
	enum class TextureBindingKind : uint8_t
	{
		// `texture_2d<f32>` and a filtering `sampler`: the 8-bit and
		// half-float colour formats, filtered or not.
		Filterable,
		// `texture_2d<f32>` and a non-filtering `sampler` (a nearest one):
		// any colour format, the 32-bit float ones included, or a depth
		// format read as its stored values (`textureLoad`; WebGPU cannot
		// sample depth through a filtering or plain sampler otherwise).
		Unfilterable,
		// `texture_depth_2d` and a `sampler_comparison`: a depth format
		// through a comparison sampler (SamplerDesc::CompareEnable).
		Depth,
	};

	// One texture pair of a pipeline's group 0: its kind, and whether the
	// texture is sampled as a 2D texture or a cube (`texture_cube<f32>`,
	// `texture_depth_cube`) - the bound texture or view must be one.
	struct TextureBinding
	{
		TextureBindingKind Kind = TextureBindingKind::Filterable;
		TextureDimension Dimension = TextureDimension::Texture2D;
	};

	// A pipeline's group 0: the texture pairs (texture i at binding 2i, its
	// sampler at 2i + 1, visible to the fragment stage), then the read-only
	// storage buffers (buffer j at binding 2 * Textures.size() + j, visible
	// to the vertex and fragment stages):
	//
	//     @group(0) @binding(0) var t0 : texture_2d<f32>;        // Filterable
	//     @group(0) @binding(1) var s0 : sampler;
	//     @group(0) @binding(2) var t1 : texture_depth_2d;       // Depth
	//     @group(0) @binding(3) var s1 : sampler_comparison;
	//     @group(0) @binding(4) var t2 : texture_cube<f32>;      // Filterable, Cube
	//     @group(0) @binding(5) var s2 : sampler;
	//     @group(0) @binding(6) var<storage, read> b0 : Block;   // buffer 0
	struct BindingLayout
	{
		std::span<const TextureBinding> Textures; // at most WebGpuCommandList::kMaxBoundTextures
		uint32_t StorageBuffers = 0;              // at most WebGpuCommandList::kMaxBoundStorageBuffers
	};

	class WebGpuDevice final : public Device
	{
	public:
		~WebGpuDevice() override;
		WebGpuDevice(const WebGpuDevice&) = delete;
		WebGpuDevice& operator=(const WebGpuDevice&) = delete;

		BufferHandle CreateBuffer(const BufferDesc& desc, const char* debugName) override;
		void DestroyBuffer(BufferHandle handle) override;
		// Through the queue (wgpuQueueWriteBuffer): the bytes reach the
		// buffer before any work submitted after the call. Sizes and offsets
		// are 4-byte multiples.
		void SetBufferData(BufferHandle handle, const void* data, uint64_t size, uint64_t offset) override;
		void UploadBufferViaStaging(BufferHandle handle, const void* data, uint64_t size) override;
		void WriteBindlessBuffer(uint32_t index, BufferHandle handle) override;

		TextureHandle CreateTexture(const TextureDesc& desc, const void* initialData, uint64_t dataSize, const char* debugName) override;
		TextureHandle CreateTextureFromBakedMips(uint32_t width, uint32_t height,
			const std::vector<std::vector<uint8_t>>& mipLevels, const char* debugName) override;
		// The same in `format` (RGBA8 UNORM or sRGB, BGRA8 likewise): one
		// level per entry, as many as given (a full chain is
		// floor(log2(max(width, height))) + 1 levels).
		TextureHandle CreateTextureFromBakedMips(uint32_t width, uint32_t height,
			const std::vector<std::vector<uint8_t>>& mipLevels, Format format, const char* debugName);
		// `nativeImage` is a WGPUTexture the caller owns.
		TextureHandle CreateTextureFromNativeImage(void* nativeImage, uint32_t width, uint32_t height, Format format) override;
		// `nativeImage` is a WGPUTexture the caller owns; the handle has a
		// view of it (a render target), nothing more.
		TextureHandle AdoptExternalImage(void* nativeImage) override;
		void DestroyTexture(TextureHandle handle) override;
		void SetTextureData(TextureHandle handle, const void* data, uint64_t size) override;
		// Through the queue (wgpuQueueWriteTexture), like SetTextureData.
		void SetTextureSubresource(TextureHandle handle, uint32_t mip, uint32_t layer, const void* data, uint64_t size) override;
		TextureHandle CreateTextureView(TextureHandle texture, const TextureViewDesc& desc, const char* debugName) override;
		void UpdateTextureBakedMips(TextureHandle handle, const std::vector<std::vector<uint8_t>>& mipLevels) override;
		uint32_t GetBindlessIndex(TextureHandle handle) override;

		SamplerHandle CreateSampler(const SamplerDesc& desc, const char* debugName) override;
		void DestroySampler(SamplerHandle handle) override;

		// Refused (an invalid handle, logged): WebGPU takes WGSL only.
		ShaderHandle CreateShader(std::span<const uint32_t> spirv, ShaderStage stage, const char* debugName, const ShaderIdentity* identity) override;
		// Requires desc.Wgsl.
		ShaderHandle CreateShaderFromDesc(const ShaderDesc& desc) override;
		void DestroyShader(ShaderHandle handle) override;
		ShaderReloadResult ReloadShader(std::string_view name, std::span<const uint32_t> spirv) override;
		void InvalidatePipelines(const ShaderSourceId& source) override;

		// Triangle lists, no culling, counter-clockwise front faces (as on
		// Vulkan); group 0 is an empty set (the bindless set's place) and
		// group 1 the push constants when PushConstantSize > 0.
		PipelineHandle CreatePipeline(const PipelineStateDesc& desc, const char* debugName) override;
		// The same with group 0 laid out as `layout` says (WebGPU only),
		// bound per draw with WebGpuCommandList::BindTextures and
		// BindStorageBuffers. A pipeline without a fragment shader is
		// depth-only.
		PipelineHandle CreatePipeline(const PipelineStateDesc& desc, const BindingLayout& layout, const char* debugName);
		// The same with `textureCount` Filterable texture pairs and no
		// storage buffer (0 is the plain form).
		PipelineHandle CreatePipeline(const PipelineStateDesc& desc, uint32_t textureCount, const char* debugName);
		PipelineHandle CreateComputePipeline(const ComputePipelineDesc& desc, const char* debugName) override;
		void DestroyPipeline(PipelineHandle handle) override;

		CommandListHandle CreateCommandList(QueueHandle queue, uint32_t threadIndex) override;
		void DestroyCommandList(CommandListHandle handle) override;
		CommandList* GetCommandList(CommandListHandle handle) override;

		QueueHandle GetQueue(QueueKind kind) override;

		// Queue writes are already ordered before later submits: no batch to
		// gather.
		void BeginUploadBatch() override {}
		void EndUploadBatch() override {}

		uint64_t Submit(QueueHandle queue, std::span<const CommandListHandle> commandLists,
			std::span<const TimelineWait> waits, std::span<const TimelineSignal> signals) override;

		void WaitIdle() override;

		// Refused (logged): a canvas presents through CanvasPresenter.
		SwapchainHandle CreateSwapchain(void* window) override;
		void DestroySwapchain(SwapchainHandle handle) override;

		// The last value a Submit signalled, and the last the queue reported
		// done (any thread).
		uint64_t LastSubmittedValue() const;
		uint64_t CompletedValue() const;
		bool IsDeviceThread() const { return std::this_thread::get_id() == m_Thread; }

		WGPUInstance GetInstance() const { return m_Instance; }
		WGPUAdapter GetAdapter() const { return m_Adapter; }
		WGPUDevice GetDevice() const { return m_Device; }
		WGPUQueue GetWgpuQueue() const { return m_Queue; }
		// The surface on the canvas RequestDevice named (null without one).
		WGPUSurface GetCanvasSurface() const { return m_Surface; }
		const std::string& CanvasSelector() const { return m_CanvasSelector; }
		const WGPULimits& Limits() const { return m_Limits; }
		// The group-0 texture bind groups cached (one per distinct set bound).
		size_t CachedTextureGroups() const { return m_TextureGroups.size(); }

		// The texture's WebGPU objects, for code that works with them
		// directly (null for an invalid handle).
		WGPUTexture GetTexture(TextureHandle handle) const;
		WGPUTextureView GetTextureView(TextureHandle handle) const;
		// Reads level 0 of a texture's first layer back - or, for a 2D view
		// (CreateTextureView), the view's level of its layer: one face of a
		// cube - after the work submitted so far: `done` gets the pixels in
		// tightly packed rows (the texture's own format), or ok = false. The
		// read is asynchronous - `done` runs on the device's thread once the
		// browser has the bytes, after this call has returned to it. What a
		// test or a capture reads a frame with; a cube view is refused.
		using ReadCallback = std::function<void(bool ok, std::vector<uint8_t> pixels, uint32_t width, uint32_t height)>;
		void ReadTextureAsync(TextureHandle handle, ReadCallback done);

		// Points an adopted handle (AdoptExternalImage) at another texture,
		// keeping the handle: how a presenter hands out the canvas's texture
		// of the frame under one handle.
		void RetargetAdoptedTexture(TextureHandle handle, WGPUTexture texture);

	private:
		friend void RequestDevice(const char*, DeviceCallback);
		struct Timeline;
		struct Replay;

		WebGpuDevice(WGPUInstance instance, WGPUAdapter adapter, WGPUDevice device, WGPUSurface surface, std::string canvasSelector,
			std::shared_ptr<Timeline> timeline);

		// A generation-checked table of one kind of object. Handles are
		// never reused until the slot is freed.
		template <typename T>
		class Table
		{
		public:
			template <typename H>
			H Add(T value)
			{
				uint32_t index = 0;
				if (!m_Free.empty())
				{
					index = m_Free.back();
					m_Free.pop_back();
				}
				else
				{
					index = (uint32_t)m_Slots.size();
					m_Slots.emplace_back();
				}
				Slot& slot = m_Slots[index];
				slot.Value = std::move(value);
				slot.Live = true;
				H handle;
				handle.Index = index;
				handle.Generation = slot.Generation;
				return handle;
			}
			T* Get(const Handle& handle)
			{
				if (handle.Index >= m_Slots.size())
					return nullptr;
				Slot& slot = m_Slots[handle.Index];
				return slot.Live && slot.Generation == handle.Generation ? &slot.Value : nullptr;
			}
			const T* Get(const Handle& handle) const { return const_cast<Table*>(this)->Get(handle); }
			void Free(const Handle& handle)
			{
				Slot& slot = m_Slots[handle.Index];
				slot.Value = T{};
				slot.Live = false;
				++slot.Generation;
				m_Free.push_back(handle.Index);
			}
			template <typename Fn>
			void ForEach(Fn&& fn)
			{
				for (Slot& slot : m_Slots)
					if (slot.Live)
						fn(slot.Value);
			}

		private:
			struct Slot
			{
				T Value{};
				uint32_t Generation = 0;
				bool Live = false;
			};
			std::vector<Slot> m_Slots;
			std::vector<uint32_t> m_Free;
		};

		struct BufferEntry
		{
			WGPUBuffer Buffer = nullptr;
			uint64_t Size = 0;
			bool Storage = false; // made with BufferUsage::Storage
			bool Retiring = false;
		};
		struct SamplerEntry
		{
			WGPUSampler Sampler = nullptr;
			bool Linear = false;
			bool Compare = false;
		};
		// A pipeline's group 0 (BindingLayout, held by value).
		struct GroupLayout
		{
			uint32_t TextureCount = 0;
			uint32_t BufferCount = 0;
			TextureBindingKind Kinds[WebGpuCommandList::kMaxBoundTextures] = {};
			TextureDimension Dimensions[WebGpuCommandList::kMaxBoundTextures] = {};
			bool Empty() const { return TextureCount == 0 && BufferCount == 0; }
			// Names the layout among the cached ones.
			uint64_t Key() const;
		};
		struct TextureEntry
		{
			WGPUTexture Texture = nullptr;
			WGPUTextureView View = nullptr;
			uint32_t Width = 0, Height = 0, MipLevels = 1;
			uint32_t Layers = 1;
			Format PixelFormat = Format::Undefined;
			// How the view samples (a cube texture's default view is the
			// cube).
			TextureDimension Dimension = TextureDimension::Texture2D;
			uint32_t BindlessIndex = ~0u;
			bool Owned = false; // the device made the texture (else only the view is ours)
			bool Retiring = false;
			// A view's texture (CreateTextureView), its first level and layer,
			// and a texture's live views.
			TextureHandle Parent;
			uint32_t BaseMip = 0, BaseLayer = 0;
			uint32_t ViewCount = 0;
		};
		struct ShaderEntry
		{
			WGPUShaderModule Module = nullptr;
			ShaderStage Stage = ShaderStage::Vertex;
			std::string Name;
		};
		struct PipelineEntry
		{
			WGPURenderPipeline Render = nullptr;
			WGPUComputePipeline Compute = nullptr;
			uint32_t PushConstantSize = 0;
			GroupLayout Group0;
		};
		// A destroyed object, freed once the queue has finished the work
		// submitted after it was destroyed.
		struct Retired
		{
			enum class Kind : uint8_t { Buffer, Texture } What;
			Handle Which;
			uint64_t AfterValue = 0;
		};

		void AssertDeviceThread(const char* what) const;
		void FreeRetired();
		uint32_t AllocateBindlessIndex();
		void WriteTextureLevels(WGPUTexture texture, Format format, uint32_t width, uint32_t height,
			const std::vector<std::vector<uint8_t>>& levels);
		WGPUPipelineLayout MakePipelineLayout(bool compute, uint32_t pushConstantSize, WGPUBindGroupLayout group0);
		void EnsurePushCapacity(uint64_t bytes);
		void ReplayList(Replay& replay, const WebGpuCommandList& list);
		WGPUBindGroupLayout Group0Layout(const GroupLayout& layout);
		// Group 0 for a pipeline's textures and buffers: one bind group per
		// distinct (layout, views, samplers, buffers), reused by every draw
		// and frame that binds the same set; null (logged) when one is not
		// live or does not suit its binding.
		WGPUBindGroup MakeGroup0(const GroupLayout& layout, const cmd::BindTextures& textures, const cmd::BindStorageBuffers& buffers);
		// Drops the cached groups naming a view, sampler or buffer about to
		// go.
		void ForgetTextureGroups(const void* object);

		WGPUInstance m_Instance = nullptr;
		WGPUAdapter m_Adapter = nullptr;
		WGPUDevice m_Device = nullptr;
		WGPUQueue m_Queue = nullptr;
		WGPUSurface m_Surface = nullptr;
		std::string m_CanvasSelector;
		WGPULimits m_Limits{};
		std::thread::id m_Thread;

		Table<BufferEntry> m_Buffers;
		Table<TextureEntry> m_Textures;
		Table<SamplerEntry> m_Samplers;
		Table<ShaderEntry> m_Shaders;
		Table<PipelineEntry> m_Pipelines;
		// Lists may be looked up from any thread.
		mutable std::mutex m_ListsMutex;
		Table<std::unique_ptr<WebGpuCommandList>> m_Lists;
		std::vector<Retired> m_Retired;
		uint32_t m_NextBindless = 0;
		std::vector<uint32_t> m_FreeBindless;

		// Group 0 (empty, the bindless set's place) and the push-constant
		// group 1 (graphics and compute visibility), over one storage
		// buffer written per Submit.
		// Group 0's layouts by texture count (index 0 unused), and the cached
		// texture groups keyed by layout, then each pair's view and sampler.
		std::map<uint64_t, WGPUBindGroupLayout> m_GroupLayouts;
		std::map<std::vector<const void*>, WGPUBindGroup> m_TextureGroups;
		WGPUBindGroupLayout m_EmptyLayout = nullptr;
		WGPUBindGroup m_EmptyGroup = nullptr;
		WGPUBindGroupLayout m_PushLayout[2] = {};
		WGPUBindGroup m_PushGroup[2] = {};
		WGPUBuffer m_PushBuffer = nullptr;
		uint64_t m_PushCapacity = 0;
		uint32_t m_PushAlignment = 256;

		std::shared_ptr<Timeline> m_Timeline;
	};

} // namespace hearth::rhi::webgpu
