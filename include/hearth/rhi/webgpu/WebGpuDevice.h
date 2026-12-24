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
// pretending: bindless (indices are handed out, BindGlobalSet does nothing;
// resource tables bind instead), SPIR-V shaders (CreateShaderFromDesc with
// WGSL is the way), swapchains (CanvasSurface and WebGpuPresenter are), raw timestamp writes
// (timed labels time passes instead) and dynamic depth bias. A line-fill
// pipeline draws each triangle's edges as a line list.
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
#include "hearth/rhi/GpuFrameDebugData.h"
#include "hearth/rhi/webgpu/WebGpuCommandList.h"

#include <webgpu/webgpu.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <unordered_map>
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

	// A pipeline's group 0 is its ResourceLayout (Resources.h), numbered in
	// slot order: a texture slot is its texture then its sampler, a buffer
	// slot one binding, a set of capacity C its C textures and samplers,
	// pairwise. A layout of a Texture, a ShadowTexture, a Buffer, a cube and
	// a TextureSet of 2:
	//
	//     @group(0) @binding(0) var t0 : texture_2d<f32>;        // Texture
	//     @group(0) @binding(1) var s0 : sampler;
	//     @group(0) @binding(2) var t1 : texture_depth_2d;       // ShadowTexture
	//     @group(0) @binding(3) var s1 : sampler_comparison;
	//     @group(0) @binding(4) var<storage, read> b2 : Block;   // Buffer (read_write: BufferRW)
	//     @group(0) @binding(5) var t3 : texture_cube<f32>;      // Texture, Cube
	//     @group(0) @binding(6) var s3 : sampler;
	//     @group(0) @binding(7) var t4_0 : texture_2d<f32>;      // TextureSet, entry 0
	//     @group(0) @binding(8) var s4_0 : sampler;
	//     @group(0) @binding(9) var t4_1 : texture_2d<f32>;      // entry 1
	//     @group(0) @binding(10) var s4_1 : sampler;
	//
	// A slot of dimension Texture3D is `texture_3d<f32>`. A
	// TextureUnfilterable slot is `texture_2d<f32>` (unfilterable-float)
	// with a non-filtering sampler. Textures and read-only buffers are
	// visible to the vertex and fragment stages, a read-write buffer to the
	// fragment stage, everything in a compute pipeline to the compute stage.
	// Unbound set entries take the first entry.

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
		// Buffers have no bindless slot on WebGPU (~0u): SetResources binds
		// them.
		uint32_t GetBindlessIndex(BufferHandle handle) override;

		TextureHandle CreateTexture(const TextureDesc& desc, const void* initialData, uint64_t dataSize, const char* debugName) override;
		using Device::CreateTextureFromBakedMips;
		// A streamed prefix's finer levels start as the finest resident one
		// repeated texel by texel (the Vulkan device filters it up), until
		// UploadTextureMip replaces them. `format` is RGBA8 UNORM or sRGB
		// (BGRA8 likewise), or a block-compressed one, whose size is whole
		// blocks and whose chain comes whole: one level per entry, as many as given (a full
		// chain is floor(log2(max(width, height))) + 1 levels).
		TextureHandle CreateTextureFromBakedMips(uint32_t width, uint32_t height,
			const std::vector<std::vector<uint8_t>>& mipLevels, Format format, const char* debugName, uint32_t firstMipCount = 0) override;
		// `nativeImage` is a WGPUTexture the caller owns.
		TextureHandle CreateTextureFromNativeImage(void* nativeImage, uint32_t width, uint32_t height, Format format) override;
		// `nativeImage` is a WGPUTexture the caller owns; the handle has a
		// view of it (a render target), nothing more.
		TextureHandle AdoptExternalImage(void* nativeImage) override;
		void DestroyTexture(TextureHandle handle) override;
		void SetTextureData(TextureHandle handle, const void* data, uint64_t size) override;
		// Through the queue (wgpuQueueWriteTexture), like SetTextureData.
		void SetTextureSubresource(TextureHandle handle, uint32_t mip, uint32_t layer, const void* data, uint64_t size) override;
		/// Writes a rectangle of one mip of one layer of a 2D texture (Device::SetTextureRegion), through the queue.
		void SetTextureRegion(TextureHandle handle, uint32_t mip, uint32_t layer, uint32_t x, uint32_t y, uint32_t width, uint32_t height,
			const void* data, uint64_t size) override;
		TextureHandle CreateTextureView(TextureHandle texture, const TextureViewDesc& desc, const char* debugName) override;
		void UpdateTextureBakedMips(TextureHandle handle, const std::vector<std::vector<uint8_t>>& mipLevels) override;
		void UploadTextureMip(TextureHandle handle, uint32_t mip, const std::vector<uint8_t>& pixels) override;
		/// Copies whole levels between two sampled textures, ordered with the uploads (Device::CopyTextureLevels).
		void CopyTextureLevels(TextureHandle src, uint32_t srcMip, TextureHandle dst, uint32_t dstMip, uint32_t mipCount) override;
		// The state is Vulkan's (a descriptor's layout); WebGPU tracks none.
		void SetTextureSampler(TextureHandle texture, SamplerHandle sampler, TextureState sampledIn = TextureState::ShaderRead) override;
		uint32_t GetBindlessIndex(TextureHandle handle) override;
		// A TextureSet slot binds its Capacity entries; an entry's index is
		// its position.
		uint32_t ResourceSetCapacity(const ResourceSlot& slot) override;
		uint32_t ResourceSetEntry(TextureHandle texture, SamplerHandle sampler, uint32_t position) override;
		// The adapter's limits, which the device asked for at creation.
		DeviceLimits GetLimits() const override;
		// Core WebGPU's format table, R16G16_UNORM with texture-formats-tier1,
		// the block-compressed families with texture-compression-bc and
		// texture-compression-astc.
		bool SupportsFormat(Format format, TextureUsage usage) const override;
#if defined(HEARTH_GPU_DEBUG)
		// Where timed labels report (the program's; null: nothing is timed).
		// It must outlive the device: results arrive from the browser later.
		void SetGpuTimingSink(GpuTimingSink* sink) { m_TimingSink = sink; }
#endif
		// The optional features the device asked for and got.
		bool HasTextureFormatsTier1() const { return m_TextureFormatsTier1; }
		bool HasTimestampQuery() const { return m_TimestampQuery; }

		SamplerHandle CreateSampler(const SamplerDesc& desc, const char* debugName) override;
		void DestroySampler(SamplerHandle handle) override;

		// Refused (an invalid handle, logged): WebGPU takes WGSL only.
		ShaderHandle CreateShader(std::span<const uint32_t> spirv, ShaderStage stage, const char* debugName, const ShaderIdentity* identity) override;
		// Requires desc.Wgsl.
		ShaderHandle CreateShaderFromDesc(const ShaderDesc& desc) override;
		void DestroyShader(ShaderHandle handle) override;
		// Takes the WGSL (a reload without it is refused).
		ShaderReloadResult ReloadShader(std::string_view name, const ShaderDesc& code) override;
		void InvalidatePipelines(const ShaderSourceId& source) override;

		// Triangle lists, no culling, counter-clockwise front faces (as on
		// Vulkan); group 0 is the resource layout (see above; an empty set
		// without one) and group 1 the push constants when PushConstantSize
		// > 0. A pipeline without a fragment shader is depth-only. A layout
		// over the adapter's per-stage limits is refused.
		PipelineHandle CreatePipeline(const PipelineStateDesc& desc, const char* debugName) override;
		PipelineHandle CreateComputePipeline(const ComputePipelineDesc& desc, const char* debugName) override;
		void DestroyPipeline(PipelineHandle handle) override;

		CommandListHandle CreateCommandList(QueueHandle queue, uint32_t threadIndex) override;
		// A list that records for a frame slot (CommandList::FrameSlot): the
		// presenter's per-pass lists. The list records on any thread.
		CommandListHandle CreateFrameCommandList(uint32_t frameSlot);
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

		// Refused (logged): a canvas presents through WebGpuPresenter (or CanvasSurface).
		SwapchainHandle CreateSwapchain(void* window) override;
		void DestroySwapchain(SwapchainHandle handle) override;

		// The last value a Submit signalled, and the last the queue reported
		// done (any thread).
		uint64_t LastSubmittedValue() const;
		uint64_t CompletedValue() const;
		bool IsDeviceThread() const override { return std::this_thread::get_id() == m_Thread; }
		uint64_t GetCompletedSubmitValue() override { return CompletedValue(); }
		const void* GetBufferMappedData(BufferHandle) override { return nullptr; }

		WGPUInstance GetInstance() const { return m_Instance; }
		WGPUAdapter GetAdapter() const { return m_Adapter; }
		// The adapter as the browser describes it ("nvidia ampere (a discrete
		// GPU)"; empty when the browser gave no information).
		const std::string& AdapterDescription() const { return m_AdapterDescription; }
		WGPUDevice GetDevice() const { return m_Device; }
		WGPUQueue GetWgpuQueue() const { return m_Queue; }
		// The surface on the canvas RequestDevice named (null without one).
		WGPUSurface GetCanvasSurface() const { return m_Surface; }
		const std::string& CanvasSelector() const { return m_CanvasSelector; }
		const WGPULimits& Limits() const { return m_Limits; }
		// The group-0 bind groups cached (one per distinct set bound).
		size_t CachedResourceGroups() const { return m_ResourceGroups.size(); }

		// The texture's WebGPU objects, for code that works with them
		// directly (null for an invalid handle).
		WGPUTexture GetTexture(TextureHandle handle) const;
		WGPUTextureView GetTextureView(TextureHandle handle) const;
		// Runs `done` on the device's thread once the browser has the bytes,
		// after this call has returned to it.
		void ReadTextureAsync(TextureHandle texture, TextureState current, TextureReadCallback done) override;
		void ReadBufferAsync(BufferHandle buffer, uint64_t offset, uint64_t size, BufferReadCallback done) override;
		// Delivers the reads refused at their call (the browser delivers
		// the rest itself).
		void Poll() override;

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
			// fn(handle, value) for each live slot.
			template <typename H, typename Fn>
			void ForEachHandle(Fn&& fn)
			{
				for (uint32_t i = 0; i < m_Slots.size(); ++i)
				{
					if (!m_Slots[i].Live)
						continue;
					H handle;
					handle.Index = i;
					handle.Generation = m_Slots[i].Generation;
					fn(handle, m_Slots[i].Value);
				}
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
			bool Indirect = false; // made with BufferUsage::Indirect
			bool Readback = false; // made with BufferUsage::Readback: mappable, read in place
			bool Retiring = false;
			// An index buffer's CPU copy and the edge list built from it for
			// line-fill pipelines (rebuilt when the copy has changed).
			std::vector<uint8_t> Shadow;
			uint64_t Version = 0, EdgesVersion = ~0ull;
			WGPUBuffer Edges = nullptr;
		};
		struct SamplerEntry
		{
			WGPUSampler Sampler = nullptr;
			bool Linear = false;
			bool Compare = false;
		};
		// A pipeline's group 0: its resource layout's slots (names held
		// apart), and whether the pipeline is a compute one (the bindings'
		// visibility).
		struct GroupLayout
		{
			std::vector<ResourceSlot> Slots;
			std::vector<std::string> Names;
			bool Compute = false;
			bool Empty() const { return Slots.empty(); }
			// Names the layout among the cached ones.
			std::string Key() const;
		};
		struct TextureEntry
		{
			WGPUTexture Texture = nullptr;
			WGPUTextureView View = nullptr;
			// A storage texture's first level, the view a StorageTexture
			// slot binds (a storage binding sees one level).
			WGPUTextureView StorageView = nullptr;
			uint32_t Width = 0, Height = 0, MipLevels = 1;
			uint32_t Layers = 1;
			// A 3D texture's slices at its first level (1 for any other).
			uint32_t Depth = 1;
			Format PixelFormat = Format::Undefined;
			// How the view samples (a cube texture's default view is the
			// cube).
			TextureDimension Dimension = TextureDimension::Texture2D;
			// The sampler a resource binding without one uses (the device's,
			// DefaultSampler): the one the texture's Vulkan descriptor names.
			WGPUSampler DefaultSampler = nullptr;
			bool DefaultLinear = false;
			bool DefaultCompare = false;
			// SetTextureSampler's sampler holds a reference of the texture's.
			bool OwnsDefaultSampler = false;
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
			std::string Wgsl; // what a reload compares
		};
		// What a pipeline was made from, its arrays owned (a reload rebuilds
		// it).
		struct PipelineSource
		{
			bool Compute = false;
			PipelineStateDesc Render;
			ComputePipelineDesc ComputeDesc;
			std::vector<PipelineStateDesc::Attribute> Attributes;
			std::vector<ResourceSlot> Slots;
			std::vector<std::string> SlotNames;
			std::string Name;
		};
		struct PipelineEntry
		{
			WGPURenderPipeline Render = nullptr;
			WGPUComputePipeline Compute = nullptr;
			uint32_t PushConstantSize = 0;
			GroupLayout Group0;
			// PolygonFillMode::Line: a line-list twin drawing triangle edges.
			bool Lines = false;
			std::shared_ptr<PipelineSource> Source;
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
		void ApplyPendingBufferWrites();
		void WriteBuffer(BufferHandle handle, const void* data, uint64_t size, uint64_t offset);
		uint32_t AllocateBindlessIndex();
		void WriteTextureLevels(WGPUTexture texture, Format format, uint32_t width, uint32_t height,
			const std::vector<std::vector<uint8_t>>& levels);
		WGPUPipelineLayout MakePipelineLayout(bool compute, uint32_t pushConstantSize, WGPUBindGroupLayout group0);
		void EnsurePushCapacity(uint64_t bytes);
		// The source a pipeline keeps for a reload: the desc with its arrays
		// copied and its spans pointing at the copies.
		std::shared_ptr<PipelineSource> KeepSource(const PipelineStateDesc* render, const ComputePipelineDesc* compute, const char* debugName);
		// A depth copy WebGPU cannot make with a copy (part of a
		// subresource): a draw writing the source's depth into the
		// destination's rectangle, layer by layer.
		void ReplayDepthCopy(WGPUCommandEncoder encoder, const TextureEntry& src, const TextureEntry& dst, const TextureCopy& copy);
		// Clears the begun pass's attachments inside its render area (a pass
		// clears whole attachments, so a partial one loads and draws its
		// clear): the colours `clearColour` marks, the depth when
		// `clearDepth`.
		void ReplayAreaClear(Replay& r, const cmd::BeginRendering& begin, const bool* clearColour, bool clearDepth);
		// The area clear's pipelines, by their attachments' formats and what
		// each writes.
		std::unordered_map<std::string, WGPURenderPipeline> m_AreaClearPipelines;
		WGPUBindGroupLayout m_AreaClearLayout = nullptr;
		// A line pipeline's index buffer: the edges of `entry`'s triangles
		// (two indices an edge, six a triangle), and of sequential triangles
		// for a non-indexed draw of `vertices` vertices.
		WGPUBuffer EdgesOf(BufferEntry& entry);
		WGPUBuffer SequenceEdges(uint32_t vertices);
		WGPUBuffer m_SequenceEdges = nullptr;
		uint32_t m_SequenceVertices = 0;
		WGPURenderPipeline m_DepthCopyPipeline = nullptr;
		WGPUBindGroupLayout m_DepthCopyLayout = nullptr;
		void ReplayList(Replay& replay, const WebGpuCommandList& list);
		WGPUBindGroupLayout Group0Layout(const GroupLayout& layout);
		// The pipeline's group 0 from its resource layout, or false (logged)
		// when the layout is over the adapter's limits.
		bool MakeGroupLayout(const ResourceLayout& resources, bool compute, const char* debugName, GroupLayout& layout) const;
		// Group 0 for a pipeline's resources: one bind group per distinct
		// (layout, views, samplers, buffers), reused by every draw and frame
		// that binds the same set; null (logged) when one is not live or
		// does not suit its slot.
		WGPUBindGroup MakeGroup0(const GroupLayout& layout, std::span<const cmd::ResourceBinding> bindings,
			std::span<const cmd::ResourceSetEntry> entries);
		// Drops the cached groups naming a view, sampler or buffer about to
		// go.
		void ForgetResourceGroups(const void* object);
		// The device's own samplers, the textures' defaults: one per
		// (filter, address, mipmaps), alive with the device.
		WGPUSampler DefaultSampler(bool linear, bool repeat, bool mipmaps);

		WGPUInstance m_Instance = nullptr;
		WGPUAdapter m_Adapter = nullptr;
		std::string m_AdapterDescription;
		WGPUDevice m_Device = nullptr;
		WGPUQueue m_Queue = nullptr;
		WGPUSurface m_Surface = nullptr;
		std::string m_CanvasSelector;
		WGPULimits m_Limits{};
		bool m_TextureFormatsTier1 = false;
		bool m_TextureCompressionBc = false;
		bool m_TextureCompressionAstc = false;
		bool m_TimestampQuery = false;
#if defined(HEARTH_GPU_DEBUG)
		GpuTimingSink* m_TimingSink = nullptr;
#endif
		// One submit's GPU timing: its query set (two writes a timed pass)
		// and the timed labels' ranges in it.
		struct SubmitTiming
		{
			WGPUQuerySet Queries = nullptr;
			uint32_t Capacity = 0, Used = 0;
			struct Range { std::string Name; uint32_t Begin, End; };
			std::vector<Range> Ranges;
		};
		// Maps `resolved` (the submit's resolved timestamps) once the GPU is
		// done, and reports each timed label's range to the sink.
		void ReportTiming(SubmitTiming& timing, WGPUBuffer resolved);
		std::thread::id m_Thread;

		Table<BufferEntry> m_Buffers;
		Table<TextureEntry> m_Textures;
		Table<SamplerEntry> m_Samplers;
		Table<ShaderEntry> m_Shaders;
		Table<PipelineEntry> m_Pipelines;
		// Lists may be looked up from any thread.
		mutable std::mutex m_ListsMutex;
		// SetBufferData calls made off the device's thread, applied (in call
		// order) by the device thread's next SetBufferData or Submit.
		struct PendingBufferWrite
		{
			BufferHandle Handle;
			uint64_t Offset = 0;
			std::vector<uint8_t> Bytes;
		};
		std::mutex m_PendingWritesMutex;
		std::vector<PendingBufferWrite> m_PendingWrites;
		Table<std::unique_ptr<WebGpuCommandList>> m_Lists;
		// Refused reads waiting for the next Poll.
		std::vector<std::function<void()>> m_RefusedReads;
		std::vector<Retired> m_Retired;
		uint32_t m_NextBindless = 0;
		std::vector<uint32_t> m_FreeBindless;

		// Group 0 (empty without a resource layout) and the push-constant
		// group 1 (graphics and compute visibility), over one storage
		// buffer written per Submit.
		// Group 0's layouts by GroupLayout::Key, and the cached groups keyed
		// by layout, then each binding's view, sampler or buffer.
		std::map<std::string, WGPUBindGroupLayout> m_GroupLayouts;
		std::map<std::vector<const void*>, WGPUBindGroup> m_ResourceGroups;
		std::map<uint32_t, WGPUSampler> m_DefaultSamplers;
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
