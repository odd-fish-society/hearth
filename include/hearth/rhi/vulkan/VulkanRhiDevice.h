#pragma once

// The Vulkan implementation of the RHI: every handle wraps one of the
// Vulkan classes beside this header. It holds the device lifecycle, the
// generation-checked handle tables, the resource create/destroy surface,
// the per-slot bindless sets and the retire queue.

#include "hearth/rhi/RHI.h"

#include "hearth/rhi/vulkan/VulkanCommon.h"
#include "hearth/rhi/vulkan/VulkanDevice.h"
#include "hearth/rhi/vulkan/VulkanBuffer.h"
#include "hearth/rhi/vulkan/VulkanImage2D.h"
#include "hearth/rhi/vulkan/VulkanPipeline.h"
#include "hearth/rhi/vulkan/VulkanShaderModule.h"
#include "hearth/rhi/vulkan/VulkanSwapchain.h"

#include <array>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <vector>
#include <atomic>
#include <unordered_map>

namespace hearth::platform { class Window; }

namespace hearth::rhi {

	// The RHI's sampler (CreateSampler): one of the device's cached
	// samplers (VulkanRhiDevice::AcquireSampler), which the device owns.
	class VulkanRhiDevice;
	class VulkanSampler
	{
	public:
		void Init(VulkanRhiDevice& device, const SamplerDesc& desc, const std::string& debugName);
		VkSampler GetHandle() const;
		bool IsComparison() const { return m_Comparison; }
		// Its slot in the sampler array (binding 3).
		uint32_t GetIndex() const { return m_Index; }

	private:
		VkSampler m_Sampler = VK_NULL_HANDLE;
		uint32_t m_Index = 0;
		bool m_Comparison = false;
	};

	// The command-list implementation: wraps one VkCommandBuffer and
	// resolves every handle through the owning device. Constructed with
	// the frame slot its buffer records for (CommandList::FrameSlot) -
	// the record job's (frame slot, record thread) pool slot. A seam
	// callback receives the pass's list itself (RenderPassContext); a
	// renderer that wraps a buffer it was handed builds its wrapper
	// from the list it got (same buffer, same slot), never from a slot
	// looked up elsewhere.
	class VulkanRhiDevice;
	class VulkanCommandList final : public CommandList
	{
	public:
		VulkanCommandList(VulkanRhiDevice* device, VkCommandBuffer commandBuffer, uint32_t frameSlot);

		void Begin() override;
		void End() override;
		void BeginRendering(std::span<const AttachmentDesc> attachments) override;
		void EndRendering() override;
		void Barrier(std::span<const BarrierDesc> barriers) override;
		void BindPipeline(PipelineHandle pipeline) override;
		void BindGlobalSet() override;
		void SetViewport(float x, float y, float width, float height, float minDepth = 0.0f, float maxDepth = 1.0f) override;
		void SetScissor(int32_t x, int32_t y, uint32_t width, uint32_t height) override;
		void PushConstants(uint32_t stages, uint32_t offset, const void* data, uint32_t size) override;
		void SetResources(std::span<const ResourceBinding> bindings) override;
		void BindVertexBuffer(BufferHandle buffer, uint64_t offset = 0) override;
		void BindIndexBuffer(BufferHandle buffer, uint64_t offset = 0) override;
		void Draw(uint32_t vertexCount, uint32_t instanceCount = 1,
			uint32_t firstVertex = 0, uint32_t firstInstance = 0) override;
		void DrawIndexed(uint32_t indexCount, uint32_t instanceCount = 1,
			uint32_t firstIndex = 0, int32_t vertexOffset = 0, uint32_t firstInstance = 0) override;
		void Dispatch(uint32_t groupX, uint32_t groupY, uint32_t groupZ) override;
		/// Records `vkCmdDrawIndirect`.
		void DrawIndirect(BufferHandle arguments, uint64_t offset) override;
		/// Records `vkCmdDrawIndexedIndirect`.
		void DrawIndexedIndirect(BufferHandle arguments, uint64_t offset) override;
		/// Records `vkCmdDispatchIndirect`.
		void DispatchIndirect(BufferHandle arguments, uint64_t offset) override;
		void CopyBufferToBuffer(BufferHandle src, BufferHandle dst,
			uint64_t srcOffset, uint64_t dstOffset, uint64_t size) override;
		/// Rebuilds or refits a dynamic bottom level from this frame's geometry, with the build's barriers around it (CommandList::BuildBottomLevel).
		bool BuildBottomLevel(AccelerationStructureHandle bottomLevel, std::span<const BottomLevelGeometry> geometries,
			AccelerationBuild how = AccelerationBuild::Rebuild) override;
		/// Rebuilds or refits a top level from an instance buffer, with the build's barriers around it (CommandList::BuildTopLevel).
		void BuildTopLevel(AccelerationStructureHandle topLevel, BufferHandle instances, uint64_t offset, uint32_t count,
			AccelerationBuild how = AccelerationBuild::Rebuild) override;
		void CopyBufferToTexture(BufferHandle src, TextureHandle dst,
			uint32_t width, uint32_t height) override;
		void CopyTextureToBuffer(TextureHandle src, BufferHandle dst,
			uint32_t width, uint32_t height, uint32_t rowPitch, uint32_t depth) override;
		void CopyTexture(TextureHandle src, TextureHandle dst, const TextureCopy& copy) override;
		void BeginLabel(const char* name, bool timed = true) override;
		void EndLabel() override;
		void WriteTimestamp(uint32_t queryIndex) override;

		VkCommandBuffer GetCommandBuffer() const;

	private:
		VulkanRhiDevice* m_Device = nullptr;
		VkCommandBuffer m_CommandBuffer = VK_NULL_HANDLE;
		VkPipelineLayout m_BoundLayout = VK_NULL_HANDLE;
		VkPipelineBindPoint m_BoundBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
		PipelineHandle m_BoundPipeline;
		// The layout the global set was last bound with (SetResources binds
		// it when the bound layout has not had it).
		VkPipelineLayout m_GlobalSetLayoutBound = VK_NULL_HANDLE;
	};

	// A wrapped external image (CreateTextureFromNativeImage) - the caller owns the
	// VkImage; the RHI owns only the view + the bindless slot. Destruction
	// retires the view + slot (no image, no sampler - the shared fixed
	// sampler must never enter a retire entry). The image itself is recorded
	// so barrier targets resolve through the same handle (the swapchain
	// images are adopted this way).
	class VulkanWrappedTexture
	{
	public:
		VulkanWrappedTexture(uint32_t bindlessIndex, VkImageView view, VkImage image, bool ownsView = true,
			uint32_t width = 1, uint32_t height = 1, bool depth = false)
			: BindlessIndex(bindlessIndex), View(view), Image(image), OwnsView(ownsView), Width(width), Height(height), Depth(depth) {}

		uint32_t GetBindlessIndex() const { return BindlessIndex; }
		VkImageView GetView() const { return View; }
		VkImage GetImage() const { return Image; }
		// False for a view the image's owner keeps (AdoptImageView).
		bool GetOwnsView() const { return OwnsView; }
		uint32_t GetWidth() const { return Width; }
		uint32_t GetHeight() const { return Height; }
		bool IsDepth() const { return Depth; }

	private:
		uint32_t BindlessIndex = 0;
		VkImageView View = VK_NULL_HANDLE;
		VkImage Image = VK_NULL_HANDLE;
		bool OwnsView = true;
		uint32_t Width = 1, Height = 1;
		bool Depth = false;
	};

	// A view of part of an owned image (CreateTextureView): its own image
	// view and bindless entry (with the image's sampler), and the
	// subresource range its barriers cover.
	struct VulkanTextureView
	{
		VulkanImage2D* Parent = nullptr;
		VkImageView View = VK_NULL_HANDLE;
		uint32_t BindlessIndex = 0;
		VkImageSubresourceRange Range{};
		uint32_t Width = 1, Height = 1;
		TextureDimension Dimension = TextureDimension::Texture2D;
	};

	// One TextureHandle space: an entry is EXACTLY one of an owned
	// VulkanImage2D, a wrapped external image or a view of an owned image
	// (two tables sharing the same handle type would alias
	// {index, generation} and mis-resolve).
	struct VulkanTextureEntry
	{
		std::unique_ptr<VulkanImage2D> Owned;
		std::unique_ptr<VulkanWrappedTexture> Wrapped;
		std::unique_ptr<VulkanTextureView> View;

		bool IsWrapped() const { return Wrapped != nullptr; }
		uint32_t GetBindlessIndex() const
		{
			return Wrapped ? Wrapped->GetBindlessIndex()
				: (Owned ? Owned->GetBindlessIndex() : (View ? View->BindlessIndex : 0));
		}
	};

	class VulkanRhiDevice final : public Device
	{
	public:
		VulkanRhiDevice();
		~VulkanRhiDevice() override;

		// The device lifecycle: lazy on first window (the window is needed
		// for GLFW's instance-extension query), destroyed by the program
		// through ShutdownDevice.
		void EnsureDevice(hearth::platform::Window* windowForExtensionQuery);
		// Where the driver pipeline cache persists (empty: it does not): read
		// when the device is created (loaded) and when it shuts down
		// (written; its directory is made).
		void SetPipelineCacheFile(std::string path) { m_PipelineCachePath = std::move(path); }
		void ShutdownDevice();
		VulkanDevice* GetVulkan() { return &m_Vulkan; }

		// ---- The global bindless set + the retire queue ---------------
		// One UPDATE_AFTER_BIND set PER FRAME SLOT (TotalFrameSlots
		// identical copies - a slot's set is only touched when that slot's
		// previous submission has retired, so rewrites are legal). Every
		// descriptor write goes through a monotonic write log and is
		// applied to a slot's set as a single batch when that slot begins
		// recording; a texture's BindlessIndex is written once at creation
		// and recycled through the retire queue only after its tombstone
		// write has been applied to EVERY slot's set.
		static constexpr uint32_t kBindlessTextures = 16384;
		static constexpr uint32_t kBindlessBuffers = 4096;
		// The device's distinct samplers (the sampler cache).
		static constexpr uint32_t kBindlessSamplers = 1024;
		// The set's bindings: the combined image + sampler array (each
		// texture with its own sampler, and the pairs a resource table made
		// for a texture bound with another sampler) and the storage buffers.
		static constexpr uint32_t kBindingCombined = 0;
		static constexpr uint32_t kBindingBuffers = 1;
		// The top levels ray queries trace (binding 2, present only where
		// ray queries are supported): an index each, for its life.
		static constexpr uint32_t kBindingAccelerationStructures = 2;
		/// How many top levels can live at once (binding 2's size).
		static constexpr uint32_t kBindlessAccelerationStructures = 64;
		/// The storage images compute shaders write: one entry per texture made with TextureUsage::Storage (a view of its first level, in GENERAL), an index space of its own.
		static constexpr uint32_t kBindingStorageImages = 3;
		/// How many storage textures can live at once (binding 3's size).
		static constexpr uint32_t kBindlessStorageImages = 1024;

		VkDescriptorSet GetGlobalDescriptorSet(uint32_t slot) const { return m_GlobalSets[slot]; }
		VkDescriptorSetLayout GetGlobalSetLayout() const { return m_GlobalSetLayout; }

		uint32_t AllocateBindlessTextureIndex();
		// Writes the index's combined entry (binding 0) and its sampled
		// image (binding 2); `sampler` (one of AcquireSampler's) becomes the
		// index's default sampler, the one a resource binding without a
		// sampler of its own uses.
		void WriteTextureDescriptor(uint32_t index, VkImageView imageView, VkSampler sampler, VkImageLayout layout);
		// The device's samplers: one per distinct create info (pNext must
		// be null), alive until the device shuts down, each with its slot in
		// the sampler cache. Every sampler the device or its images use
		// comes from here; nothing destroys one.
		VkSampler AcquireSampler(const VkSamplerCreateInfo& info, const char* debugName);
		// A cached sampler's slot in the sampler cache.
		uint32_t GetSamplerIndex(VkSampler sampler, bool* comparison = nullptr) const;
		// A texture's resource index (Resources.h): its entry in the
		// combined array, or the pair's when `sampler` is another one
		// (invalid: the texture's own sampler).
		uint32_t PackedTextureIndex(TextureHandle texture, SamplerHandle sampler);
		// Applies every logged write with Seq > this slot's last
		// applied seq to the slot's set in one vkUpdateDescriptorSets batch
		// (idempotent; called from VulkanCommandList::BindGlobalSet).
		void ApplyDescriptorLog(uint32_t slot);
		// A window registers its slots' base when it allocates them (the
		// GC floor's expected set); a closing window's slots deactivate
		// so their stale seq can't pin the floor.
		void NoteSlotExpected(uint32_t base);
		void DeactivateWindowSlots(uint32_t base);
		void QueueTextureForDestruction(VkImage image, VmaAllocation allocation,
			VkImageView imageView, uint32_t bindlessIndex);
		/// A fresh entry in the storage-image binding, for a storage texture at its creation.
		///
		/// The entry is written, tombstoned and recycled through the
		/// descriptor log and the retire queue like a texture's sampled entry.
		uint32_t AllocateBindlessStorageImageIndex();
		/// Writes a storage-image entry: the view of one level, in GENERAL.
		void WriteStorageImageDescriptor(uint32_t index, VkImageView imageView);
		/// Retires a storage texture's view and its entry (the entry recycles once every slot's set dropped it).
		void QueueStorageImageForDestruction(VkImageView imageView, uint32_t storageIndex);
		// The submit thread's record-start reset notification - the slot's
		// command buffers (the last reference to the frame's resources)
		// are freed here, so the retire entries tagged for this reset can
		// free too.
		void NoteSlotReset(uint32_t slot);
		// A retire entry frees at the slot's Nth reset after it was queued
		// (QueueRetire tags it count + this). A releasing slot's owner calls
		// NoteSlotReset this many times once its GPU work is done, so every
		// entry still tagged to the slot frees.
		static constexpr uint64_t kRetireResetDistance = 2;
		void QueuePipelineForDestruction(VkPipeline pipeline, VkPipelineLayout layout);
		void QueueShaderForDestruction(VkShaderModule shader);

		// Frees every entry whose slot's record-start resets reached its tag
		// (called once per frame by the program's window frame, after the
		// enqueue, on the loop thread). Shutdown drains unconditionally
		// instead. The retire queue is loop-thread-owned -
		// QueueRetire (the choke point every Queue*ForDestruction / Destroy* /
		// GPU-object destructor reaches) and both drains assert
		// VulkanDevice::IsGameThread(). Only NoteSlotReset crosses threads,
		// through the atomic reset counts.
		void DrainRetireQueue();
		void DrainRetireQueueUnconditional();

		// Dev/test accessor: true while the index is handed out and not yet
		// recycled by a drain (for the tests' assertions). An index
		// awaiting its tombstone's application is NOT live.
		bool IsBindlessIndexLive(uint32_t index) const;

		// Dev/test accessor: true once the index is back in the free list
		// - i.e. the timeline passed AND every slot applied its tombstone
		// (what a retire test asserts).
		bool IsBindlessIndexRecycled(uint32_t index) const;

		// Dev/test accessor: the retire queue's current depth (a test can
		// assert that a buffer's destruction queues instead of destroying
		// synchronously).
		size_t GetRetireQueueSize() const;

		// Dev/test accessors (for checks of the Retiring slot state):
		// owner-live = the owner-side lookup resolves (false from
		// DestroyBuffer on - a second destroy is rejected); recycled = the
		// table slot was released (generation bumped) and its index is back
		// in the free list.
		bool IsBufferOwnerLive(BufferHandle handle) const { return m_Buffers.Get(handle) != nullptr; }
		bool IsBufferSlotRecycled(BufferHandle handle) const;
		size_t GetPipelineCacheSize() const { return m_PipelineCache.size(); }
		// The reload no-op guard compares the re-read SPIR-V against
		// the shader's current module (nullptr when absent).
		const std::vector<uint32_t>* GetShaderSpirV(ShaderHandle handle) const
		{
			const VulkanShaderModule* shader = m_Shaders.Get(handle);
			return shader ? &shader->GetSpirV() : nullptr;
		}

		// ---- Device -------------------------------------------------------
		// creates exactly desc.Usage (a device-local buffer adds
		// TRANSFER_DST, its staging-upload target).
		BufferHandle CreateBuffer(const BufferDesc& desc, const char* debugName) override;
		// Retires the buffer and its table slot together through the retire
		// queue (loop thread, like every QueueRetire). From this call on the
		// handle is dead to its owner (every owner-side lookup fails, a
		// second destroy asserts), but the record-side resolution
		// (GetBufferHandle) keeps resolving it until the free - the frame
		// still recording on the submit thread may name it (a recorded draw
		// carries the handle, not an owning reference).
		void DestroyBuffer(BufferHandle handle) override;
		void SetBufferData(BufferHandle handle, const void* data, uint64_t size, uint64_t offset = 0) override;
		// A host-visible buffer's mapped data, for a readback (null otherwise).
		const void* GetBufferMappedData(BufferHandle handle) override;
		uint32_t GetBindlessIndex(BufferHandle handle) override;
		void UploadBufferViaStaging(BufferHandle handle, const void* data, uint64_t size) override;

		TextureHandle CreateTexture(const TextureDesc& desc, const void* initialData, uint64_t dataSize, const char* debugName) override;
		using Device::CreateTextureFromBakedMips;
		TextureHandle CreateTextureFromBakedMips(uint32_t width, uint32_t height,
			const std::vector<std::vector<uint8_t>>& mipLevels, Format format, const char* debugName) override;
		/// Makes a baked chain's texture whose levels hold nothing yet (Device::CreateUnwrittenTexture).
		TextureHandle CreateUnwrittenTexture(uint32_t width, uint32_t height, uint32_t mipCount, Format format, const char* debugName) override;
		TextureHandle CreateTextureFromNativeImage(void* nativeImage, uint32_t width, uint32_t height, Format format) override;
		TextureHandle AdoptExternalImage(void* nativeImage) override;
		// An image and a view of it that their owner keeps (a swapchain's
		// depth), adopted with its size: a barrier target and an
		// attachment. When the owner also wrote the view into the bindless
		// set, its slot makes the handle a resource slot too (sampled with
		// the sampler the owner wrote). Destroy releases the handle only;
		// the view and the slot stay the owner's.
		TextureHandle AdoptImageView(VkImage image, VkImageView view, uint32_t width, uint32_t height, bool depth,
			uint32_t bindlessIndex = ~0u);
		void DestroyTexture(TextureHandle handle) override;
		void SetTextureData(TextureHandle handle, const void* data, uint64_t size) override;
		void SetTextureSubresource(TextureHandle handle, uint32_t mip, uint32_t layer, const void* data, uint64_t size) override;
		/// Writes a rectangle of one mip of one layer of a 2D texture (Device::SetTextureRegion), through a staging buffer.
		void SetTextureRegion(TextureHandle handle, uint32_t mip, uint32_t layer, uint32_t x, uint32_t y, uint32_t width, uint32_t height,
			const void* data, uint64_t size) override;
		TextureHandle CreateTextureView(TextureHandle texture, const TextureViewDesc& desc, const char* debugName) override;
		/// Puts another texture's image behind this one's handle, bindless entry and sampler (Device::ReplaceTexture).
		bool ReplaceTexture(TextureHandle texture, TextureHandle with) override;
		/// Copies whole levels between two sampled textures, ordered with the uploads (Device::CopyTextureLevels).
		void CopyTextureLevels(TextureHandle src, uint32_t srcMip, TextureHandle dst, uint32_t dstMip, uint32_t mipCount) override;
		void SetTextureSampler(TextureHandle texture, SamplerHandle sampler, TextureState sampledIn = TextureState::ShaderRead) override;
		uint32_t GetBindlessIndex(TextureHandle handle) override;
		uint32_t ResourceSetCapacity(const ResourceSlot& slot) override;
		uint32_t ResourceSetEntry(TextureHandle texture, SamplerHandle sampler, uint32_t position) override;
		DeviceLimits GetLimits() const override;
		bool IsDeviceThread() const override { return m_Vulkan.IsGameThread(); }
		uint64_t GetCompletedSubmitValue() override { return m_Vulkan.GetCompletedTimelineValue(); }
		bool SupportsFormat(Format format, TextureUsage usage) const override;
		/// The largest device-local heap's use and budget (Device::GetVideoMemory).
		VideoMemory GetVideoMemory() const override;

		/// Whether the device enabled pipeline-statistics queries (Device::SupportsPipelineStatistics).
		bool SupportsPipelineStatistics() const override { return m_Vulkan.IsPipelineStatisticsSupported(); }
		/// Device::SetPipelineStatistics.
		void SetPipelineStatistics(bool enabled) override { m_Vulkan.SetPipelineStatistics(enabled); }
		/// Whether the device enabled ray queries (Device::SupportsRayQuery).
		bool SupportsRayQuery() const override { return m_Vulkan.IsRayQuerySupported(); }
		/// Builds a bottom level on the transient commands (Device::CreateBottomLevel).
		AccelerationStructureHandle CreateBottomLevel(std::span<const BottomLevelGeometry> geometries, const char* debugName) override;
		/// Makes a dynamic bottom level and its build scratch, built later on a command list (Device::CreateDynamicBottomLevel).
		AccelerationStructureHandle CreateDynamicBottomLevel(std::span<const BottomLevelGeometry> geometries, const char* debugName) override;
		/// Makes a top level and its build scratch, and writes its binding-2 descriptor (Device::CreateTopLevel).
		AccelerationStructureHandle CreateTopLevel(uint32_t maxInstances, const char* debugName) override;
		/// A bottom level's device address (Device::GetBottomLevelAddress).
		uint64_t GetBottomLevelAddress(AccelerationStructureHandle bottomLevel) override;
		/// A buffer's device address (Device::GetBufferAddress).
		uint64_t GetBufferAddress(BufferHandle buffer) override { return BufferDeviceAddress(buffer); }
		/// Retires a structure through the retire queue (Device::DestroyAccelerationStructure).
		void DestroyAccelerationStructure(AccelerationStructureHandle handle) override;
		// An acceleration structure (a bottom or a top level) and its storage.
		struct VulkanAccelerationStructure
		{
			/// The Vulkan structure.
			VkAccelerationStructureKHR Handle = VK_NULL_HANDLE;
			/// The buffer it lives in.
			VkBuffer Buffer = VK_NULL_HANDLE;
			/// The buffer's memory.
			VmaAllocation Allocation = VK_NULL_HANDLE;
			/// The structure's device address (what an instance names a bottom level by).
			uint64_t Address = 0;
			/// Whether it is a top level.
			bool TopLevel = false;
			/// A top level's instance capacity.
			uint32_t MaxInstances = 0;
			/// A top level's build scratch, kept for every rebuild.
			VkBuffer Scratch = VK_NULL_HANDLE;
			/// The scratch's memory.
			VmaAllocation ScratchAllocation = VK_NULL_HANDLE;
			/// The scratch's device address.
			uint64_t ScratchAddress = 0;
			/// A top level's index in binding 2 (~0u: none).
			uint32_t DescriptorIndex = ~0u;
			/// A dynamic bottom level (rebuilt on a command list; its scratch is kept).
			bool Dynamic = false;
			/// A dynamic bottom level's triangles per geometry, the most a rebuild may have.
			std::vector<uint32_t> PrimitiveCounts;
			/// A dynamic bottom level's vertices per geometry, the most a rebuild may name.
			std::vector<uint32_t> VertexCounts;
			/// What the last command-list build had (a bottom level: each geometry's triangles, vertices and opacity; a top level: its instance count): a refit needs the same. Empty until the first.
			std::vector<uint32_t> BuiltShape;
		};
		// Notes a command-list build of `handle` with `shape` (under the
		// table's lock: record threads) and returns whether it refits: asked
		// to, and the last build had the same shape.
		bool NoteAccelerationBuild(AccelerationStructureHandle handle, std::span<const uint32_t> shape, AccelerationBuild how);
		// A live or retiring acceleration structure, copied under the
		// table's lock (record threads); false for an unknown handle.
		bool ResolveAccelerationStructure(AccelerationStructureHandle handle, VulkanAccelerationStructure& out) const;
		// The Vulkan geometries of triangle geometries (false: one is refused,
		// logged with `name`).
		bool MakeTriangleGeometries(std::span<const BottomLevelGeometry> geometries, const char* name,
			std::vector<VkAccelerationStructureGeometryKHR>& vkGeometries, std::vector<VkAccelerationStructureBuildRangeInfoKHR>& ranges,
			std::vector<uint32_t>& primitiveCounts) const;
		// A buffer's device address (made with BufferUsage::AccelerationInput or
		// for an acceleration structure; 0 for an unknown buffer).
		uint64_t BufferDeviceAddress(BufferHandle handle) const;

		SamplerHandle CreateSampler(const SamplerDesc& desc, const char* debugName) override;
		void DestroySampler(SamplerHandle handle) override;

		ShaderHandle CreateShader(std::span<const uint32_t> spirv, ShaderStage stage, const char* debugName, const ShaderIdentity* identity = nullptr) override;
		void DestroyShader(ShaderHandle handle) override;
		ShaderReloadResult ReloadShader(std::string_view name, const ShaderDesc& code) override;

		PipelineHandle CreatePipeline(const PipelineStateDesc& desc, const char* debugName) override;
		PipelineHandle CreateComputePipeline(const ComputePipelineDesc& desc, const char* debugName) override;
		void DestroyPipeline(PipelineHandle handle) override;
		void InvalidatePipelines(const ShaderSourceId& source) override;

		CommandListHandle CreateCommandList(QueueHandle queue, uint32_t threadIndex) override;
		void DestroyCommandList(CommandListHandle handle) override;
		CommandList* GetCommandList(CommandListHandle handle) override;

		QueueHandle GetQueue(QueueKind kind) override;

		// The upload batch delegates to the VulkanDevice (see its own
		// comment - thread-local state, one submit without waitIdle).
		void BeginUploadBatch() override { m_Vulkan.BeginUploadBatch(); }
		void EndUploadBatch() override { m_Vulkan.EndUploadBatch(); }

		uint64_t Submit(QueueHandle queue, std::span<const CommandListHandle> commandLists,
			std::span<const TimelineWait> waits, std::span<const TimelineSignal> signals) override;

		void WaitIdle() override;
		void ReadTextureAsync(TextureHandle texture, TextureState current, TextureReadCallback done) override;
		void ReadBufferAsync(BufferHandle buffer, uint64_t offset, uint64_t size, BufferReadCallback done) override;
		void Poll() override;

		SwapchainHandle CreateSwapchain(void* window) override;
		void DestroySwapchain(SwapchainHandle handle) override;

		// ---- Internal accessors the CommandList uses to resolve handles ----
		void SetClearColour(const float rgba[4])
		{
			for (int i = 0; i < 4; i++) m_ClearColour[i] = rgba[i];
		}
		const float* GetClearColour() const { return m_ClearColour; }
		VkBuffer GetBufferHandle(BufferHandle handle) const;
		VkImage GetTextureImage(TextureHandle handle) const;
		// Whether the texture (or a view's) is a depth image; false for an
		// adopted image, whose aspect only its states tell.
		bool IsDepthTexture(TextureHandle handle) const;
		VkImageView GetTextureView(TextureHandle handle) const;
		// A sampler's Vulkan object, to write into a descriptor with a view
		// (WriteTextureDescriptor); null for an invalid handle.
		VkSampler GetSampler(SamplerHandle handle) const;
		VkExtent2D GetTextureSize(TextureHandle handle) const;
		// What a copy names for a texture or a view: its image, aspect, the
		// view's first mip and layer (0 for a texture), the size at that
		// mip, and its view dimension. False for an invalid handle.
		struct CopyTarget
		{
			VkImage Image = VK_NULL_HANDLE;
			VkImageAspectFlags Aspect = VK_IMAGE_ASPECT_COLOR_BIT;
			uint32_t BaseMip = 0, BaseLayer = 0;
			uint32_t Width = 0, Height = 0;
			uint32_t Depth = 1; // a 3D texture's slices
			VkFormat Format = VK_FORMAT_UNDEFINED;
			TextureDimension Dimension = TextureDimension::Texture2D;
		};
		bool GetCopyTarget(TextureHandle handle, CopyTarget& target) const;
		// A view's subresource range (false for a texture that is not a
		// view): what a barrier on the view's handle covers.
		bool GetTextureViewRange(TextureHandle handle, VkImageSubresourceRange& range) const;
		VkPipeline GetPipelineHandle(PipelineHandle handle) const;
		VkPipelineLayout GetPipelineLayout(PipelineHandle handle) const;
		VkPipelineBindPoint GetPipelineBindPoint(PipelineHandle handle) const;
		// The pipeline's resource layout (null for an invalid handle).
		const VulkanPipeline* GetPipeline(PipelineHandle handle) const { return m_Pipelines.Get(handle); }
		// One slot's uint for SetResources (Resources.h), or false with the
		// reason in `error` when the binding does not suit the slot.
		bool ResolveResource(const ResourceSlot& slot, const ResourceBinding& binding, uint32_t& value, std::string& error);
		bool ResolveTexture(const ResourceSlot& slot, const ResourceBinding& binding, uint32_t& value, std::string& error);
		/// A StorageTexture slot's uint (the texture's storage-image entry), or false with the reason when the texture is not for storage, or of another format or dimension.
		bool ResolveStorageTexture(const ResourceSlot& slot, const ResourceBinding& binding, uint32_t& value, std::string& error);

	private:
		// `slot` (DestroyBuffer's) is the RHI handle whose table slot
		// releases WITH the buffer at the free, so a handle a pipelined
		// record still names keeps resolving until then. Invalid = a raw
		// buffer with no live slot (the shutdown sweep). Private:
		// DestroyBuffer is the one entry point that marks and retires a table
		// slot.
		void QueueBufferForDestruction(VkBuffer buffer, VmaAllocation allocation, uint32_t bindlessIndex = ~0u, BufferHandle slot = {});

		// The global bindless set and the retire
		// queue. The stamp is the value the NEXT submit will signal
		// - the earliest submission that could reference the object.
		void CreateGlobalBindlessSet();
		void DestroyGlobalBindlessSet();
		void CreateFixedSamplers();
		// The 1x1 white null texture every tombstone write points a
		// freed slot at (a REAL descriptor - nulling the slot instead
		// requires the nullDescriptor feature, and even enabled it faults
		// the current NVIDIA driver).
		void CreateNullTexture();
		void DestroyNullTexture();
		// The tombstone target for a freed buffer slot (a real 16-byte
		// buffer - nulling the descriptor needs the nullDescriptor
		// feature, which is not enabled).
		void CreateNullBuffer();
		void DestroyNullBuffer();
		// The tombstone target for a freed storage-image slot (a real 1x1x1
		// storage image in GENERAL).
		void CreateNullStorageImage();
		void DestroyNullStorageImage();

		// The descriptor write log. All writes - creation, rewrite,
		// tombstone - append here; nothing writes a set directly. A slot's
		// set applies its pending entries at record start
		// (ApplyDescriptorLog).
		struct DescriptorWriteLogEntry
		{
			// A Texture or Tombstone entry writes binding 0 at its index, a
			// Buffer entry binding 1, a StorageImage entry binding 3 (a
			// freed buffer or storage image is rewritten with the null one,
			// under its own kind).
			enum class Kind : uint8_t { Texture, Buffer, Tombstone, StorageImage };

			Kind           Kind_ = Kind::Texture;
			uint64_t       Seq = 0;
			uint32_t       Index = 0; // array element in the bindless binding
			uint32_t       Binding = 0; // the bindless binding (0 = textures, 1 = buffers, 3 = storage images)
			VkImageView    ImageView = VK_NULL_HANDLE;
			VkSampler      Sampler = VK_NULL_HANDLE;
			VkImageLayout  ImageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
			VkBuffer       Buffer = VK_NULL_HANDLE;
		};

		// Mirrors a log append into the per-index current-descriptor table
		// (m_DescriptorLogMutex held).
		void RecordCurrentDescriptor(const DescriptorWriteLogEntry& entry);

		// The oldest applied seq across all slots - the log-entry GC and
		// the tombstone-recycle floor (callers hold m_DescriptorLogMutex).
		uint64_t MinLastAppliedSeq() const;
		// Moves every pending-reuse index whose tombstone every slot has
		// applied back to the free list (m_DescriptorLogMutex held).
		void TryRecyclePendingIndices();

		struct RetireEntry
		{
			enum class Kind : uint8_t { Texture, Buffer, Pipeline, Shader, AccelerationStructure, StorageImage };

			Kind        Kind_ = Kind::Texture;
			// The frame-boundary tags - one per window live at the retire:
			// the entry frees once each of those windows' current slot has
			// had its record-start resets (the NoteSlotReset bumps) reach
			// the tag. No timeline prediction (a last-submitted+1 stamp
			// frees one submission early when an upload batch or another
			// window's submit interleaves).
			uint32_t    TagCount = 0;
			std::array<uint32_t, kMaxWindows> Slots{};
			std::array<uint64_t, kMaxWindows> ResetTags{};
			VkImage     Image = VK_NULL_HANDLE;
			VmaAllocation Allocation = VK_NULL_HANDLE;
			VkImageView ImageView = VK_NULL_HANDLE;
			VkBuffer    Buffer = VK_NULL_HANDLE;
			VkPipeline  Pipeline = VK_NULL_HANDLE;
			VkPipelineLayout Layout = VK_NULL_HANDLE;
			VkShaderModule ShaderModule = VK_NULL_HANDLE;
			// Buffer: the RHI handle whose (retiring) table slot releases
			// before the VkBuffer is destroyed - the entry carries its own
			// copies (invalid = no slot to release).
			BufferHandle BufferSlot;
			// Texture: a destroyed texture's (retiring) table slot, released
			// after the drain that frees this entry (the release runs the
			// texture's destructor, which queues its image).
			TextureHandle TextureSlot;
			uint32_t    BindlessIndex = 0;
			bool        HasBindlessIndex = false;
			// The tombstone log write's seq (0 = none). The index is
			// reusable only once the reset tag passed AND every
			// slot's set has applied this seq.
			uint64_t    TombstoneSeq = 0;
			// AccelerationStructure: the structure, its table slot, a top
			// level's scratch (Buffer/Allocation above hold its storage) and
			// its binding-2 index (~0u: none).
			VkAccelerationStructureKHR AccelerationStructure = VK_NULL_HANDLE;
			AccelerationStructureHandle AccelerationSlot;
			VkBuffer    ScratchBuffer = VK_NULL_HANDLE;
			VmaAllocation ScratchAllocation = VK_NULL_HANDLE;
			uint32_t    AccelerationIndex = ~0u;
		};
		void QueueRetire(RetireEntry&& entry);
		bool IsRetireEntryDue(const RetireEntry& entry) const;
		void FreeRetireEntry(const RetireEntry& entry);
		// The texture slots the drained entries retired, released once the
		// drain's loop is done (a release queues the texture's image).
		void ReleaseRetiredTextureSlots();
		std::vector<TextureHandle> m_RetiredTextureSlots;
		// The Vk objects + the bindless index (under the descriptor log lock).
		void FreeRetireEntryObjects(const RetireEntry& entry);
		// The dev assert every retire-queue access goes through (the loop
		// thread is its one owner).
		void AssertRetireQueueOwner(const char* entryPoint) const;

		// The generation-checked handle table: fixed-slot objects + a
		// freelist; a freed slot bumps its generation.
		template <typename THandle, typename TObject>
		struct Table
		{
			// The handle tables are read by the record workers
			// (GetBufferHandle/GetTextureView during record) while the loop
			// thread mutates them (CreateBuffer/DestroyBuffer +
			// streaming creates and the retire-queue frees) - a plain vector
			// reallocation torn by a concurrent Get() is a data race that
			// corrupts the handle and SIGSEGVs in the driver. Readers take
			// the shared lock (readers don't block readers); writers take the
			// exclusive lock (they are infrequent, loop-thread-only) - the
			// same shape as the descriptor write log's mutex.
			struct Slot
			{
				std::unique_ptr<TObject> Object;
				uint32_t Generation = 0;
				bool Alive = false;
				// Destroyed by its owner, the release pending in the retire
				// queue (buffers and textures). Get() treats it as gone;
				// GetResolvableNoLock still resolves it.
				bool Retiring = false;
			};
			std::vector<Slot> Slots;
			std::vector<uint32_t> Free;
			mutable std::shared_mutex Mutex;

			THandle Acquire()
			{
				std::unique_lock lock(Mutex);
				uint32_t index;
				if (!Free.empty())
				{
					index = Free.back();
					Free.pop_back();
				}
				else
				{
					index = (uint32_t)Slots.size();
					Slots.emplace_back();
				}
				Slot& slot = Slots[index];
				slot.Alive = true;
				slot.Retiring = false;
				slot.Object.reset();
				THandle handle;
				handle.Index = index;
				handle.Generation = slot.Generation;
				return handle;
			}

			bool Release(const THandle& handle)
			{
				std::unique_lock lock(Mutex);
				if (handle.Index >= Slots.size() || !Slots[handle.Index].Alive)
					return false;
				if (Slots[handle.Index].Generation != handle.Generation)
					return false;
				Slot& slot = Slots[handle.Index];
				slot.Object.reset();
				slot.Alive = false;
				slot.Retiring = false;
				slot.Generation++;
				Free.push_back(handle.Index);
				return true;
			}

			TObject* Get(const THandle& handle) const
			{
				std::shared_lock lock(Mutex);
				return GetNoLock(handle);
			}

			// Unlocked lookup for callers that already hold the shared lock
			// and need to read the object's fields under it (reading them
			// AFTER Get()'s lock dropped is a use-after-free against a
			// concurrent Release).
			TObject* GetNoLock(const THandle& handle) const
			{
				TObject* object = GetResolvableNoLock(handle);
				return object && !Slots[handle.Index].Retiring ? object : nullptr;
			}

			// The record-side lookup: also resolves a Retiring slot (its
			// object lives until the retire queue releases it, and a
			// pipelined frame's record may still name the handle).
			TObject* GetResolvableNoLock(const THandle& handle) const
			{
				if (handle.Index >= Slots.size() || !Slots[handle.Index].Alive)
					return nullptr;
				if (Slots[handle.Index].Generation != handle.Generation)
					return nullptr;
				return Slots[handle.Index].Object.get();
			}

			// The owner's destroy - marks the live slot Retiring and returns
			// its object (nullptr for an invalid, stale or already-retiring
			// handle). Release frees it.
			TObject* BeginRetire(const THandle& handle)
			{
				std::unique_lock lock(Mutex);
				TObject* object = GetNoLock(handle);
				if (object)
					Slots[handle.Index].Retiring = true;
				return object;
			}

			// Publishes the slot's object AFTER the (slow) caller-side
			// initialization - the write takes the exclusive lock so a
			// concurrent Get() can never observe a half-published slot
			// (the previous raw post-Acquire writes raced the shared Get()
			// reads - a data race that corrupted handle lookups).
			void Publish(const THandle& handle, std::unique_ptr<TObject> obj)
			{
				std::unique_lock lock(Mutex);
				if (handle.Index < Slots.size())
					Slots[handle.Index].Object = std::move(obj);
			}

			void Clear()
			{
				std::unique_lock lock(Mutex);
				for (Slot& slot : Slots)
					slot.Object.reset();
				Slots.clear();
				Free.clear();
			}
		};

		VulkanDevice m_Vulkan;
		bool m_Initialized = false;
		float m_ClearColour[4] = { 0.1f, 0.1f, 0.1f, 1.0f };

		Table<BufferHandle, VulkanBuffer> m_Buffers;
		Table<TextureHandle, VulkanTextureEntry> m_Textures;
		Table<SamplerHandle, VulkanSampler> m_Samplers;
		Table<ShaderHandle, VulkanShaderModule> m_Shaders;
		Table<PipelineHandle, VulkanPipeline> m_Pipelines;
		Table<AccelerationStructureHandle, VulkanAccelerationStructure> m_AccelerationStructures;
		// Binding 2's free indices (an index returns when its structure's
		// retire frees, so no pending work names it) and the next unused one.
		std::vector<uint32_t> m_FreeAccelerationIndices;
		uint32_t m_NextAccelerationIndex = 0;
		// A buffer for an acceleration structure's storage or a build's
		// scratch (device local, named by address).
		bool CreateAccelerationBuffer(uint64_t size, VkBufferUsageFlags usage, uint64_t alignment, VkBuffer& buffer, VmaAllocation& allocation, uint64_t& address, const char* debugName);

		// The pipeline cache - keyed by (state hash, vertex shader handle,
		// fragment shader handle); a hit returns the cached pipeline
		// (refcounted so create-once/destroy-once callers stay balanced).
		// Entries evict when either shader dies or when
		// InvalidatePipelines names the shader's source.
		struct PipelineCacheEntry
		{
			PipelineHandle Handle;
			uint32_t RefCount = 0;
			// What a shader reload rebuilds it from.
			VulkanPipelineSpec Spec;
			std::string Name;
		};
		struct PipelineCacheKey
		{
			uint64_t StateHash = 0;
			ShaderHandle VertexShader;
			ShaderHandle FragmentShader;

			bool operator==(const PipelineCacheKey& other) const
			{
				return StateHash == other.StateHash && VertexShader.Index == other.VertexShader.Index
					&& VertexShader.Generation == other.VertexShader.Generation
					&& FragmentShader.Index == other.FragmentShader.Index
					&& FragmentShader.Generation == other.FragmentShader.Generation;
			}
		};
		struct PipelineCacheKeyHash
		{
			size_t operator()(const PipelineCacheKey& k) const
			{
				size_t h = std::hash<uint64_t>{}(k.StateHash);
				h ^= std::hash<uint32_t>{}(k.VertexShader.Index) + 0x9e3779b9 + (h << 6) + (h >> 2);
				h ^= std::hash<uint32_t>{}(k.VertexShader.Generation) + 0x9e3779b9 + (h << 6) + (h >> 2);
				h ^= std::hash<uint32_t>{}(k.FragmentShader.Index) + 0x9e3779b9 + (h << 6) + (h >> 2);
				h ^= std::hash<uint32_t>{}(k.FragmentShader.Generation) + 0x9e3779b9 + (h << 6) + (h >> 2);
				return h;
			}
		};
		std::unordered_map<PipelineCacheKey, PipelineCacheEntry, PipelineCacheKeyHash> m_PipelineCache;
		uint64_t HashPipelineStateDesc(const PipelineStateDesc& desc);
		// The cache's shared tail: a hit bumps the refcount, a miss builds
		// the pipeline from `spec` and publishes it.
		PipelineHandle FindOrCreateCachedPipeline(const PipelineCacheKey& key, const VulkanPipelineSpec& spec, const char* debugName);
		void EvictPipelineEntry(const PipelineCacheKey& key);
		void CreatePipelineCache();
		void SavePipelineCache();

		// The on-disk driver pipeline cache: loaded at creation and written
		// at shutdown when the program names a file (SetPipelineCacheFile).
		VkPipelineCache m_VkPipelineCache = VK_NULL_HANDLE;
		std::string m_PipelineCachePath;
		Table<CommandListHandle, VulkanCommandList> m_CommandLists;
		Table<SwapchainHandle, VulkanSwapchain> m_Swapchains;

		// The two fixed samplers a single-level texture picks from at
		// creation (single-level filtering, the parameters a UI renderer
		// expects).
		VkSampler m_FixedSamplerLinear = VK_NULL_HANDLE;
		VkSampler m_FixedSamplerNearest = VK_NULL_HANDLE;

		// The tombstone target (a real 1x1 white texture) - freed
		// slots point here until recycled, so no slot's set ever names a
		// destroyed view and no null-handle write is needed.
		VkImage m_NullTextureImage = VK_NULL_HANDLE;
		VmaAllocation m_NullTextureAllocation = VK_NULL_HANDLE;
		VkImageView m_NullTextureView = VK_NULL_HANDLE;
		VkSampler m_NullTextureSampler = VK_NULL_HANDLE;
		// The buffer-side null descriptor (16 bytes).
		VkBuffer m_NullBuffer = VK_NULL_HANDLE;
		VmaAllocation m_NullBufferAllocation = VK_NULL_HANDLE;
		// The storage-image-side null descriptor.
		VkImage m_NullStorageImage = VK_NULL_HANDLE;
		VmaAllocation m_NullStorageAllocation = VK_NULL_HANDLE;
		VkImageView m_NullStorageView = VK_NULL_HANDLE;

		VkDescriptorSetLayout m_GlobalSetLayout = VK_NULL_HANDLE;
		VkDescriptorPool m_GlobalSetPool = VK_NULL_HANDLE;
		// One set per frame slot (identical layout); a slot's set is only
		// written when that slot begins recording (its previous
		// submission has retired by then).
		VkDescriptorSet m_GlobalSets[VulkanDevice::TotalFrameSlots] = {};

		// The write log + per-slot apply bookkeeping. Guarded by
		// m_DescriptorLogMutex (appends happen on the loop thread at
		// creation/destruction; the apply + bind run on record threads).
		std::vector<DescriptorWriteLogEntry> m_DescriptorWriteLog;
		uint64_t m_NextDescriptorSeq = 1;
		uint64_t m_LastAppliedSeq[VulkanDevice::TotalFrameSlots] = {};
		// The per-slot expected/activation flags: a window's slots register
		// when the window allocates its slot base (NoteSlotExpected), and the
		// GC floor takes the min over the EXPECTED slots only. The
		// never-expected slots (the never-opened windows) stay out of the
		// floor (a min over every slot never moved: the log grew forever and
		// tombstoned indices never recycled), and an expected slot that
		// hasn't applied yet pins the floor at its seq 0 until its first
		// apply (the re-seed below). A closing window deactivates its slots
		// (DeactivateWindowSlots).
		bool m_SlotExpected[VulkanDevice::TotalFrameSlots] = {};
		// The latest log entry per bindless index (textures: binding 0,
		// buffers: binding 1; Seq 0 = never written), the tombstones of
		// indices pending reuse included. Every append to the log is
		// mirrored here and the GC never drops from it, so a slot that
		// becomes expected mid-session (or is recycled) re-seeds its set
		// from it at its first apply instead of replaying only the log's
		// tail. Guarded by m_DescriptorLogMutex.
		std::vector<DescriptorWriteLogEntry> m_CurrentTextureDescriptors;
		std::vector<DescriptorWriteLogEntry> m_CurrentBufferDescriptors;
		std::vector<DescriptorWriteLogEntry> m_CurrentStorageImageDescriptors;
		// The combined entries made for a texture bound with a sampler other
		// than its own, by (texture index << 32 | sampler slot), and each
		// texture index's pairs (rewritten with it, retired with it).
		// Guarded by m_DescriptorLogMutex.
		struct SamplerPair
		{
			uint32_t Index = 0;
			uint32_t SamplerSlot = 0;
			VkSampler Sampler = VK_NULL_HANDLE;
		};
		std::unordered_map<uint64_t, uint32_t> m_SamplerPairIndex;
		std::unordered_map<uint32_t, std::vector<SamplerPair>> m_SamplerPairsOf;
		// A pair's entry for (texture index, sampler), made on first use: a
		// fresh index no submitted work names, so it is written into every
		// slot's set at once (any thread; m_DescriptorLogMutex taken).
		uint32_t SamplerPairIndex(uint32_t textureIndex, uint32_t samplerSlot, VkSampler sampler);
		uint32_t AllocateBindlessTextureIndexLocked();
		// Each texture index's default sampler slot (WriteTextureDescriptor),
		// with kDefaultSamplerCompares set when that sampler compares (a
		// shadow slot may bind the texture's own sampler), read lock-free by
		// the record threads (SetResources).
		static constexpr uint32_t kDefaultSamplerCompares = 1u << 31;
		std::unique_ptr<std::atomic<uint32_t>[]> m_TextureDefaultSampler = std::make_unique<std::atomic<uint32_t>[]>(kBindlessTextures);
		// False until a slot's first apply (and again from NoteSlotExpected):
		// that apply is the full re-seed from the tables above.
		bool m_SlotSeeded[VulkanDevice::TotalFrameSlots] = {};
		std::vector<std::pair<uint32_t, uint64_t>> m_PendingIndexReuse; // (index, tombstone seq)
		mutable std::mutex m_DescriptorLogMutex;

		// The apply-side scratch buffers (reused across applies, so an
		// apply allocates nothing at full-log size). Only touched under
		// m_DescriptorLogMutex.
		std::vector<VkWriteDescriptorSet> m_ApplyScratchWrites;
		std::vector<VkDescriptorImageInfo> m_ApplyScratchImageInfos;
		std::vector<VkDescriptorBufferInfo> m_ApplyScratchBufferInfos;
		// The entries one apply writes (the log's tail, or the re-seed
		// tables).
		std::vector<const DescriptorWriteLogEntry*> m_ApplyScratchEntries;

		std::vector<uint32_t> m_FreeBindlessIndices;
		uint32_t m_NextBindlessIndex = 0;
		// The buffer binding's own free/reuse lists (the two bindings'
		// index spaces are separate).
		std::vector<std::pair<uint32_t, uint64_t>> m_PendingBufferIndexReuse;
		std::vector<uint32_t> m_FreeBindlessBufferIndices;
		uint32_t m_NextBindlessBufferIndex = 0;
		uint32_t AllocateBindlessBufferIndex();
		void WriteBufferDescriptor(uint32_t index, VkBuffer buffer);
		// The storage-image binding's own free/reuse lists.
		std::vector<std::pair<uint32_t, uint64_t>> m_PendingStorageImageIndexReuse;
		std::vector<uint32_t> m_FreeBindlessStorageImageIndices;
		uint32_t m_NextBindlessStorageImageIndex = 0;
		// The current-descriptor table of a binding (m_DescriptorLogMutex held).
		std::vector<DescriptorWriteLogEntry>& CurrentDescriptors(uint32_t binding);

		// The sampler cache (AcquireSampler): the create info each sampler
		// was made from, in slot order. Guarded by m_SamplerMutex.
		struct CachedSampler
		{
			VkSamplerCreateInfo Info{};
			VkSampler Sampler = VK_NULL_HANDLE;
		};
		std::vector<CachedSampler> m_SamplerCache;
		mutable std::mutex m_SamplerMutex;
		void DestroySamplerCache();

		// The readbacks in flight (ReadTextureAsync / ReadBufferAsync),
		// delivered by Poll once the timeline passes their value. Loop
		// thread only.
		struct PendingRead
		{
			uint64_t Value = 0;
			VkCommandBuffer Commands = VK_NULL_HANDLE;
			VkBuffer Staging = VK_NULL_HANDLE;
			VmaAllocation StagingAllocation = VK_NULL_HANDLE;
			uint64_t Size = 0;
			uint32_t Width = 0, Height = 0; // 0 for a buffer read
			// A Readback buffer's read in place (no staging, no commands).
			BufferHandle Direct;
			uint64_t DirectOffset = 0;
			TextureReadCallback TextureDone;
			BufferReadCallback BufferDone;
			// A read refused at the call: delivered as failed at the next
			// Poll (a callback never runs inside the call).
			bool Refused = false;
		};
		std::vector<PendingRead> m_PendingReads;
		void RefuseRead(TextureReadCallback done);
		// A block-compressed texture the GPU cannot make (true, logged).
		bool RefuseCompressed(Format format, TextureUsage usage, const char* debugName) const;
		void RefuseRead(BufferReadCallback done);
		bool BeginRead(uint64_t size, PendingRead& read);
		void FinishPendingReads(bool shutdown);
		// Loop-thread-owned, unlocked by design (AssertRetireQueueOwner).
		std::vector<RetireEntry> m_RetireQueue;
		// The per-slot record-start reset counts (the submit thread's
		// NoteSlotReset bumps them after the command buffers free) - the
		// retire entries tag against them.
		std::atomic<uint64_t> m_SlotResetCount[VulkanDevice::TotalFrameSlots] = {};

		QueueHandle m_GraphicsQueue;
	};

} // namespace hearth::rhi
