#pragma once

// The command-list surface. Recordable from any thread. A CommandList is
// bound to the thread whose pool it came from - recording from another
// thread is a dev assert. A list also carries the FRAME SLOT of the pool
// it came from (the pools are keyed by (frame slot, record thread)) - the
// record-side slot every per-slot pick reads (the bindless set, the
// timestamp pool, the per-slot draw queues), passed with the list instead
// of read from a thread-local.

#include "hearth/rhi/Types.h"
#include "hearth/rhi/States.h"
#include "hearth/rhi/Format.h"
#include "hearth/rhi/BarrierDesc.h"
#include "hearth/rhi/Resources.h"

#include <cstdint>
#include <span>

namespace hearth::rhi {

	// One dynamic-rendering attachment set (the backend uses dynamic
	// rendering, so there are no render-pass objects).
	// The render area comes from the first colour attachment's size.
	// The colour side is an ARRAY (MRT for the
	// G-buffer pass); LoadColor still clears every colour attachment with
	// the device's single clear colour (no per-attachment clear values).
	struct AttachmentDesc
	{
		static constexpr uint32_t kMaxColorAttachments = 8;

		TextureHandle Colors[kMaxColorAttachments] = {}; // invalid = absent
		uint32_t ColorCount = 1;
		// Per-attachment clear values (the G-buffer pass clears
		// GB/SceneColor to different defaults than the display target's
		// clear colour). LoadColor = false ignores these.
		float ClearValues[kMaxColorAttachments][4] = {};
		TextureHandle Depth;               // invalid = no depth attachment
		bool   DepthReadOnly = false;
		bool   LoadColor = true;           // true = clear (the per-attachment values above)
		bool   LoadDepth = true;           // true = clear to DepthClearValue
		// What a depth clear writes: 1 for a pass testing less-than, 0 for a
		// reversed-depth one.
		float  DepthClearValue = 1.0f;
		// false: the pass's results are not kept (a depth only the pass
		// itself tests against).
		bool   StoreColor = true;
		bool   StoreDepth = true;
		// The rectangle the pass renders and clears (the rest of each
		// attachment keeps its contents); an empty one is the attachments'
		// whole size. One cascade or slice of a shadow atlas.
		uint32_t RenderAreaX = 0, RenderAreaY = 0;
		uint32_t RenderAreaWidth = 0, RenderAreaHeight = 0;
	};

	// One texture-to-texture copy: `LayerCount` layers of one mip, a
	// Width x Height rectangle (0: the source mip's whole size) from
	// (SrcX, SrcY) of the source to (DstX, DstY) of the destination. Both
	// textures share a format; the source is in TransferSrc, the
	// destination in TransferDst. A block-compressed format's rectangle is
	// whole blocks, or ends at both levels' edges.
	struct TextureCopy
	{
		uint32_t SrcMip = 0, SrcLayer = 0;
		uint32_t DstMip = 0, DstLayer = 0;
		uint32_t LayerCount = 1;
		uint32_t SrcX = 0, SrcY = 0;
		uint32_t DstX = 0, DstY = 0;
		uint32_t Width = 0, Height = 0;
	};

	class CommandList
	{
	public:
		virtual ~CommandList() = default;

		// The frame slot this list records for (the slot of its pool), set
		// once at construction - a list cannot exist without one.
		uint32_t FrameSlot() const { return m_FrameSlot; }

		virtual void Begin() = 0;
		virtual void End() = 0;

		virtual void BeginRendering(std::span<const AttachmentDesc> attachments) = 0;
		virtual void EndRendering() = 0;

		// Dynamic viewport/scissor state.
		virtual void SetViewport(float x, float y, float width, float height, float minDepth = 0.0f, float maxDepth = 1.0f) = 0;
		virtual void SetScissor(int32_t x, int32_t y, uint32_t width, uint32_t height) = 0;

		virtual void Barrier(std::span<const BarrierDesc> barriers) = 0;

		virtual void BindPipeline(PipelineHandle pipeline) = 0;
		// Binds the device's global bindless descriptor set at set 0, at the
		// bound pipeline's bind point (graphics or compute). Must follow
		// BindPipeline (the set layout lives in the pipeline layout).
		virtual void BindGlobalSet() = 0;
		virtual void PushConstants(uint32_t stages, uint32_t offset, const void* data, uint32_t size) = 0;
		// The bound pipeline's resources (its ResourceLayout) for the draws
		// or dispatches that follow: one binding per slot, in slot order.
		// After BindPipeline; a later BindPipeline needs its own call. A
		// binding that does not suit its slot (a missing or dead resource, a
		// texture of another dimension, a comparison sampler on a plain
		// slot or none on a shadow one, a buffer made without Storage) is an
		// error: logged, and asserted in debug builds.
		virtual void SetResources(std::span<const ResourceBinding> bindings) = 0;
		virtual void BindVertexBuffer(BufferHandle buffer, uint64_t offset = 0) = 0;
		virtual void BindIndexBuffer(BufferHandle buffer, uint64_t offset = 0) = 0;

		virtual void Draw(uint32_t vertexCount, uint32_t instanceCount = 1,
			uint32_t firstVertex = 0, uint32_t firstInstance = 0) = 0;
		virtual void DrawIndexed(uint32_t indexCount, uint32_t instanceCount = 1,
			uint32_t firstIndex = 0, int32_t vertexOffset = 0, uint32_t firstInstance = 0) = 0;

		// Outside BeginRendering, with a compute pipeline bound.
		virtual void Dispatch(uint32_t groupX, uint32_t groupY, uint32_t groupZ) = 0;

		/// Draws with its arguments read from a buffer: `{ vertexCount, instanceCount, firstVertex, firstInstance }`, 16 bytes.
		///
		/// The buffer is made with `BufferUsage::Indirect` and `offset` is a
		/// multiple of 4. A pass that writes the arguments declares
		/// `BufferState::ComputeWrite` and this pass `BufferState::Indirect`, and
		/// the render graph puts the barrier between. One draw per call (WebGPU
		/// has no multi-draw or draw count). Keep `firstInstance` 0: WebGPU
		/// without the `indirect-first-instance` feature skips such a draw
		/// silently. A zero instance count is a valid empty draw. A line-fill
		/// pipeline refuses it on WebGPU, whose line emulation needs the counts
		/// on the CPU.
		virtual void DrawIndirect(BufferHandle arguments, uint64_t offset) = 0;
		/// Draws indexed with its arguments read from a buffer: `{ indexCount, instanceCount, firstIndex, vertexOffset, firstInstance }`, 20 bytes.
		///
		/// The rules are `DrawIndirect`'s.
		virtual void DrawIndexedIndirect(BufferHandle arguments, uint64_t offset) = 0;
		/// Dispatches with its group counts read from a buffer: `{ groupX, groupY, groupZ }`, 12 bytes.
		///
		/// Outside `BeginRendering`, with a compute pipeline bound; the buffer
		/// and offset follow `DrawIndirect`'s rules. A zero group count is a
		/// valid empty dispatch.
		virtual void DispatchIndirect(BufferHandle arguments, uint64_t offset) = 0;

		virtual void CopyBufferToBuffer(BufferHandle src, BufferHandle dst,
			uint64_t srcOffset, uint64_t dstOffset, uint64_t size) = 0;
		/// Rebuilds or refits a dynamic bottom level (Device::CreateDynamicBottomLevel) from geometries of the same number and no more triangles or vertices each - this frame's vertices.
		///
		/// `how`: AccelerationBuild (a refit falls back to a rebuild when the
		/// counts differ from the last build's). Whether a build refits is
		/// decided when it is recorded, from the last recorded build: record a
		/// structure's builds in the order the GPU runs them (one owner's
		/// command lists, frame after frame), and submit what you record.
		/// Outside BeginRendering. Ordered after every earlier shader, transfer
		/// or host write (a skinning dispatch's) and every earlier use of the
		/// structure; later builds and rays wait for it. False when refused
		/// (logged): the structure keeps what it held, so a top level built
		/// this frame must not name it (an instance's mask of 0 hides it).
		virtual bool BuildBottomLevel(AccelerationStructureHandle bottomLevel, std::span<const BottomLevelGeometry> geometries,
			AccelerationBuild how = AccelerationBuild::Rebuild)
		{
			(void)bottomLevel;
			(void)geometries;
			(void)how;
			return false;
		}
		/// Rebuilds or refits a top level from `count` TopLevelInstance records at `offset` in a buffer made with BufferUsage::AccelerationInput.
		///
		/// `how`: AccelerationBuild (a refit falls back to a rebuild when
		/// `count` differs from the last build's; the order rule is
		/// BuildBottomLevel's). Outside BeginRendering. The call orders itself: the build waits for
		/// every earlier shader or transfer write (the instances) and every
		/// earlier read of the top level, and every later shader read waits
		/// for the build. `count` above the top level's maxInstances is
		/// clamped (logged). Nothing is recorded where ray queries are
		/// unsupported.
		virtual void BuildTopLevel(AccelerationStructureHandle topLevel, BufferHandle instances, uint64_t offset, uint32_t count,
			AccelerationBuild how = AccelerationBuild::Rebuild)
		{
			(void)topLevel;
			(void)instances;
			(void)offset;
			(void)count;
			(void)how;
		}
		// Copies tight rows from the buffer's start into level 0 of the
		// texture's first layer, a width x height rectangle at its corner
		// (WebGPU takes only rows of a multiple of 256 bytes). A 3D texture
		// is refused (logged, nothing recorded): its levels are
		// written with Device::SetTextureSubresource.
		virtual void CopyBufferToTexture(BufferHandle src, TextureHandle dst,
			uint32_t width, uint32_t height) = 0;
		// `rowPitch` is the buffer's bytes per row: 0 packs the rows tightly,
		// which WebGPU accepts only for 256-byte rows (CopyRowPitch); a
		// block-compressed texture's row is a row of blocks. A 3D
		// texture copies `depth` slices from its first, each one height rows
		// after the last; any other texture copies one (depth 1).
		virtual void CopyTextureToBuffer(TextureHandle src, BufferHandle dst,
			uint32_t width, uint32_t height, uint32_t rowPitch, uint32_t depth = 1) = 0;
		// Outside BeginRendering. A depth copy of part of a subresource
		// draws on WebGPU (which copies depth whole only); either way the
		// destination holds the source's values. A copy naming a 3D texture
		// is refused (logged, nothing recorded).
		virtual void CopyTexture(TextureHandle src, TextureHandle dst, const TextureCopy& copy) = 0;

		// timed = false: a debug label only (RenderDoc/Nsight), no GPU
		// timestamp pair - for fine-grained labels whose individual timing
		// would be noise and would use up the per-frame timestamp pool.
		virtual void BeginLabel(const char* name, bool timed = true) = 0;
		virtual void EndLabel() = 0;
		virtual void WriteTimestamp(uint32_t queryIndex) = 0;

	protected:
		explicit CommandList(uint32_t frameSlot) : m_FrameSlot(frameSlot) {}

	private:
		uint32_t m_FrameSlot = 0;
	};

} // namespace hearth::rhi
