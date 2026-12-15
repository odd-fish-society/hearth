#pragma once

// A WebGPU command list: a CPU-side stream of commands, recordable on any
// thread (WebGPU's own encoders belong to the thread that made the device).
// The device replays the streams into one command encoder when they are
// submitted.

#include "hearth/rhi/CommandList.h"

#include <cstdint>
#include <variant>
#include <vector>

namespace hearth::rhi::webgpu {

	namespace cmd {

		// Every AttachmentDesc of the call merged, as Vulkan's rendering
		// info merges them: the valid colours in order, the last depth.
		struct BeginRendering
		{
			TextureHandle Colors[AttachmentDesc::kMaxColorAttachments];
			float ClearValues[AttachmentDesc::kMaxColorAttachments][4] = {};
			bool ClearColor[AttachmentDesc::kMaxColorAttachments] = {};
			uint32_t ColorCount = 0;
			TextureHandle Depth;
			bool DepthReadOnly = false;
			bool ClearDepth = true;
			float DepthClearValue = 1.0f;
			bool StoreColor[AttachmentDesc::kMaxColorAttachments] = {};
			bool StoreDepth = true;
			uint32_t AreaX = 0, AreaY = 0, AreaWidth = 0, AreaHeight = 0;
		};
		struct EndRendering {};
		struct SetViewport { float X, Y, Width, Height, MinDepth, MaxDepth; };
		struct SetScissor { int32_t X, Y; uint32_t Width, Height; };
		struct BindPipeline { PipelineHandle Pipeline; };
		// Bytes [DataOffset, DataOffset + Size) of the list's byte arena.
		struct PushConstants { uint32_t Offset, Size, DataOffset; };
		struct BindVertexBuffer { BufferHandle Buffer; uint64_t Offset; };
		struct BindIndexBuffer { BufferHandle Buffer; uint64_t Offset; };
		struct Draw { uint32_t VertexCount, InstanceCount, FirstVertex, FirstInstance; };
		struct DrawIndexed { uint32_t IndexCount, InstanceCount, FirstIndex; int32_t VertexOffset; uint32_t FirstInstance; };
		struct Dispatch { uint32_t X, Y, Z; };
		struct DrawIndirect { BufferHandle Arguments; uint64_t Offset; };
		struct DrawIndexedIndirect { BufferHandle Arguments; uint64_t Offset; };
		struct DispatchIndirect { BufferHandle Arguments; uint64_t Offset; };
		struct CopyBufferToBuffer { BufferHandle Src, Dst; uint64_t SrcOffset, DstOffset, Size; };
		struct CopyBufferToTexture { BufferHandle Src; TextureHandle Dst; uint32_t Width, Height; };
		struct CopyTextureToBuffer { TextureHandle Src; BufferHandle Dst; uint32_t Width, Height, RowPitch, Depth; };
		struct CopyTexture { TextureHandle Src, Dst; TextureCopy Copy; };
		// A label's name is bytes [NameOffset, NameOffset + NameSize) of the
		// list's byte arena.
		struct BeginLabel { uint32_t NameOffset, NameSize; bool Timed; };
		struct EndLabel {};
		// One slot's binding (CommandList::SetResources): a set's entries
		// are [FirstEntry, FirstEntry + EntryCount) of the list's entries.
		struct ResourceBinding
		{
			TextureHandle Texture;
			SamplerHandle Sampler;
			BufferHandle Buffer;
			uint32_t FirstEntry = 0, EntryCount = 0;
		};
		struct ResourceSetEntry
		{
			TextureHandle Texture;
			SamplerHandle Sampler;
		};
		// Bindings [First, First + Count) of the list's bindings.
		struct SetResources { uint32_t First, Count; };

		using Command = std::variant<BeginRendering, EndRendering, SetViewport, SetScissor, BindPipeline, PushConstants,
			BindVertexBuffer, BindIndexBuffer, Draw, DrawIndexed, Dispatch, DrawIndirect, DrawIndexedIndirect, DispatchIndirect, CopyBufferToBuffer, CopyBufferToTexture, CopyTextureToBuffer,
			SetResources, CopyTexture, BeginLabel, EndLabel>;

	} // namespace cmd

	class WebGpuCommandList final : public CommandList
	{
	public:
		explicit WebGpuCommandList(uint32_t frameSlot = 0) : CommandList(frameSlot) {}

		// Clears the stream (a list is re-recorded after each submit).
		void Begin() override;
		void End() override;

		void BeginRendering(std::span<const AttachmentDesc> attachments) override;
		void EndRendering() override;
		// A negative height is Vulkan's y-up viewport: WebGPU's clip space
		// is already y-up, so it replays as the same rectangle with a
		// positive height. A positive height draws y-up on WebGPU, where
		// Vulkan draws y-down.
		void SetViewport(float x, float y, float width, float height, float minDepth, float maxDepth) override;
		void SetScissor(int32_t x, int32_t y, uint32_t width, uint32_t height) override;
		// WebGPU's depth bias is the pipeline's alone: logged once, ignored.

		// WebGPU tracks every resource's usage itself: nothing to record.
		void Barrier(std::span<const BarrierDesc> barriers) override;

		void BindPipeline(PipelineHandle pipeline) override;
		// No bindless set on core WebGPU: logged once by the device, ignored.
		void BindGlobalSet() override;
		// The block (at most kMaxPushConstantBytes) goes to the device's
		// push-constant buffer at each draw or dispatch that follows a
		// change, bound at group 1 with a dynamic offset.
		void PushConstants(uint32_t stages, uint32_t offset, const void* data, uint32_t size) override;
		// Group 0 for the draws or dispatches that follow, built (and cached)
		// by the device when they replay; a binding that does not suit its
		// slot skips them with an error.
		void SetResources(std::span<const ResourceBinding> bindings) override;

		void BindVertexBuffer(BufferHandle buffer, uint64_t offset) override;
		// 32-bit indices, as on Vulkan.
		void BindIndexBuffer(BufferHandle buffer, uint64_t offset) override;

		void Draw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance) override;
		void DrawIndexed(uint32_t indexCount, uint32_t instanceCount, uint32_t firstIndex, int32_t vertexOffset, uint32_t firstInstance) override;
		void Dispatch(uint32_t groupX, uint32_t groupY, uint32_t groupZ) override;
		/// Records an indirect draw, replayed into the render pass encoder; the arguments are checked at replay.
		void DrawIndirect(BufferHandle arguments, uint64_t offset) override;
		/// Records an indexed indirect draw, replayed into the render pass encoder; the arguments are checked at replay.
		void DrawIndexedIndirect(BufferHandle arguments, uint64_t offset) override;
		/// Records an indirect dispatch, replayed into a compute pass encoder; the arguments are checked at replay.
		void DispatchIndirect(BufferHandle arguments, uint64_t offset) override;

		// WebGPU's copies need 4-byte sizes and offsets, and a texture
		// copy's rows 256-byte aligned: a copy that is not is refused with
		// an error when it replays.
		void CopyBufferToBuffer(BufferHandle src, BufferHandle dst, uint64_t srcOffset, uint64_t dstOffset, uint64_t size) override;
		void CopyBufferToTexture(BufferHandle src, TextureHandle dst, uint32_t width, uint32_t height) override;
		void CopyTextureToBuffer(TextureHandle src, BufferHandle dst, uint32_t width, uint32_t height, uint32_t rowPitch, uint32_t depth) override;
		// A depth copy of less than a whole subresource replays as a draw
		// (WebGPU copies depth whole only).
		void CopyTexture(TextureHandle src, TextureHandle dst, const TextureCopy& copy) override;

		// A label is a debug group on whatever is open where it begins (the
		// encoder, or a pass, whose end closes it). A timed one, on an
		// adapter with timestamp-query and with a GpuTimingSink set, times
		// the passes inside it: from the first one's start to the last
		// one's end (a label begun inside a pass times that pass).
		void BeginLabel(const char* name, bool timed) override;
		void EndLabel() override;
		// Vulkan's raw query write has no WebGPU counterpart: logged once,
		// ignored (timed labels are the timing).
		void WriteTimestamp(uint32_t queryIndex) override;

		const std::vector<cmd::Command>& Commands() const { return m_Commands; }
		const std::vector<uint8_t>& Bytes() const { return m_Bytes; }
		const std::vector<cmd::ResourceBinding>& Resources() const { return m_Resources; }
		const std::vector<cmd::ResourceSetEntry>& SetEntries() const { return m_SetEntries; }
		// Draws and dispatches in the stream: an upper bound on the
		// push-constant snapshots its replay writes.
		uint32_t WorkCount() const { return m_WorkCount; }

		static constexpr uint32_t kMaxPushConstantBytes = 256;

	private:
		std::vector<cmd::Command> m_Commands;
		std::vector<uint8_t> m_Bytes;
		std::vector<cmd::ResourceBinding> m_Resources;
		std::vector<cmd::ResourceSetEntry> m_SetEntries;
		uint32_t m_WorkCount = 0;
	};

} // namespace hearth::rhi::webgpu
