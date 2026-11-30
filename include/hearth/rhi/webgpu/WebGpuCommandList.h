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
		struct CopyBufferToBuffer { BufferHandle Src, Dst; uint64_t SrcOffset, DstOffset, Size; };
		struct CopyBufferToTexture { BufferHandle Src; TextureHandle Dst; uint32_t Width, Height; };
		struct CopyTextureToBuffer { TextureHandle Src; BufferHandle Dst; uint32_t Width, Height; };
		// Group 0's textures and samplers for the draws that follow.
		struct BindTextures
		{
			TextureHandle Textures[16];
			SamplerHandle Samplers[16];
			uint32_t Count = 0;
		};
		// Group 0's read-only storage buffers for the draws that follow
		// (whole buffers).
		struct BindStorageBuffers
		{
			BufferHandle Buffers[4];
			uint32_t Count = 0;
		};

		using Command = std::variant<BeginRendering, EndRendering, SetViewport, SetScissor, BindPipeline, PushConstants,
			BindVertexBuffer, BindIndexBuffer, Draw, DrawIndexed, Dispatch, CopyBufferToBuffer, CopyBufferToTexture, CopyTextureToBuffer,
			BindTextures, BindStorageBuffers>;

	} // namespace cmd

	class WebGpuCommandList final : public CommandList
	{
	public:
		WebGpuCommandList() : CommandList(0) {}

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
		void SetDepthBias(float constantFactor, float clamp, float slopeFactor) override;

		// WebGPU tracks every resource's usage itself: nothing to record.
		void Barrier(std::span<const BarrierDesc> barriers) override;

		void BindPipeline(PipelineHandle pipeline) override;
		// No bindless set on core WebGPU: logged once by the device, ignored.
		void BindGlobalSet() override;
		// The block (at most kMaxPushConstantBytes) goes to the device's
		// push-constant buffer at each draw or dispatch that follows a
		// change, bound at group 1 with a dynamic offset.
		void PushConstants(uint32_t stages, uint32_t offset, const void* data, uint32_t size) override;
		// The textures and samplers of group 0 for the draws that follow
		// (WebGPU only: a pipeline made with a binding layout, see
		// WebGpuDevice::CreatePipeline). Texture i pairs with sampler i;
		// at most kMaxBoundTextures, and as many as the pipeline declares
		// (extra pairs are ignored, too few - or one that does not suit its
		// pair's kind - skip the draw with an error). Like the rest of a
		// list's state, they stay bound across pipelines and render passes
		// until the next call.
		void BindTextures(std::span<const TextureHandle> textures, std::span<const SamplerHandle> samplers);
		// WebGPU's default per-stage limit of sampled textures and samplers.
		static constexpr uint32_t kMaxBoundTextures = 16;
		// Group 0's read-only storage buffers for the draws that follow, the
		// same way: buffer j is the pipeline's storage buffer j, made with
		// BufferUsage::Storage; at most kMaxBoundStorageBuffers.
		void BindStorageBuffers(std::span<const BufferHandle> buffers);
		static constexpr uint32_t kMaxBoundStorageBuffers = 4;

		void BindVertexBuffer(BufferHandle buffer, uint64_t offset) override;
		// 32-bit indices, as on Vulkan.
		void BindIndexBuffer(BufferHandle buffer, uint64_t offset) override;

		void Draw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance) override;
		void DrawIndexed(uint32_t indexCount, uint32_t instanceCount, uint32_t firstIndex, int32_t vertexOffset, uint32_t firstInstance) override;
		void Dispatch(uint32_t groupX, uint32_t groupY, uint32_t groupZ) override;

		// WebGPU's copies need 4-byte sizes and offsets, and a texture
		// copy's rows 256-byte aligned: a copy that is not is refused with
		// an error when it replays.
		void CopyBufferToBuffer(BufferHandle src, BufferHandle dst, uint64_t srcOffset, uint64_t dstOffset, uint64_t size) override;
		void CopyBufferToTexture(BufferHandle src, TextureHandle dst, uint32_t width, uint32_t height) override;
		void CopyTextureToBuffer(TextureHandle src, BufferHandle dst, uint32_t width, uint32_t height) override;

		// Labels and timestamps are not recorded on WebGPU (a label may span
		// passes on Vulkan, which WebGPU's debug groups cannot).
		void BeginLabel(const char* name, bool timed) override;
		void EndLabel() override;
		void WriteTimestamp(uint32_t queryIndex) override;

		const std::vector<cmd::Command>& Commands() const { return m_Commands; }
		const std::vector<uint8_t>& Bytes() const { return m_Bytes; }
		// Draws and dispatches in the stream: an upper bound on the
		// push-constant snapshots its replay writes.
		uint32_t WorkCount() const { return m_WorkCount; }

		static constexpr uint32_t kMaxPushConstantBytes = 256;

	private:
		std::vector<cmd::Command> m_Commands;
		std::vector<uint8_t> m_Bytes;
		uint32_t m_WorkCount = 0;
	};

} // namespace hearth::rhi::webgpu
