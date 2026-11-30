#include "hearth/rhi/webgpu/WebGpuCommandList.h"

#include "Notices.h"

#include "hearth/Assert.h"
#include "hearth/Log.h"

#include <algorithm>
#include <cstring>
#include <mutex>

namespace hearth::rhi::webgpu {

	HEARTH_LOG_CATEGORY(LogWebGpu)

	void WebGpuCommandList::Begin()
	{
		m_Commands.clear();
		m_Bytes.clear();
		m_WorkCount = 0;
	}

	void WebGpuCommandList::End() {}

	void WebGpuCommandList::BeginRendering(std::span<const AttachmentDesc> attachments)
	{
		cmd::BeginRendering begin;
		for (const AttachmentDesc& attachment : attachments)
		{
			for (uint32_t i = 0; i < attachment.ColorCount && i < AttachmentDesc::kMaxColorAttachments; ++i)
			{
				if (!IsValid(attachment.Colors[i]) || begin.ColorCount == AttachmentDesc::kMaxColorAttachments)
					continue;
				const uint32_t at = begin.ColorCount++;
				begin.Colors[at] = attachment.Colors[i];
				begin.ClearColor[at] = attachment.LoadColor;
				std::memcpy(begin.ClearValues[at], attachment.ClearValues[i], sizeof(begin.ClearValues[at]));
			}
			if (IsValid(attachment.Depth))
			{
				begin.Depth = attachment.Depth;
				begin.DepthReadOnly = attachment.DepthReadOnly;
				begin.ClearDepth = attachment.LoadDepth;
			}
		}
		m_Commands.emplace_back(begin);
	}

	void WebGpuCommandList::EndRendering() { m_Commands.emplace_back(cmd::EndRendering{}); }

	void WebGpuCommandList::SetViewport(float x, float y, float width, float height, float minDepth, float maxDepth)
	{
		m_Commands.emplace_back(cmd::SetViewport{ x, y, width, height, minDepth, maxDepth });
	}

	void WebGpuCommandList::SetScissor(int32_t x, int32_t y, uint32_t width, uint32_t height)
	{
		m_Commands.emplace_back(cmd::SetScissor{ x, y, width, height });
	}

	void WebGpuCommandList::SetDepthBias(float, float, float)
	{
		static std::once_flag logged;
		std::call_once(logged, []() {
			HEARTH_LOG_WARN(LogWebGpu, "SetDepthBias is not supported on WebGPU (a pipeline's own depth bias applies): ignored");
		});
	}

	void WebGpuCommandList::Barrier(std::span<const BarrierDesc>) {}

	void WebGpuCommandList::BindPipeline(PipelineHandle pipeline) { m_Commands.emplace_back(cmd::BindPipeline{ pipeline }); }

	void WebGpuCommandList::BindGlobalSet() { detail::NoteBindlessUnsupported(); }

	void WebGpuCommandList::PushConstants(uint32_t, uint32_t offset, const void* data, uint32_t size)
	{
		if (offset + size > kMaxPushConstantBytes)
		{
			HEARTH_LOG_ERROR(LogWebGpu, "push constants [{}, {}) past the {}-byte block: dropped", offset, offset + size, kMaxPushConstantBytes);
			HEARTH_ASSERT(false, "push constants past the WebGPU block");
			return;
		}
		const uint32_t at = (uint32_t)m_Bytes.size();
		m_Bytes.insert(m_Bytes.end(), static_cast<const uint8_t*>(data), static_cast<const uint8_t*>(data) + size);
		m_Commands.emplace_back(cmd::PushConstants{ offset, size, at });
	}

	void WebGpuCommandList::BindTextures(std::span<const TextureHandle> textures, std::span<const SamplerHandle> samplers)
	{
		static_assert(sizeof(cmd::BindTextures::Textures) / sizeof(TextureHandle) == kMaxBoundTextures);
		cmd::BindTextures bind;
		bind.Count = (uint32_t)std::min<size_t>(std::min(textures.size(), samplers.size()), kMaxBoundTextures);
		if (textures.size() != samplers.size() || textures.size() > kMaxBoundTextures)
			HEARTH_LOG_ERROR(LogWebGpu, "BindTextures: {} textures and {} samplers (pairs, at most {}): {} pairs bound",
				textures.size(), samplers.size(), kMaxBoundTextures, bind.Count);
		for (uint32_t i = 0; i < bind.Count; ++i)
		{
			bind.Textures[i] = textures[i];
			bind.Samplers[i] = samplers[i];
		}
		m_Commands.emplace_back(bind);
	}

	void WebGpuCommandList::BindStorageBuffers(std::span<const BufferHandle> buffers)
	{
		static_assert(sizeof(cmd::BindStorageBuffers::Buffers) / sizeof(BufferHandle) == kMaxBoundStorageBuffers);
		cmd::BindStorageBuffers bind;
		bind.Count = (uint32_t)std::min<size_t>(buffers.size(), kMaxBoundStorageBuffers);
		if (buffers.size() > kMaxBoundStorageBuffers)
			HEARTH_LOG_ERROR(LogWebGpu, "BindStorageBuffers: {} buffers (at most {}): {} bound", buffers.size(), kMaxBoundStorageBuffers, bind.Count);
		for (uint32_t i = 0; i < bind.Count; ++i)
			bind.Buffers[i] = buffers[i];
		m_Commands.emplace_back(bind);
	}

	void WebGpuCommandList::BindVertexBuffer(BufferHandle buffer, uint64_t offset) { m_Commands.emplace_back(cmd::BindVertexBuffer{ buffer, offset }); }
	void WebGpuCommandList::BindIndexBuffer(BufferHandle buffer, uint64_t offset) { m_Commands.emplace_back(cmd::BindIndexBuffer{ buffer, offset }); }

	void WebGpuCommandList::Draw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance)
	{
		m_Commands.emplace_back(cmd::Draw{ vertexCount, instanceCount, firstVertex, firstInstance });
		++m_WorkCount;
	}

	void WebGpuCommandList::DrawIndexed(uint32_t indexCount, uint32_t instanceCount, uint32_t firstIndex, int32_t vertexOffset, uint32_t firstInstance)
	{
		m_Commands.emplace_back(cmd::DrawIndexed{ indexCount, instanceCount, firstIndex, vertexOffset, firstInstance });
		++m_WorkCount;
	}

	void WebGpuCommandList::Dispatch(uint32_t groupX, uint32_t groupY, uint32_t groupZ)
	{
		m_Commands.emplace_back(cmd::Dispatch{ groupX, groupY, groupZ });
		++m_WorkCount;
	}

	void WebGpuCommandList::CopyBufferToBuffer(BufferHandle src, BufferHandle dst, uint64_t srcOffset, uint64_t dstOffset, uint64_t size)
	{
		m_Commands.emplace_back(cmd::CopyBufferToBuffer{ src, dst, srcOffset, dstOffset, size });
	}

	void WebGpuCommandList::CopyBufferToTexture(BufferHandle src, TextureHandle dst, uint32_t width, uint32_t height)
	{
		m_Commands.emplace_back(cmd::CopyBufferToTexture{ src, dst, width, height });
	}

	void WebGpuCommandList::CopyTextureToBuffer(TextureHandle src, BufferHandle dst, uint32_t width, uint32_t height)
	{
		m_Commands.emplace_back(cmd::CopyTextureToBuffer{ src, dst, width, height });
	}

	namespace {
		void NoteLabelsUnsupported()
		{
			static std::once_flag logged;
			std::call_once(logged, []() {
				HEARTH_LOG_INFO(LogWebGpu, "debug labels and GPU timestamps are not recorded on WebGPU");
			});
		}
	} // namespace

	void WebGpuCommandList::BeginLabel(const char*, bool) { NoteLabelsUnsupported(); }
	void WebGpuCommandList::EndLabel() {}
	void WebGpuCommandList::WriteTimestamp(uint32_t) { NoteLabelsUnsupported(); }

} // namespace hearth::rhi::webgpu
