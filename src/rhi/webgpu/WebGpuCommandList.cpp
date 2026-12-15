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
		m_Resources.clear();
		m_SetEntries.clear();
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
				begin.StoreColor[at] = attachment.StoreColor;
				std::memcpy(begin.ClearValues[at], attachment.ClearValues[i], sizeof(begin.ClearValues[at]));
			}
			if (IsValid(attachment.Depth))
			{
				begin.Depth = attachment.Depth;
				begin.DepthReadOnly = attachment.DepthReadOnly;
				begin.ClearDepth = attachment.LoadDepth;
				begin.DepthClearValue = attachment.DepthClearValue;
				begin.StoreDepth = attachment.StoreDepth;
			}
			if (attachment.RenderAreaWidth != 0 && attachment.RenderAreaHeight != 0)
			{
				begin.AreaX = attachment.RenderAreaX;
				begin.AreaY = attachment.RenderAreaY;
				begin.AreaWidth = attachment.RenderAreaWidth;
				begin.AreaHeight = attachment.RenderAreaHeight;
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

	void WebGpuCommandList::CopyTexture(TextureHandle src, TextureHandle dst, const TextureCopy& copy)
	{
		m_Commands.emplace_back(cmd::CopyTexture{ src, dst, copy });
	}

	void WebGpuCommandList::SetResources(std::span<const ResourceBinding> bindings)
	{
		const uint32_t first = (uint32_t)m_Resources.size();
		for (const ResourceBinding& binding : bindings)
		{
			cmd::ResourceBinding copy;
			copy.Texture = binding.Texture;
			copy.Sampler = binding.Sampler;
			copy.Buffer = binding.Buffer;
			copy.FirstEntry = (uint32_t)m_SetEntries.size();
			copy.EntryCount = (uint32_t)binding.Set.size();
			for (size_t i = 0; i < binding.Set.size(); ++i)
			{
				const SamplerHandle sampler = binding.SetSamplers.empty() ? SamplerHandle{}
					: binding.SetSamplers.size() == 1                     ? binding.SetSamplers[0]
																		  : (i < binding.SetSamplers.size() ? binding.SetSamplers[i] : SamplerHandle{});
				m_SetEntries.push_back({ binding.Set[i], sampler });
			}
			m_Resources.push_back(copy);
		}
		m_Commands.emplace_back(cmd::SetResources{ first, (uint32_t)bindings.size() });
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

	void WebGpuCommandList::DrawIndirect(BufferHandle arguments, uint64_t offset)
	{
		m_Commands.emplace_back(cmd::DrawIndirect{ arguments, offset });
		++m_WorkCount;
	}

	void WebGpuCommandList::DrawIndexedIndirect(BufferHandle arguments, uint64_t offset)
	{
		m_Commands.emplace_back(cmd::DrawIndexedIndirect{ arguments, offset });
		++m_WorkCount;
	}

	void WebGpuCommandList::DispatchIndirect(BufferHandle arguments, uint64_t offset)
	{
		m_Commands.emplace_back(cmd::DispatchIndirect{ arguments, offset });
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

	void WebGpuCommandList::CopyTextureToBuffer(TextureHandle src, BufferHandle dst, uint32_t width, uint32_t height, uint32_t rowPitch, uint32_t depth)
	{
		m_Commands.emplace_back(cmd::CopyTextureToBuffer{ src, dst, width, height, rowPitch, depth });
	}

	namespace {
		void NoteRawTimestampsUnsupported()
		{
			static std::once_flag logged;
			std::call_once(logged, []() {
				HEARTH_LOG_INFO(LogWebGpu, "WriteTimestamp is not recorded on WebGPU (timed labels are its GPU timing)");
			});
		}
	} // namespace

	void WebGpuCommandList::BeginLabel(const char* name, bool timed)
	{
		const size_t size = name ? std::strlen(name) : 0;
		const uint32_t at = (uint32_t)m_Bytes.size();
		m_Bytes.insert(m_Bytes.end(), name, name + size);
		m_Commands.emplace_back(cmd::BeginLabel{ at, (uint32_t)size, timed });
	}

	void WebGpuCommandList::EndLabel() { m_Commands.emplace_back(cmd::EndLabel{}); }

	void WebGpuCommandList::WriteTimestamp(uint32_t) { NoteRawTimestampsUnsupported(); }

} // namespace hearth::rhi::webgpu
