#include "hearth/rhi/vulkan/VulkanRhiDevice.h"
#include "hearth/Assert.h"
#include "hearth/Log.h"
#include "hearth/rhi/vulkan/DescriptorLogUtil.h"
#include "hearth/rhi/vulkan/PipelineCacheFile.h"
#include "hearth/rhi/vulkan/VulkanShaderReflection.h"

#include <blake3.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <cstring>

namespace hearth::rhi {

	namespace {

		VkShaderStageFlagBits ToVkStage(ShaderStage stage)
		{
			switch (stage)
			{
			case ShaderStage::Vertex:   return VK_SHADER_STAGE_VERTEX_BIT;
			case ShaderStage::Fragment: return VK_SHADER_STAGE_FRAGMENT_BIT;
			case ShaderStage::Compute:  return VK_SHADER_STAGE_COMPUTE_BIT;
			}
			return VK_SHADER_STAGE_VERTEX_BIT;
		}

		VkCompareOp ToVkCompareOp(CompareOp op)
		{
			switch (op)
			{
			case CompareOp::Never:          return VK_COMPARE_OP_NEVER;
			case CompareOp::Less:           return VK_COMPARE_OP_LESS;
			case CompareOp::LessOrEqual:    return VK_COMPARE_OP_LESS_OR_EQUAL;
			case CompareOp::Equal:          return VK_COMPARE_OP_EQUAL;
			case CompareOp::GreaterOrEqual: return VK_COMPARE_OP_GREATER_OR_EQUAL;
			case CompareOp::Greater:        return VK_COMPARE_OP_GREATER;
			case CompareOp::Always:         return VK_COMPARE_OP_ALWAYS;
			}
			return VK_COMPARE_OP_LESS;
		}

		VkPolygonMode ToVkPolygonMode(PolygonFillMode mode)
		{
			switch (mode)
			{
			case PolygonFillMode::Fill: return VK_POLYGON_MODE_FILL;
			case PolygonFillMode::Line: return VK_POLYGON_MODE_LINE;
			}
			return VK_POLYGON_MODE_FILL;
		}

		VkBlendFactor ToVkBlendFactor(BlendFactor factor)
		{
			switch (factor)
			{
			case BlendFactor::Zero:             return VK_BLEND_FACTOR_ZERO;
			case BlendFactor::One:              return VK_BLEND_FACTOR_ONE;
			case BlendFactor::SrcAlpha:         return VK_BLEND_FACTOR_SRC_ALPHA;
			case BlendFactor::OneMinusSrcAlpha: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
			}
			return VK_BLEND_FACTOR_SRC_ALPHA;
		}

		VkFormat ToVkFormat(Format format)
		{
			switch (format)
			{
			case Format::B8G8R8A8_UNORM:     return VK_FORMAT_B8G8R8A8_UNORM;
			case Format::B8G8R8A8_SRGB:      return VK_FORMAT_B8G8R8A8_SRGB;
			case Format::R8G8B8A8_UNORM:     return VK_FORMAT_R8G8B8A8_UNORM;
			case Format::R8G8B8A8_SRGB:      return VK_FORMAT_R8G8B8A8_SRGB;
			case Format::R8_UNORM:           return VK_FORMAT_R8_UNORM;
			case Format::D32_SFLOAT:         return VK_FORMAT_D32_SFLOAT;
			case Format::R16G16_UNORM:       return VK_FORMAT_R16G16_UNORM;
			case Format::R16G16B16A16_SFLOAT: return VK_FORMAT_R16G16B16A16_SFLOAT;
			case Format::R16G16_SFLOAT:      return VK_FORMAT_R16G16_SFLOAT;
			case Format::R32G32B32_SFLOAT:   return VK_FORMAT_R32G32B32_SFLOAT;
			case Format::R32G32B32A32_SFLOAT: return VK_FORMAT_R32G32B32A32_SFLOAT;
			case Format::R32G32_SFLOAT:      return VK_FORMAT_R32G32_SFLOAT;
			case Format::R32_SFLOAT:         return VK_FORMAT_R32_SFLOAT;
			case Format::R32_UINT:           return VK_FORMAT_R32_UINT;
			case Format::BC7_UNORM:          return VK_FORMAT_BC7_UNORM_BLOCK;
			case Format::BC7_SRGB:           return VK_FORMAT_BC7_SRGB_BLOCK;
			case Format::BC5_UNORM:          return VK_FORMAT_BC5_UNORM_BLOCK;
			case Format::BC4_UNORM:          return VK_FORMAT_BC4_UNORM_BLOCK;
			case Format::ASTC_4x4_UNORM:     return VK_FORMAT_ASTC_4x4_UNORM_BLOCK;
			case Format::ASTC_4x4_SRGB:      return VK_FORMAT_ASTC_4x4_SRGB_BLOCK;
			case Format::Undefined:          return VK_FORMAT_UNDEFINED;
			}
			return VK_FORMAT_UNDEFINED;
		}

		VkImageLayout ToVkLayout(TextureState state)
		{
			switch (state)
			{
			case TextureState::Undefined:    return VK_IMAGE_LAYOUT_UNDEFINED;
			case TextureState::RenderTarget: return VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
			// The RHI's depth images are D32 depth-only (no stencil aspect
			// anywhere), so the depth-only layouts are the ones every scope
			// + tracker uses - deriving the STENCIL variants for a depth
			// view's barriers mismatches the tracked layout.
			case TextureState::DepthWrite:   return VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
			case TextureState::DepthRead:    return VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL;
			case TextureState::ShaderRead:   return VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
			case TextureState::DepthShaderRead: return VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
			case TextureState::TransferSrc:  return VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
			case TextureState::TransferDst:  return VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
			case TextureState::Present:      return VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
			case TextureState::SwapchainAcquired: return VK_IMAGE_LAYOUT_UNDEFINED;
			// Image stores need GENERAL (the storage descriptor's layout).
			case TextureState::StorageWrite: return VK_IMAGE_LAYOUT_GENERAL;
			}
			return VK_IMAGE_LAYOUT_UNDEFINED;
		}

		// The one place states map to (stage, access) pairs. The masks
		// cover the access the state implies; every barrier is emitted via
		// synchronization2 (VkDependencyInfo), never vkCmdPipelineBarrier.
		VkPipelineStageFlags2 ToVkStageMask(TextureState state)
		{
			switch (state)
			{
			// TOP_OF_PIPE (not NONE) is the first-use source stage; an empty stage here would give a barrier with an empty
			// first synchronization scope.
			case TextureState::Undefined:    return VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
			case TextureState::RenderTarget: return VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
			case TextureState::DepthWrite:   return VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
			// DepthRead is the shared shadow atlases' rest state, SAMPLED
			// by the lighting fragment shaders in DEPTH_READ_ONLY_OPTIMAL
			// (the layout their bindless descriptors are written in) - the
			// fragment-shader stage + sampled read join the depth-test
			// read, so a cast -> read barrier makes the cast's writes
			// visible to the samples and a read -> cast barrier orders
			// those samples before the next cast (the WAR edge).
			case TextureState::DepthRead:    return VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT
				| VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
			// A sampled read by any shader stage: a vertex stage (a heightfield),
			// a fragment stage, or a compute pass reading a texture an earlier
			// pass drew. One state for all, so a barrier into it makes the
			// writes visible to whichever stage reads.
			case TextureState::ShaderRead:   return VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
			case TextureState::DepthShaderRead: return VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
			case TextureState::TransferSrc:  return VK_PIPELINE_STAGE_2_TRANSFER_BIT;
			case TextureState::TransferDst:  return VK_PIPELINE_STAGE_2_TRANSFER_BIT;
			case TextureState::Present:      return VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
			// The acquire semaphore's wait stage
			// (VulkanSwapchain::SubmitAndPresent's pWaitDstStageMask) -
			// the first barrier's source scope must include it so the
			// layout transition chains after the wait (TOP_OF_PIPE did
			// not: the syncval WAR against vkAcquireNextImageKHR).
			// Change the two together.
			case TextureState::SwapchainAcquired: return VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
			case TextureState::StorageWrite: return VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
			}
			return VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
		}

		VkAccessFlags2 ToVkAccessMask(TextureState state)
		{
			switch (state)
			{
			case TextureState::Undefined:    return VK_ACCESS_2_NONE;
			case TextureState::RenderTarget: return VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
			case TextureState::DepthWrite:   return VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
			case TextureState::DepthRead:    return VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
			case TextureState::ShaderRead:   return VK_ACCESS_2_SHADER_READ_BIT;
			case TextureState::DepthShaderRead: return VK_ACCESS_2_SHADER_READ_BIT;
			case TextureState::TransferSrc:  return VK_ACCESS_2_TRANSFER_READ_BIT;
			case TextureState::TransferDst:  return VK_ACCESS_2_TRANSFER_WRITE_BIT;
			case TextureState::Present:      return VK_ACCESS_2_NONE;
			case TextureState::SwapchainAcquired: return VK_ACCESS_2_NONE;
			case TextureState::StorageWrite: return VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
			}
			return VK_ACCESS_2_NONE;
		}

		VkPipelineStageFlags2 ToVkStageMask(BufferState state)
		{
			switch (state)
			{
			case BufferState::Undefined:    return VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
			case BufferState::VertexIndex:  return VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT;
			case BufferState::Uniform:      return VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
			case BufferState::Storage:      return VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
			case BufferState::TransferSrc:  return VK_PIPELINE_STAGE_2_TRANSFER_BIT;
			case BufferState::TransferDst:  return VK_PIPELINE_STAGE_2_TRANSFER_BIT;
			case BufferState::Indirect:     return VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
			case BufferState::ComputeRead:  return VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
			case BufferState::ComputeWrite: return VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
			case BufferState::HostRead:     return VK_PIPELINE_STAGE_2_HOST_BIT;
			}
			return VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
		}

		VkAccessFlags2 ToVkAccessMask(BufferState state)
		{
			switch (state)
			{
			case BufferState::Undefined:    return VK_ACCESS_2_NONE;
			case BufferState::VertexIndex:  return VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT;
			case BufferState::Uniform:      return VK_ACCESS_2_UNIFORM_READ_BIT;
			case BufferState::Storage:      return VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
			case BufferState::TransferSrc:  return VK_ACCESS_2_TRANSFER_READ_BIT;
			case BufferState::TransferDst:  return VK_ACCESS_2_TRANSFER_WRITE_BIT;
			case BufferState::Indirect:     return VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
			case BufferState::ComputeRead:  return VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
			case BufferState::ComputeWrite: return VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
			case BufferState::HostRead:     return VK_ACCESS_2_HOST_READ_BIT;
			}
			return VK_ACCESS_2_NONE;
		}


		// An acceleration structure's accesses: its build (which also reads
		// the structure it refits) and the ray queries of every stage that
		// may trace.
		VkPipelineStageFlags2 ToVkStageMask(AccelerationState state)
		{
			switch (state)
			{
			case AccelerationState::Undefined:    return VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
			case AccelerationState::Build:        return VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
			case AccelerationState::RayQueryRead: return VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
			}
			return VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
		}

		VkAccessFlags2 ToVkAccessMask(AccelerationState state)
		{
			switch (state)
			{
			case AccelerationState::Undefined:    return VK_ACCESS_2_NONE;
			case AccelerationState::Build:        return VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
			case AccelerationState::RayQueryRead: return VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
			}
			return VK_ACCESS_2_NONE;
		}

		PipelineCacheIdentity QueryPipelineCacheIdentity(VkPhysicalDevice physicalDevice)
		{
			VkPhysicalDeviceProperties props{};
			vkGetPhysicalDeviceProperties(physicalDevice, &props);
			PipelineCacheIdentity identity;
			identity.VendorId = props.vendorID;
			identity.DeviceId = props.deviceID;
			memcpy(identity.CacheUuid, props.pipelineCacheUUID, sizeof(identity.CacheUuid));
			return identity;
		}
	} // namespace

	// ---- VulkanSampler ----------------------------------------------------------
	// The standalone sampler (a VulkanImage2D bakes its own
	// internally; this is the RHI's general form, behind CreateSampler).

	void VulkanSampler::Init(VulkanRhiDevice& rhiDevice, const SamplerDesc& desc, const std::string& debugName)
	{
		VulkanDevice& device = *rhiDevice.GetVulkan();

		VkSamplerCreateInfo info{};
		info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
		info.magFilter = desc.Linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
		info.minFilter = desc.Linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
		info.mipmapMode = desc.Linear ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
		info.addressModeU = desc.Repeat ? VK_SAMPLER_ADDRESS_MODE_REPEAT : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
		info.addressModeV = info.addressModeU;
		info.addressModeW = info.addressModeU;
		info.anisotropyEnable = desc.Anisotropy && device.IsSamplerAnisotropySupported();
		info.maxAnisotropy = 1.0f;
		if (info.anisotropyEnable)
		{
			// 16x, or the device's limit below it (a larger request is a
			// validation error).
			VkPhysicalDeviceProperties properties;
			vkGetPhysicalDeviceProperties(device.GetPhysicalDevice(), &properties);
			info.maxAnisotropy = std::min(16.0f, properties.limits.maxSamplerAnisotropy);
		}
		info.minLod = 0.0f;
		info.maxLod = VK_LOD_CLAMP_NONE;
		info.compareEnable = desc.CompareEnable ? VK_TRUE : VK_FALSE;
		info.compareOp = desc.CompareEnable ? ToVkCompareOp(desc.Compare) : VK_COMPARE_OP_ALWAYS;

		m_Sampler = rhiDevice.AcquireSampler(info, debugName.c_str());
		m_Index = rhiDevice.GetSamplerIndex(m_Sampler);
		m_Comparison = desc.CompareEnable;
	}

	VkSampler VulkanSampler::GetHandle() const { return m_Sampler; }

	// ---- VulkanCommandList ------------------------------------------------------
	// Wraps one VkCommandBuffer and resolves every handle through the owning
	// device. Command buffers come from the device's (frame, thread)-keyed pools;
	// the list carries the frame slot of the pool (there is no thread-local
	// record index).

	VulkanCommandList::VulkanCommandList(VulkanRhiDevice* device, VkCommandBuffer commandBuffer, uint32_t frameSlot)
		: CommandList(frameSlot), m_Device(device), m_CommandBuffer(commandBuffer)
	{
		HEARTH_ASSERT(frameSlot < VulkanDevice::TotalFrameSlots, "a command list constructed with an out-of-range frame slot");
	}

	void VulkanCommandList::Begin()
	{
		VkCommandBufferBeginInfo info{};
		info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
		VulkanCheckResult(vkBeginCommandBuffer(m_CommandBuffer, &info), "vkBeginCommandBuffer", __FILE__, __LINE__);
	}

	void VulkanCommandList::End()
	{
		VulkanCheckResult(vkEndCommandBuffer(m_CommandBuffer), "vkEndCommandBuffer", __FILE__, __LINE__);
	}

	void VulkanCommandList::BeginRendering(std::span<const AttachmentDesc> attachments)
	{
		VkRenderingInfo renderingInfo{};
		renderingInfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
		VkRenderingAttachmentInfo colourAttachments[AttachmentDesc::kMaxColorAttachments]{};
		uint32_t colourCount = 0;
		VkRenderingAttachmentInfo depthAttachment{};
		bool hasDepth = false;
		VkExtent2D renderArea{};
		VkExtent2D depthExtent{};
		VkRect2D area{};

		for (const AttachmentDesc& attachment : attachments)
		{
			if (attachment.RenderAreaWidth != 0 && attachment.RenderAreaHeight != 0)
				area = { { (int32_t)attachment.RenderAreaX, (int32_t)attachment.RenderAreaY }, { attachment.RenderAreaWidth, attachment.RenderAreaHeight } };
			for (uint32_t i = 0; i < attachment.ColorCount; ++i)
			{
				if (!IsValid(attachment.Colors[i]))
					continue;
				VkRenderingAttachmentInfo& colourAttachment = colourAttachments[colourCount];
				colourAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
				colourAttachment.imageView = m_Device->GetTextureView(attachment.Colors[i]);
				colourAttachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
				colourAttachment.loadOp = attachment.LoadColor ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
				colourAttachment.storeOp = attachment.StoreColor ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;
				// The per-attachment clear value (the single device clear
				// colour stays as the fallback for callers that don't set
				// one - all-zero is the default).
				colourAttachment.clearValue.color = { { attachment.ClearValues[i][0], attachment.ClearValues[i][1],
					attachment.ClearValues[i][2], attachment.ClearValues[i][3] } };
				colourCount++;
				if (renderArea.width == 0)
					renderArea = m_Device->GetTextureSize(attachment.Colors[i]);
			}
			if (IsValid(attachment.Depth))
			{
				hasDepth = true;
				depthAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
				depthAttachment.imageView = m_Device->GetTextureView(attachment.Depth);
				// The layouts the DepthWrite and DepthRead barriers leave
				// (the depth images are depth-only).
				depthAttachment.imageLayout = attachment.DepthReadOnly
					? VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL
					: VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
				depthAttachment.loadOp = attachment.LoadDepth ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
				depthAttachment.storeOp = attachment.StoreDepth ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;
				depthAttachment.clearValue.depthStencil = { attachment.DepthClearValue, 0 };
				depthExtent = m_Device->GetTextureSize(attachment.Depth);
			}
		}
		renderingInfo.colorAttachmentCount = colourCount;
		renderingInfo.pColorAttachments = colourAttachments;
		renderingInfo.pDepthAttachment = hasDepth ? &depthAttachment : nullptr;
		// The render area is the first colour attachment's size, or the depth
		// attachment's for a depth-only pass (a shadow map's).
		renderingInfo.renderArea.extent = renderArea.width != 0 ? renderArea : depthExtent;
		if (area.extent.width != 0)
			renderingInfo.renderArea = area;
		renderingInfo.layerCount = 1;
		vkCmdBeginRendering(m_CommandBuffer, &renderingInfo);
	}

	void VulkanCommandList::EndRendering()
	{
		vkCmdEndRendering(m_CommandBuffer);
	}

	void VulkanCommandList::Barrier(std::span<const BarrierDesc> barriers)
	{
		// Synchronization2 only - every barrier becomes a
		// VkImageMemoryBarrier2/VkBufferMemoryBarrier2/VkMemoryBarrier2 inside one
		// VkDependencyInfo. State-to-(stage, access, layout) lives solely
		// in the anonymous-namespace tables above.
		std::vector<VkImageMemoryBarrier2> imageBarriers;
		std::vector<VkBufferMemoryBarrier2> bufferBarriers;
		// (An acceleration structure's access is a memory dependency: its
		// storage is no image, and its buffer is the device's own.)
		std::vector<VkMemoryBarrier2> memoryBarriers;

		for (const BarrierDesc& barrier : barriers)
		{
			for (uint32_t i = 0; i < barrier.TextureCount; i++)
			{
				const TextureBarrier& t = barrier.Textures[i];
				// The aspect is the image's (a depth image's copy states are
				// TransferSrc/TransferDst); an adopted image's comes from its
				// states.
				bool depth = m_Device->IsDepthTexture(t.Texture)
					|| t.From == TextureState::DepthWrite || t.From == TextureState::DepthRead
					|| t.From == TextureState::DepthShaderRead
					|| t.To == TextureState::DepthWrite || t.To == TextureState::DepthRead
					|| t.To == TextureState::DepthShaderRead;
				VkImageMemoryBarrier2 b{};
				b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
				b.image = m_Device->GetTextureImage(t.Texture);
				b.oldLayout = ToVkLayout(t.From);
				b.newLayout = ToVkLayout(t.To);
				b.srcStageMask = ToVkStageMask(t.From);
				b.srcAccessMask = ToVkAccessMask(t.From);
				b.dstStageMask = ToVkStageMask(t.To);
				b.dstAccessMask = ToVkAccessMask(t.To);
				b.subresourceRange = {
					depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT,
					t.BaseMip, t.MipCount, t.BaseLayer, t.LayerCount
				};
				// A view's barrier covers the view's subresources (a
				// barrier names a range relative to its texture, so one on a
				// view's whole range is the view's own range).
				VkImageSubresourceRange viewRange;
				if (m_Device->GetTextureViewRange(t.Texture, viewRange))
				{
					const uint32_t mips = t.MipCount == kRemainingMipLevels ? viewRange.levelCount : std::min(t.MipCount, viewRange.levelCount);
					const uint32_t layers = t.LayerCount == kRemainingArrayLayers ? viewRange.layerCount : std::min(t.LayerCount, viewRange.layerCount);
					b.subresourceRange = { viewRange.aspectMask, viewRange.baseMipLevel + t.BaseMip, mips, viewRange.baseArrayLayer + t.BaseLayer, layers };
				}
				imageBarriers.push_back(b);
			}
			for (uint32_t i = 0; i < barrier.BufferCount; i++)
			{
				const BufferBarrier& t = barrier.Buffers[i];
				VkBufferMemoryBarrier2 b{};
				b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
				b.buffer = m_Device->GetBufferHandle(t.Buffer);
				b.srcStageMask = ToVkStageMask(t.From);
				b.srcAccessMask = ToVkAccessMask(t.From);
				b.dstStageMask = ToVkStageMask(t.To);
				b.dstAccessMask = ToVkAccessMask(t.To);
				b.offset = t.Offset;
				b.size = t.Size;
				bufferBarriers.push_back(b);
			}
			for (uint32_t i = 0; i < barrier.AccelerationCount; i++)
			{
				const AccelerationBarrier& t = barrier.Accelerations[i];
				VkMemoryBarrier2 b{};
				b.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
				b.srcStageMask = ToVkStageMask(t.From);
				b.srcAccessMask = ToVkAccessMask(t.From);
				b.dstStageMask = ToVkStageMask(t.To);
				b.dstAccessMask = ToVkAccessMask(t.To);
				memoryBarriers.push_back(b);
			}
		}

		if (!imageBarriers.empty() || !bufferBarriers.empty() || !memoryBarriers.empty())
		{
			VkDependencyInfo dependency{};
			dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
			dependency.imageMemoryBarrierCount = (uint32_t)imageBarriers.size();
			dependency.pImageMemoryBarriers = imageBarriers.data();
			dependency.bufferMemoryBarrierCount = (uint32_t)bufferBarriers.size();
			dependency.pBufferMemoryBarriers = bufferBarriers.data();
			dependency.memoryBarrierCount = (uint32_t)memoryBarriers.size();
			dependency.pMemoryBarriers = memoryBarriers.data();
			vkCmdPipelineBarrier2(m_CommandBuffer, &dependency);
		}
	}

	void VulkanCommandList::BindPipeline(PipelineHandle pipeline)
	{
		m_BoundPipeline = pipeline;
		m_BoundLayout = m_Device->GetPipelineLayout(pipeline);
		m_BoundBindPoint = m_Device->GetPipelineBindPoint(pipeline);
		vkCmdBindPipeline(m_CommandBuffer, m_BoundBindPoint, m_Device->GetPipelineHandle(pipeline));
	}

	void VulkanCommandList::BindGlobalSet()
	{
		// The global bindless set at set 0; the layout comes from the bound
		// pipeline's layout, so BindPipeline must have run first.
		// The list's record-side frame slot picks the slot's SET. The set
		// itself is applied ONCE per slot by the submit thread BEFORE the
		// record fan-out (ProcessSubmittedFrame) - applying it here would
		// update the set concurrently with the sibling workers' binds and
		// draws on the same set (a host-access race the driver's bind path
		// then crashes on).
		HEARTH_ASSERT(m_BoundLayout != VK_NULL_HANDLE, "BindGlobalSet called before BindPipeline");
		const uint32_t slot = FrameSlot();
		HEARTH_ASSERT(slot < VulkanDevice::TotalFrameSlots, "BindGlobalSet with an out-of-range record frame slot");
		VkDescriptorSet set = m_Device->GetGlobalDescriptorSet(slot);
		vkCmdBindDescriptorSets(m_CommandBuffer, m_BoundBindPoint, m_BoundLayout, 0, 1, &set, 0, nullptr);
		m_GlobalSetLayoutBound = m_BoundLayout;
	}

	void VulkanCommandList::SetResources(std::span<const ResourceBinding> bindings)
	{
		const VulkanPipeline* pipeline = m_Device->GetPipeline(m_BoundPipeline);
		HEARTH_ASSERT(pipeline, "SetResources called before BindPipeline");
		if (!pipeline)
			return;
		const std::vector<ResourceSlot>& slots = pipeline->GetResourceSlots();
		constexpr size_t kMaxSlots = 64;
		HEARTH_ASSERT(bindings.size() == slots.size() && slots.size() <= kMaxSlots, "SetResources binds one resource per slot of the pipeline's layout");
		if (bindings.size() != slots.size() || slots.size() > kMaxSlots)
		{
			HEARTH_LOG_ERROR(::hearth::LogVulkan, "SetResources: {} bindings for a layout of {} slots", bindings.size(), slots.size());
			return;
		}
		if (slots.empty())
			return;
		// The indices name the global set: bound with this layout once.
		if (m_GlobalSetLayoutBound != m_BoundLayout)
			BindGlobalSet();
		uint32_t values[kMaxSlots] = {};
		std::string error;
		for (size_t i = 0; i < slots.size(); ++i)
		{
			if (!m_Device->ResolveResource(slots[i], bindings[i], values[i], error))
			{
				HEARTH_LOG_ERROR(::hearth::LogVulkan, "SetResources: slot {} ('{}'): {}", i, pipeline->GetResourceName(i), error);
				HEARTH_ASSERT(false, "a resource binding does not suit its slot (logged)");
				values[i] = 0;
			}
		}
		vkCmdPushConstants(m_CommandBuffer, m_BoundLayout, pipeline->GetPushConstantStages(), pipeline->GetResourcePushOffset(),
			(uint32_t)(4 * slots.size()), values);
	}

	void VulkanCommandList::SetViewport(float x, float y, float width, float height, float minDepth, float maxDepth)
	{
		VkViewport viewport{};
		viewport.x = x;
		viewport.y = y;
		viewport.width = width;
		viewport.height = height;
		viewport.minDepth = minDepth;
		viewport.maxDepth = maxDepth;
		vkCmdSetViewport(m_CommandBuffer, 0, 1, &viewport);
	}

	void VulkanCommandList::SetScissor(int32_t x, int32_t y, uint32_t width, uint32_t height)
	{
		VkRect2D scissor{};
		scissor.offset = { x, y };
		scissor.extent = { width, height };
		vkCmdSetScissor(m_CommandBuffer, 0, 1, &scissor);
	}

	void VulkanCommandList::PushConstants(uint32_t stages, uint32_t offset, const void* data, uint32_t size)
	{
		vkCmdPushConstants(m_CommandBuffer, m_BoundLayout, (VkShaderStageFlags)stages, offset, size, data);
	}

	void VulkanCommandList::BindVertexBuffer(BufferHandle buffer, uint64_t offset)
	{
		VkBuffer handle = m_Device->GetBufferHandle(buffer);
		VkDeviceSize offsets[] = { offset };
		vkCmdBindVertexBuffers(m_CommandBuffer, 0, 1, &handle, offsets);
	}

	void VulkanCommandList::BindIndexBuffer(BufferHandle buffer, uint64_t offset)
	{
		vkCmdBindIndexBuffer(m_CommandBuffer, m_Device->GetBufferHandle(buffer), offset, VK_INDEX_TYPE_UINT32);
	}

	void VulkanCommandList::Draw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance)
	{
		vkCmdDraw(m_CommandBuffer, vertexCount, instanceCount, firstVertex, firstInstance);
	}

	void VulkanCommandList::DrawIndexed(uint32_t indexCount, uint32_t instanceCount, uint32_t firstIndex, int32_t vertexOffset, uint32_t firstInstance)
	{
		vkCmdDrawIndexed(m_CommandBuffer, indexCount, instanceCount, firstIndex, vertexOffset, firstInstance);
	}

	void VulkanCommandList::Dispatch(uint32_t groupX, uint32_t groupY, uint32_t groupZ)
	{
		vkCmdDispatch(m_CommandBuffer, groupX, groupY, groupZ);
	}

	void VulkanCommandList::DrawIndirect(BufferHandle arguments, uint64_t offset)
	{
		HEARTH_ASSERT(offset % 4 == 0, "an indirect draw's arguments sit at a 4-byte-aligned offset");
		vkCmdDrawIndirect(m_CommandBuffer, m_Device->GetBufferHandle(arguments), offset, 1, 0);
	}

	void VulkanCommandList::DrawIndexedIndirect(BufferHandle arguments, uint64_t offset)
	{
		HEARTH_ASSERT(offset % 4 == 0, "an indirect draw's arguments sit at a 4-byte-aligned offset");
		vkCmdDrawIndexedIndirect(m_CommandBuffer, m_Device->GetBufferHandle(arguments), offset, 1, 0);
	}

	void VulkanCommandList::DispatchIndirect(BufferHandle arguments, uint64_t offset)
	{
		HEARTH_ASSERT(offset % 4 == 0, "an indirect dispatch's arguments sit at a 4-byte-aligned offset");
		vkCmdDispatchIndirect(m_CommandBuffer, m_Device->GetBufferHandle(arguments), offset);
	}

	void VulkanCommandList::CopyBufferToBuffer(BufferHandle src, BufferHandle dst, uint64_t srcOffset, uint64_t dstOffset, uint64_t size)
	{
		VkBufferCopy region{ srcOffset, dstOffset, size };
		vkCmdCopyBuffer(m_CommandBuffer, m_Device->GetBufferHandle(src), m_Device->GetBufferHandle(dst), 1, &region);
	}

	void VulkanCommandList::CopyBufferToTexture(BufferHandle src, TextureHandle dst, uint32_t width, uint32_t height)
	{
		VulkanRhiDevice::CopyTarget target;
		if (m_Device->GetCopyTarget(dst, target) && target.Dimension == TextureDimension::Texture3D)
		{
			HEARTH_LOG_ERROR(::hearth::LogVulkan, "CopyBufferToTexture: a 3D texture is written with SetTextureSubresource - skipped");
			return;
		}
		VkBufferImageCopy region{};
		region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
		region.imageExtent = { width, height, 1 };
		vkCmdCopyBufferToImage(m_CommandBuffer, m_Device->GetBufferHandle(src),
			m_Device->GetTextureImage(dst), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
	}

	void VulkanCommandList::CopyTextureToBuffer(TextureHandle src, BufferHandle dst, uint32_t width, uint32_t height, uint32_t rowPitch, uint32_t depth)
	{
		VulkanRhiDevice::CopyTarget source;
		const bool known = m_Device->GetCopyTarget(src, source);
		const bool volume = known && source.Dimension == TextureDimension::Texture3D;
		if (volume ? depth < 1 || depth > source.Depth : depth != 1)
		{
			HEARTH_LOG_ERROR(::hearth::LogVulkan, "CopyTextureToBuffer: {} slices of a texture {} deep - skipped", depth, known ? source.Depth : 0u);
			return;
		}
		VkBufferImageCopy region{};
		if (rowPitch != 0)
		{
			const FormatBlock block = known ? BlockOf(source.Format) : FormatBlock{};
			HEARTH_ASSERT(block.Bytes != 0 && rowPitch % block.Bytes == 0 && rowPitch >= block.RowBytes(width),
				"CopyTextureToBuffer: a row pitch is a whole number of texels (or blocks), at least the copy's width");
			if (block.Bytes != 0)
				region.bufferRowLength = rowPitch / block.Bytes * block.Width;
		}
		region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
		region.imageExtent = { width, height, depth };
		vkCmdCopyImageToBuffer(m_CommandBuffer, m_Device->GetTextureImage(src),
			VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, m_Device->GetBufferHandle(dst), 1, &region);
	}

	void VulkanCommandList::BeginLabel(const char* name, bool timed)
	{
		m_Device->GetVulkan()->CmdBeginDebugLabel(m_CommandBuffer, FrameSlot(), name, nullptr, timed);
	}

	void VulkanCommandList::EndLabel()
	{
		m_Device->GetVulkan()->CmdEndDebugLabel(m_CommandBuffer, FrameSlot());
	}

	void VulkanCommandList::WriteTimestamp(uint32_t queryIndex)
	{
		// The device's timestamp pools are frame-indexed; the list's own
		// slot is the pool its frame reads back (always writing frame 0's
		// pool would land a non-zero slot's labels in a pool no one reads).
		// Every list carries a slot, so there is no fallback pool.
		vkCmdWriteTimestamp(m_CommandBuffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
			m_Device->GetVulkan()->GetTimestampPool(FrameSlot()), queryIndex);
	}

	void VulkanCommandList::CopyTexture(TextureHandle src, TextureHandle dst, const TextureCopy& copy)
	{
		VulkanRhiDevice::CopyTarget from, to;
		if (!m_Device->GetCopyTarget(src, from) || !m_Device->GetCopyTarget(dst, to))
		{
			HEARTH_LOG_ERROR(::hearth::LogVulkan, "CopyTexture: the source or destination is not a live texture - skipped");
			return;
		}
		if (from.Dimension == TextureDimension::Texture3D || to.Dimension == TextureDimension::Texture3D)
		{
			HEARTH_LOG_ERROR(::hearth::LogVulkan, "CopyTexture: a 3D texture is not copied - skipped");
			return;
		}
		VkImageCopy region{};
		region.srcSubresource = { from.Aspect, from.BaseMip + copy.SrcMip, from.BaseLayer + copy.SrcLayer, copy.LayerCount };
		region.dstSubresource = { to.Aspect, to.BaseMip + copy.DstMip, to.BaseLayer + copy.DstLayer, copy.LayerCount };
		region.srcOffset = { (int32_t)copy.SrcX, (int32_t)copy.SrcY, 0 };
		region.dstOffset = { (int32_t)copy.DstX, (int32_t)copy.DstY, 0 };
		region.extent = { copy.Width ? copy.Width : std::max(from.Width >> copy.SrcMip, 1u), copy.Height ? copy.Height : std::max(from.Height >> copy.SrcMip, 1u), 1 };
		vkCmdCopyImage(m_CommandBuffer, from.Image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, to.Image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
	}

	VkCommandBuffer VulkanCommandList::GetCommandBuffer() const { return m_CommandBuffer; }

	// ---- VulkanRhiDevice ------------------------------------------------------

	VulkanRhiDevice::VulkanRhiDevice() = default;

	VulkanRhiDevice::~VulkanRhiDevice()
	{
		// The program idles + destroys the device (ShutdownDevice) before
		// this object dies; the handle tables are cleared defensively here.
		m_Swapchains.Clear();
		m_CommandLists.Clear();
		m_Pipelines.Clear();
		m_Shaders.Clear();
		m_Samplers.Clear();
		m_Textures.Clear();
		m_Buffers.Clear();
	}

	void VulkanRhiDevice::EnsureDevice(hearth::platform::Window* windowForExtensionQuery)
	{
		if (m_Initialized)
			return;
		// The Offscreen mode passes no window - the device is created
		// without the surface extensions; the windowed path's assert is
		// dropped so the null window flows through (the instance-extension
		// query skips on null).
		m_Vulkan.Init(windowForExtensionQuery);
		m_Initialized = true;
		m_GraphicsQueue.Index = 0;
		m_GraphicsQueue.Generation = 0;
		CreateGlobalBindlessSet();
		CreateFixedSamplers();
		CreateNullTexture();
		CreateNullBuffer();
		CreateNullStorageImage();
		CreatePipelineCache();
	}

	// The driver pipeline cache (VkPipelineCache), persisted to the
	// program's file when it names one. A
	// cache is disposable, so no file state may stop a launch - a rejected
	// file is a cold start, and a blob the driver refuses (NVIDIA:
	// VK_ERROR_UNKNOWN on a damaged body) too.
	void VulkanRhiDevice::CreatePipelineCache()
	{
		VkPipelineCacheCreateInfo info{};
		info.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
		std::vector<uint8_t> cached;
		if (!m_PipelineCachePath.empty())
		{
			std::ifstream file(m_PipelineCachePath, std::ios::binary);
			if (file.is_open())
			{
				cached.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
				const uint8_t* payload = nullptr;
				size_t payloadSize = 0;
				const PipelineCacheFileStatus status = ParsePipelineCacheFile(cached,
					QueryPipelineCacheIdentity(m_Vulkan.GetPhysicalDevice()), payload, payloadSize);
				if (status == PipelineCacheFileStatus::Ok)
				{
					info.initialDataSize = payloadSize;
					info.pInitialData = payload;
				}
				else
					HEARTH_LOG_WARN(::hearth::LogVulkan, "Pipeline cache: ignoring {0} ({1}), cold start.",
						m_PipelineCachePath, PipelineCacheFileStatusName(status));
			}
		}
		VkResult result = vkCreatePipelineCache(m_Vulkan.GetDevice(), &info, nullptr, &m_VkPipelineCache);
		if (result != VK_SUCCESS && info.initialDataSize != 0)
		{
			HEARTH_LOG_WARN(::hearth::LogVulkan, "Pipeline cache: the driver refused {0} (VkResult {1}), cold start.",
				m_PipelineCachePath, (int)result);
			info.initialDataSize = 0;
			info.pInitialData = nullptr;
			result = vkCreatePipelineCache(m_Vulkan.GetDevice(), &info, nullptr, &m_VkPipelineCache);
		}
		VK_CHECK(result);
	}

	void VulkanRhiDevice::SavePipelineCache()
	{
		if (m_VkPipelineCache == VK_NULL_HANDLE)
			return;
		if (m_PipelineCachePath.empty())
		{
			vkDestroyPipelineCache(m_Vulkan.GetDevice(), m_VkPipelineCache, nullptr);
			m_VkPipelineCache = VK_NULL_HANDLE;
			return;
		}
		size_t size = 0;
		VK_CHECK(vkGetPipelineCacheData(m_Vulkan.GetDevice(), m_VkPipelineCache, &size, nullptr));
		std::vector<uint8_t> blob(size);
		if (size > 0)
			VK_CHECK(vkGetPipelineCacheData(m_Vulkan.GetDevice(), m_VkPipelineCache, &size, blob.data()));
		vkDestroyPipelineCache(m_Vulkan.GetDevice(), m_VkPipelineCache, nullptr);
		m_VkPipelineCache = VK_NULL_HANDLE;
		if (!WritePipelineCacheFileAtomic(m_PipelineCachePath,
			BuildPipelineCacheFile(blob.data(), size, QueryPipelineCacheIdentity(m_Vulkan.GetPhysicalDevice()))))
			HEARTH_LOG_WARN(::hearth::LogVulkan, "Pipeline cache: could not write {0}, the next launch is a cold start.", m_PipelineCachePath);
	}

	// The two fixed samplers a single-level texture picks from, for
	// single-level filtering (what a UI renderer expects: nearest for a
	// font atlas, linear for images); both CLAMP and clamp maxLod to 0 so
	// a (conceptually) single-level image can never pick a downsampled
	// level.
	void VulkanRhiDevice::CreateFixedSamplers()
	{
		{
			VkSamplerCreateInfo info{};
			info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
			info.magFilter = VK_FILTER_LINEAR;
			info.minFilter = VK_FILTER_LINEAR;
			info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
			info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
			info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
			info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
			info.minLod = 0.0f;
			info.maxLod = 0.0f;
			m_FixedSamplerLinear = AcquireSampler(info, "Fixed Sampler (linear, clamp)");
		}
		{
			VkSamplerCreateInfo info{};
			info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
			info.magFilter = VK_FILTER_NEAREST;
			info.minFilter = VK_FILTER_NEAREST;
			info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
			info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
			info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
			info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
			info.minLod = 0.0f;
			info.maxLod = 0.0f;
			m_FixedSamplerNearest = AcquireSampler(info, "Fixed Sampler (nearest, clamp)");
		}
	}

	// The 1x1 white texture every tombstone write points a freed slot
	// at. Always a REAL descriptor (no null-handle write): a slot whose
	// view was destroyed can never be named again, and any code that
	// samples a freed index gets a harmless white texel instead of
	// undefined garbage.
	void VulkanRhiDevice::CreateNullTexture()
	{
		VkImageCreateInfo imageInfo{};
		imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
		imageInfo.imageType = VK_IMAGE_TYPE_2D;
		imageInfo.format = VK_FORMAT_R8G8B8A8_UNORM;
		imageInfo.extent = { 1, 1, 1 };
		imageInfo.mipLevels = 1;
		imageInfo.arrayLayers = 1;
		imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
		imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
		imageInfo.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
		imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
		imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

		VmaAllocationCreateInfo allocInfo{};
		allocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

		VulkanCheckResult(vmaCreateImage(m_Vulkan.GetAllocator(), &imageInfo, &allocInfo,
			&m_NullTextureImage, &m_NullTextureAllocation, nullptr), "vmaCreateImage", __FILE__, __LINE__);
		m_Vulkan.SetObjectName(VK_OBJECT_TYPE_IMAGE, (uint64_t)m_NullTextureImage, "Bindless Null Texture");

		VkImageViewCreateInfo viewInfo{};
		viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
		viewInfo.image = m_NullTextureImage;
		viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
		viewInfo.format = VK_FORMAT_R8G8B8A8_UNORM;
		viewInfo.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
		VulkanCheckResult(vkCreateImageView(m_Vulkan.GetDevice(), &viewInfo, nullptr, &m_NullTextureView),
			"vkCreateImageView", __FILE__, __LINE__);
		m_Vulkan.SetObjectName(VK_OBJECT_TYPE_IMAGE_VIEW, (uint64_t)m_NullTextureView, "Bindless Null Texture View");

		VkSamplerCreateInfo samplerInfo{};
		samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
		samplerInfo.magFilter = VK_FILTER_NEAREST;
		samplerInfo.minFilter = VK_FILTER_NEAREST;
		samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
		samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
		samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
		samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
		samplerInfo.minLod = 0.0f;
		samplerInfo.maxLod = 0.0f;
		m_NullTextureSampler = AcquireSampler(samplerInfo, "Bindless Null Texture Sampler");

		// Fill the texel white on the transient pool (device init has no
		// frame machinery to defer through - the waitIdle here is fine).
		{
			VkCommandBuffer cmd = m_Vulkan.BeginSingleTimeCommands();

			VkImageMemoryBarrier2 toDst{};
			toDst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
			toDst.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
			toDst.srcAccessMask = VK_ACCESS_2_NONE;
			toDst.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
			toDst.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
			toDst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
			toDst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
			toDst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			toDst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			toDst.image = m_NullTextureImage;
			toDst.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
			VkDependencyInfo toDstDep{};
			toDstDep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
			toDstDep.imageMemoryBarrierCount = 1;
			toDstDep.pImageMemoryBarriers = &toDst;
			vkCmdPipelineBarrier2(cmd, &toDstDep);

			const VkClearColorValue white{ { 1.0f, 1.0f, 1.0f, 1.0f } };
			const VkImageSubresourceRange range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
			vkCmdClearColorImage(cmd, m_NullTextureImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &white, 1, &range);

			VkImageMemoryBarrier2 toRead{};
			toRead.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
			toRead.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
			toRead.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
			toRead.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
			toRead.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
			toRead.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
			toRead.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
			toRead.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			toRead.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			toRead.image = m_NullTextureImage;
			toRead.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
			VkDependencyInfo toReadDep{};
			toReadDep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
			toReadDep.imageMemoryBarrierCount = 1;
			toReadDep.pImageMemoryBarriers = &toRead;
			vkCmdPipelineBarrier2(cmd, &toReadDep);

			m_Vulkan.EndSingleTimeCommands(cmd);
		}

		// The slot 0 is the reserved "none" sentinel - the shaders'
		// 0-as-none gates (the sky/LUT indices) sample the null texture.
		// The allocator starts at 1 so no real texture can ever land on
		// the sentinel.
		WriteTextureDescriptor(0, m_NullTextureView, m_NullTextureSampler, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		m_NextBindlessIndex = 1;
	}

	void VulkanRhiDevice::DestroyNullTexture()
	{
		// After DestroyGlobalBindlessSet: no set references the view. Its
		// sampler is the cache's.
		if (m_NullTextureView != VK_NULL_HANDLE)
			vkDestroyImageView(m_Vulkan.GetDevice(), m_NullTextureView, nullptr);
		if (m_NullTextureImage != VK_NULL_HANDLE)
			vmaDestroyImage(m_Vulkan.GetAllocator(), m_NullTextureImage, m_NullTextureAllocation);
		m_NullTextureSampler = VK_NULL_HANDLE;
		m_NullTextureView = VK_NULL_HANDLE;
		m_NullTextureImage = VK_NULL_HANDLE;
		m_NullTextureAllocation = VK_NULL_HANDLE;
	}

	void VulkanRhiDevice::CreateNullBuffer()
	{
		// The buffer-side tombstone target (16 bytes; storage-buffer
		// descriptors need a real, live buffer).
		VkBufferCreateInfo bufferInfo{};
		bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
		bufferInfo.size = 16;
		bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
		bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

		VmaAllocationCreateInfo allocInfo{};
		allocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

		VulkanCheckResult(vmaCreateBuffer(m_Vulkan.GetAllocator(), &bufferInfo, &allocInfo,
			&m_NullBuffer, &m_NullBufferAllocation, nullptr), "vmaCreateBuffer", __FILE__, __LINE__);
		m_Vulkan.SetObjectName(VK_OBJECT_TYPE_BUFFER, (uint64_t)m_NullBuffer, "Bindless Null Buffer");
	}

	void VulkanRhiDevice::DestroyNullBuffer()
	{
		if (m_NullBuffer != VK_NULL_HANDLE)
			vmaDestroyBuffer(m_Vulkan.GetAllocator(), m_NullBuffer, m_NullBufferAllocation);
		m_NullBuffer = VK_NULL_HANDLE;
		m_NullBufferAllocation = VK_NULL_HANDLE;
	}

	void VulkanRhiDevice::CreateNullStorageImage()
	{
		// The storage-image tombstone target: a 1x1x1 volume in a format
		// every device stores to, left in GENERAL (the layout a storage
		// descriptor names). Nothing ever writes it: a freed slot is never
		// named by a dispatch.
		VkImageCreateInfo imageInfo{};
		imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
		imageInfo.imageType = VK_IMAGE_TYPE_3D;
		imageInfo.format = VK_FORMAT_R16G16B16A16_SFLOAT;
		imageInfo.extent = { 1, 1, 1 };
		imageInfo.mipLevels = 1;
		imageInfo.arrayLayers = 1;
		imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
		imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
		imageInfo.usage = VK_IMAGE_USAGE_STORAGE_BIT;
		imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
		imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
		VmaAllocationCreateInfo allocInfo{};
		allocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
		VulkanCheckResult(vmaCreateImage(m_Vulkan.GetAllocator(), &imageInfo, &allocInfo, &m_NullStorageImage, &m_NullStorageAllocation, nullptr),
			"vmaCreateImage", __FILE__, __LINE__);
		m_Vulkan.SetObjectName(VK_OBJECT_TYPE_IMAGE, (uint64_t)m_NullStorageImage, "Bindless Null Storage Image");

		VkImageViewCreateInfo viewInfo{};
		viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
		viewInfo.image = m_NullStorageImage;
		viewInfo.viewType = VK_IMAGE_VIEW_TYPE_3D;
		viewInfo.format = VK_FORMAT_R16G16B16A16_SFLOAT;
		viewInfo.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
		VulkanCheckResult(vkCreateImageView(m_Vulkan.GetDevice(), &viewInfo, nullptr, &m_NullStorageView), "vkCreateImageView", __FILE__, __LINE__);
		m_Vulkan.SetObjectName(VK_OBJECT_TYPE_IMAGE_VIEW, (uint64_t)m_NullStorageView, "Bindless Null Storage Image View");

		VkCommandBuffer cmd = m_Vulkan.BeginSingleTimeCommands();
		VkImageMemoryBarrier2 toGeneral{};
		toGeneral.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
		toGeneral.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
		toGeneral.srcAccessMask = VK_ACCESS_2_NONE;
		toGeneral.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
		toGeneral.dstAccessMask = VK_ACCESS_2_NONE;
		toGeneral.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
		toGeneral.newLayout = VK_IMAGE_LAYOUT_GENERAL;
		toGeneral.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		toGeneral.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		toGeneral.image = m_NullStorageImage;
		toGeneral.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
		VkDependencyInfo dependency{};
		dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
		dependency.imageMemoryBarrierCount = 1;
		dependency.pImageMemoryBarriers = &toGeneral;
		vkCmdPipelineBarrier2(cmd, &dependency);
		m_Vulkan.EndSingleTimeCommands(cmd);
	}

	void VulkanRhiDevice::DestroyNullStorageImage()
	{
		// After DestroyGlobalBindlessSet: no set references the view.
		if (m_NullStorageView != VK_NULL_HANDLE)
			vkDestroyImageView(m_Vulkan.GetDevice(), m_NullStorageView, nullptr);
		if (m_NullStorageImage != VK_NULL_HANDLE)
			vmaDestroyImage(m_Vulkan.GetAllocator(), m_NullStorageImage, m_NullStorageAllocation);
		m_NullStorageView = VK_NULL_HANDLE;
		m_NullStorageImage = VK_NULL_HANDLE;
		m_NullStorageAllocation = VK_NULL_HANDLE;
	}

	void VulkanRhiDevice::ShutdownDevice()
	{
		if (!m_Initialized)
			return;

		// The cache entries are referenced by the table slots - the sweep
		// below owns their destruction, so the cache map itself just
		// clears (the refcounts die with it).
		m_PipelineCache.clear();

		// With no submits left the timeline never advances again: idle the
		// device, drain everything queued so far, queue every still-live
		// non-texture resource (the wrappers have no freeing destructors -
		// only VulkanImage2D/VulkanSwapchain release themselves through
		// Clear), clear the handle tables, drain again, then hand the (now
		// clean) device over to VulkanDevice::Shutdown.
		vkDeviceWaitIdle(m_Vulkan.GetDevice());
		FinishPendingReads(true);
		DrainRetireQueueUnconditional();
		for (const auto& slot : m_Pipelines.Slots)
		{
			if (slot.Alive && slot.Object)
				QueuePipelineForDestruction(slot.Object->GetHandle(), slot.Object->GetLayout());
		}
		for (const auto& slot : m_Shaders.Slots)
		{
			if (slot.Alive && slot.Object)
				QueueShaderForDestruction(slot.Object->GetHandle());
		}
		// A Retiring buffer's entry was freed (and its slot released) by the
		// drain above; the check keeps a straggler from being queued twice.
		for (const auto& slot : m_Buffers.Slots)
		{
			if (slot.Alive && slot.Object && !slot.Retiring)
				QueueBufferForDestruction(slot.Object->GetHandle(), slot.Object->GetAllocation());
		}
		// Live acceleration structures retire like the buffers (their slots
		// clear with the table).
		for (uint32_t i = 0; i < (uint32_t)m_AccelerationStructures.Slots.size(); ++i)
		{
			const auto& slot = m_AccelerationStructures.Slots[i];
			if (!slot.Alive || !slot.Object || slot.Retiring)
				continue;
			RetireEntry entry;
			entry.Kind_ = RetireEntry::Kind::AccelerationStructure;
			entry.AccelerationStructure = slot.Object->Handle;
			entry.Buffer = slot.Object->Buffer;
			entry.Allocation = slot.Object->Allocation;
			entry.ScratchBuffer = slot.Object->Scratch;
			entry.ScratchAllocation = slot.Object->ScratchAllocation;
			QueueRetire(std::move(entry));
		}
		for (const auto& slot : m_Textures.Slots)
		{
			if (slot.Alive && slot.Object && slot.Object->IsWrapped() && slot.Object->Wrapped->GetView() != VK_NULL_HANDLE)
				QueueTextureForDestruction(VK_NULL_HANDLE, VK_NULL_HANDLE, slot.Object->Wrapped->GetView(), slot.Object->Wrapped->GetBindlessIndex());
			// A view still alive at shutdown retires with its image (its
			// count is released so the image's own retire goes ahead).
			if (slot.Alive && slot.Object && slot.Object->View)
			{
				QueueTextureForDestruction(VK_NULL_HANDLE, VK_NULL_HANDLE, slot.Object->View->View, slot.Object->View->BindlessIndex);
				--slot.Object->View->Parent->ViewCount();
			}
		}
		m_Swapchains.Clear();
		m_CommandLists.Clear();
		m_Pipelines.Clear();
		m_Shaders.Clear();
		m_Samplers.Clear();
		m_Textures.Clear();
		m_Buffers.Clear();
		m_AccelerationStructures.Clear();
		DrainRetireQueueUnconditional();
		DestroyGlobalBindlessSet();
		DestroyNullBuffer();
		DestroyNullStorageImage();
		DestroyNullTexture();
		// Every sampler is the cache's (never in a retire entry).
		DestroySamplerCache();
		m_FixedSamplerLinear = VK_NULL_HANDLE;
		m_FixedSamplerNearest = VK_NULL_HANDLE;
		// Persist the driver pipeline cache before the device dies (the
		// blob comes from the driver itself).
		SavePipelineCache();
		m_Vulkan.Shutdown();
		m_Initialized = false;
	}

	// ---- The global bindless set + the retire queue ----------------------------

	void VulkanRhiDevice::CreateGlobalBindlessSet()
	{
		VkPhysicalDeviceDescriptorIndexingProperties indexingProperties{};
		indexingProperties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES;
		VkPhysicalDeviceProperties2 properties2{};
		properties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
		properties2.pNext = &indexingProperties;
		vkGetPhysicalDeviceProperties2(m_Vulkan.GetPhysicalDevice(), &properties2);

		// The combined entries count as sampled images and as samplers.
		HEARTH_ASSERT(indexingProperties.maxDescriptorSetUpdateAfterBindSampledImages >= kBindlessTextures,
			"the device's update-after-bind sampled-image capacity is below the bindless texture array");
		HEARTH_ASSERT(indexingProperties.maxPerStageDescriptorUpdateAfterBindSampledImages >= kBindlessTextures,
			"the device's per-stage update-after-bind sampled-image capacity is below the bindless texture array");
		HEARTH_ASSERT(indexingProperties.maxDescriptorSetUpdateAfterBindSamplers >= kBindlessTextures,
			"the device's update-after-bind sampler capacity is below the bindless texture array");
		HEARTH_ASSERT(indexingProperties.maxPerStageDescriptorUpdateAfterBindSamplers >= kBindlessTextures,
			"the device's per-stage update-after-bind sampler capacity is below the bindless texture array");
		HEARTH_ASSERT(indexingProperties.maxDescriptorSetUpdateAfterBindStorageBuffers >= kBindlessBuffers,
			"the device's update-after-bind storage-buffer capacity is below the bindless buffer array");
		HEARTH_ASSERT(indexingProperties.maxPerStageDescriptorUpdateAfterBindStorageBuffers >= kBindlessBuffers,
			"the device's per-stage update-after-bind storage-buffer capacity is below the bindless buffer array");
		HEARTH_ASSERT(indexingProperties.maxDescriptorSetUpdateAfterBindStorageImages >= kBindlessStorageImages,
			"the device's update-after-bind storage-image capacity is below the bindless storage-image array");
		HEARTH_ASSERT(indexingProperties.maxPerStageDescriptorUpdateAfterBindStorageImages >= kBindlessStorageImages,
			"the device's per-stage update-after-bind storage-image capacity is below the bindless storage-image array");

		// PARTIALLY_BOUND | UPDATE_AFTER_BIND; deliberately no
		// VARIABLE_DESCRIPTOR_COUNT (one binding per set, and the full
		// capacity is allocated anyway - runtimeDescriptorArray sizes the
		// shader's [] from descriptorCount). Every graphics stage and
		// compute (one set for every pipeline). UPDATE_UNUSED_WHILE_PENDING is the
		// safety net for the tombstone rewrites (a freed slot is re-pointed
		// at the null texture while the set may still be pending).
		constexpr VkDescriptorBindingFlags kFlags =
			VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;
		VkDescriptorBindingFlags flags[] = { kFlags, kFlags, kFlags, kFlags };

		// The top levels' binding exists only where ray queries do (the
		// binding numbers stay put without it).
		const struct { uint32_t Binding; VkDescriptorType Type; uint32_t Count; } kBindings[] = {
			{ kBindingCombined, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kBindlessTextures },
			{ kBindingBuffers, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kBindlessBuffers },
			{ kBindingAccelerationStructures, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, kBindlessAccelerationStructures },
			{ kBindingStorageImages, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kBindlessStorageImages },
		};
		VkDescriptorSetLayoutBinding bindings[std::size(kBindings)] = {};
		VkDescriptorPoolSize poolSizes[std::size(kBindings)] = {};
		uint32_t bindingCount = 0;
		for (const auto& binding : kBindings)
		{
			if (binding.Binding == kBindingAccelerationStructures && !SupportsRayQuery())
				continue;
			bindings[bindingCount].binding = binding.Binding;
			bindings[bindingCount].descriptorType = binding.Type;
			bindings[bindingCount].descriptorCount = binding.Count;
			bindings[bindingCount].stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT;
			poolSizes[bindingCount] = { binding.Type, binding.Count * VulkanDevice::TotalFrameSlots };
			++bindingCount;
		}
		VkDescriptorSetLayoutBindingFlagsCreateInfo flagsInfo{};
		flagsInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
		flagsInfo.bindingCount = bindingCount;
		flagsInfo.pBindingFlags = flags;

		VkDescriptorSetLayoutCreateInfo layoutInfo{};
		layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
		layoutInfo.pNext = &flagsInfo;
		// The layout too must carry the update-after-bind flag for the
		// UPDATE_AFTER_BIND binding flags to be legal
		// (VUID-VkDescriptorSetLayoutCreateInfo-flags-03000).
		layoutInfo.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
		layoutInfo.bindingCount = bindingCount;
		layoutInfo.pBindings = bindings;

		VulkanCheckResult(vkCreateDescriptorSetLayout(m_Vulkan.GetDevice(), &layoutInfo, nullptr, &m_GlobalSetLayout),
			"vkCreateDescriptorSetLayout", __FILE__, __LINE__);
		m_Vulkan.SetObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT, (uint64_t)m_GlobalSetLayout, "Global Bindless Set Layout");

		VkDescriptorPoolCreateInfo poolInfo{};
		poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
		poolInfo.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
		// One set per frame slot (TotalFrameSlots identical sets; a
		// slot's set is only written when that slot begins recording).
		poolInfo.maxSets = VulkanDevice::TotalFrameSlots;
		poolInfo.poolSizeCount = bindingCount;
		poolInfo.pPoolSizes = poolSizes;

		VulkanCheckResult(vkCreateDescriptorPool(m_Vulkan.GetDevice(), &poolInfo, nullptr, &m_GlobalSetPool),
			"vkCreateDescriptorPool", __FILE__, __LINE__);
		m_Vulkan.SetObjectName(VK_OBJECT_TYPE_DESCRIPTOR_POOL, (uint64_t)m_GlobalSetPool, "Global Bindless Set Pool");

		VkDescriptorSetAllocateInfo allocInfo{};
		allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
		allocInfo.descriptorPool = m_GlobalSetPool;
		allocInfo.descriptorSetCount = VulkanDevice::TotalFrameSlots;
		VkDescriptorSetLayout layouts[VulkanDevice::TotalFrameSlots];
		for (VkDescriptorSetLayout& layout : layouts)
			layout = m_GlobalSetLayout;
		allocInfo.pSetLayouts = layouts;

		VulkanCheckResult(vkAllocateDescriptorSets(m_Vulkan.GetDevice(), &allocInfo, m_GlobalSets),
			"vkAllocateDescriptorSets", __FILE__, __LINE__);
		m_Vulkan.SetObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET, (uint64_t)m_GlobalSets[0], "Global Bindless Set");
	}

	void VulkanRhiDevice::DestroyGlobalBindlessSet()
	{
		// The sets are freed with the pool (no FREE_DESCRIPTOR_SET flag).
		if (m_GlobalSetPool != VK_NULL_HANDLE)
			vkDestroyDescriptorPool(m_Vulkan.GetDevice(), m_GlobalSetPool, nullptr);
		if (m_GlobalSetLayout != VK_NULL_HANDLE)
			vkDestroyDescriptorSetLayout(m_Vulkan.GetDevice(), m_GlobalSetLayout, nullptr);
		m_GlobalSetPool = VK_NULL_HANDLE;
		m_GlobalSetLayout = VK_NULL_HANDLE;
		for (VkDescriptorSet& set : m_GlobalSets)
			set = VK_NULL_HANDLE;
		m_DescriptorWriteLog.clear();
		m_CurrentTextureDescriptors.clear();
		m_CurrentBufferDescriptors.clear();
		m_CurrentStorageImageDescriptors.clear();
		m_SamplerPairIndex.clear();
		m_SamplerPairsOf.clear();
		m_PendingIndexReuse.clear();
		m_PendingStorageImageIndexReuse.clear();
	}

	uint32_t VulkanRhiDevice::AllocateBindlessTextureIndex()
	{
		std::lock_guard lock(m_DescriptorLogMutex);
		return AllocateBindlessTextureIndexLocked();
	}

	uint32_t VulkanRhiDevice::AllocateBindlessTextureIndexLocked()
	{
		uint32_t index;
		if (!m_FreeBindlessIndices.empty())
		{
			index = m_FreeBindlessIndices.back();
			m_FreeBindlessIndices.pop_back();

			// A recycled index's old texture entries (its tombstone, and
			// anything else) are superseded by the new owner's write - the
			// buffer binding's entries at the same number stay.
			DropSupersededEntries(m_DescriptorWriteLog, index, 0);
		}
		else
		{
			HEARTH_ASSERT(m_NextBindlessIndex < kBindlessTextures, "bindless texture array exhausted");
			index = m_NextBindlessIndex++;
		}
		return index;
	}

	void VulkanRhiDevice::WriteTextureDescriptor(uint32_t index, VkImageView imageView, VkSampler sampler, VkImageLayout layout)
	{
		// Appends to the versioned write log; the write lands on a
		// slot's set when that slot begins recording (ApplyDescriptorLog)
		// - which, by the timeline, is after the slot's previous submission
		// has retired, so a rewrite of a live index is always legal.
		DescriptorWriteLogEntry entry;
		entry.Kind_ = DescriptorWriteLogEntry::Kind::Texture;
		entry.Index = index;
		entry.ImageView = imageView;
		entry.Sampler = sampler;
		entry.ImageLayout = layout;
		bool compares = false;
		const uint32_t samplerIndex = GetSamplerIndex(sampler, &compares);
		HEARTH_ASSERT(samplerIndex != ~0u, "a texture descriptor's sampler comes from AcquireSampler");

		HEARTH_ASSERT(index < kBindlessTextures, "a texture descriptor's index lies inside the bindless array");
		m_TextureDefaultSampler[index].store(samplerIndex | (compares ? kDefaultSamplerCompares : 0u), std::memory_order_relaxed);

		std::lock_guard lock(m_DescriptorLogMutex);
		entry.Seq = m_NextDescriptorSeq++;
		m_DescriptorWriteLog.push_back(entry);
		RecordCurrentDescriptor(entry);
		// The texture's pairs follow it (its view and the state it is
		// sampled in), each with its own sampler.
		const auto pairs = m_SamplerPairsOf.find(index);
		if (pairs == m_SamplerPairsOf.end())
			return;
		for (const SamplerPair& pair : pairs->second)
		{
			DescriptorWriteLogEntry rewrite = entry;
			rewrite.Index = pair.Index;
			rewrite.Sampler = pair.Sampler;
			rewrite.Seq = m_NextDescriptorSeq++;
			m_DescriptorWriteLog.push_back(rewrite);
			RecordCurrentDescriptor(rewrite);
		}
	}

	uint32_t VulkanRhiDevice::SamplerPairIndex(uint32_t textureIndex, uint32_t samplerSlot, VkSampler sampler)
	{
		std::lock_guard lock(m_DescriptorLogMutex);
		const uint64_t key = ((uint64_t)textureIndex << 32) | samplerSlot;
		const auto found = m_SamplerPairIndex.find(key);
		if (found != m_SamplerPairIndex.end())
			return found->second;
		HEARTH_ASSERT(textureIndex < m_CurrentTextureDescriptors.size()
			&& m_CurrentTextureDescriptors[textureIndex].Kind_ == DescriptorWriteLogEntry::Kind::Texture,
			"a sampler pair for a texture with no live entry");
		DescriptorWriteLogEntry entry = m_CurrentTextureDescriptors[textureIndex];
		entry.Index = AllocateBindlessTextureIndexLocked();
		entry.Sampler = sampler;
		entry.Seq = m_NextDescriptorSeq++;
		// A fresh index: no submitted work names it, so every slot's set
		// takes it now (UPDATE_UNUSED_WHILE_PENDING), and a slot seeded
		// later reads it from the current table. It is not logged - a
		// logged write would be replayed into sets whose pending work may
		// by then name it.
		RecordCurrentDescriptor(entry);
		VkDescriptorImageInfo imageInfo{};
		imageInfo.imageLayout = entry.ImageLayout;
		imageInfo.imageView = entry.ImageView;
		imageInfo.sampler = entry.Sampler;
		VkWriteDescriptorSet writes[VulkanDevice::TotalFrameSlots]{};
		for (uint32_t slot = 0; slot < VulkanDevice::TotalFrameSlots; ++slot)
		{
			writes[slot].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			writes[slot].dstSet = m_GlobalSets[slot];
			writes[slot].dstBinding = kBindingCombined;
			writes[slot].dstArrayElement = entry.Index;
			writes[slot].descriptorCount = 1;
			writes[slot].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
			writes[slot].pImageInfo = &imageInfo;
		}
		vkUpdateDescriptorSets(m_Vulkan.GetDevice(), VulkanDevice::TotalFrameSlots, writes, 0, nullptr);
		m_SamplerPairIndex.emplace(key, entry.Index);
		m_SamplerPairsOf[textureIndex].push_back({ entry.Index, samplerSlot, sampler });
		return entry.Index;
	}

	VkSampler VulkanRhiDevice::AcquireSampler(const VkSamplerCreateInfo& info, const char* debugName)
	{
		HEARTH_ASSERT(info.pNext == nullptr, "a cached sampler's create info has no chain");
		const auto same = [](const VkSamplerCreateInfo& a, const VkSamplerCreateInfo& b) {
			return a.flags == b.flags && a.magFilter == b.magFilter && a.minFilter == b.minFilter && a.mipmapMode == b.mipmapMode
				&& a.addressModeU == b.addressModeU && a.addressModeV == b.addressModeV && a.addressModeW == b.addressModeW
				&& a.mipLodBias == b.mipLodBias && a.anisotropyEnable == b.anisotropyEnable && a.maxAnisotropy == b.maxAnisotropy
				&& a.compareEnable == b.compareEnable && a.compareOp == b.compareOp && a.minLod == b.minLod && a.maxLod == b.maxLod
				&& a.borderColor == b.borderColor && a.unnormalizedCoordinates == b.unnormalizedCoordinates;
		};
		std::lock_guard lock(m_SamplerMutex);
		for (const CachedSampler& cached : m_SamplerCache)
			if (same(cached.Info, info))
				return cached.Sampler;
		HEARTH_ASSERT(m_SamplerCache.size() < kBindlessSamplers, "the sampler cache is full (kBindlessSamplers distinct samplers)");
		CachedSampler cached;
		cached.Info = info;
		cached.Info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
		VulkanCheckResult(vkCreateSampler(m_Vulkan.GetDevice(), &cached.Info, nullptr, &cached.Sampler), "vkCreateSampler", __FILE__, __LINE__);
		if (debugName && *debugName)
			m_Vulkan.SetObjectName(VK_OBJECT_TYPE_SAMPLER, (uint64_t)cached.Sampler, debugName);
		m_SamplerCache.push_back(cached);
		return cached.Sampler;
	}

	uint32_t VulkanRhiDevice::GetSamplerIndex(VkSampler sampler, bool* comparison) const
	{
		std::lock_guard lock(m_SamplerMutex);
		for (size_t i = 0; i < m_SamplerCache.size(); ++i)
			if (m_SamplerCache[i].Sampler == sampler)
			{
				if (comparison)
					*comparison = m_SamplerCache[i].Info.compareEnable == VK_TRUE;
				return (uint32_t)i;
			}
		return ~0u;
	}

	void VulkanRhiDevice::DestroySamplerCache()
	{
		std::lock_guard lock(m_SamplerMutex);
		for (const CachedSampler& cached : m_SamplerCache)
			vkDestroySampler(m_Vulkan.GetDevice(), cached.Sampler, nullptr);
		m_SamplerCache.clear();
	}

	uint32_t VulkanRhiDevice::AllocateBindlessBufferIndex()
	{
		std::lock_guard lock(m_DescriptorLogMutex);

		uint32_t index;
		if (!m_FreeBindlessBufferIndices.empty())
		{
			index = m_FreeBindlessBufferIndices.back();
			m_FreeBindlessBufferIndices.pop_back();

			// A recycled index's old buffer entries are superseded by the
			// new owner's write (the texture binding's stay).
			DropSupersededEntries(m_DescriptorWriteLog, index, 1);
		}
		else
		{
			HEARTH_ASSERT(m_NextBindlessBufferIndex < kBindlessBuffers, "bindless buffer array exhausted");
			index = m_NextBindlessBufferIndex++;
		}
		return index;
	}

	void VulkanRhiDevice::WriteBufferDescriptor(uint32_t index, VkBuffer buffer)
	{
		DescriptorWriteLogEntry entry;
		entry.Kind_ = DescriptorWriteLogEntry::Kind::Buffer;
		entry.Binding = 1;
		entry.Index = index;
		entry.Buffer = buffer;

		std::lock_guard lock(m_DescriptorLogMutex);
		entry.Seq = m_NextDescriptorSeq++;
		m_DescriptorWriteLog.push_back(entry);
		RecordCurrentDescriptor(entry);
	}

	uint32_t VulkanRhiDevice::AllocateBindlessStorageImageIndex()
	{
		std::lock_guard lock(m_DescriptorLogMutex);

		uint32_t index;
		if (!m_FreeBindlessStorageImageIndices.empty())
		{
			index = m_FreeBindlessStorageImageIndices.back();
			m_FreeBindlessStorageImageIndices.pop_back();
			DropSupersededEntries(m_DescriptorWriteLog, index, kBindingStorageImages);
		}
		else
		{
			HEARTH_ASSERT(m_NextBindlessStorageImageIndex < kBindlessStorageImages, "bindless storage-image array exhausted");
			index = m_NextBindlessStorageImageIndex++;
		}
		return index;
	}

	void VulkanRhiDevice::WriteStorageImageDescriptor(uint32_t index, VkImageView imageView)
	{
		HEARTH_ASSERT(index < kBindlessStorageImages, "a storage-image descriptor's index lies inside the bindless array");
		DescriptorWriteLogEntry entry;
		entry.Kind_ = DescriptorWriteLogEntry::Kind::StorageImage;
		entry.Binding = kBindingStorageImages;
		entry.Index = index;
		entry.ImageView = imageView;
		entry.ImageLayout = VK_IMAGE_LAYOUT_GENERAL;

		std::lock_guard lock(m_DescriptorLogMutex);
		entry.Seq = m_NextDescriptorSeq++;
		m_DescriptorWriteLog.push_back(entry);
		RecordCurrentDescriptor(entry);
	}

	std::vector<VulkanRhiDevice::DescriptorWriteLogEntry>& VulkanRhiDevice::CurrentDescriptors(uint32_t binding)
	{
		if (binding == kBindingBuffers)
			return m_CurrentBufferDescriptors;
		if (binding == kBindingStorageImages)
			return m_CurrentStorageImageDescriptors;
		return m_CurrentTextureDescriptors;
	}

	void VulkanRhiDevice::RecordCurrentDescriptor(const DescriptorWriteLogEntry& entry)
	{
		std::vector<DescriptorWriteLogEntry>& table = CurrentDescriptors(entry.Binding);
		if (entry.Index >= table.size())
			table.resize((size_t)entry.Index + 1);
		table[entry.Index] = entry;
	}

	void VulkanRhiDevice::ApplyDescriptorLog(uint32_t slot)
	{
		HEARTH_ASSERT(slot < VulkanDevice::TotalFrameSlots, "descriptor apply with an out-of-range frame slot");

		std::lock_guard lock(m_DescriptorLogMutex);

		const uint64_t lastApplied = m_LastAppliedSeq[slot];
		// A slot's first apply (at birth, or after NoteSlotExpected)
		// re-seeds the WHOLE set from the current-descriptor tables - the
		// log's GC has already dropped every entry the other slots applied,
		// so the tail alone left a mid-session window with most of its set
		// unwritten.
		const bool reseed = !m_SlotSeeded[slot];

		// Collect the entries this slot hasn't applied yet (they are
		// already in log order, seq ascending - the apply lower_bounds
		// the monotonic seq instead of walking the whole log from 0).
		// The scratch buffers are reused across applies (no log-sized
		// allocation per slot per frame).
		std::vector<VkWriteDescriptorSet>& writes = m_ApplyScratchWrites;
		std::vector<VkDescriptorImageInfo>& imageInfos = m_ApplyScratchImageInfos;
		std::vector<VkDescriptorBufferInfo>& bufferInfos = m_ApplyScratchBufferInfos;
		writes.clear();
		imageInfos.clear();
		bufferInfos.clear();
		const auto pendingBegin = std::lower_bound(m_DescriptorWriteLog.begin(), m_DescriptorWriteLog.end(), lastApplied,
			[](const DescriptorWriteLogEntry& entry, uint64_t seq) { return entry.Seq <= seq; });
		std::vector<const DescriptorWriteLogEntry*>& pending = m_ApplyScratchEntries;
		pending.clear();
		if (reseed)
		{
			for (const DescriptorWriteLogEntry& entry : m_CurrentTextureDescriptors)
				if (entry.Seq != 0)
					pending.push_back(&entry);
			for (const DescriptorWriteLogEntry& entry : m_CurrentBufferDescriptors)
				if (entry.Seq != 0)
					pending.push_back(&entry);
			for (const DescriptorWriteLogEntry& entry : m_CurrentStorageImageDescriptors)
				if (entry.Seq != 0)
					pending.push_back(&entry);
		}
		else
		{
			for (auto it = pendingBegin; it != m_DescriptorWriteLog.end(); ++it)
				pending.push_back(&*it);
		}
		// The infos are pointed at: no reallocation while the writes are
		// built.
		const size_t pendingCount = pending.size();
		writes.reserve(pendingCount);
		imageInfos.reserve(pendingCount);
		bufferInfos.reserve(pendingCount);

		uint64_t maxSeq = lastApplied;
		for (const DescriptorWriteLogEntry* pendingEntry : pending)
		{
			const DescriptorWriteLogEntry& entry = *pendingEntry;

			VkWriteDescriptorSet write{};
			write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			write.dstSet = m_GlobalSets[slot];
			write.dstBinding = entry.Binding;
			write.dstArrayElement = entry.Index;
			write.descriptorCount = 1;

			if (entry.Kind_ == DescriptorWriteLogEntry::Kind::Buffer)
			{
				// The binding-1 storage-buffer side. A tombstone entry for a
				// freed buffer slot carries the null buffer (a real
				// descriptor - nulling the slot needs the nullDescriptor
				// feature, which is not enabled).
				VkDescriptorBufferInfo bufferInfo{};
				bufferInfo.buffer = entry.Buffer;
				bufferInfo.offset = 0;
				bufferInfo.range = VK_WHOLE_SIZE;
				bufferInfos.push_back(bufferInfo);

				write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
				write.pBufferInfo = &bufferInfos.back();
				writes.push_back(write);
				maxSeq = std::max(maxSeq, entry.Seq);
				continue;
			}

			// A texture (or its tombstone, which names the null texture), or
			// a storage image (or the null one, for a freed slot).
			VkDescriptorImageInfo imageInfo{};
			imageInfo.imageLayout = entry.ImageLayout;
			imageInfo.imageView = entry.ImageView;
			imageInfo.sampler = entry.Sampler;
			imageInfos.push_back(imageInfo);
			write.descriptorType = entry.Kind_ == DescriptorWriteLogEntry::Kind::StorageImage ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
				: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
			write.pImageInfo = &imageInfos.back();
			writes.push_back(write);
			maxSeq = std::max(maxSeq, entry.Seq);
		}
		// The re-seed covers every append so far (the tables hold the
		// latest entry of each index the log ever named).
		if (reseed)
		{
			maxSeq = std::max(maxSeq, m_NextDescriptorSeq - 1);
			m_SlotSeeded[slot] = true;
		}

		if (!writes.empty())
			vkUpdateDescriptorSets(m_Vulkan.GetDevice(), (uint32_t)writes.size(), writes.data(), 0, nullptr);
		m_LastAppliedSeq[slot] = maxSeq; // lastApplied when nothing was pending

		// GC: an entry every slot has applied is dead weight (the log would
		// otherwise grow forever across a long session's loads/unloads).
		const uint64_t floor = MinLastAppliedSeq();
		size_t keep = 0;
		for (size_t i = 0; i < m_DescriptorWriteLog.size(); i++)
		{
			if (m_DescriptorWriteLog[i].Seq <= floor)
				continue;
			if (keep != i)
				m_DescriptorWriteLog[keep] = m_DescriptorWriteLog[i];
			keep++;
		}
		m_DescriptorWriteLog.resize(keep);

		TryRecyclePendingIndices();
	}

	uint64_t VulkanRhiDevice::MinLastAppliedSeq() const
	{
		// The min over the EXPECTED slots. An expected slot that hasn't
		// applied yet reads as the seq 0 - the floor stays 0 until it
		// applies, so no index pending reuse can recycle before its
		// tombstone reaches that slot (the first apply is the whole-set
		// re-seed, which covers every append so far). The never-expected
		// slots (the never-opened windows) stay out.
		uint64_t min = UINT64_MAX;
		for (uint32_t i = 0; i < VulkanDevice::TotalFrameSlots; i++)
		{
			if (!m_SlotExpected[i])
				continue;
			min = std::min(min, m_LastAppliedSeq[i]);
		}
		return min == UINT64_MAX ? 0u : min;
	}

	void VulkanRhiDevice::NoteSlotExpected(uint32_t base)
	{
		std::lock_guard lock(m_DescriptorLogMutex);
		for (uint32_t i = 0; i < VulkanDevice::FramesInFlight; i++)
		{
			const uint32_t slot = base + i;
			if (slot < VulkanDevice::TotalFrameSlots)
			{
				m_SlotExpected[slot] = true;
				// The slot's next apply re-seeds its whole set, and until then
				// it pins the GC floor at 0 (a recycled slot's old seq must
				// not count).
				m_SlotSeeded[slot] = false;
				m_LastAppliedSeq[slot] = 0;
			}
		}
	}

	void VulkanRhiDevice::DeactivateWindowSlots(uint32_t base)
	{
		std::lock_guard lock(m_DescriptorLogMutex);
		for (uint32_t i = 0; i < VulkanDevice::FramesInFlight; i++)
		{
			const uint32_t slot = base + i;
			if (slot < VulkanDevice::TotalFrameSlots)
				m_SlotExpected[slot] = false;
		}
	}

	void VulkanRhiDevice::TryRecyclePendingIndices()
	{
		// m_DescriptorLogMutex held. An index becomes reusable once every
		// slot's set has applied the tombstone that cleared it.
		const uint64_t floor = MinLastAppliedSeq();

		size_t write = 0;
		for (size_t i = 0; i < m_PendingIndexReuse.size(); i++)
		{
			if (m_PendingIndexReuse[i].second <= floor)
			{
				m_FreeBindlessIndices.push_back(m_PendingIndexReuse[i].first);
				continue;
			}
			if (write != i)
				m_PendingIndexReuse[write] = m_PendingIndexReuse[i];
			write++;
		}
		m_PendingIndexReuse.resize(write);

		// The buffer binding's own pending list.
		write = 0;
		for (size_t i = 0; i < m_PendingBufferIndexReuse.size(); i++)
		{
			if (m_PendingBufferIndexReuse[i].second <= floor)
			{
				m_FreeBindlessBufferIndices.push_back(m_PendingBufferIndexReuse[i].first);
				continue;
			}
			if (write != i)
				m_PendingBufferIndexReuse[write] = m_PendingBufferIndexReuse[i];
			write++;
		}
		m_PendingBufferIndexReuse.resize(write);

		// The storage-image binding's.
		write = 0;
		for (size_t i = 0; i < m_PendingStorageImageIndexReuse.size(); i++)
		{
			if (m_PendingStorageImageIndexReuse[i].second <= floor)
			{
				m_FreeBindlessStorageImageIndices.push_back(m_PendingStorageImageIndexReuse[i].first);
				continue;
			}
			if (write != i)
				m_PendingStorageImageIndexReuse[write] = m_PendingStorageImageIndexReuse[i];
			write++;
		}
		m_PendingStorageImageIndexReuse.resize(write);
	}

	void VulkanRhiDevice::QueueTextureForDestruction(VkImage image, VmaAllocation allocation,
		VkImageView imageView, uint32_t bindlessIndex)
	{
		RetireEntry entry;
		entry.Kind_ = RetireEntry::Kind::Texture;
		entry.Image = image;
		entry.Allocation = allocation;
		entry.ImageView = imageView;
		entry.BindlessIndex = bindlessIndex;
		// A barrier-only adoption carries the ~0u sentinel (no bindless
		// slot) - it must never enter the free list or get a tombstone.
		entry.HasBindlessIndex = bindlessIndex < kBindlessTextures;

		// The tombstone re-points the slot at the null texture (a REAL
		// descriptor - nulling the slot needs the nullDescriptor feature,
		// which even enabled faults the current NVIDIA driver). The index
		// is recycled only after every slot applied it.
		std::vector<RetireEntry> pairs;
		if (entry.HasBindlessIndex)
		{
			const auto tombstoneFor = [this](uint32_t index) {
				DescriptorWriteLogEntry tombstone;
				tombstone.Kind_ = DescriptorWriteLogEntry::Kind::Tombstone;
				tombstone.Index = index;
				tombstone.ImageView = m_NullTextureView;
				tombstone.Sampler = m_NullTextureSampler;
				tombstone.ImageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
				tombstone.Seq = m_NextDescriptorSeq++;
				m_DescriptorWriteLog.push_back(tombstone);
				RecordCurrentDescriptor(tombstone);
				return tombstone.Seq;
			};
			std::lock_guard lock(m_DescriptorLogMutex);
			entry.TombstoneSeq = tombstoneFor(bindlessIndex);
			// The texture's sampler pairs name its view too: each retires
			// with it, ahead of it (their entries go before the view does).
			const auto found = m_SamplerPairsOf.find(bindlessIndex);
			if (found != m_SamplerPairsOf.end())
			{
				for (const SamplerPair& pair : found->second)
				{
					RetireEntry retired;
					retired.Kind_ = RetireEntry::Kind::Texture;
					retired.BindlessIndex = pair.Index;
					retired.HasBindlessIndex = true;
					retired.TombstoneSeq = tombstoneFor(pair.Index);
					pairs.push_back(retired);
					m_SamplerPairIndex.erase(((uint64_t)bindlessIndex << 32) | pair.SamplerSlot);
				}
				m_SamplerPairsOf.erase(found);
			}
		}

		for (RetireEntry& pair : pairs)
			QueueRetire(std::move(pair));
		QueueRetire(std::move(entry));
	}

	void VulkanRhiDevice::QueueStorageImageForDestruction(VkImageView imageView, uint32_t storageIndex)
	{
		RetireEntry entry;
		entry.Kind_ = RetireEntry::Kind::StorageImage;
		entry.ImageView = imageView;
		entry.BindlessIndex = storageIndex;
		entry.HasBindlessIndex = storageIndex < kBindlessStorageImages;
		// The slot is re-pointed at the null storage image; the index
		// recycles once every slot's set applied that write.
		if (entry.HasBindlessIndex)
		{
			DescriptorWriteLogEntry tombstone;
			tombstone.Kind_ = DescriptorWriteLogEntry::Kind::StorageImage;
			tombstone.Binding = kBindingStorageImages;
			tombstone.Index = storageIndex;
			tombstone.ImageView = m_NullStorageView;
			tombstone.ImageLayout = VK_IMAGE_LAYOUT_GENERAL;
			std::lock_guard lock(m_DescriptorLogMutex);
			tombstone.Seq = m_NextDescriptorSeq++;
			m_DescriptorWriteLog.push_back(tombstone);
			RecordCurrentDescriptor(tombstone);
			entry.TombstoneSeq = tombstone.Seq;
		}
		QueueRetire(std::move(entry));
	}

	void VulkanRhiDevice::QueueBufferForDestruction(VkBuffer buffer, VmaAllocation allocation, uint32_t bindlessIndex, BufferHandle slot)
	{
		RetireEntry entry;
		entry.Kind_ = RetireEntry::Kind::Buffer;
		entry.Buffer = buffer;
		entry.Allocation = allocation;
		entry.BufferSlot = slot;
		entry.BindlessIndex = bindlessIndex;
		entry.HasBindlessIndex = bindlessIndex < kBindlessBuffers;

		// The buffer slot's tombstone re-points the descriptor at the
		// 16-byte null buffer (a REAL descriptor); the index recycles only
		// after every slot applied it - the texture side's own contract.
		if (entry.HasBindlessIndex)
		{
			DescriptorWriteLogEntry tombstone;
			tombstone.Kind_ = DescriptorWriteLogEntry::Kind::Buffer;
			tombstone.Binding = 1;
			tombstone.Index = bindlessIndex;
			tombstone.Buffer = m_NullBuffer;
			std::lock_guard lock(m_DescriptorLogMutex);
			tombstone.Seq = m_NextDescriptorSeq++;
			m_DescriptorWriteLog.push_back(tombstone);
			RecordCurrentDescriptor(tombstone);
			entry.TombstoneSeq = tombstone.Seq;
		}

		QueueRetire(std::move(entry));
	}

	void VulkanRhiDevice::QueuePipelineForDestruction(VkPipeline pipeline, VkPipelineLayout layout)
	{
		RetireEntry entry;
		entry.Kind_ = RetireEntry::Kind::Pipeline;
		entry.Pipeline = pipeline;
		entry.Layout = layout;
		QueueRetire(std::move(entry));
	}

	void VulkanRhiDevice::QueueShaderForDestruction(VkShaderModule shader)
	{
		RetireEntry entry;
		entry.Kind_ = RetireEntry::Kind::Shader;
		entry.ShaderModule = shader;
		QueueRetire(std::move(entry));
	}

	void VulkanRhiDevice::QueueRetire(RetireEntry&& entry)
	{
		// The frame-boundary tagging - the entry frees once the current
		// slot of every window live now has had its record-start resets
		// reach the tag (a frame's own command buffers referencing the
		// object are freed at the slot's reset TWO record-starts later, and
		// that reset's acquire-fence wait covers the frame's submission
		// completion). Every window, not only the main one: a resource one
		// window destroys may be named by another window's frame published
		// before the destroy and recorded after it (the UI's textures are
		// shared by every window). No timeline prediction: an interleaved
		// upload batch or another window's submit cannot consume the stamp
		// (a last-submitted+1 stamp frees one submission early). A window
		// closing waits its last submission and bumps its slots past every
		// tag, so its entries never wait on a window that is gone.
		// The retire queue is loop-thread-owned - asserted here, in both
		// drains and in the size accessor. A GPU object released on any
		// other thread is the caller's defect: the swapchain rebuild runs on
		// the loop thread under the submit-idle park, and recording never
		// creates or destroys device objects. With no window (before the
		// first window's Init, after the last one's teardown) the entry tags
		// slot 0, and the ShutdownDevice unconditional drain frees it.
		AssertRetireQueueOwner("QueueRetire");
		entry.TagCount = 0;
		for (VulkanWindowContext* window : m_Vulkan.GetLiveWindowContexts())
		{
			if (!window)
				continue;
			const uint32_t slot = window->GetCurrentFrameSlot();
			entry.Slots[entry.TagCount] = slot;
			entry.ResetTags[entry.TagCount] = m_SlotResetCount[slot].load(std::memory_order_relaxed) + kRetireResetDistance;
			++entry.TagCount;
		}
		if (entry.TagCount == 0)
		{
			entry.Slots[0] = 0;
			entry.ResetTags[0] = m_SlotResetCount[0].load(std::memory_order_relaxed) + kRetireResetDistance;
			entry.TagCount = 1;
		}
		m_RetireQueue.push_back(std::move(entry));
	}

	bool VulkanRhiDevice::IsRetireEntryDue(const RetireEntry& entry) const
	{
		for (uint32_t i = 0; i < entry.TagCount; ++i)
		{
			if (entry.ResetTags[i] > m_SlotResetCount[entry.Slots[i]].load(std::memory_order_acquire))
				return false;
		}
		return true;
	}

	void VulkanRhiDevice::AssertRetireQueueOwner(const char* entryPoint) const
	{
		(void)entryPoint;
		HEARTH_ASSERT(m_Vulkan.IsGameThread(), std::string("VulkanRhiDevice::") + entryPoint + " off the game thread - the retire queue is game-thread-owned; a GPU object's last Ref must drop on the game thread");
	}

	size_t VulkanRhiDevice::GetRetireQueueSize() const
	{
		AssertRetireQueueOwner("GetRetireQueueSize");
		return m_RetireQueue.size();
	}

	void VulkanRhiDevice::NoteSlotReset(uint32_t slot)
	{
		if (slot < VulkanDevice::TotalFrameSlots)
			m_SlotResetCount[slot].fetch_add(1u, std::memory_order_release);
	}

	void VulkanRhiDevice::FreeRetireEntry(const RetireEntry& entry)
	{
		// A destroyed RHI buffer's Retiring table slot releases with its
		// VkBuffer - the handle resolved until now (the record of a frame
		// that named it is done by the slot's reset tag). The slot releases
		// BEFORE the VkBuffer is destroyed (the entry carries its own
		// Buffer/Allocation copies): a future reset-tag violation then
		// resolves to VK_NULL_HANDLE, which validation reports, never to a
		// destroyed VkBuffer. The table's own lock, outside the descriptor
		// log lock, which the release never needs.
		if (entry.Kind_ == RetireEntry::Kind::Buffer && IsValid(entry.BufferSlot))
		{
			const bool released = m_Buffers.Release(entry.BufferSlot);
			HEARTH_ASSERT(released, "retiring an invalid/stale RHI buffer slot");
			(void)released;
		}
		if (entry.Kind_ == RetireEntry::Kind::Texture && IsValid(entry.TextureSlot))
			m_RetiredTextureSlots.push_back(entry.TextureSlot);
		if (entry.Kind_ == RetireEntry::Kind::AccelerationStructure && IsValid(entry.AccelerationSlot))
		{
			const bool released = m_AccelerationStructures.Release(entry.AccelerationSlot);
			HEARTH_ASSERT(released, "retiring an invalid/stale acceleration structure slot");
			(void)released;
		}

		FreeRetireEntryObjects(entry);
	}

	bool VulkanRhiDevice::IsBufferSlotRecycled(BufferHandle handle) const
	{
		std::shared_lock lock(m_Buffers.Mutex);
		if (handle.Index >= m_Buffers.Slots.size())
			return false;
		const auto& slot = m_Buffers.Slots[handle.Index];
		if (slot.Alive || slot.Generation == handle.Generation)
			return false;
		return std::find(m_Buffers.Free.begin(), m_Buffers.Free.end(), handle.Index) != m_Buffers.Free.end();
	}

	void VulkanRhiDevice::FreeRetireEntryObjects(const RetireEntry& entry)
	{
		// The destruction of a texture's Vk view and the purge of its
		// REAL log entries must be atomic w.r.t. ApplyDescriptorLog - a
		// record worker mid-apply holds this mutex, so destroying the view
		// only here (under the same lock) guarantees no apply can ever
		// touch a freed VkImageView, and no worker that already copied the
		// write can race the free (DrainRetireQueue runs on the loop
		// thread, the apply on record workers).
		std::lock_guard lock(m_DescriptorLogMutex);

		switch (entry.Kind_)
		{
		case RetireEntry::Kind::Texture:
			if (entry.ImageView != VK_NULL_HANDLE)
				vkDestroyImageView(m_Vulkan.GetDevice(), entry.ImageView, nullptr);
			if (entry.Image != VK_NULL_HANDLE)
				vmaDestroyImage(m_Vulkan.GetAllocator(), entry.Image, entry.Allocation);
			break;
		case RetireEntry::Kind::StorageImage:
			if (entry.ImageView != VK_NULL_HANDLE)
				vkDestroyImageView(m_Vulkan.GetDevice(), entry.ImageView, nullptr);
			break;
		case RetireEntry::Kind::Buffer:
			if (entry.Buffer != VK_NULL_HANDLE)
				vmaDestroyBuffer(m_Vulkan.GetAllocator(), entry.Buffer, entry.Allocation);
			break;
		case RetireEntry::Kind::Pipeline:
			if (entry.Pipeline != VK_NULL_HANDLE)
				vkDestroyPipeline(m_Vulkan.GetDevice(), entry.Pipeline, nullptr);
			if (entry.Layout != VK_NULL_HANDLE)
				vkDestroyPipelineLayout(m_Vulkan.GetDevice(), entry.Layout, nullptr);
			break;
		case RetireEntry::Kind::Shader:
			if (entry.ShaderModule != VK_NULL_HANDLE)
				vkDestroyShaderModule(m_Vulkan.GetDevice(), entry.ShaderModule, nullptr);
			break;
		case RetireEntry::Kind::AccelerationStructure:
			if (entry.AccelerationStructure != VK_NULL_HANDLE)
				vkDestroyAccelerationStructureKHR(m_Vulkan.GetDevice(), entry.AccelerationStructure, nullptr);
			if (entry.Buffer != VK_NULL_HANDLE)
				vmaDestroyBuffer(m_Vulkan.GetAllocator(), entry.Buffer, entry.Allocation);
			if (entry.ScratchBuffer != VK_NULL_HANDLE)
				vmaDestroyBuffer(m_Vulkan.GetAllocator(), entry.ScratchBuffer, entry.ScratchAllocation);
			// Its binding-2 index: no pending work names it any more (the
			// mutex is already held).
			if (entry.AccelerationIndex != ~0u)
				m_FreeAccelerationIndices.push_back(entry.AccelerationIndex);
			break;
		}
		if (entry.HasBindlessIndex)
		{
			// The index returns to the free list only when its
			// tombstone has been applied to EVERY slot's set (until then
			// some slot's set still names the destroyed view).
			// Every REAL write for this index is now dead weight that must
			// never be applied (a slot replaying it would dereference the
			// freed view, and the min-lastApplied GC floor never advances
			// while any slot is idle). Drop them; the tombstone stays to
			// clear the slots.
			const uint32_t binding = entry.Kind_ == RetireEntry::Kind::Buffer ? kBindingBuffers
				: entry.Kind_ == RetireEntry::Kind::StorageImage		 ? kBindingStorageImages
																		 : kBindingCombined;
			for (auto it = m_DescriptorWriteLog.begin(); it != m_DescriptorWriteLog.end();)
			{
				// (A buffer's or storage image's tombstone has its binding's
				// own kind: its seq tells it apart.)
				if (it->Index == entry.BindlessIndex && it->Binding == binding && it->Kind_ != DescriptorWriteLogEntry::Kind::Tombstone
					&& it->Seq != entry.TombstoneSeq)
					it = m_DescriptorWriteLog.erase(it);
				else
					++it;
			}
			// The re-seed table must never name the freed view/buffer either
			// - a write that followed the tombstone (dropped from the log
			// above) falls back to the null descriptor the tombstone wrote.
			std::vector<DescriptorWriteLogEntry>& table = CurrentDescriptors(binding);
			if (entry.TombstoneSeq != 0 && entry.BindlessIndex < table.size() && table[entry.BindlessIndex].Seq > entry.TombstoneSeq)
			{
				DescriptorWriteLogEntry& current = table[entry.BindlessIndex];
				if (binding == kBindingBuffers)
				{
					current.Buffer = m_NullBuffer;
				}
				else if (binding == kBindingStorageImages)
				{
					current.ImageView = m_NullStorageView;
					current.ImageLayout = VK_IMAGE_LAYOUT_GENERAL;
				}
				else
				{
					current.Kind_ = DescriptorWriteLogEntry::Kind::Tombstone;
					current.ImageView = m_NullTextureView;
					current.Sampler = m_NullTextureSampler;
					current.ImageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
				}
			}

			const bool recycled = entry.TombstoneSeq == 0 || entry.TombstoneSeq <= MinLastAppliedSeq();
			if (entry.Kind_ == RetireEntry::Kind::Buffer)
			{
				if (recycled)
					m_FreeBindlessBufferIndices.push_back(entry.BindlessIndex);
				else
					m_PendingBufferIndexReuse.emplace_back(entry.BindlessIndex, entry.TombstoneSeq);
			}
			else if (entry.Kind_ == RetireEntry::Kind::StorageImage)
			{
				if (recycled)
					m_FreeBindlessStorageImageIndices.push_back(entry.BindlessIndex);
				else
					m_PendingStorageImageIndexReuse.emplace_back(entry.BindlessIndex, entry.TombstoneSeq);
			}
			else
			{
				if (recycled)
					m_FreeBindlessIndices.push_back(entry.BindlessIndex);
				else
					m_PendingIndexReuse.emplace_back(entry.BindlessIndex, entry.TombstoneSeq);
			}
		}
	}

	void VulkanRhiDevice::DrainRetireQueue()
	{
		AssertRetireQueueOwner("DrainRetireQueue");
		if (m_RetireQueue.empty())
			return;

		// The per-entry reset-tag check (the slot's record-start
		// resets) instead of the completed-timeline stamp.
		size_t write = 0;
		for (size_t i = 0; i < m_RetireQueue.size(); i++)
		{
			const RetireEntry& entry = m_RetireQueue[i];
			if (IsRetireEntryDue(entry))
			{
				FreeRetireEntry(entry);
				continue;
			}
			if (write != i)
				m_RetireQueue[write] = std::move(m_RetireQueue[i]);
			write++;
		}
		m_RetireQueue.resize(write);
		ReleaseRetiredTextureSlots();
	}

	void VulkanRhiDevice::DrainRetireQueueUnconditional()
	{
		AssertRetireQueueOwner("DrainRetireQueueUnconditional");
		// A texture slot released at shutdown (never destroyed) queues its
		// image: drain until nothing is left.
		while (!m_RetireQueue.empty())
		{
			std::vector<RetireEntry> entries;
			entries.swap(m_RetireQueue);
			for (const RetireEntry& entry : entries)
				FreeRetireEntry(entry);
			ReleaseRetiredTextureSlots();
		}
	}

	void VulkanRhiDevice::ReleaseRetiredTextureSlots()
	{
		std::vector<TextureHandle> slots;
		slots.swap(m_RetiredTextureSlots);
		for (const TextureHandle handle : slots)
		{
			const bool released = m_Textures.Release(handle);
			HEARTH_ASSERT(released, "retiring an invalid/stale RHI texture slot");
			(void)released;
		}
	}

	bool VulkanRhiDevice::IsBindlessIndexLive(uint32_t index) const
	{
		std::lock_guard lock(m_DescriptorLogMutex);
		if (index >= m_NextBindlessIndex)
			return false;
		for (uint32_t freeIndex : m_FreeBindlessIndices)
			if (freeIndex == index)
				return false;
		for (const auto& [pendingIndex, seq] : m_PendingIndexReuse)
			if (pendingIndex == index)
				return false;
		return true;
	}

	bool VulkanRhiDevice::IsBindlessIndexRecycled(uint32_t index) const
	{
		std::lock_guard lock(m_DescriptorLogMutex);
		for (uint32_t freeIndex : m_FreeBindlessIndices)
			if (freeIndex == index)
				return true;
		return false;
	}

	// ---- Buffer -----------------------------------------------------------------

	BufferHandle VulkanRhiDevice::CreateBuffer(const BufferDesc& desc, const char* debugName)
	{
		HEARTH_ASSERT(m_Initialized, "RHI buffer created before the device");
		HEARTH_ASSERT(desc.Usage != BufferUsage::None, "RHI buffer created with no usage (BufferDesc::Usage is explicit)");
		VkBufferUsageFlags usage = 0;
		if (HasUsage(desc.Usage, BufferUsage::Vertex))
			usage |= VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
		if (HasUsage(desc.Usage, BufferUsage::Index))
			usage |= VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
		if (HasUsage(desc.Usage, BufferUsage::Storage))
			usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
		if (HasUsage(desc.Usage, BufferUsage::Indirect))
			usage |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
		if (HasUsage(desc.Usage, BufferUsage::TransferSrc))
			usage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
		// A build's input is named by its address; without ray queries the
		// usage is dropped (the buffer serves its other uses).
		if (HasUsage(desc.Usage, BufferUsage::AccelerationInput) && SupportsRayQuery())
			usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
		// A device-local buffer is filled only through UploadBufferViaStaging
		// (the static upload), so it is always a transfer destination.
		if (HasUsage(desc.Usage, BufferUsage::TransferDst) || !desc.HostVisible)
			usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
		const bool readback = HasUsage(desc.Usage, BufferUsage::Readback);
		HEARTH_ASSERT(!readback || desc.Usage == (BufferUsage::Readback | BufferUsage::TransferDst) || desc.Usage == BufferUsage::Readback,
			"a Readback buffer is a copy destination only (WebGPU's mappable buffers allow nothing else)");
		if (readback)
			usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;

		BufferHandle handle = m_Buffers.Acquire();
		VulkanBuffer* buffer = new VulkanBuffer();
		buffer->Init(m_Vulkan, desc.Size, usage,
			readback ? VulkanBuffer::Memory::HostRead : desc.HostVisible ? VulkanBuffer::Memory::HostWrite : VulkanBuffer::Memory::Device,
			debugName);
		// A storage buffer's slot in the bindless storage array, for its
		// life (DestroyBuffer's retire tombstones and recycles it).
		if (HasUsage(desc.Usage, BufferUsage::Storage))
		{
			const uint32_t index = AllocateBindlessBufferIndex();
			buffer->SetBindlessIndex(index);
			WriteBufferDescriptor(index, buffer->GetHandle());
		}
		m_Buffers.Publish(handle, std::unique_ptr<VulkanBuffer>(buffer));
		return handle;
	}

	void VulkanRhiDevice::DestroyBuffer(BufferHandle handle)
	{
		// The slot is marked Retiring (dead to the owner) and released by
		// FreeRetireEntry with the VkBuffer, so the submit thread's
		// in-flight record of the previous frame can still resolve the
		// handle. BeginRetire is a real side effect, kept out of the assert
		// so it runs in every config (a slot left alive is double-queued by
		// the ShutdownDevice sweep).
		VulkanBuffer* buffer = m_Buffers.BeginRetire(handle);
		HEARTH_ASSERT(buffer, "destroying an invalid/stale RHI buffer");
		if (buffer)
			QueueBufferForDestruction(buffer->GetHandle(), buffer->GetAllocation(), buffer->GetBindlessIndex(), handle);
	}

	uint32_t VulkanRhiDevice::GetBindlessIndex(BufferHandle handle)
	{
		const VulkanBuffer* buffer = m_Buffers.Get(handle);
		return buffer ? buffer->GetBindlessIndex() : ~0u;
	}

	void VulkanRhiDevice::SetBufferData(BufferHandle handle, const void* data, uint64_t size, uint64_t offset)
	{
		if (VulkanBuffer* buffer = m_Buffers.Get(handle))
			buffer->SetData(data, size, offset);
	}

	const void* VulkanRhiDevice::GetBufferMappedData(BufferHandle handle)
	{
		VulkanBuffer* buffer = m_Buffers.Get(handle);
		return buffer ? buffer->GetMappedData() : nullptr;
	}

	void VulkanRhiDevice::UploadBufferViaStaging(BufferHandle handle, const void* data, uint64_t size)
	{
		if (VulkanBuffer* buffer = m_Buffers.Get(handle))
		{
			HEARTH_ASSERT((buffer->GetUsage() & VK_BUFFER_USAGE_TRANSFER_DST_BIT) != 0, "UploadBufferViaStaging into a buffer created without transfer-dst usage");
			buffer->UploadViaStaging(data, size);
		}
	}

	// ---- Texture ------------------------------------------------------------------

	TextureHandle VulkanRhiDevice::CreateTexture(const TextureDesc& desc, const void* initialData, uint64_t dataSize, const char* debugName)
	{
		HEARTH_ASSERT(m_Initialized, "RHI texture created before the device");
		if (RefuseCompressed(desc.PixelFormat, desc.Usage, debugName))
			return {};

		TextureHandle handle = m_Textures.Acquire();
		VulkanImage2D* texture = nullptr;
		// The RENDER TARGET path - a colour or depth attachment in the
		// requested format, sampled back by the passes that read it.
		const bool colourTarget = HasUsage(desc.Usage, TextureUsage::ColorTarget);
		const bool depthTarget = HasUsage(desc.Usage, TextureUsage::DepthTarget);
		HEARTH_ASSERT(!(colourTarget && depthTarget), "a render target is colour or depth, not both");
		HEARTH_ASSERT(!depthTarget || desc.PixelFormat == Format::D32_SFLOAT, "a depth target is D32_SFLOAT");
		HEARTH_ASSERT(desc.ArrayLayers >= 1, "a texture has at least one layer");
		HEARTH_ASSERT(desc.Depth >= 1, "a texture has at least one slice");
		HEARTH_ASSERT(desc.Depth == 1 || (!desc.Cube && desc.ArrayLayers == 1 && !colourTarget && !depthTarget),
			"a 3D texture is one sampled volume: no cube, no array, no attachment");
		const bool compressed = IsBlockCompressed(desc.PixelFormat);
		if (compressed || desc.Cube || desc.ArrayLayers > 1 || desc.Depth > 1 || HasUsage(desc.Usage, TextureUsage::Storage)
			|| ((colourTarget || depthTarget) && desc.MipLevels > 1))
		{
			// The layered path (a volume and a compressed chain too, whose
			// mips no blit makes): created sampled, written a subresource at
			// a time.
			HEARTH_ASSERT(!initialData || (compressed && desc.MipLevels == 1 && desc.Layers() == 1 && desc.Depth == 1),
				"a layered, compressed or 3D texture's levels are written with SetTextureSubresource");
			texture = new VulkanImage2D(*this, desc.Width, desc.Height, ToVkFormat(desc.PixelFormat), desc.MipLevels, desc.Layers(), desc.Cube, desc.Usage,
				std::max(desc.Depth, 1u));
			if (initialData && dataSize > 0)
				texture->UploadSubresource(0, 0, initialData, dataSize);
		}
		else if (colourTarget || depthTarget)
		{
			texture = new VulkanImage2D(*this, desc.Width, desc.Height, ToVkFormat(desc.PixelFormat), depthTarget);
		}
		else if (desc.MipLevels == 1 && desc.PixelFormat != Format::R8G8B8A8_UNORM)
		{
			// Any other format (a float, an sRGB colour, a single channel):
			// made in that format and its one level written as given (the
			// RGBA8 upload below would make it RGBA8 whatever it was asked).
			HEARTH_ASSERT(!initialData || dataSize == (uint64_t)desc.Width * desc.Height * TexelBytes(desc.PixelFormat),
				"a texture's initial data is width * height texels of its format");
			texture = new VulkanImage2D(*this, desc.Width, desc.Height, ToVkFormat(desc.PixelFormat), 1, 1, false, desc.Usage);
			if (initialData && dataSize > 0)
				texture->UploadSubresource(0, 0, initialData, dataSize);
			else
			{
				const std::vector<uint8_t> zeros((size_t)desc.Width * desc.Height * TexelBytes(desc.PixelFormat), 0);
				texture->UploadSubresource(0, 0, zeros.data(), zeros.size());
			}
		}
		else if (desc.MipLevels == 1)
		{
			// A genuinely single-level texture (the baked-mip ctor
			// uploads each level directly - no blit chain). The fixed
			// sampler's maxLod-0 clamp + one level gives exact
			// single-level filtering.
			std::vector<std::vector<uint8_t>> levels;
			if (initialData && dataSize > 0)
				levels.push_back(std::vector<uint8_t>((const uint8_t*)initialData, (const uint8_t*)initialData + dataSize));
			else
				levels.push_back(std::vector<uint8_t>((size_t)desc.Width * desc.Height * 4, 0));
			texture = new VulkanImage2D(*this, desc.Width, desc.Height, levels);
		}
		else
		{
			texture = new VulkanImage2D(*this, desc.Width, desc.Height);
			if (initialData && dataSize > 0)
				texture->SetData(initialData, (uint32_t)dataSize);
		}
		std::unique_ptr<VulkanTextureEntry> entry = std::make_unique<VulkanTextureEntry>();
		entry->Owned.reset(texture);
		m_Textures.Publish(handle, std::move(entry));

		// The texture's ctor already wrote its bindless descriptor with its
		// baked (linear, repeat) sampler; for the single-level path, re-write
		// with the fixed sampler the caller chose (UPDATE_AFTER_BIND - safe
		// at creation). Multi-mip textures keep the baked sampler (a fixed
		// maxLod-0 sampler would defeat the mip chain).
		// A depth target keeps the nearest sampler its constructor wrote
		// (depth is never filtered).
		if (desc.MipLevels == 1 && !depthTarget)
		{
			WriteTextureDescriptor(texture->GetBindlessIndex(), texture->GetImageView(),
				desc.Sampler == SamplerKind::Nearest ? m_FixedSamplerNearest : m_FixedSamplerLinear,
				VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		}
		if (desc.InitialState != TextureState::Undefined && ToVkLayout(desc.InitialState) != texture->GetCurrentLayout())
		{
			HEARTH_ASSERT(!initialData, "a texture made with initial data starts sampled");
			texture->TransitionAll(ToVkLayout(desc.InitialState), ToVkStageMask(desc.InitialState), ToVkAccessMask(desc.InitialState));
		}
		(void)debugName;
		return handle;
	}

	bool VulkanRhiDevice::RefuseCompressed(Format format, TextureUsage usage, const char* debugName) const
	{
		if (!IsBlockCompressed(format) || SupportsFormat(format, usage))
			return false;
		HEARTH_LOG_ERROR(::hearth::LogVulkan, "texture '{}': block-compressed format {} cannot be made for usage {:#x} on this GPU - not created",
			debugName ? debugName : "", (uint32_t)format, (uint32_t)usage);
		return true;
	}

	TextureHandle VulkanRhiDevice::CreateTextureFromBakedMips(uint32_t width, uint32_t height,
		const std::vector<std::vector<uint8_t>>& mipLevels, Format format, const char* debugName)
	{
		HEARTH_ASSERT(m_Initialized, "RHI texture created before the device");
		HEARTH_ASSERT(format == Format::R8G8B8A8_UNORM || format == Format::R8G8B8A8_SRGB || IsBlockCompressed(format),
			"baked textures are RGBA8 UNORM or sRGB, or block-compressed");
		if (RefuseCompressed(format, TextureUsage::Sampled | TextureUsage::CopySrc | TextureUsage::CopyDst, debugName))
			return {};
		TextureHandle handle = m_Textures.Acquire();
		std::unique_ptr<VulkanTextureEntry> entry = std::make_unique<VulkanTextureEntry>();
		entry->Owned.reset(new VulkanImage2D(*this, width, height, mipLevels, ToVkFormat(format)));
		m_Textures.Publish(handle, std::move(entry));
		(void)debugName;
		return handle;
	}

	TextureHandle VulkanRhiDevice::CreateUnwrittenTexture(uint32_t width, uint32_t height, uint32_t mipCount, Format format, const char* debugName)
	{
		HEARTH_ASSERT(m_Initialized, "RHI texture created before the device");
		HEARTH_ASSERT(format == Format::R8G8B8A8_UNORM || format == Format::R8G8B8A8_SRGB || IsBlockCompressed(format),
			"an unwritten texture is RGBA8 UNORM or sRGB, or block-compressed");
		if (RefuseCompressed(format, TextureUsage::Sampled | TextureUsage::CopySrc | TextureUsage::CopyDst, debugName))
			return {};
		TextureHandle handle = m_Textures.Acquire();
		std::unique_ptr<VulkanTextureEntry> entry = std::make_unique<VulkanTextureEntry>();
		entry->Owned.reset(new VulkanImage2D(*this, width, height, mipCount, ToVkFormat(format)));
		m_Textures.Publish(handle, std::move(entry));
		return handle;
	}

	TextureHandle VulkanRhiDevice::CreateTextureFromNativeImage(void* nativeImage, uint32_t width, uint32_t height, Format format)
	{
		HEARTH_ASSERT(m_Initialized, "RHI wrapped image created before the device");
		HEARTH_ASSERT(nativeImage, "wrapping a null image");
		HEARTH_ASSERT(format == Format::B8G8R8A8_UNORM || format == Format::R8G8B8A8_UNORM,
			"wrapped images are BGRA8/RGBA8 only (the framebuffer/texture formats in use)");

		VkImage image = (VkImage)nativeImage;

		VkImageViewCreateInfo viewInfo{};
		viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
		viewInfo.image = image;
		viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
		viewInfo.format = ToVkFormat(format);
		viewInfo.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
		VkImageView view = VK_NULL_HANDLE;
		VulkanCheckResult(vkCreateImageView(m_Vulkan.GetDevice(), &viewInfo, nullptr, &view), "vkCreateImageView", __FILE__, __LINE__);
		m_Vulkan.SetObjectName(VK_OBJECT_TYPE_IMAGE_VIEW, (uint64_t)view, "Wrapped External Image View");

		uint32_t index = AllocateBindlessTextureIndex();
		WriteTextureDescriptor(index, view, m_FixedSamplerLinear, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

		TextureHandle handle = m_Textures.Acquire();
		std::unique_ptr<VulkanTextureEntry> entry = std::make_unique<VulkanTextureEntry>();
		entry->Wrapped.reset(new VulkanWrappedTexture(index, view, image));
		m_Textures.Publish(handle, std::move(entry));
		(void)width; (void)height;
		return handle;
	}

	TextureHandle VulkanRhiDevice::AdoptExternalImage(void* nativeImage)
	{
		HEARTH_ASSERT(m_Initialized, "RHI image adopted before the device");
		HEARTH_ASSERT(nativeImage, "adopting a null image");

		// Barrier-target adoption: no view, no bindless slot (the sentinel
		// index never recycles). Destroy releases the handle only.
		TextureHandle handle = m_Textures.Acquire();
		std::unique_ptr<VulkanTextureEntry> entry = std::make_unique<VulkanTextureEntry>();
		entry->Wrapped.reset(new VulkanWrappedTexture(~0u, VK_NULL_HANDLE, (VkImage)nativeImage));
		m_Textures.Publish(handle, std::move(entry));
		return handle;
	}

	TextureHandle VulkanRhiDevice::AdoptImageView(VkImage image, VkImageView view, uint32_t width, uint32_t height, bool depth,
		uint32_t bindlessIndex)
	{
		HEARTH_ASSERT(m_Initialized, "RHI image adopted before the device");
		HEARTH_ASSERT(image && view, "adopting a null image or view");
		TextureHandle handle = m_Textures.Acquire();
		std::unique_ptr<VulkanTextureEntry> entry = std::make_unique<VulkanTextureEntry>();
		entry->Wrapped.reset(new VulkanWrappedTexture(bindlessIndex, view, image, false, width, height, depth));
		m_Textures.Publish(handle, std::move(entry));
		return handle;
	}

	void VulkanRhiDevice::DestroyTexture(TextureHandle handle)
	{
		// The slot is marked Retiring (dead to the owner) and released by the
		// retire queue, so a record of a frame still in flight - another
		// window's, say - resolves the handle it was given until that frame
		// is done. The wrapped-image path retires the view only (the image
		// is caller-owned; the fixed sampler must never enter a retire
		// entry); barrier-only adoptions have no view. An owned image is
		// queued now, beside the slot, so both free at the same drain.
		// BeginRetire is a real side effect, kept out of the assert.
		VulkanTextureEntry* entry = m_Textures.BeginRetire(handle);
		HEARTH_ASSERT(entry, "destroying an invalid/stale RHI texture");
		if (!entry)
			return;
		if (entry->IsWrapped() && entry->Wrapped->GetView() != VK_NULL_HANDLE && entry->Wrapped->GetOwnsView())
			QueueTextureForDestruction(VK_NULL_HANDLE, VK_NULL_HANDLE, entry->Wrapped->GetView(), entry->Wrapped->GetBindlessIndex());
		// A view retires its own image view and bindless entry; the image
		// is its texture's.
		if (entry->View)
		{
			QueueTextureForDestruction(VK_NULL_HANDLE, VK_NULL_HANDLE, entry->View->View, entry->View->BindlessIndex);
			--entry->View->Parent->ViewCount();
		}
		if (entry->Owned)
			entry->Owned->QueueDestruction();
		RetireEntry slot;
		slot.Kind_ = RetireEntry::Kind::Texture;
		slot.TextureSlot = handle;
		QueueRetire(std::move(slot));
	}

	void VulkanRhiDevice::SetTextureSubresource(TextureHandle handle, uint32_t mip, uint32_t layer, const void* data, uint64_t size)
	{
		VulkanTextureEntry* entry = m_Textures.Get(handle);
		HEARTH_ASSERT(entry && entry->Owned, "SetTextureSubresource on a texture the device does not own (or a view)");
		if (!entry || !entry->Owned)
			return;
		entry->Owned->UploadSubresource(mip, layer, data, size);
	}

	void VulkanRhiDevice::SetTextureRegion(TextureHandle handle, uint32_t mip, uint32_t layer, uint32_t x, uint32_t y, uint32_t width, uint32_t height,
		const void* data, uint64_t size)
	{
		VulkanTextureEntry* entry = m_Textures.Get(handle);
		HEARTH_ASSERT(entry && entry->Owned, "SetTextureRegion on a texture the device does not own (or a view)");
		if (!entry || !entry->Owned)
			return;
		entry->Owned->UploadRegion(mip, layer, x, y, width, height, data, size);
	}

	TextureHandle VulkanRhiDevice::CreateTextureView(TextureHandle texture, const TextureViewDesc& desc, const char* debugName)
	{
		HEARTH_ASSERT(m_Initialized, "RHI texture view created before the device");
		VulkanTextureEntry* parentEntry = m_Textures.Get(texture);
		HEARTH_ASSERT(parentEntry && parentEntry->Owned, "a view is of a texture the device owns");
		if (!parentEntry || !parentEntry->Owned)
			return {};
		VulkanImage2D& image = *parentEntry->Owned;
		// A 3D image is seen as a volume only: a 2D view of its slices
		// would need the image made 2D-array compatible.
		const bool volume = image.GetViewDimension() == TextureDimension::Texture3D;
		bool shapeOk = false;
		switch (desc.Dimension)
		{
		case TextureDimension::Texture2D: shapeOk = !volume && desc.LayerCount == 1; break;
		case TextureDimension::Texture2DArray: shapeOk = !volume; break;
		case TextureDimension::Cube: shapeOk = image.IsCube() && desc.BaseLayer % 6 == 0 && desc.LayerCount == 6; break;
		case TextureDimension::CubeArray:
			shapeOk = image.IsCube() && desc.BaseLayer % 6 == 0 && desc.LayerCount % 6 == 0 && m_Vulkan.IsImageCubeArraySupported();
			break;
		case TextureDimension::Texture3D: shapeOk = volume && desc.BaseLayer == 0 && desc.LayerCount == 1; break;
		}
		const bool inRange = desc.MipCount >= 1 && desc.BaseMip + desc.MipCount <= image.GetMipLevels() && desc.LayerCount >= 1
			&& desc.BaseLayer + desc.LayerCount <= image.GetLayers() && shapeOk;
		HEARTH_ASSERT(inRange, "a view's mips and layers lie inside its texture (a cube view is six faces of a cube from a multiple of six, a cube "
							   "array's a multiple of six, a 2D view one layer, a 3D texture's view 3D)");
		if (!inRange)
			return {};

		auto view = std::make_unique<VulkanTextureView>();
		view->Parent = &image;
		view->Range = { image.IsDepth() ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT, desc.BaseMip, desc.MipCount, desc.BaseLayer, desc.LayerCount };
		view->Width = std::max(image.GetWidth() >> desc.BaseMip, 1u);
		view->Height = std::max(image.GetHeight() >> desc.BaseMip, 1u);
		VkImageViewCreateInfo viewInfo{};
		viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
		viewInfo.image = image.GetImage();
		viewInfo.viewType = ToVkImageViewType(desc.Dimension);
		viewInfo.format = image.GetFormat();
		viewInfo.subresourceRange = view->Range;
		VulkanCheckResult(vkCreateImageView(m_Vulkan.GetDevice(), &viewInfo, nullptr, &view->View), "vkCreateImageView", __FILE__, __LINE__);
		m_Vulkan.SetObjectName(VK_OBJECT_TYPE_IMAGE_VIEW, (uint64_t)view->View, debugName ? debugName : "Texture View");
		// A cube view is sampled through the shaders' samplerCube alias of
		// the bindless binding, a 3D one through sampler3D, a 2D one through
		// sampler2D.
		view->Dimension = desc.Dimension;
		view->BindlessIndex = AllocateBindlessTextureIndex();
		WriteTextureDescriptor(view->BindlessIndex, view->View, image.GetSampler(),
			image.IsDepth() ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		++image.ViewCount();

		TextureHandle handle = m_Textures.Acquire();
		std::unique_ptr<VulkanTextureEntry> entry = std::make_unique<VulkanTextureEntry>();
		entry->View = std::move(view);
		m_Textures.Publish(handle, std::move(entry));
		return handle;
	}

	void VulkanRhiDevice::SetTextureData(TextureHandle handle, const void* data, uint64_t size)
	{
		if (VulkanTextureEntry* entry = m_Textures.Get(handle))
		{
			if (entry->Owned)
				entry->Owned->SetData(data, (uint32_t)size);
		}
	}

	bool VulkanRhiDevice::ReplaceTexture(TextureHandle handle, TextureHandle with)
	{
		HEARTH_ASSERT(m_Vulkan.IsGameThread(), "ReplaceTexture belongs to the loop thread");
		VulkanTextureEntry* to = m_Textures.Get(handle);
		VulkanTextureEntry* from = m_Textures.Get(with);
		const char* refusal = nullptr;
		if (!to || !from || !to->Owned || !from->Owned || to == from)
			refusal = "two different textures the device made";
		else
		{
			VulkanImage2D& target = *to->Owned;
			VulkanImage2D& source = *from->Owned;
			if (target.IsDepth() || source.IsDepth() || target.IsSrgb() || source.IsSrgb()
				|| target.GetStorageView() != VK_NULL_HANDLE || source.GetStorageView() != VK_NULL_HANDLE)
				refusal = "colour textures not for storage";
			else if (target.ViewCount() != 0 || source.ViewCount() != 0)
				refusal = "textures without views";
			else if (target.GetViewDimension() != source.GetViewDimension())
				refusal = "textures of one dimension";
			else if (target.GetCurrentLayout() != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL || source.GetCurrentLayout() != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
				refusal = "sampled textures";
		}
		if (refusal)
		{
			HEARTH_LOG_ERROR(::hearth::LogVulkan, "ReplaceTexture refused: it takes {}", refusal);
			return false;
		}
		{
			// The record threads read an entry's image under the shared lock.
			std::unique_lock lock(m_Textures.Mutex);
			to->Owned->SwapImage(*from->Owned);
		}
		// A frame in flight keeps the old view: its slot's set takes the write
		// when the slot next records, and the old image is retired below.
		const uint32_t index = to->Owned->GetBindlessIndex();
		VkSampler sampler = VK_NULL_HANDLE;
		VkImageLayout layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		{
			// (The entry's own sampler may be a fixed one the image does not know.)
			std::lock_guard lock(m_DescriptorLogMutex);
			sampler = m_CurrentTextureDescriptors[index].Sampler;
			layout = m_CurrentTextureDescriptors[index].ImageLayout;
		}
		WriteTextureDescriptor(index, to->Owned->GetImageView(), sampler, layout);
		DestroyTexture(with);
		return true;
	}

	void VulkanRhiDevice::CopyTextureLevels(TextureHandle src, uint32_t srcMip, TextureHandle dst, uint32_t dstMip, uint32_t mipCount)
	{
		const VulkanTextureEntry* from = m_Textures.Get(src);
		VulkanTextureEntry* to = m_Textures.Get(dst);
		const char* refusal = nullptr;
		if (!from || !to || !from->Owned || !to->Owned || from == to)
			refusal = "two different textures the device made";
		else
		{
			const VulkanImage2D& source = *from->Owned;
			const VulkanImage2D& target = *to->Owned;
			if (source.GetFormat() != target.GetFormat() || source.IsDepth() || source.GetLayers() != target.GetLayers())
				refusal = "colour textures of one format and one number of layers";
			else if (source.GetVolumeDepth() > 1 || target.GetVolumeDepth() > 1)
				refusal = "no 3D texture";
			else if (!source.IsCopySource())
				refusal = "a source made with CopySrc";
			else if (mipCount == 0 || srcMip + mipCount > source.GetMipLevels() || dstMip + mipCount > target.GetMipLevels())
				refusal = "levels both have";
			else if (source.GetCurrentLayout() != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL || target.GetCurrentLayout() != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
				refusal = "sampled textures";
			else
				for (uint32_t i = 0; i < mipCount && !refusal; ++i)
					if (std::max(source.GetWidth() >> (srcMip + i), 1u) != std::max(target.GetWidth() >> (dstMip + i), 1u)
						|| std::max(source.GetHeight() >> (srcMip + i), 1u) != std::max(target.GetHeight() >> (dstMip + i), 1u))
						refusal = "levels of the same size";
		}
		if (refusal)
		{
			HEARTH_LOG_ERROR(::hearth::LogVulkan, "CopyTextureLevels refused ({} levels, {} to {}): it takes {}", mipCount, srcMip, dstMip, refusal);
			return;
		}
		to->Owned->CopyLevelsFrom(*from->Owned, srcMip, dstMip, mipCount);
	}

	void VulkanRhiDevice::SetTextureSampler(TextureHandle texture, SamplerHandle sampler, TextureState sampledIn)
	{
		HEARTH_ASSERT(sampledIn == TextureState::ShaderRead || sampledIn == TextureState::DepthShaderRead || sampledIn == TextureState::DepthRead,
			"a texture is sampled in ShaderRead, DepthShaderRead or DepthRead");
		const VulkanSampler* vulkanSampler = m_Samplers.Get(sampler);
		VulkanTextureEntry* entry = m_Textures.Get(texture);
		HEARTH_ASSERT(vulkanSampler && entry, "SetTextureSampler on a dead texture or sampler");
		if (!vulkanSampler || !entry)
			return;
		const VkImageLayout layout = ToVkLayout(sampledIn);
		if (entry->Owned)
		{
			entry->Owned->SetSampler(vulkanSampler->GetHandle(), layout);
		}
		else if (entry->View)
		{
			WriteTextureDescriptor(entry->View->BindlessIndex, entry->View->View, vulkanSampler->GetHandle(), layout);
		}
		else if (entry->Wrapped && entry->Wrapped->GetView() != VK_NULL_HANDLE)
		{
			WriteTextureDescriptor(entry->Wrapped->GetBindlessIndex(), entry->Wrapped->GetView(), vulkanSampler->GetHandle(), layout);
		}
	}

	uint32_t VulkanRhiDevice::GetBindlessIndex(TextureHandle handle)
	{
		if (const VulkanTextureEntry* entry = m_Textures.Get(handle))
		{
			// Barrier-only adoptions carry the ~0u sentinel (no bindless
			// slot) - never hand it to a caller.
			uint32_t index = entry->GetBindlessIndex();
			return index == ~0u ? 0 : index;
		}
		return 0;
	}

	uint32_t VulkanRhiDevice::PackedTextureIndex(TextureHandle texture, SamplerHandle sampler)
	{
		uint32_t value = 0;
		std::string error;
		ResourceSlot slot;
		slot.Kind = ResourceKind::TextureSet;
		ResourceBinding binding = ResourceBinding::Of(texture, sampler);
		return ResolveTexture(slot, binding, value, error) ? value : 0;
	}

	bool VulkanRhiDevice::ResolveTexture(const ResourceSlot& slot, const ResourceBinding& binding, uint32_t& value, std::string& error)
	{
		uint32_t index = ~0u;
		TextureDimension dimension = TextureDimension::Texture2D;
		bool depth = false;
		{
			std::shared_lock lock(m_Textures.Mutex);
			const VulkanTextureEntry* entry = m_Textures.GetResolvableNoLock(binding.Texture);
			if (!entry)
			{
				error = "no live texture";
				return false;
			}
			index = entry->GetBindlessIndex();
			if (entry->Owned)
			{
				dimension = entry->Owned->GetViewDimension();
				depth = entry->Owned->IsDepth();
			}
			else if (entry->View)
			{
				dimension = entry->View->Dimension;
				depth = entry->View->Parent->IsDepth();
			}
			else if (entry->Wrapped)
			{
				depth = entry->Wrapped->IsDepth();
			}
		}
		if (index >= kBindlessTextures)
		{
			error = "the texture has no bindless slot (an adopted image)";
			return false;
		}
		// A set entry is checked as a plain texture.
		const ResourceKind kind = slot.Kind == ResourceKind::TextureSet ? ResourceKind::Texture : slot.Kind;
		if (slot.Kind != ResourceKind::TextureSet && dimension != slot.Dimension)
		{
			error = std::string("a ") + DimensionName(dimension) + " texture on a " + DimensionName(slot.Dimension) + " slot";
			return false;
		}
		if (depth && kind == ResourceKind::Texture)
		{
			error = "a depth texture on a filterable slot (depth is TextureUnfilterable or ShadowTexture)";
			return false;
		}
		if (!depth && kind == ResourceKind::ShadowTexture)
		{
			error = "a colour texture on a shadow slot";
			return false;
		}
		uint32_t samplerIndex = 0;
		VkSampler samplerObject = VK_NULL_HANDLE;
		if (IsValid(binding.Sampler))
		{
			std::shared_lock lock(m_Samplers.Mutex);
			const VulkanSampler* sampler = m_Samplers.GetNoLock(binding.Sampler);
			if (!sampler)
			{
				error = "no live sampler";
				return false;
			}
			if (sampler->IsComparison() != (kind == ResourceKind::ShadowTexture))
			{
				error = kind == ResourceKind::ShadowTexture ? "a shadow slot needs a comparison sampler" : "a comparison sampler on a plain slot";
				return false;
			}
			samplerIndex = sampler->GetIndex();
			samplerObject = sampler->GetHandle();
		}
		else
		{
			// The texture's own sampler (its TextureDesc's, or the one
			// SetTextureSampler gave it).
			const uint32_t record = m_TextureDefaultSampler[index].load(std::memory_order_relaxed);
			if (((record & kDefaultSamplerCompares) != 0) != (kind == ResourceKind::ShadowTexture))
			{
				error = kind == ResourceKind::ShadowTexture ? "a shadow slot needs a comparison sampler (the texture's own does not compare)"
					: "the texture's own sampler compares, on a plain slot";
				return false;
			}
			samplerIndex = record & ~kDefaultSamplerCompares;
		}
		// The texture's own entry, or the pair's for another sampler.
		const uint32_t own = m_TextureDefaultSampler[index].load(std::memory_order_relaxed) & ~kDefaultSamplerCompares;
		value = samplerObject == VK_NULL_HANDLE || samplerIndex == own ? index : SamplerPairIndex(index, samplerIndex, samplerObject);
		return true;
	}

	bool VulkanRhiDevice::ResolveStorageTexture(const ResourceSlot& slot, const ResourceBinding& binding, uint32_t& value, std::string& error)
	{
		std::shared_lock lock(m_Textures.Mutex);
		const VulkanTextureEntry* entry = m_Textures.GetResolvableNoLock(binding.Texture);
		if (!entry)
		{
			error = "no live texture";
			return false;
		}
		if (!entry->Owned)
		{
			error = "a storage slot binds a texture the device made, not a view or an adopted image";
			return false;
		}
		const VulkanImage2D& image = *entry->Owned;
		if (image.GetStorageIndex() >= kBindlessStorageImages)
		{
			error = "the texture was made without TextureUsage::Storage (or is neither 2D nor 3D)";
			return false;
		}
		if (image.GetViewDimension() != slot.Dimension)
		{
			error = std::string("a ") + DimensionName(image.GetViewDimension()) + " texture on a " + DimensionName(slot.Dimension) + " storage slot";
			return false;
		}
		if (slot.StorageFormat == Format::Undefined || ToVkFormat(slot.StorageFormat) != image.GetFormat())
		{
			error = "the texture's format is not the storage slot's (format " + std::to_string((uint32_t)slot.StorageFormat) + ")";
			return false;
		}
		value = image.GetStorageIndex();
		return true;
	}

	bool VulkanRhiDevice::ResolveResource(const ResourceSlot& slot, const ResourceBinding& binding, uint32_t& value, std::string& error)
	{
		switch (slot.Kind)
		{
		case ResourceKind::Texture:
		case ResourceKind::TextureUnfilterable:
		case ResourceKind::ShadowTexture:
			return ResolveTexture(slot, binding, value, error);
		case ResourceKind::Buffer:
		case ResourceKind::BufferRW:
		{
			std::shared_lock lock(m_Buffers.Mutex);
			const VulkanBuffer* buffer = m_Buffers.GetResolvableNoLock(binding.Buffer);
			if (!buffer)
			{
				error = "no live buffer";
				return false;
			}
			if (buffer->GetBindlessIndex() >= kBindlessBuffers)
			{
				error = "the buffer was made without BufferUsage::Storage";
				return false;
			}
			value = buffer->GetBindlessIndex();
			return true;
		}
		case ResourceKind::TextureSet:
			// The entries' indices travel with the draw (ResourceSetEntry).
			value = 0;
			return true;
		case ResourceKind::StorageTexture:
			return ResolveStorageTexture(slot, binding, value, error);
		case ResourceKind::AccelerationStructure:
		{
			VulkanAccelerationStructure structure;
			if (!ResolveAccelerationStructure(binding.AccelerationStructure, structure) || !structure.TopLevel || structure.DescriptorIndex == ~0u)
			{
				error = "no live top level";
				return false;
			}
			value = structure.DescriptorIndex;
			return true;
		}
		}
		error = "an unknown slot kind";
		return false;
	}

	uint32_t VulkanRhiDevice::ResourceSetCapacity(const ResourceSlot&)
	{
		return kBindlessTextures;
	}

	uint32_t VulkanRhiDevice::ResourceSetEntry(TextureHandle texture, SamplerHandle sampler, uint32_t)
	{
		return PackedTextureIndex(texture, sampler);
	}

	bool VulkanRhiDevice::BeginRead(uint64_t size, PendingRead& read)
	{
		HEARTH_ASSERT(m_Vulkan.IsGameThread(), "a readback starts on the loop thread");
		VkBufferCreateInfo bufferInfo{};
		bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
		bufferInfo.size = std::max<uint64_t>(size, 4);
		bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
		VmaAllocationCreateInfo allocInfo{};
		allocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
		allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
		if (vmaCreateBuffer(m_Vulkan.GetAllocator(), &bufferInfo, &allocInfo, &read.Staging, &read.StagingAllocation, nullptr) != VK_SUCCESS)
			return false;
		read.Size = size;
		read.Commands = m_Vulkan.BeginOneOff();
		return true;
	}

	void VulkanRhiDevice::RefuseRead(TextureReadCallback done)
	{
		PendingRead read;
		read.Refused = true;
		read.TextureDone = std::move(done);
		m_PendingReads.push_back(std::move(read));
	}

	void VulkanRhiDevice::RefuseRead(BufferReadCallback done)
	{
		PendingRead read;
		read.Refused = true;
		read.BufferDone = std::move(done);
		m_PendingReads.push_back(std::move(read));
	}

	void VulkanRhiDevice::ReadTextureAsync(TextureHandle texture, TextureState current, TextureReadCallback done)
	{
		CopyTarget source;
		if (!GetCopyTarget(texture, source) || (source.Dimension != TextureDimension::Texture2D && source.Dimension != TextureDimension::Cube
													&& source.Dimension != TextureDimension::Texture2DArray && source.Dimension != TextureDimension::CubeArray))
		{
			HEARTH_LOG_ERROR(::hearth::LogVulkan, "ReadTextureAsync: not a live 2D, cube or array texture - refused");
			RefuseRead(std::move(done));
			return;
		}
		// A texture reads its first layer; a view must be a 2D one.
		bool isView = false;
		{
			std::shared_lock lock(m_Textures.Mutex);
			const VulkanTextureEntry* entry = m_Textures.GetResolvableNoLock(texture);
			isView = entry && entry->View;
		}
		if (isView && source.Dimension != TextureDimension::Texture2D)
		{
			HEARTH_LOG_ERROR(::hearth::LogVulkan, "ReadTextureAsync: a {} view is read through a 2D view of one layer - refused", DimensionName(source.Dimension));
			RefuseRead(std::move(done));
			return;
		}
		PendingRead read;
		const uint64_t size = BlockOf(source.Format).LevelBytes(source.Width, source.Height);
		if (size == 0 || !BeginRead(size, read))
		{
			RefuseRead(std::move(done));
			return;
		}
		read.Width = source.Width;
		read.Height = source.Height;
		read.TextureDone = std::move(done);
		const VkImageSubresourceRange range = { source.Aspect, source.BaseMip, 1, source.BaseLayer, 1 };
		const auto barrier = [&](VkImageLayout fromLayout, VkPipelineStageFlags2 fromStage, VkAccessFlags2 fromAccess, VkImageLayout toLayout,
								 VkPipelineStageFlags2 toStage, VkAccessFlags2 toAccess) {
			VkImageMemoryBarrier2 b{};
			b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
			b.srcStageMask = fromStage;
			b.srcAccessMask = fromAccess;
			b.dstStageMask = toStage;
			b.dstAccessMask = toAccess;
			b.oldLayout = fromLayout;
			b.newLayout = toLayout;
			b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			b.image = source.Image;
			b.subresourceRange = range;
			VkDependencyInfo dependency{};
			dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
			dependency.imageMemoryBarrierCount = 1;
			dependency.pImageMemoryBarriers = &b;
			vkCmdPipelineBarrier2(read.Commands, &dependency);
		};
		// Everything submitted before writes the texture first (ALL_COMMANDS
		// in, back to the state's own stages out).
		barrier(ToVkLayout(current), VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
		VkBufferImageCopy region{};
		region.imageSubresource = { source.Aspect, source.BaseMip, source.BaseLayer, 1 };
		region.imageExtent = { source.Width, source.Height, 1 };
		vkCmdCopyImageToBuffer(read.Commands, source.Image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, read.Staging, 1, &region);
		barrier(VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_NONE, ToVkLayout(current), ToVkStageMask(current),
			ToVkAccessMask(current));
		read.Value = m_Vulkan.SubmitOneOff(read.Commands);
		m_PendingReads.push_back(std::move(read));
	}

	void VulkanRhiDevice::ReadBufferAsync(BufferHandle buffer, uint64_t offset, uint64_t size, BufferReadCallback done)
	{
		const VkBuffer source = GetBufferHandle(buffer);
		const VulkanBuffer* entry = m_Buffers.Get(buffer);
		// A Readback buffer is read where it lies, once the work submitted
		// so far has finished.
		if (entry && entry->IsReadback() && size != 0 && offset + size <= entry->GetSize())
		{
			HEARTH_ASSERT(m_Vulkan.IsGameThread(), "a readback starts on the loop thread");
			PendingRead read;
			read.Direct = buffer;
			read.DirectOffset = offset;
			read.Size = size;
			read.Value = m_Vulkan.GetLastSubmittedValue();
			read.BufferDone = std::move(done);
			m_PendingReads.push_back(std::move(read));
			return;
		}
		if (source == VK_NULL_HANDLE || size == 0 || !entry || (entry->GetUsage() & VK_BUFFER_USAGE_TRANSFER_SRC_BIT) == 0)
		{
			HEARTH_LOG_ERROR(::hearth::LogVulkan, "ReadBufferAsync: not a live buffer made with BufferUsage::TransferSrc, or nothing to read - refused");
			RefuseRead(std::move(done));
			return;
		}
		PendingRead read;
		if (!BeginRead(size, read))
		{
			RefuseRead(std::move(done));
			return;
		}
		read.BufferDone = std::move(done);
		VkMemoryBarrier2 before{};
		before.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
		before.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
		before.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
		before.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
		before.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
		VkDependencyInfo dependency{};
		dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
		dependency.memoryBarrierCount = 1;
		dependency.pMemoryBarriers = &before;
		vkCmdPipelineBarrier2(read.Commands, &dependency);
		VkBufferCopy region{ offset, 0, size };
		vkCmdCopyBuffer(read.Commands, source, read.Staging, 1, &region);
		read.Value = m_Vulkan.SubmitOneOff(read.Commands);
		m_PendingReads.push_back(std::move(read));
	}

	void VulkanRhiDevice::Poll()
	{
		FinishPendingReads(false);
	}

	void VulkanRhiDevice::FinishPendingReads(bool shutdown)
	{
		if (m_PendingReads.empty())
			return;
		const uint64_t completed = m_Vulkan.GetCompletedTimelineValue();
		// Moved out first: a callback may start another read.
		std::vector<PendingRead> done;
		for (auto it = m_PendingReads.begin(); it != m_PendingReads.end();)
		{
			if (shutdown || it->Value <= completed)
			{
				done.push_back(std::move(*it));
				it = m_PendingReads.erase(it);
			}
			else
			{
				++it;
			}
		}
		for (PendingRead& read : done)
		{
			// At shutdown nothing is delivered: the program is going.
			std::vector<uint8_t> bytes;
			if (read.Refused)
			{
				if (!shutdown && read.TextureDone)
					read.TextureDone(false, {}, 0, 0);
				else if (!shutdown && read.BufferDone)
					read.BufferDone(false, {});
				continue;
			}
			const bool ok = !shutdown && read.Value <= completed;
			if (rhi::IsValid(read.Direct))
			{
				// Read in place: the buffer may have been destroyed meanwhile
				// (it still resolves while its retire entry waits).
				std::shared_lock lock(m_Buffers.Mutex);
				const VulkanBuffer* entry = m_Buffers.GetResolvableNoLock(read.Direct);
				if (ok && entry && entry->GetMappedData())
				{
					vmaInvalidateAllocation(m_Vulkan.GetAllocator(), entry->GetAllocation(), read.DirectOffset, read.Size);
					const auto* mapped = static_cast<const uint8_t*>(entry->GetMappedData()) + read.DirectOffset;
					bytes.assign(mapped, mapped + read.Size);
				}
				lock.unlock();
				if (shutdown)
					continue;
				const bool delivered = ok && bytes.size() == read.Size;
				read.BufferDone(delivered, std::move(bytes));
				continue;
			}
			if (ok)
			{
				vmaInvalidateAllocation(m_Vulkan.GetAllocator(), read.StagingAllocation, 0, VK_WHOLE_SIZE);
				void* mapped = nullptr;
				if (vmaMapMemory(m_Vulkan.GetAllocator(), read.StagingAllocation, &mapped) == VK_SUCCESS)
				{
					bytes.assign(static_cast<const uint8_t*>(mapped), static_cast<const uint8_t*>(mapped) + read.Size);
					vmaUnmapMemory(m_Vulkan.GetAllocator(), read.StagingAllocation);
				}
			}
			m_Vulkan.FreeOneOff(read.Commands);
			vmaDestroyBuffer(m_Vulkan.GetAllocator(), read.Staging, read.StagingAllocation);
			if (shutdown)
				continue;
			const bool delivered = ok && bytes.size() == read.Size;
			if (read.TextureDone)
				read.TextureDone(delivered, std::move(bytes), read.Width, read.Height);
			else if (read.BufferDone)
				read.BufferDone(delivered, std::move(bytes));
		}
	}

	DeviceLimits VulkanRhiDevice::GetLimits() const
	{
		DeviceLimits limits;
		limits.SampledTexturesPerStage = kBindlessTextures;
		limits.SamplersPerStage = kBindlessSamplers;
		limits.StorageBuffersPerStage = kBindlessBuffers;
		limits.StorageTexturesPerStage = kBindlessStorageImages;
		VkPhysicalDeviceProperties properties;
		vkGetPhysicalDeviceProperties(const_cast<VulkanDevice&>(m_Vulkan).GetPhysicalDevice(), &properties);
		limits.PushConstantBytes = properties.limits.maxPushConstantsSize;
		limits.LineFill = m_Vulkan.IsFillModeNonSolidSupported();
		return limits;
	}

	VideoMemory VulkanRhiDevice::GetVideoMemory() const
	{
		if (!m_Vulkan.IsMemoryBudgetSupported())
			return {};
		VkPhysicalDeviceMemoryBudgetPropertiesEXT budgets{};
		budgets.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
		VkPhysicalDeviceMemoryProperties2 properties{};
		properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
		properties.pNext = &budgets;
		vkGetPhysicalDeviceMemoryProperties2(const_cast<VulkanDevice&>(m_Vulkan).GetPhysicalDevice(), &properties);
		// The largest: a discrete GPU may have a small one the CPU writes too.
		const VkPhysicalDeviceMemoryProperties& memory = properties.memoryProperties;
		VmaBudget blocks[VK_MAX_MEMORY_HEAPS]{};
		vmaGetHeapBudgets(m_Vulkan.GetAllocator(), blocks);
		VideoMemory video;
		VkDeviceSize largest = 0;
		for (uint32_t heap = 0; heap < memory.memoryHeapCount; heap++)
			if ((memory.memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0 && memory.memoryHeaps[heap].size > largest)
			{
				largest = memory.memoryHeaps[heap].size;
				// The allocator keeps blocks it has emptied, which the driver
				// still counts: the next thing made goes there.
				const VkDeviceSize empty = blocks[heap].statistics.blockBytes - blocks[heap].statistics.allocationBytes;
				video = { budgets.heapUsage[heap] - std::min(budgets.heapUsage[heap], empty), budgets.heapBudget[heap] };
			}
		return video;
	}

	bool VulkanRhiDevice::SupportsFormat(Format format, TextureUsage usage) const
	{
		const VkFormat vkFormat = ToVkFormat(format);
		if (vkFormat == VK_FORMAT_UNDEFINED || format == Format::R32_UINT) // a vertex format, as on WebGPU
			return false;
		// A compressed family is sampled only with its device feature on,
		// whatever the format's own properties say.
		if (IsBlockCompressed(format))
		{
			const bool astc = format == Format::ASTC_4x4_UNORM || format == Format::ASTC_4x4_SRGB;
			if (!(astc ? m_Vulkan.IsTextureCompressionAstcSupported() : m_Vulkan.IsTextureCompressionBcSupported()))
				return false;
		}
		VkFormatProperties properties;
		vkGetPhysicalDeviceFormatProperties(const_cast<VulkanDevice&>(m_Vulkan).GetPhysicalDevice(), vkFormat, &properties);
		const VkFormatFeatureFlags features = properties.optimalTilingFeatures;
		const struct { TextureUsage Use; VkFormatFeatureFlags Needs; } kNeeds[] = {
			{ TextureUsage::Sampled, VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT },
			{ TextureUsage::ColorTarget, VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT },
			{ TextureUsage::DepthTarget, VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT },
			{ TextureUsage::CopySrc, VK_FORMAT_FEATURE_TRANSFER_SRC_BIT },
			{ TextureUsage::CopyDst, VK_FORMAT_FEATURE_TRANSFER_DST_BIT },
			{ TextureUsage::Storage, VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT },
		};
		for (const auto& need : kNeeds)
			if (HasUsage(usage, need.Use) && (features & need.Needs) != need.Needs)
				return false;
		return true;
	}

	// ---- Sampler / Shader / Pipeline ----------------------------------------------

	SamplerHandle VulkanRhiDevice::CreateSampler(const SamplerDesc& desc, const char* debugName)
	{
		HEARTH_ASSERT(m_Initialized, "RHI sampler created before the device");
		SamplerHandle handle = m_Samplers.Acquire();
		VulkanSampler* sampler = new VulkanSampler();
		sampler->Init(*this, desc, debugName ? debugName : "");
		m_Samplers.Publish(handle, std::unique_ptr<VulkanSampler>(sampler));
		return handle;
	}

	void VulkanRhiDevice::DestroySampler(SamplerHandle handle)
	{
		// The sampler itself is the cache's: only the handle goes.
		const bool samplerReleased = m_Samplers.Release(handle);
		HEARTH_ASSERT(samplerReleased, "destroying an invalid/stale RHI sampler");
	}

	ShaderHandle VulkanRhiDevice::CreateShader(std::span<const uint32_t> spirv, ShaderStage stage, const char* debugName, const ShaderIdentity* identity)
	{
		HEARTH_ASSERT(m_Initialized, "RHI shader created before the device");
		ShaderHandle handle = m_Shaders.Acquire();
		VulkanShaderModule* shader = new VulkanShaderModule();
		shader->Init(m_Vulkan, std::vector<uint32_t>(spirv.begin(), spirv.end()), ToVkStage(stage), debugName);
		if (identity)
		{
			shader->Identity = *identity;
			shader->HasIdentity = true;
		}
		m_Shaders.Publish(handle, std::unique_ptr<VulkanShaderModule>(shader));
		return handle;
	}

	Device::ShaderReloadResult VulkanRhiDevice::ReloadShader(std::string_view name, const ShaderDesc& desc)
	{
		const std::span<const uint32_t> spirv = desc.Spirv;
		HEARTH_ASSERT(m_Initialized, "RHI shader reloaded before the device");
		ShaderReloadResult result;
		const std::vector<uint32_t> code(spirv.begin(), spirv.end());

		std::vector<VulkanShaderModule*> changed;
		{
			std::shared_lock lock(m_Shaders.Mutex);
			for (auto& slot : m_Shaders.Slots)
			{
				if (!slot.Alive || !slot.Object || slot.Object->GetName() != name)
					continue;
				result.Matched++;
				if (slot.Object->GetSpirV() != code) // a reload source may resend unchanged SPIR-V
					changed.push_back(slot.Object.get());
			}
		}
		if (changed.empty())
			return result;

		// The CPU side builds the push block and binds the bindless array:
		// a shader that changed either needs that code changed too.
		const VulkanShaderReflectionInfo fresh = VulkanShaderReflection::Reflect(code);
		for (VulkanShaderModule* shader : changed)
		{
			const VulkanShaderReflectionInfo old = VulkanShaderReflection::Reflect(shader->GetSpirV());
			if (old.PushConstantSize != fresh.PushConstantSize)
			{
				result.Refusal = "its push-constant block changed (" + std::to_string(old.PushConstantSize) + " -> " +
				                 std::to_string(fresh.PushConstantSize) + " bytes)";
				return result;
			}
			if (old.HasCombinedImageSampler != fresh.HasCombinedImageSampler ||
			    (old.HasCombinedImageSampler && old.CombinedImageSamplerBinding != fresh.CombinedImageSamplerBinding))
			{
				result.Refusal = "its sampler binding changed";
				return result;
			}
		}

		// The new modules, then every cached pipeline baking a changed shader
		// rebuilt from its spec with them - nothing is swapped until all exist.
		std::vector<std::unique_ptr<VulkanShaderModule>> modules;
		std::unordered_map<const VulkanShaderModule*, VulkanShaderModule*> fresher;
		for (VulkanShaderModule* shader : changed)
		{
			auto module = std::make_unique<VulkanShaderModule>();
			module->Init(m_Vulkan, code, shader->GetStage(), std::string(name));
			fresher[shader] = module.get();
			modules.push_back(std::move(module));
		}
		struct Rebuilt
		{
			PipelineHandle Handle;
			VulkanPipeline Pipeline;
		};
		std::vector<Rebuilt> rebuilt;
		for (const auto& [key, entry] : m_PipelineCache)
		{
			auto vs = fresher.find(entry.Spec.VertexShader);
			auto fs = fresher.find(entry.Spec.FragmentShader);
			auto cs = fresher.find(entry.Spec.ComputeShader);
			if (vs == fresher.end() && fs == fresher.end() && cs == fresher.end())
				continue;
			VulkanPipelineSpec spec = entry.Spec;
			if (vs != fresher.end())
				spec.VertexShader = vs->second;
			if (fs != fresher.end())
				spec.FragmentShader = fs->second;
			if (cs != fresher.end())
				spec.ComputeShader = cs->second;
			Rebuilt r;
			r.Handle = entry.Handle;
			r.Pipeline.Init(m_Vulkan, spec, entry.Name, m_VkPipelineCache);
			rebuilt.push_back(std::move(r));
		}

		// The swap: each slot takes its new object, the old ones retire (the
		// in-flight frames may still reference them). The cache entries' specs
		// keep pointing at the slot objects, which now hold the new modules.
		for (size_t i = 0; i < changed.size(); i++)
		{
			changed[i]->SwapContents(*modules[i]);
			QueueShaderForDestruction(modules[i]->GetHandle());
		}
		for (Rebuilt& r : rebuilt)
		{
			VulkanPipeline* pipeline = m_Pipelines.Get(r.Handle);
			HEARTH_ASSERT(pipeline, "a cached pipeline without its slot");
			pipeline->SwapContents(r.Pipeline);
			QueuePipelineForDestruction(r.Pipeline.GetHandle(), r.Pipeline.GetLayout());
		}
		result.Shaders = (uint32_t)changed.size();
		result.Pipelines = (uint32_t)rebuilt.size();
		return result;
	}

	void VulkanRhiDevice::DestroyShader(ShaderHandle handle)
	{
		// Pipelines bake the shader modules in - evict every cached
		// pipeline referencing the dying shader first.
		std::vector<PipelineCacheKey> evict;
		for (const auto& [key, entry] : m_PipelineCache)
			if ((key.VertexShader.Index == handle.Index && key.VertexShader.Generation == handle.Generation) ||
				(key.FragmentShader.Index == handle.Index && key.FragmentShader.Generation == handle.Generation))
				evict.push_back(key);
		for (const PipelineCacheKey& key : evict)
			EvictPipelineEntry(key);

		if (VulkanShaderModule* shader = m_Shaders.Get(handle))
			QueueShaderForDestruction(shader->GetHandle());
		const bool shaderReleased = m_Shaders.Release(handle);
		HEARTH_ASSERT(shaderReleased, "destroying an invalid/stale RHI shader");
	}

	namespace {
		// A resource layout's part of a pipeline's cache key.
		void HashResourceLayout(blake3_hasher& hasher, const ResourceLayout& layout)
		{
			const uint32_t head[2] = { (uint32_t)layout.Slots.size(), layout.PushOffset };
			blake3_hasher_update(&hasher, head, sizeof(head));
			for (const ResourceSlot& slot : layout.Slots)
			{
				const uint32_t fields[3] = { (uint32_t)slot.Kind, (uint32_t)slot.Dimension, slot.Capacity };
				blake3_hasher_update(&hasher, fields, sizeof(fields));
			}
		}

		// The layout copied into the spec (the pipeline keeps it for
		// SetResources); its uints must fit the push range.
		void FillResourceSpec(VulkanPipelineSpec& spec, const ResourceLayout& layout, const char* debugName)
		{
			const uint32_t end = layout.PushOffset + 4u * (uint32_t)layout.Slots.size();
			const bool fits = layout.Slots.empty() || (layout.PushOffset % 4 == 0 && end <= spec.PushConstantSize);
			HEARTH_ASSERT(fits, "a pipeline's resource indices lie inside its push range (4-byte aligned)");
			if (!fits)
				HEARTH_LOG_ERROR(::hearth::LogVulkan, "pipeline '{}': {} resource slots at push offset {} need {} bytes, the push range has {}",
					debugName ? debugName : "", layout.Slots.size(), layout.PushOffset, end, spec.PushConstantSize);
			for (const ResourceSlot& slot : layout.Slots)
			{
				ResourceSlot copy = slot;
				copy.Name = nullptr;
				spec.ResourceSlots.push_back(copy);
				spec.ResourceNames.emplace_back(slot.Name ? slot.Name : "");
			}
			spec.ResourcePushOffset = layout.PushOffset;
		}
	} // namespace

	uint64_t VulkanRhiDevice::HashPipelineStateDesc(const PipelineStateDesc& desc)
	{
		blake3_hasher hasher;
		blake3_hasher_init(&hasher);
		auto feed = [&](const void* p, size_t n) { blake3_hasher_update(&hasher, p, n); };
		uint64_t vs = ((uint64_t)desc.VertexShader.Index << 32) | desc.VertexShader.Generation;
		uint64_t fs = ((uint64_t)desc.FragmentShader.Index << 32) | desc.FragmentShader.Generation;
		feed(&vs, sizeof(vs));
		feed(&fs, sizeof(fs));
		feed(&desc.VertexStride, sizeof(desc.VertexStride));
		for (const auto& attribute : desc.VertexAttributes)
		{
			uint32_t location = attribute.Location;
			uint32_t format = (uint32_t)attribute.PixelFormat;
			uint32_t offset = attribute.Offset;
			feed(&location, sizeof(location));
			feed(&format, sizeof(format));
			feed(&offset, sizeof(offset));
		}
		uint32_t blend = desc.EnableBlend ? 1u : 0u;
		uint32_t blendSrc = (uint32_t)desc.ColorBlendSrc;
		uint32_t blendDst = (uint32_t)desc.ColorBlendDst;
		uint32_t preserveAlpha = desc.PreserveDestinationAlpha ? 1u : 0u;
		uint32_t alphaSrc = (uint32_t)desc.AlphaBlendSrc;
		uint32_t alphaDst = (uint32_t)desc.AlphaBlendDst;
		uint32_t depthTest = desc.DepthTestEnable ? 1u : 0u;
		uint32_t depthWrite = desc.DepthWriteEnable ? 1u : 0u;
		uint32_t compareOp = (uint32_t)desc.DepthCompareOp;
		uint32_t polygonMode = (uint32_t)desc.PolygonMode;
		uint32_t colourCount = desc.ColorAttachmentCount;
		uint32_t depthFormat = (uint32_t)desc.DepthAttachmentFormat;
		feed(&blend, sizeof(blend));
		feed(&blendSrc, sizeof(blendSrc));
		feed(&blendDst, sizeof(blendDst));
		feed(&preserveAlpha, sizeof(preserveAlpha));
		feed(&alphaSrc, sizeof(alphaSrc));
		feed(&alphaDst, sizeof(alphaDst));
		feed(&depthTest, sizeof(depthTest));
		feed(&depthWrite, sizeof(depthWrite));
		feed(&compareOp, sizeof(compareOp));
		feed(&polygonMode, sizeof(polygonMode));
		feed(&colourCount, sizeof(colourCount));
		for (uint32_t i = 0; i < desc.ColorAttachmentCount; ++i)
		{
			uint32_t colourFormat = (uint32_t)desc.ColorAttachmentFormats[i];
			feed(&colourFormat, sizeof(colourFormat));
		}
		feed(&depthFormat, sizeof(depthFormat));
		feed(&desc.PushConstantSize, sizeof(desc.PushConstantSize));
		feed(&desc.PushConstantStages, sizeof(desc.PushConstantStages));
		HashResourceLayout(hasher, desc.Resources);
		uint8_t out[BLAKE3_OUT_LEN];
		blake3_hasher_finalize(&hasher, out, sizeof(out));
		uint64_t hash = 0;
		for (int i = 0; i < 8; i++)
			hash = (hash << 8) | out[i];
		return hash;
	}

	PipelineHandle VulkanRhiDevice::CreatePipeline(const PipelineStateDesc& desc, const char* debugName)
	{
		HEARTH_ASSERT(m_Initialized, "RHI pipeline created before the device");

		// The cache lookup - keyed by (state hash, vertex shader handle,
		// fragment shader handle). A hit returns the cached pipeline
		// (refcounted); a miss creates one through the driver's
		// VkPipelineCache.
		PipelineCacheKey key;
		key.StateHash = HashPipelineStateDesc(desc);
		key.VertexShader = desc.VertexShader;
		key.FragmentShader = desc.FragmentShader;
		auto cached = m_PipelineCache.find(key);
		if (cached != m_PipelineCache.end())
		{
			cached->second.RefCount++;
			return cached->second.Handle;
		}

		VulkanPipelineSpec spec;
		spec.VertexShader = m_Shaders.Get(desc.VertexShader);
		spec.FragmentShader = m_Shaders.Get(desc.FragmentShader);
		spec.VertexStride = desc.VertexStride;
		for (const auto& attribute : desc.VertexAttributes)
			spec.VertexAttributes.push_back({ attribute.Location, ToVkFormat(attribute.PixelFormat), attribute.Offset });
		spec.EnableBlend = desc.EnableBlend;
		spec.ColorBlendSrc = ToVkBlendFactor(desc.ColorBlendSrc);
		spec.ColorBlendDst = ToVkBlendFactor(desc.ColorBlendDst);
		spec.PreserveDestinationAlpha = desc.PreserveDestinationAlpha;
		spec.AlphaBlendSrc = ToVkBlendFactor(desc.AlphaBlendSrc);
		spec.AlphaBlendDst = ToVkBlendFactor(desc.AlphaBlendDst);
		spec.DepthTestEnable = desc.DepthTestEnable;
		spec.DepthWriteEnable = desc.DepthWriteEnable;
		spec.DepthCompareOp = ToVkCompareOp(desc.DepthCompareOp);
		spec.DepthBiasEnable = desc.DepthBiasEnable;
		spec.DepthBiasConstantFactor = desc.DepthBiasConstantFactor;
		spec.DepthBiasSlopeFactor = desc.DepthBiasSlopeFactor;
		spec.PolygonMode = ToVkPolygonMode(desc.PolygonMode);
		HEARTH_ASSERT(desc.ColorAttachmentCount <= PipelineStateDesc::kMaxColorAttachments,
			"pipeline colour-attachment count over the RHI maximum");
		spec.ColorAttachmentCount = desc.ColorAttachmentCount;
		for (uint32_t i = 0; i < desc.ColorAttachmentCount; ++i)
			spec.ColorAttachmentFormats[i] = ToVkFormat(desc.ColorAttachmentFormats[i]);
		spec.DepthAttachmentFormat = ToVkFormat(desc.DepthAttachmentFormat);
		spec.PushConstantSize = desc.PushConstantSize;
		spec.PushConstantStages = desc.PushConstantStages;
		FillResourceSpec(spec, desc.Resources, debugName);
		// Every RHI pipeline shares the global bindless set (set 0);
		// the layout is baked in implicitly - no PipelineStateDesc field.
		spec.DescriptorSetLayout = m_GlobalSetLayout;
		return FindOrCreateCachedPipeline(key, spec, debugName);
	}

	PipelineHandle VulkanRhiDevice::CreateComputePipeline(const ComputePipelineDesc& desc, const char* debugName)
	{
		HEARTH_ASSERT(m_Initialized, "RHI compute pipeline created before the device");
		// The key's vertex-shader slot holds the compute shader, so
		// DestroyShader's eviction and InvalidatePipelines match it as they
		// match a graphics pipeline's shaders; the tag keeps the hash apart
		// from any graphics state.
		blake3_hasher hasher;
		blake3_hasher_init(&hasher);
		const char tag[] = "compute";
		blake3_hasher_update(&hasher, tag, sizeof(tag));
		blake3_hasher_update(&hasher, &desc.PushConstantSize, sizeof(desc.PushConstantSize));
		HashResourceLayout(hasher, desc.Resources);
		uint8_t out[BLAKE3_OUT_LEN];
		blake3_hasher_finalize(&hasher, out, sizeof(out));
		PipelineCacheKey key;
		for (int i = 0; i < 8; i++)
			key.StateHash = (key.StateHash << 8) | out[i];
		key.VertexShader = desc.ComputeShader;

		VulkanPipelineSpec spec;
		spec.ComputeShader = m_Shaders.Get(desc.ComputeShader);
		HEARTH_ASSERT(spec.ComputeShader && spec.ComputeShader->GetStage() == VK_SHADER_STAGE_COMPUTE_BIT,
			"CreateComputePipeline needs a live compute shader");
		spec.PushConstantSize = desc.PushConstantSize;
		spec.PushConstantStages = VK_SHADER_STAGE_COMPUTE_BIT;
		FillResourceSpec(spec, desc.Resources, debugName);
		spec.DescriptorSetLayout = m_GlobalSetLayout;
		return FindOrCreateCachedPipeline(key, spec, debugName);
	}

	PipelineHandle VulkanRhiDevice::FindOrCreateCachedPipeline(const PipelineCacheKey& key, const VulkanPipelineSpec& spec, const char* debugName)
	{
		auto cached = m_PipelineCache.find(key);
		if (cached != m_PipelineCache.end())
		{
			cached->second.RefCount++;
			return cached->second.Handle;
		}

		PipelineHandle handle = m_Pipelines.Acquire();
		VulkanPipeline* pipeline = new VulkanPipeline();
		pipeline->Init(m_Vulkan, spec, debugName ? debugName : "", m_VkPipelineCache);
		m_Pipelines.Publish(handle, std::unique_ptr<VulkanPipeline>(pipeline));

		PipelineCacheEntry entry;
		entry.Handle = handle;
		entry.RefCount = 1;
		entry.Spec = spec;
		entry.Name = debugName ? debugName : "";
		m_PipelineCache.emplace(key, std::move(entry));
		return handle;
	}

	void VulkanRhiDevice::EvictPipelineEntry(const PipelineCacheKey& key)
	{
		auto it = m_PipelineCache.find(key);
		if (it == m_PipelineCache.end())
			return;
		const PipelineHandle handle = it->second.Handle;
		if (VulkanPipeline* pipeline = m_Pipelines.Get(handle))
			QueuePipelineForDestruction(pipeline->GetHandle(), pipeline->GetLayout());
		m_Pipelines.Release(handle);
		m_PipelineCache.erase(it);
	}

	void VulkanRhiDevice::DestroyPipeline(PipelineHandle handle)
	{
		// The refcounted cache path: the final destroy evicts the entry
		// (queueing the Vk objects + releasing the slot).
		for (auto it = m_PipelineCache.begin(); it != m_PipelineCache.end(); ++it)
		{
			if (it->second.Handle.Index == handle.Index && it->second.Handle.Generation == handle.Generation)
			{
				if (it->second.RefCount > 1)
				{
					it->second.RefCount--;
					return;
				}
				EvictPipelineEntry(it->first);
				return;
			}
		}

		if (VulkanPipeline* pipeline = m_Pipelines.Get(handle))
			QueuePipelineForDestruction(pipeline->GetHandle(), pipeline->GetLayout());
		const bool pipelineReleased = m_Pipelines.Release(handle);
		HEARTH_ASSERT(pipelineReleased, "destroying an invalid/stale RHI pipeline");
	}

	void VulkanRhiDevice::InvalidatePipelines(const ShaderSourceId& source)
	{
		std::vector<PipelineCacheKey> evict;
		for (const auto& [key, entry] : m_PipelineCache)
		{
			auto matchesAsset = [&](ShaderHandle handle) -> bool {
				VulkanShaderModule* shader = m_Shaders.Get(handle);
				return shader && shader->HasIdentity && shader->Identity.Source == source;
			};
			if (matchesAsset(key.VertexShader) || matchesAsset(key.FragmentShader))
				evict.push_back(key);
		}
		for (const PipelineCacheKey& key : evict)
			EvictPipelineEntry(key);
	}

	// ---- Command lists / queues / submit ------------------------------------------

	CommandListHandle VulkanRhiDevice::CreateCommandList(QueueHandle queue, uint32_t threadIndex)
	{
		HEARTH_ASSERT(m_Initialized, "RHI command list created before the device");
		HEARTH_ASSERT(threadIndex == 0, "command lists created through the Device interface record on thread 0");
		(void)queue;

		VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
		VkCommandBufferAllocateInfo allocInfo{};
		allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
		allocInfo.commandPool = m_Vulkan.GetCommandPool(0);
		allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
		allocInfo.commandBufferCount = 1;
		VulkanCheckResult(vkAllocateCommandBuffers(m_Vulkan.GetDevice(), &allocInfo, &commandBuffer),
			"vkAllocateCommandBuffers", __FILE__, __LINE__);

		CommandListHandle handle = m_CommandLists.Acquire();
		// The buffer comes from frame slot 0's thread-0 pool, so the list
		// records for slot 0 (no caller creates lists this way today; the
		// frame records through the per-job lists).
		m_CommandLists.Publish(handle, std::unique_ptr<VulkanCommandList>(new VulkanCommandList(this, commandBuffer, 0)));
		return handle;
	}

	void VulkanRhiDevice::DestroyCommandList(CommandListHandle handle)
	{
		const bool commandListReleased = m_CommandLists.Release(handle);
		HEARTH_ASSERT(commandListReleased, "destroying an invalid/stale RHI command list");
	}

	CommandList* VulkanRhiDevice::GetCommandList(CommandListHandle handle)
	{
		return m_CommandLists.Get(handle);
	}

	QueueHandle VulkanRhiDevice::GetQueue(QueueKind kind)
	{
		// All three kinds resolve to the single graphics queue.
		(void)kind;
		return m_GraphicsQueue;
	}

	uint64_t VulkanRhiDevice::Submit(QueueHandle queue, std::span<const CommandListHandle> commandLists,
		std::span<const TimelineWait> waits, std::span<const TimelineSignal> signals)
	{
		// A timeline submit. All queues resolve to the one graphics queue;
		// its timeline is the only semaphore waits/signals name, so
		// multiple entries collapse to the single largest value.
		// Every submit signals one fresh value (allocated here when the
		// caller passes none) and returns it.
		(void)queue;

		std::vector<VkCommandBuffer> buffers;
		buffers.reserve(commandLists.size());
		for (CommandListHandle handle : commandLists)
		{
			if (auto* list = m_CommandLists.Get(handle))
				buffers.push_back(list->GetCommandBuffer());
		}
		HEARTH_ASSERT(!buffers.empty(), "Submit requires at least one command list (v1)");

		uint64_t waitValue = 0;
		for (const TimelineWait& wait : waits)
			waitValue = std::max(waitValue, wait.Value);

		uint64_t signalValue = 0;
		for (const TimelineSignal& signal : signals)
			signalValue = std::max(signalValue, signal.Value);

		VkTimelineSemaphoreSubmitInfo timelineInfo{};
		timelineInfo.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
		timelineInfo.waitSemaphoreValueCount = waitValue != 0 ? 1u : 0u;
		timelineInfo.pWaitSemaphoreValues = &waitValue;
		timelineInfo.signalSemaphoreValueCount = 1u;
		timelineInfo.pSignalSemaphoreValues = &signalValue;

		VkSemaphore timelineSemaphore = m_Vulkan.GetTimelineSemaphore();
		// Timeline-semaphore waits must carry stage mask 0 (the wait is not
		// scoped to any pipeline stage).
		VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_NONE;

		VkSubmitInfo submitInfo{};
		submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
		submitInfo.pNext = &timelineInfo;
		submitInfo.waitSemaphoreCount = timelineInfo.waitSemaphoreValueCount;
		submitInfo.pWaitSemaphores = &timelineSemaphore;
		submitInfo.pWaitDstStageMask = &waitStage;
		submitInfo.commandBufferCount = (uint32_t)buffers.size();
		submitInfo.pCommandBuffers = buffers.data();
		submitInfo.signalSemaphoreCount = 1;
		submitInfo.pSignalSemaphores = &timelineSemaphore;

		// The value allocation + the vkQueueSubmit share one critical
		// section on the queue mutex: concurrent allocators (two windows'
		// frame submits, the upload batch) must execute in allocation
		// order (VUID-VkSubmitInfo-pSignalSemaphores-03242).
		{
			std::lock_guard queueLock(m_Vulkan.GetQueueMutex());
			if (signalValue == 0)
				signalValue = m_Vulkan.AllocateTimelineValue();
			else
			{
				// An explicit signal must outrun every wait in this submit
				// (the same semaphore is both waited and signalled) and
				// keep the device's allocator monotonic for later submits.
				HEARTH_ASSERT(signalValue > waitValue, "a submit must signal past every timeline value it waits on");
				m_Vulkan.AdvanceTimelineValue(signalValue);
			}
			VulkanCheckResult(vkQueueSubmit(m_Vulkan.GetGraphicsQueue(), 1, &submitInfo, VK_NULL_HANDLE),
				"vkQueueSubmit", __FILE__, __LINE__);
		}
		return signalValue;
	}

	void VulkanRhiDevice::WaitIdle()
	{
		if (m_Initialized)
		{
			// Scope the device-wait under the queue mutex (live submit
			// threads on the same queue - the wait covers ONLY this).
			std::lock_guard queueLock(m_Vulkan.GetQueueMutex());
			vkDeviceWaitIdle(m_Vulkan.GetDevice());
		}
	}

	SwapchainHandle VulkanRhiDevice::CreateSwapchain(void* window)
	{
		// Wraps a per-window swapchain (timeline-paced, no per-frame
		// fences). The program's window frame may instead drive its frame
		// loop through its own VulkanSwapchain instance; this is the RHI's
		// handle-owned form of per-window swapchain state.
		EnsureDevice((hearth::platform::Window*)window);
		SwapchainHandle handle = m_Swapchains.Acquire();
		m_Swapchains.Publish(handle, std::make_unique<VulkanSwapchain>());
		m_Swapchains.Get(handle)->Init(m_Vulkan, *this, (hearth::platform::Window*)window);
		return handle;
	}

	void VulkanRhiDevice::DestroySwapchain(SwapchainHandle handle)
	{
		if (VulkanSwapchain* swapchain = m_Swapchains.Get(handle))
			swapchain->Shutdown();
		m_Swapchains.Release(handle);
	}

	// ---- Internal handle resolution ------------------------------------------------

	VkBuffer VulkanRhiDevice::GetBufferHandle(BufferHandle handle) const
	{
		// The field read happens under the table's shared lock: the wrapper
		// may be freed by a concurrent loop-thread Release the instant the
		// lock drops (the record workers read these during record).
		// A Retiring slot still resolves (the record of a frame that drew it
		// may run after its owner died).
		std::shared_lock lock(m_Buffers.Mutex);
		if (const VulkanBuffer* buffer = m_Buffers.GetResolvableNoLock(handle))
			return buffer->GetHandle();
		return VK_NULL_HANDLE;
	}

	bool VulkanRhiDevice::IsDepthTexture(TextureHandle handle) const
	{
		std::shared_lock lock(m_Textures.Mutex);
		if (const VulkanTextureEntry* entry = m_Textures.GetResolvableNoLock(handle))
		{
			if (entry->Owned)
				return entry->Owned->IsDepth();
			if (entry->View)
				return entry->View->Parent->IsDepth();
			if (entry->Wrapped)
				return entry->Wrapped->IsDepth();
		}
		return false;
	}

	VkImage VulkanRhiDevice::GetTextureImage(TextureHandle handle) const
	{
		// Wrapped entries carry no owned image (the caller owns it) - but the
		// adopted image is recorded so barrier targets resolve through the
		// same handle. Read under the table's shared lock.
		std::shared_lock lock(m_Textures.Mutex);
		if (const VulkanTextureEntry* entry = m_Textures.GetResolvableNoLock(handle))
		{
			if (entry->Owned)
				return entry->Owned->GetImage();
			if (entry->Wrapped)
				return entry->Wrapped->GetImage();
			if (entry->View)
				return entry->View->Parent->GetImage();
		}
		return VK_NULL_HANDLE;
	}

	VkSampler VulkanRhiDevice::GetSampler(SamplerHandle handle) const
	{
		std::shared_lock lock(m_Samplers.Mutex);
		const VulkanSampler* sampler = m_Samplers.GetNoLock(handle);
		return sampler ? sampler->GetHandle() : VK_NULL_HANDLE;
	}

	VkImageView VulkanRhiDevice::GetTextureView(TextureHandle handle) const
	{
		std::shared_lock lock(m_Textures.Mutex);
		if (const VulkanTextureEntry* entry = m_Textures.GetResolvableNoLock(handle))
		{
			if (entry->Owned)
				return entry->Owned->GetImageView();
			if (entry->View)
				return entry->View->View;
			if (entry->Wrapped)
				return entry->Wrapped->GetView();
		}
		return VK_NULL_HANDLE;
	}

	bool VulkanRhiDevice::GetCopyTarget(TextureHandle handle, CopyTarget& target) const
	{
		std::shared_lock lock(m_Textures.Mutex);
		const VulkanTextureEntry* entry = m_Textures.GetResolvableNoLock(handle);
		if (!entry || (!entry->Owned && !entry->View))
			return false;
		const VulkanImage2D& image = entry->Owned ? *entry->Owned : *entry->View->Parent;
		target.Image = image.GetImage();
		target.Aspect = image.IsDepth() ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
		target.Format = image.GetFormat();
		if (entry->View)
		{
			target.BaseMip = entry->View->Range.baseMipLevel;
			target.BaseLayer = entry->View->Range.baseArrayLayer;
			target.Width = entry->View->Width;
			target.Height = entry->View->Height;
			target.Dimension = entry->View->Dimension;
		}
		else
		{
			target.Width = image.GetWidth();
			target.Height = image.GetHeight();
			target.Dimension = image.GetViewDimension();
			target.Depth = image.GetVolumeDepth();
		}
		return true;
	}

	VkExtent2D VulkanRhiDevice::GetTextureSize(TextureHandle handle) const
	{
		std::shared_lock lock(m_Textures.Mutex);
		if (const VulkanTextureEntry* entry = m_Textures.GetResolvableNoLock(handle))
		{
			if (entry->Owned)
				return { entry->Owned->GetWidth(), entry->Owned->GetHeight() };
			if (entry->View)
				return { entry->View->Width, entry->View->Height };
			if (entry->Wrapped)
				return { entry->Wrapped->GetWidth(), entry->Wrapped->GetHeight() };
		}
		return { 1, 1 };
	}

	bool VulkanRhiDevice::GetTextureViewRange(TextureHandle handle, VkImageSubresourceRange& range) const
	{
		std::shared_lock lock(m_Textures.Mutex);
		if (const VulkanTextureEntry* entry = m_Textures.GetResolvableNoLock(handle); entry && entry->View)
		{
			range = entry->View->Range;
			return true;
		}
		return false;
	}

	VkPipeline VulkanRhiDevice::GetPipelineHandle(PipelineHandle handle) const
	{
		std::shared_lock lock(m_Pipelines.Mutex);
		if (const VulkanPipeline* pipeline = m_Pipelines.GetNoLock(handle))
			return pipeline->GetHandle();
		return VK_NULL_HANDLE;
	}

	VkPipelineBindPoint VulkanRhiDevice::GetPipelineBindPoint(PipelineHandle handle) const
	{
		std::shared_lock lock(m_Pipelines.Mutex);
		if (const VulkanPipeline* pipeline = m_Pipelines.GetNoLock(handle))
			return pipeline->GetBindPoint();
		return VK_PIPELINE_BIND_POINT_GRAPHICS;
	}

	VkPipelineLayout VulkanRhiDevice::GetPipelineLayout(PipelineHandle handle) const
	{
		std::shared_lock lock(m_Pipelines.Mutex);
		if (const VulkanPipeline* pipeline = m_Pipelines.GetNoLock(handle))
			return pipeline->GetLayout();
		return VK_NULL_HANDLE;
	}

} // namespace hearth::rhi
