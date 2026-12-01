#include "hearth/rhi/vulkan/VulkanPipeline.h"

namespace hearth::rhi {

	void VulkanPipeline::Init(VulkanDevice& device, const VulkanPipelineSpec& spec, const std::string& debugName,
	                          VkPipelineCache cache)
	{
		m_Device = &device;
		m_ResourceSlots = spec.ResourceSlots;
		m_ResourceNames = spec.ResourceNames;
		m_ResourcePushOffset = spec.ResourcePushOffset;
		m_PushConstantStages = spec.PushConstantStages;

		// A single push-constant range. Stage flags default to VERTEX_BIT;
		// a pipeline may set VERTEX_BIT | FRAGMENT_BIT so the fragment stage
		// can read a value (a discard mode, say) at an offset past the
		// vertex mat4 (see VulkanPipeline.h). One range (never two) avoids the
		// overlapping-range push VUID (VUID-vkCmdPushConstants-offset-01796)
		// that two per-stage ranges sharing byte 0 would trigger.
		VkPushConstantRange pushConstantRange{};
		pushConstantRange.stageFlags = spec.PushConstantStages;
		pushConstantRange.offset = 0;
		pushConstantRange.size = spec.PushConstantSize;

		VkPipelineLayoutCreateInfo layoutCreateInfo{};
		layoutCreateInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
		layoutCreateInfo.setLayoutCount = spec.DescriptorSetLayout != VK_NULL_HANDLE ? 1u : 0u;
		layoutCreateInfo.pSetLayouts = &spec.DescriptorSetLayout;
		layoutCreateInfo.pushConstantRangeCount = spec.PushConstantSize > 0 ? 1u : 0u;
		layoutCreateInfo.pPushConstantRanges = &pushConstantRange;

		VK_CHECK(vkCreatePipelineLayout(device.GetDevice(), &layoutCreateInfo, nullptr, &m_Layout));
		device.SetObjectName(VK_OBJECT_TYPE_PIPELINE_LAYOUT, (uint64_t)m_Layout, debugName + " Layout");

		if (spec.ComputeShader)
		{
			m_BindPoint = VK_PIPELINE_BIND_POINT_COMPUTE;
			VkComputePipelineCreateInfo computeInfo{};
			computeInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
			computeInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
			computeInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
			computeInfo.stage.module = spec.ComputeShader->GetHandle();
			computeInfo.stage.pName = "main";
			computeInfo.layout = m_Layout;
			VK_CHECK(vkCreateComputePipelines(device.GetDevice(), cache, 1, &computeInfo, nullptr, &m_Pipeline));
			device.SetObjectName(VK_OBJECT_TYPE_PIPELINE, (uint64_t)m_Pipeline, debugName);
			return;
		}
		m_BindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;

		VkPipelineShaderStageCreateInfo stages[2] = {};
		stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
		stages[0].stage = spec.VertexShader->GetStage();
		stages[0].module = spec.VertexShader->GetHandle();
		stages[0].pName = "main";
		stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
		stages[1].stage = spec.FragmentShader->GetStage();
		stages[1].module = spec.FragmentShader->GetHandle();
		stages[1].pName = "main";

		VkVertexInputBindingDescription bindingDescription{};
		bindingDescription.binding = 0;
		bindingDescription.stride = spec.VertexStride;
		bindingDescription.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

		std::vector<VkVertexInputAttributeDescription> attributeDescriptions(spec.VertexAttributes.size());
		for (size_t i = 0; i < spec.VertexAttributes.size(); i++)
		{
			attributeDescriptions[i].location = spec.VertexAttributes[i].Location;
			attributeDescriptions[i].binding = 0;
			attributeDescriptions[i].format = spec.VertexAttributes[i].Format;
			attributeDescriptions[i].offset = spec.VertexAttributes[i].Offset;
		}

		VkPipelineVertexInputStateCreateInfo vertexInputState{};
		vertexInputState.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
		vertexInputState.vertexBindingDescriptionCount = 1;
		vertexInputState.pVertexBindingDescriptions = &bindingDescription;
		vertexInputState.vertexAttributeDescriptionCount = (uint32_t)attributeDescriptions.size();
		vertexInputState.pVertexAttributeDescriptions = attributeDescriptions.data();

		VkPipelineInputAssemblyStateCreateInfo inputAssemblyState{};
		inputAssemblyState.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
		inputAssemblyState.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

		// Viewport/scissor are dynamic state (set per frame via vkCmdSetViewport/
		// vkCmdSetScissor) so the pipeline doesn't need rebuilding on resize.
		VkPipelineViewportStateCreateInfo viewportState{};
		viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
		viewportState.viewportCount = 1;
		viewportState.scissorCount = 1;

		VkPipelineRasterizationStateCreateInfo rasterizationState{};
		rasterizationState.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
		rasterizationState.polygonMode = spec.PolygonMode;
		// No culling: this is a flat, camera facing 2D quad test, not worth
		// tying correctness to getting winding order exactly right.
		rasterizationState.cullMode = VK_CULL_MODE_NONE;
		rasterizationState.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
		rasterizationState.lineWidth = 1.0f;
		// The local shadow caster's hardware slope-scaled bias (the
		// values are dynamic state).
		rasterizationState.depthBiasEnable = spec.DepthBiasEnable ? VK_TRUE : VK_FALSE;
		rasterizationState.depthBiasConstantFactor = spec.DepthBiasConstantFactor;
		rasterizationState.depthBiasSlopeFactor = spec.DepthBiasSlopeFactor;

		VkPipelineMultisampleStateCreateInfo multisampleState{};
		multisampleState.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
		multisampleState.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

		VkPipelineDepthStencilStateCreateInfo depthStencilState{};
		depthStencilState.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
		depthStencilState.depthTestEnable = spec.DepthTestEnable ? VK_TRUE : VK_FALSE;
		depthStencilState.depthWriteEnable = spec.DepthWriteEnable ? VK_TRUE : VK_FALSE;
		depthStencilState.depthCompareOp = spec.DepthCompareOp;

		VkPipelineColorBlendAttachmentState blendAttachment{};
		blendAttachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
		blendAttachment.blendEnable = spec.EnableBlend ? VK_TRUE : VK_FALSE;
		if (spec.EnableBlend)
		{
			// The colour factors come from the spec (alpha blend by default;
			// the PBR lighting passes pass One/One for additive accumulation
			// into SceneColor).
			blendAttachment.srcColorBlendFactor = spec.ColorBlendSrc;
			blendAttachment.dstColorBlendFactor = spec.ColorBlendDst;
			blendAttachment.colorBlendOp = VK_BLEND_OP_ADD;
			if (spec.PreserveDestinationAlpha)
			{
				// Leave the destination alpha untouched (outline composite):
				// the colour still blends normally, but the alpha channel of
				// the already-rendered opaque display target stays 1.0, so
				// the UI layer's own SRC_ALPHA blending of that texture doesn't show
				// the window background through the non-outline pixels.
				blendAttachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
				blendAttachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
			}
			else
			{
				blendAttachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
				blendAttachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
			}
			blendAttachment.alphaBlendOp = VK_BLEND_OP_ADD;
		}

		// One blend state per colour attachment (the G-buffer pass is count
		// 4; single-colour pipelines stay count 1).
		const uint32_t colourCount = spec.ColorAttachmentCount;
		std::vector<VkPipelineColorBlendAttachmentState> blendAttachments(colourCount, blendAttachment);

		VkPipelineColorBlendStateCreateInfo colorBlendState{};
		colorBlendState.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
		colorBlendState.attachmentCount = colourCount;
		colorBlendState.pAttachments = blendAttachments.data();

		VkDynamicState dynamicStates[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS };
		VkPipelineDynamicStateCreateInfo dynamicState{};
		dynamicState.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
		// The depth-bias state is only dynamic for the pipelines that use
		// it (the local shadow caster); the rest keep viewport/scissor.
		dynamicState.dynamicStateCount = spec.DepthBiasEnable ? 3u : 2u;
		dynamicState.pDynamicStates = dynamicStates;

		// No VkRenderPass/VkFramebuffer, this pipeline is built against the
		// dynamic rendering attachment formats directly (VK_KHR_dynamic_rendering
		// is core in 1.3).
		VkPipelineRenderingCreateInfo renderingCreateInfo{};
		renderingCreateInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
		renderingCreateInfo.colorAttachmentCount = spec.ColorAttachmentCount;
		renderingCreateInfo.pColorAttachmentFormats = spec.ColorAttachmentFormats;
		renderingCreateInfo.depthAttachmentFormat = spec.DepthAttachmentFormat;

		VkGraphicsPipelineCreateInfo pipelineCreateInfo{};
		pipelineCreateInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
		pipelineCreateInfo.pNext = &renderingCreateInfo;
		pipelineCreateInfo.stageCount = 2;
		pipelineCreateInfo.pStages = stages;
		pipelineCreateInfo.pVertexInputState = &vertexInputState;
		pipelineCreateInfo.pInputAssemblyState = &inputAssemblyState;
		pipelineCreateInfo.pViewportState = &viewportState;
		pipelineCreateInfo.pRasterizationState = &rasterizationState;
		pipelineCreateInfo.pMultisampleState = &multisampleState;
		pipelineCreateInfo.pDepthStencilState = &depthStencilState;
		pipelineCreateInfo.pColorBlendState = &colorBlendState;
		pipelineCreateInfo.pDynamicState = &dynamicState;
		pipelineCreateInfo.layout = m_Layout;

		VK_CHECK(vkCreateGraphicsPipelines(device.GetDevice(), cache, 1, &pipelineCreateInfo, nullptr, &m_Pipeline));
		device.SetObjectName(VK_OBJECT_TYPE_PIPELINE, (uint64_t)m_Pipeline, debugName);
	}

	void VulkanPipeline::Shutdown()
	{
		if (m_Pipeline != VK_NULL_HANDLE)
			vkDestroyPipeline(m_Device->GetDevice(), m_Pipeline, nullptr);
		if (m_Layout != VK_NULL_HANDLE)
			vkDestroyPipelineLayout(m_Device->GetDevice(), m_Layout, nullptr);

		m_Pipeline = VK_NULL_HANDLE;
		m_Layout = VK_NULL_HANDLE;
	}

}
