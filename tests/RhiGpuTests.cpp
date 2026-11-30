// The GPU layer on a real device (Mesa's lavapipe in CI): an offscreen
// device with no surface, driven the way a program's window frame drives
// it - a window slot claimed, the descriptor log applied at each slot's
// record start, the retire queue drained at the frame's end.

#include "hearth/rhi/RenderGraph.h"
#include "hearth/rhi/vulkan/VulkanDevice.h"
#include "hearth/rhi/vulkan/VulkanRhiDevice.h"
#include "hearth/rhi/vulkan/VulkanWindowContext.h"

#include "hamr/test.h"

#include "shaders/rhi_selftest_compare.frag.h"
#include "shaders/rhi_selftest_fill.comp.h"
#include "shaders/rhi_selftest_fullscreen.vert.h"

#include <span>
#include <vector>

namespace hearth::rhi_gpu_tests {

	using namespace hearth::rhi;

	// The program's window, as the device sees it: one window, the main one.
	class TestWindow final : public VulkanWindowContext
	{
	public:
		uint32_t Slot = 0;
		bool IsMainWindow() const override { return true; }
		uint32_t GetCurrentFrameSlot() const override { return Slot; }
	};

	// An offscreen device with one window slot, torn down in order.
	class Gpu
	{
	public:
		Gpu()
		{
			Rhi.SetPipelineCacheFile("");
			Rhi.EnsureDevice(nullptr);
			VulkanDevice& vulkan = *Rhi.GetVulkan();
			SlotBase = vulkan.AllocateWindowSlot(&Window);
			Rhi.NoteSlotExpected(SlotBase);
			vulkan.SetMainContext(&Window);
			BeginFrame(0);
		}

		~Gpu()
		{
			Rhi.WaitIdle();
			VulkanDevice& vulkan = *Rhi.GetVulkan();
			vulkan.ClearMainContext(&Window);
			vulkan.ReleaseWindowSlot(SlotBase);
			Rhi.ShutdownDevice();
		}

		// A frame's record start on the window's slot for `frame`: the slot's
		// reset is noted and its bindless set brought up to date.
		void BeginFrame(uint32_t frame)
		{
			Window.Slot = SlotBase + frame % VulkanDevice::FramesInFlight;
			Rhi.NoteSlotReset(Window.Slot);
			Rhi.ApplyDescriptorLog(Window.Slot);
		}

		// Records `record` into one submission and waits for it.
		template <typename Record>
		void Submit(Record record)
		{
			VulkanDevice& vulkan = *Rhi.GetVulkan();
			VkCommandBuffer commands = vulkan.BeginSingleTimeCommands();
			{
				VulkanCommandList list(&Rhi, commands, Window.Slot);
				record(list);
			}
			vulkan.EndSingleTimeCommands(commands);
		}

		VulkanRhiDevice Rhi;
		TestWindow Window;
		uint32_t SlotBase = 0;
	};

	constexpr uint32_t kCount = 1000;

	TEST_CASE("rhi gpu: a compute dispatch fills a storage buffer through the render graph, read back on the host")
	{
		Gpu gpu;
		VulkanRhiDevice& device = gpu.Rhi;

		const ShaderHandle shader = device.CreateShader(std::span<const uint32_t>(kRhiSelftestFillSpirv), ShaderStage::Compute, "rhi_selftest_fill.comp");
		ComputePipelineDesc desc;
		desc.ComputeShader = shader;
		desc.PushConstantSize = 2 * sizeof(uint32_t);
		const size_t cacheBefore = device.GetPipelineCacheSize();
		const PipelineHandle pipeline = device.CreateComputePipeline(desc, "fill");
		// The pipeline cache gives the same desc the same pipeline.
		const PipelineHandle again = device.CreateComputePipeline(desc, "fill (hit)");
		CHECK(again.Index == pipeline.Index);
		CHECK(again.Generation == pipeline.Generation);
		CHECK(device.GetPipelineCacheSize() == cacheBefore + 1);
		CHECK(device.GetPipelineBindPoint(pipeline) == VK_PIPELINE_BIND_POINT_COMPUTE);
		device.DestroyPipeline(again);

		BufferDesc bufferDesc;
		bufferDesc.Size = kCount * sizeof(uint32_t);
		bufferDesc.HostVisible = true;
		bufferDesc.Usage = BufferUsage::Storage;
		const BufferHandle buffer = device.CreateBuffer(bufferDesc, "fill target");
		const std::vector<uint32_t> zeros(kCount, 0u);
		device.SetBufferData(buffer, zeros.data(), bufferDesc.Size);
		const uint32_t bindlessIndex = device.AllocateBindlessBufferIndex();
		device.WriteBindlessBuffer(bindlessIndex, buffer);
		// The write reaches the slot's set at its next record start.
		gpu.BeginFrame(1);
		gpu.BeginFrame(2);

		// The dispatch writes the buffer; a declaration-only pass hands it
		// to the host (the readback's barrier).
		rg::TransientTexturePool pool;
		rg::RenderGraph graph(pool);
		const rg::RGBuffer target = graph.ImportBuffer(buffer, BufferState::Undefined);
		auto& fill = graph.AddPass("Fill");
		fill.Write(target, BufferState::ComputeWrite);
		fill.SetExecute([=](CommandList& list, const rg::PassResources&) {
			const uint32_t push[2] = { bindlessIndex, kCount };
			list.BindPipeline(pipeline);
			list.BindGlobalSet();
			list.PushConstants(kPushStageCompute, 0, push, sizeof(push));
			list.Dispatch((kCount + 63) / 64, 1, 1);
		});
		auto& readback = graph.AddPass("Readback");
		readback.Write(target, BufferState::HostRead);
		graph.Compile();
		bool computeToHost = false;
		for (const auto& barrier : graph.GetCompiledBarriers())
			computeToHost |= barrier.IsBuffer && barrier.BufferFrom == BufferState::ComputeWrite && barrier.BufferTo == BufferState::HostRead;
		CHECK(computeToHost);

		gpu.Submit([&](VulkanCommandList& list) { graph.Execute(device, list); });

		const uint32_t* values = static_cast<const uint32_t*>(device.GetBufferMappedData(buffer));
		REQUIRE(values != nullptr);
		uint32_t wrong = 0;
		for (uint32_t i = 0; i < kCount; i++)
			if (values[i] != i * 3u + 7u)
				wrong++;
		CHECK(wrong == 0u);

		device.DestroyPipeline(pipeline);
		device.DestroyShader(shader);
		device.DestroyBuffer(buffer);
	}

	TEST_CASE("rhi gpu: a destroyed texture's bindless index stays live until the retire queue frees it")
	{
		Gpu gpu;
		VulkanRhiDevice& device = gpu.Rhi;

		TextureDesc desc;
		desc.Width = 4;
		desc.Height = 4;
		const std::vector<uint8_t> pixels(4 * 4 * 4, 0x80);
		const TextureHandle texture = device.CreateTexture(desc, pixels.data(), pixels.size(), "retired");
		const uint32_t index = device.GetBindlessIndex(texture);
		CHECK(index != 0u); // 0 is the null texture
		CHECK(device.IsBindlessIndexLive(index));

		// An in-flight frame may still sample it: the destroy only queues it.
		device.DestroyTexture(texture);
		device.DrainRetireQueue();
		CHECK(device.IsBindlessIndexLive(index));

		// Frames go by: each slot's record start resets it and applies the
		// tombstone write, and the frame's end drains the queue.
		for (uint32_t frame = 3; frame < 11; frame++)
		{
			gpu.BeginFrame(frame);
			device.DrainRetireQueue();
		}
		CHECK_FALSE(device.IsBindlessIndexLive(index));
	}

	TEST_CASE("rhi gpu: a comparison sampler compares a reference with a depth texel by its own operator")
	{
		Gpu gpu;
		VulkanRhiDevice& device = gpu.Rhi;
		constexpr uint32_t kSize = 4;

		// A depth target cleared to 1, read through a LESS and a GREATER
		// comparison sampler against 0.5: 0.5 < 1 holds, 0.5 > 1 does not.
		TextureDesc depthDesc;
		depthDesc.Width = kSize;
		depthDesc.Height = kSize;
		depthDesc.PixelFormat = Format::D32_SFLOAT;
		depthDesc.DepthTarget = true;
		const TextureHandle depth = device.CreateTexture(depthDesc, nullptr, 0, "compare depth");
		TextureDesc colourDesc;
		colourDesc.Width = kSize;
		colourDesc.Height = kSize;
		colourDesc.PixelFormat = Format::R8G8B8A8_UNORM;
		colourDesc.RenderTarget = true;
		const TextureHandle colour = device.CreateTexture(colourDesc, nullptr, 0, "compare results");

		const SamplerHandle less = device.CreateSampler({ .Linear = false, .Repeat = false, .CompareEnable = true, .Compare = CompareOp::Less }, "less");
		const SamplerHandle greater = device.CreateSampler({ .Linear = false, .Repeat = false, .CompareEnable = true, .Compare = CompareOp::Greater }, "greater");
		REQUIRE(device.GetSampler(less) != VK_NULL_HANDLE);
		REQUIRE(device.GetSampler(greater) != VK_NULL_HANDLE);
		const uint32_t lessIndex = device.AllocateBindlessTextureIndex();
		const uint32_t greaterIndex = device.AllocateBindlessTextureIndex();
		device.WriteTextureDescriptor(lessIndex, device.GetTextureView(depth), device.GetSampler(less), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		device.WriteTextureDescriptor(greaterIndex, device.GetTextureView(depth), device.GetSampler(greater), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		gpu.BeginFrame(1);
		gpu.BeginFrame(2);

		const ShaderHandle vertex = device.CreateShader(std::span<const uint32_t>(kRhiSelftestFullscreenSpirv), ShaderStage::Vertex, "rhi_selftest_fullscreen.vert");
		const ShaderHandle fragment = device.CreateShader(std::span<const uint32_t>(kRhiSelftestCompareSpirv), ShaderStage::Fragment, "rhi_selftest_compare.frag");
		PipelineStateDesc desc;
		desc.VertexShader = vertex;
		desc.FragmentShader = fragment;
		desc.EnableBlend = false;
		desc.ColorAttachmentFormats[0] = Format::R8G8B8A8_UNORM;
		desc.ColorAttachmentCount = 1;
		struct Push
		{
			uint32_t FirstIndex;
			uint32_t SecondIndex;
			float Reference;
		};
		desc.PushConstantSize = sizeof(Push);
		desc.PushConstantStages = kPushStageFragment;
		const PipelineHandle pipeline = device.CreatePipeline(desc, "compare");

		BufferDesc bufferDesc;
		bufferDesc.Size = kSize * kSize * 4;
		bufferDesc.HostVisible = true;
		bufferDesc.Usage = BufferUsage::TransferDst;
		const BufferHandle readback = device.CreateBuffer(bufferDesc, "compare readback");

		rg::TransientTexturePool pool;
		rg::RenderGraph graph(pool);
		const rg::RGTexture depthTarget = graph.Import(depth, TextureState::Undefined);
		const rg::RGTexture colourTarget = graph.Import(colour, TextureState::Undefined);
		const rg::RGBuffer readbackTarget = graph.ImportBuffer(readback, BufferState::Undefined);
		auto& clear = graph.AddPass("Clear depth");
		clear.Write(depthTarget, TextureState::DepthWrite);
		clear.SetExecute([=](CommandList& list, const rg::PassResources&) {
			AttachmentDesc attachments;
			attachments.ColorCount = 0;
			attachments.Depth = depth;
			attachments.LoadDepth = true;
			list.BeginRendering({ &attachments, 1 });
			list.EndRendering();
		});
		auto& compare = graph.AddPass("Compare");
		compare.Read(depthTarget, TextureState::DepthShaderRead);
		compare.Write(colourTarget, TextureState::RenderTarget);
		compare.SetExecute([=](CommandList& list, const rg::PassResources&) {
			AttachmentDesc attachments;
			attachments.Colors[0] = colour;
			attachments.ColorCount = 1;
			list.BeginRendering({ &attachments, 1 });
			list.SetViewport(0.0f, 0.0f, (float)kSize, (float)kSize, 0.0f, 1.0f);
			list.SetScissor(0, 0, kSize, kSize);
			list.BindPipeline(pipeline);
			list.BindGlobalSet();
			const Push push{ lessIndex, greaterIndex, 0.5f };
			list.PushConstants(kPushStageFragment, 0, &push, sizeof push);
			list.Draw(3, 1, 0, 0);
			list.EndRendering();
		});
		auto& copy = graph.AddPass("Copy");
		copy.Read(colourTarget, TextureState::TransferSrc);
		copy.Write(readbackTarget, BufferState::TransferDst);
		copy.SetExecute([=](CommandList& list, const rg::PassResources&) { list.CopyTextureToBuffer(colour, readback, kSize, kSize); });
		auto& host = graph.AddPass("Readback");
		host.Write(readbackTarget, BufferState::HostRead);
		graph.Compile();

		gpu.Submit([&](VulkanCommandList& list) { graph.Execute(device, list); });

		const uint8_t* pixels = static_cast<const uint8_t*>(device.GetBufferMappedData(readback));
		REQUIRE(pixels != nullptr);
		uint32_t wrong = 0;
		for (uint32_t i = 0; i < kSize * kSize; i++)
			if (pixels[i * 4 + 0] != 255 || pixels[i * 4 + 1] != 0)
				wrong++;
		CAPTURE(pixels[0]);
		CAPTURE(pixels[1]);
		CHECK(wrong == 0u);

		device.DestroyPipeline(pipeline);
		device.DestroyShader(vertex);
		device.DestroyShader(fragment);
		device.DestroySampler(less);
		device.DestroySampler(greater);
		device.DestroyBuffer(readback);
		device.DestroyTexture(depth);
		device.DestroyTexture(colour);
	}

} // namespace hearth::rhi_gpu_tests
