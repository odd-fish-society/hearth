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
#include "shaders/rhi_selftest_cube.frag.h"
#include "shaders/rhi_selftest_fill.comp.h"
#include "shaders/rhi_selftest_fullscreen.vert.h"
#include "shaders/rhi_selftest_resources.comp.h"
#include "shaders/rhi_selftest_resources.frag.h"

#include <cstring>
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
		const uint32_t bindlessIndex = device.GetBindlessIndex(buffer);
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

	// An IEEE half from a float that one represents exactly.
	static uint16_t ToHalf(float value)
	{
		uint32_t bits;
		std::memcpy(&bits, &value, sizeof bits);
		if (value == 0.0f)
			return (uint16_t)((bits >> 16) & 0x8000u);
		return (uint16_t)(((bits >> 16) & 0x8000u) | ((((bits >> 23) & 0xffu) - 127 + 15) << 10) | ((bits & 0x7fffffu) >> 13));
	}

	TEST_CASE("rhi gpu: a cube's faces upload one at a time, a view renders into one face's level, and cubes sample through the bindless set")
	{
		Gpu gpu;
		VulkanRhiDevice& device = gpu.Rhi;
		constexpr uint32_t kSize = 4;

		// An RGBA16F cube of two levels: +X is orange at level 0; +Y's level
		// 1 is cleared to blue through a 2D view of it.
		TextureDesc cubeDesc;
		cubeDesc.Width = kSize;
		cubeDesc.Height = kSize;
		cubeDesc.MipLevels = 2;
		cubeDesc.PixelFormat = Format::R16G16B16A16_SFLOAT;
		cubeDesc.RenderTarget = true;
		cubeDesc.Cube = true;
		const TextureHandle cube = device.CreateTexture(cubeDesc, nullptr, 0, "cube");
		const float faces[6][4] = { { 1.0f, 0.25f, 0.0f, 1.0f }, {}, {}, {}, {}, {} };
		for (uint32_t face = 0; face < 6; face++)
		{
			std::vector<uint16_t> texels(kSize * kSize * 4);
			for (uint32_t i = 0; i < kSize * kSize; i++)
				for (uint32_t c = 0; c < 4; c++)
					texels[i * 4 + c] = ToHalf(faces[face][c]);
			device.SetTextureSubresource(cube, 0, face, texels.data(), texels.size() * sizeof(uint16_t));
		}
		const TextureHandle faceView = device.CreateTextureView(cube, { .BaseMip = 1, .MipCount = 1, .BaseLayer = 2, .LayerCount = 1 }, "+Y level 1");
		const TextureHandle levelView = device.CreateTextureView(cube,
			{ .BaseMip = 1, .MipCount = 1, .BaseLayer = 0, .LayerCount = 6, .Dimension = TextureDimension::Cube }, "level 1");
		REQUIRE(IsValid(faceView));
		REQUIRE(IsValid(levelView));
		CHECK(device.GetTextureSize(faceView).width == kSize / 2);
		CHECK(device.GetBindlessIndex(levelView) != 0u);

		TextureDesc colourDesc;
		colourDesc.Width = 3;
		colourDesc.Height = 1;
		colourDesc.PixelFormat = Format::R8G8B8A8_UNORM;
		colourDesc.RenderTarget = true;
		const TextureHandle colour = device.CreateTexture(colourDesc, nullptr, 0, "cube results");
		BufferDesc bufferDesc;
		bufferDesc.Size = 3 * 4;
		bufferDesc.HostVisible = true;
		bufferDesc.Usage = BufferUsage::TransferDst;
		const BufferHandle readback = device.CreateBuffer(bufferDesc, "cube readback");
		gpu.BeginFrame(1);
		gpu.BeginFrame(2);

		const ShaderHandle vertex = device.CreateShader(std::span<const uint32_t>(kRhiSelftestFullscreenSpirv), ShaderStage::Vertex, "rhi_selftest_fullscreen.vert");
		const ShaderHandle fragment = device.CreateShader(std::span<const uint32_t>(kRhiSelftestCubeSpirv), ShaderStage::Fragment, "rhi_selftest_cube.frag");
		PipelineStateDesc desc;
		desc.VertexShader = vertex;
		desc.FragmentShader = fragment;
		desc.EnableBlend = false;
		desc.ColorAttachmentFormats[0] = Format::R8G8B8A8_UNORM;
		desc.ColorAttachmentCount = 1;
		desc.PushConstantSize = 2 * sizeof(uint32_t);
		desc.PushConstantStages = kPushStageFragment;
		const PipelineHandle pipeline = device.CreatePipeline(desc, "cube");

		rg::TransientTexturePool pool;
		rg::RenderGraph graph(pool);
		// The cube starts sampled; its +Y level 1 is tracked through the
		// view that writes it.
		const rg::RGTexture faceTarget = graph.Import(faceView, TextureState::ShaderRead);
		const rg::RGTexture cubeTexture = graph.Import(cube, TextureState::ShaderRead);
		const rg::RGTexture colourTarget = graph.Import(colour, TextureState::Undefined);
		const rg::RGBuffer readbackTarget = graph.ImportBuffer(readback, BufferState::Undefined);
		auto& clear = graph.AddPass("Clear +Y level 1");
		clear.Write(faceTarget, TextureState::RenderTarget);
		clear.SetExecute([=](CommandList& list, const rg::PassResources&) {
			AttachmentDesc attachments;
			attachments.Colors[0] = faceView;
			attachments.ColorCount = 1;
			attachments.ClearValues[0][0] = 0.25f;
			attachments.ClearValues[0][1] = 0.5f;
			attachments.ClearValues[0][2] = 1.0f;
			attachments.ClearValues[0][3] = 1.0f;
			list.BeginRendering({ &attachments, 1 });
			list.EndRendering();
		});
		auto& sample = graph.AddPass("Sample");
		sample.Read(faceTarget, TextureState::ShaderRead);
		sample.Read(cubeTexture, TextureState::ShaderRead);
		sample.Write(colourTarget, TextureState::RenderTarget);
		const uint32_t cubeIndex = device.GetBindlessIndex(cube);
		const uint32_t levelIndex = device.GetBindlessIndex(levelView);
		sample.SetExecute([=](CommandList& list, const rg::PassResources&) {
			AttachmentDesc attachments;
			attachments.Colors[0] = colour;
			attachments.ColorCount = 1;
			list.BeginRendering({ &attachments, 1 });
			list.SetViewport(0.0f, 0.0f, 3.0f, 1.0f, 0.0f, 1.0f);
			list.SetScissor(0, 0, 3, 1);
			list.BindPipeline(pipeline);
			list.BindGlobalSet();
			const uint32_t push[2] = { cubeIndex, levelIndex };
			list.PushConstants(kPushStageFragment, 0, push, sizeof push);
			list.Draw(3, 1, 0, 0);
			list.EndRendering();
		});
		auto& copy = graph.AddPass("Copy");
		copy.Read(colourTarget, TextureState::TransferSrc);
		copy.Write(readbackTarget, BufferState::TransferDst);
		copy.SetExecute([=](CommandList& list, const rg::PassResources&) { list.CopyTextureToBuffer(colour, readback, 3, 1); });
		auto& host = graph.AddPass("Readback");
		host.Write(readbackTarget, BufferState::HostRead);
		graph.Compile();

		gpu.Submit([&](VulkanCommandList& list) { graph.Execute(device, list); });

		const uint8_t* pixels = static_cast<const uint8_t*>(device.GetBufferMappedData(readback));
		REQUIRE(pixels != nullptr);
		const uint8_t want[3][3] = { { 255, 64, 0 }, { 64, 128, 255 }, { 64, 128, 255 } };
		for (uint32_t x = 0; x < 3; x++)
		{
			CAPTURE(x);
			CAPTURE((int)pixels[x * 4 + 0]);
			CAPTURE((int)pixels[x * 4 + 1]);
			CAPTURE((int)pixels[x * 4 + 2]);
			for (uint32_t c = 0; c < 3; c++)
				CHECK(std::abs((int)pixels[x * 4 + c] - (int)want[x][c]) <= 1);
		}

		device.DestroyPipeline(pipeline);
		device.DestroyShader(vertex);
		device.DestroyShader(fragment);
		device.DestroyBuffer(readback);
		device.DestroyTexture(faceView);
		device.DestroyTexture(levelView);
		device.DestroyTexture(cube);
		device.DestroyTexture(colour);
	}

	TEST_CASE("rhi gpu: a resource table binds every slot kind - textures, depth by value and by comparison, a buffer, a cube, a set, an explicit sampler")
	{
		Gpu gpu;
		VulkanRhiDevice& device = gpu.Rhi;
		constexpr uint32_t kWidth = 7;

		// The textures each probe reads: red 200 (and a set's 100 / 150), a
		// depth target cleared to 1, a cube whose +X face is red 0.25.
		auto solid = [&](uint8_t red, const char* name) {
			TextureDesc desc;
			const uint8_t texel[4] = { red, 0, 0, 255 };
			return device.CreateTexture(desc, texel, sizeof texel, name);
		};
		const TextureHandle colour = solid(200, "red 200");
		const TextureHandle setFirst = solid(100, "set entry 0");
		const TextureHandle setSecond = solid(150, "set entry 1");
		TextureDesc depthDesc;
		depthDesc.PixelFormat = Format::D32_SFLOAT;
		depthDesc.DepthTarget = true;
		const TextureHandle depth = device.CreateTexture(depthDesc, nullptr, 0, "depth");
		TextureDesc cubeDesc;
		cubeDesc.PixelFormat = Format::R16G16B16A16_SFLOAT;
		cubeDesc.Cube = true;
		const TextureHandle cube = device.CreateTexture(cubeDesc, nullptr, 0, "cube");
		for (uint32_t face = 0; face < 6; face++)
		{
			const uint16_t texel[4] = { ToHalf(face == 0 ? 0.25f : 0.0f), 0, 0, ToHalf(1.0f) };
			device.SetTextureSubresource(cube, 0, face, texel, sizeof texel);
		}
		TextureDesc targetDesc;
		targetDesc.Width = kWidth;
		targetDesc.PixelFormat = Format::R8G8B8A8_UNORM;
		targetDesc.RenderTarget = true;
		const TextureHandle target = device.CreateTexture(targetDesc, nullptr, 0, "results");

		BufferDesc valuesDesc;
		valuesDesc.Size = 16;
		valuesDesc.HostVisible = true;
		valuesDesc.Usage = BufferUsage::Storage;
		const BufferHandle values = device.CreateBuffer(valuesDesc, "values");
		const uint32_t value[4] = { 77, 0, 0, 0 };
		device.SetBufferData(values, value, sizeof value);
		CHECK(device.GetBindlessIndex(values) < VulkanRhiDevice::kBindlessBuffers);

		const SamplerHandle nearest = device.CreateSampler({ .Linear = false, .Repeat = false }, "nearest");
		const SamplerHandle less = device.CreateSampler({ .Linear = false, .Repeat = false, .CompareEnable = true, .Compare = CompareOp::Less }, "less");
		// A sampler made twice is the same cached sampler.
		const SamplerHandle nearestAgain = device.CreateSampler({ .Linear = false, .Repeat = false }, "nearest again");
		CHECK(device.GetSampler(nearestAgain) == device.GetSampler(nearest));
		device.DestroySampler(nearestAgain);

		const ShaderHandle vertex = device.CreateShader(std::span<const uint32_t>(kRhiSelftestFullscreenSpirv), ShaderStage::Vertex, "rhi_selftest_fullscreen.vert");
		const ShaderHandle fragment = device.CreateShader(std::span<const uint32_t>(kRhiSelftestResourcesFragSpirv), ShaderStage::Fragment, "rhi_selftest_resources.frag");
		const ResourceSlot slots[] = {
			{ .Kind = ResourceKind::Texture, .Name = "colour" },
			{ .Kind = ResourceKind::TextureUnfilterable, .Name = "depth" },
			{ .Kind = ResourceKind::ShadowTexture, .Name = "shadow" },
			{ .Kind = ResourceKind::Buffer, .Name = "values" },
			{ .Kind = ResourceKind::Texture, .Dimension = TextureDimension::Cube, .Name = "cube" },
			{ .Kind = ResourceKind::TextureSet, .Capacity = 2, .Name = "set" },
			{ .Kind = ResourceKind::Texture, .Name = "nearest" },
		};
		struct Push
		{
			uint32_t SetFirst;
			uint32_t SetSecond;
			float Reference;
			uint32_t Pad;
			uint32_t Table[7];
		};
		PipelineStateDesc desc;
		desc.VertexShader = vertex;
		desc.FragmentShader = fragment;
		desc.EnableBlend = false;
		desc.ColorAttachmentFormats[0] = Format::R8G8B8A8_UNORM;
		desc.ColorAttachmentCount = 1;
		desc.PushConstantSize = sizeof(Push);
		desc.PushConstantStages = kPushStageFragment;
		desc.Resources = { slots, offsetof(Push, Table) };
		const PipelineHandle pipeline = device.CreatePipeline(desc, "resources");
		CHECK(device.ResourceSetCapacity(slots[5]) == VulkanRhiDevice::kBindlessTextures);

		BufferDesc readbackDesc;
		readbackDesc.Size = kWidth * 4;
		readbackDesc.HostVisible = true;
		readbackDesc.Usage = BufferUsage::TransferDst;
		const BufferHandle readback = device.CreateBuffer(readbackDesc, "readback");

		// The descriptors reach the slot's set at its next record starts.
		gpu.BeginFrame(1);
		gpu.BeginFrame(2);

		rg::TransientTexturePool pool;
		rg::RenderGraph graph(pool);
		const rg::RGTexture depthTarget = graph.Import(depth, TextureState::Undefined);
		const rg::RGTexture colourTarget = graph.Import(target, TextureState::Undefined);
		const rg::RGBuffer readbackTarget = graph.ImportBuffer(readback, BufferState::Undefined);
		auto& clear = graph.AddPass("Clear depth");
		clear.Write(depthTarget, TextureState::DepthWrite);
		clear.SetExecute([=](CommandList& list, const rg::PassResources&) {
			AttachmentDesc attachments;
			attachments.ColorCount = 0;
			attachments.Depth = depth;
			list.BeginRendering({ &attachments, 1 });
			list.EndRendering();
		});
		auto& probe = graph.AddPass("Probe");
		probe.Read(depthTarget, TextureState::DepthShaderRead);
		probe.Write(colourTarget, TextureState::RenderTarget);
		probe.SetExecute([=, &device](CommandList& list, const rg::PassResources&) {
			AttachmentDesc attachments;
			attachments.Colors[0] = target;
			attachments.ColorCount = 1;
			list.BeginRendering({ &attachments, 1 });
			list.SetViewport(0.0f, 0.0f, (float)kWidth, 1.0f, 0.0f, 1.0f);
			list.SetScissor(0, 0, kWidth, 1);
			list.BindPipeline(pipeline);
			const Push push{ device.ResourceSetEntry(setFirst, {}, 0), device.ResourceSetEntry(setSecond, {}, 1), 0.5f, 0, {} };
			list.PushConstants(kPushStageFragment, 0, &push, offsetof(Push, Table));
			const TextureHandle set[] = { setFirst, setSecond };
			const ResourceBinding bindings[] = {
				ResourceBinding::Of(colour),
				ResourceBinding::Of(depth, nearest),
				ResourceBinding::Of(depth, less),
				ResourceBinding::Of(values),
				ResourceBinding::Of(cube),
				ResourceBinding::OfSet(set),
				ResourceBinding::Of(colour, nearest),
			};
			list.SetResources(bindings);
			list.Draw(3, 1, 0, 0);
			list.EndRendering();
		});
		auto& copy = graph.AddPass("Copy");
		copy.Read(colourTarget, TextureState::TransferSrc);
		copy.Write(readbackTarget, BufferState::TransferDst);
		copy.SetExecute([=](CommandList& list, const rg::PassResources&) { list.CopyTextureToBuffer(target, readback, kWidth, 1); });
		auto& host = graph.AddPass("Readback");
		host.Write(readbackTarget, BufferState::HostRead);
		graph.Compile();
		gpu.Submit([&](VulkanCommandList& list) { graph.Execute(device, list); });

		const uint8_t* pixels = static_cast<const uint8_t*>(device.GetBufferMappedData(readback));
		REQUIRE(pixels != nullptr);
		const uint8_t expected[kWidth] = { 200, 255, 255, 77, 64, 150, 200 };
		for (uint32_t x = 0; x < kWidth; x++)
		{
			CAPTURE(x);
			CHECK(pixels[x * 4] == expected[x]);
		}

		device.DestroyPipeline(pipeline);
		device.DestroyShader(vertex);
		device.DestroyShader(fragment);
		device.DestroySampler(nearest);
		device.DestroySampler(less);
		device.DestroyBuffer(values);
		device.DestroyBuffer(readback);
		for (const TextureHandle texture : { colour, setFirst, setSecond, depth, cube, target })
			device.DestroyTexture(texture);
	}

	TEST_CASE("rhi gpu: a compute resource table reads one storage buffer and writes another")
	{
		Gpu gpu;
		VulkanRhiDevice& device = gpu.Rhi;

		const ShaderHandle shader = device.CreateShader(std::span<const uint32_t>(kRhiSelftestResourcesCompSpirv), ShaderStage::Compute, "rhi_selftest_resources.comp");
		const ResourceSlot slots[] = {
			{ .Kind = ResourceKind::BufferRW, .Name = "out" },
			{ .Kind = ResourceKind::Buffer, .Name = "in" },
		};
		ComputePipelineDesc desc;
		desc.ComputeShader = shader;
		desc.PushConstantSize = 6 * sizeof(uint32_t);
		desc.Resources = { slots, 4 * sizeof(uint32_t) };
		const PipelineHandle pipeline = device.CreateComputePipeline(desc, "double");

		BufferDesc bufferDesc;
		bufferDesc.Size = kCount * sizeof(uint32_t);
		bufferDesc.HostVisible = true;
		bufferDesc.Usage = BufferUsage::Storage;
		const BufferHandle in = device.CreateBuffer(bufferDesc, "in");
		const BufferHandle out = device.CreateBuffer(bufferDesc, "out");
		std::vector<uint32_t> input(kCount);
		for (uint32_t i = 0; i < kCount; i++)
			input[i] = i;
		device.SetBufferData(in, input.data(), bufferDesc.Size);
		const std::vector<uint32_t> zeros(kCount, 0u);
		device.SetBufferData(out, zeros.data(), bufferDesc.Size);
		gpu.BeginFrame(1);
		gpu.BeginFrame(2);

		rg::TransientTexturePool pool;
		rg::RenderGraph graph(pool);
		const rg::RGBuffer source = graph.ImportBuffer(in, BufferState::Undefined);
		const rg::RGBuffer result = graph.ImportBuffer(out, BufferState::Undefined);
		auto& run = graph.AddPass("Double");
		run.Read(source, BufferState::ComputeRead);
		run.Write(result, BufferState::ComputeWrite);
		run.SetExecute([=](CommandList& list, const rg::PassResources&) {
			list.BindPipeline(pipeline);
			const uint32_t push[4] = { kCount, 0, 0, 0 };
			list.PushConstants(kPushStageCompute, 0, push, sizeof push);
			const ResourceBinding bindings[] = { ResourceBinding::Of(out), ResourceBinding::Of(in) };
			list.SetResources(bindings);
			list.Dispatch((kCount + 63) / 64, 1, 1);
		});
		auto& readback = graph.AddPass("Readback");
		readback.Write(result, BufferState::HostRead);
		graph.Compile();
		gpu.Submit([&](VulkanCommandList& list) { graph.Execute(device, list); });

		const uint32_t* values = static_cast<const uint32_t*>(device.GetBufferMappedData(out));
		REQUIRE(values != nullptr);
		uint32_t wrong = 0;
		for (uint32_t i = 0; i < kCount; i++)
			if (values[i] != i * 2u + 1u)
				wrong++;
		CHECK(wrong == 0u);

		device.DestroyPipeline(pipeline);
		device.DestroyShader(shader);
		device.DestroyBuffer(in);
		device.DestroyBuffer(out);
	}
} // namespace hearth::rhi_gpu_tests
