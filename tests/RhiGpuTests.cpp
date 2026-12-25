// The GPU layer on a real device (Mesa's lavapipe in CI): an offscreen
// device with no surface, driven the way a program's window frame drives
// it - a window slot claimed, the descriptor log applied at each slot's
// record start, the retire queue drained at the frame's end.

#include "hearth/rhi/RenderGraph.h"
#include "hearth/rhi/vulkan/VulkanDevice.h"
#include "hearth/rhi/vulkan/VulkanRhiDevice.h"
#include "hearth/rhi/vulkan/VulkanWindowContext.h"

#include "hamr/test.h"

#include "shaders/rhi_selftest_arrays.frag.h"
#include "shaders/rhi_selftest_compare.frag.h"
#include "shaders/rhi_selftest_cube.frag.h"
#include "shaders/rhi_selftest_fill.comp.h"
#include "shaders/rhi_selftest_fullscreen.vert.h"
#include "shaders/rhi_selftest_resources.comp.h"
#include "shaders/rhi_selftest_resources.frag.h"
#include "shaders/rhi_selftest_rayquery.comp.h"
#include "shaders/rhi_selftest_storage_read.comp.h"
#include "shaders/rhi_selftest_storage_write.comp.h"
#include "shaders/rhi_selftest_texels.comp.h"
#include "shaders/rhi_selftest_uint.frag.h"
#include "shaders/rhi_selftest_uint.vert.h"
#include "shaders/rhi_selftest_volume.comp.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>
#include <utility>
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

#if defined(HEARTH_GPU_DEBUG)
	using ValidationSink = GpuFrameDebugSink;
#else
	// Without the developer tools there is no validation to buffer.
	struct ValidationSink
	{
	};
#endif

	// An offscreen device with one window slot, torn down in order. Given a
	// sink, the validation layer's messages are buffered there (the sink
	// outlives the device).
	class Gpu
	{
	public:
		explicit Gpu(ValidationSink* sink = nullptr)
		{
#if defined(HEARTH_GPU_DEBUG)
			if (sink)
				Rhi.GetVulkan()->SetGpuFrameDebugSink(sink);
#else
			(void)sink;
#endif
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


	// A half float's value (normal, subnormal and zero; no infinities met).
	float HalfToFloat(uint16_t h)
	{
		const int exponent = (h >> 10) & 0x1F;
		const float mantissa = (float)(h & 0x3FF);
		const float value = exponent == 0 ? std::ldexp(mantissa, -24) : std::ldexp(1024.0f + mantissa, exponent - 25);
		return (h & 0x8000) ? -value : value;
	}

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

	TEST_CASE("rhi gpu: a dispatch's arguments written by a compute pass drive an indirect dispatch, through the render graph's indirect barrier")
	{
		Gpu gpu;
		VulkanRhiDevice& device = gpu.Rhi;
		const ShaderHandle shader = device.CreateShader(std::span<const uint32_t>(kRhiSelftestFillSpirv), ShaderStage::Compute, "rhi_selftest_fill.comp");
		ComputePipelineDesc desc;
		desc.ComputeShader = shader;
		desc.PushConstantSize = 2 * sizeof(uint32_t);
		const PipelineHandle pipeline = device.CreateComputePipeline(desc, "fill");

		// The fill writes values[i] = 3i + 7: into the arguments buffer, its
		// first three are the groups (7, 10, 13).
		BufferDesc argumentsDesc;
		argumentsDesc.Size = 4 * sizeof(uint32_t);
		argumentsDesc.Usage = BufferUsage::Storage | BufferUsage::Indirect;
		const BufferHandle arguments = device.CreateBuffer(argumentsDesc, "dispatch arguments");
		BufferDesc targetDesc;
		targetDesc.Size = kCount * sizeof(uint32_t);
		targetDesc.HostVisible = true;
		targetDesc.Usage = BufferUsage::Storage;
		const BufferHandle target = device.CreateBuffer(targetDesc, "indirect fill target");
		const std::vector<uint32_t> zeros(kCount, 0u);
		device.SetBufferData(target, zeros.data(), targetDesc.Size);
		const uint32_t argumentsIndex = device.GetBindlessIndex(arguments);
		const uint32_t targetIndex = device.GetBindlessIndex(target);
		gpu.BeginFrame(1);
		gpu.BeginFrame(2);

		rg::TransientTexturePool pool;
		rg::RenderGraph graph(pool);
		const rg::RGBuffer argumentsRg = graph.ImportBuffer(arguments, BufferState::Undefined);
		const rg::RGBuffer targetRg = graph.ImportBuffer(target, BufferState::Undefined);
		auto& write = graph.AddPass("Write Arguments");
		write.Write(argumentsRg, BufferState::ComputeWrite);
		write.SetExecute([=](CommandList& list, const rg::PassResources&) {
			const uint32_t push[2] = { argumentsIndex, 3 };
			list.BindPipeline(pipeline);
			list.BindGlobalSet();
			list.PushConstants(kPushStageCompute, 0, push, sizeof(push));
			list.Dispatch(1, 1, 1);
		});
		auto& fill = graph.AddPass("Indirect Fill");
		fill.Read(argumentsRg, BufferState::Indirect);
		fill.Write(targetRg, BufferState::ComputeWrite);
		fill.SetExecute([=](CommandList& list, const rg::PassResources&) {
			const uint32_t push[2] = { targetIndex, kCount };
			list.BindPipeline(pipeline);
			list.BindGlobalSet();
			list.PushConstants(kPushStageCompute, 0, push, sizeof(push));
			list.DispatchIndirect(arguments, 0);
		});
		auto& readback = graph.AddPass("Readback");
		readback.Write(targetRg, BufferState::HostRead);
		graph.Compile();
		bool computeToIndirect = false;
		for (const auto& barrier : graph.GetCompiledBarriers())
			computeToIndirect |= barrier.IsBuffer && barrier.BufferFrom == BufferState::ComputeWrite && barrier.BufferTo == BufferState::Indirect;
		CHECK(computeToIndirect);

		gpu.Submit([&](VulkanCommandList& list) { graph.Execute(device, list); });

		// Seven groups of 64 along x (y and z repeat them): the first 448
		// values, and nothing after.
		const uint32_t* values = static_cast<const uint32_t*>(device.GetBufferMappedData(target));
		REQUIRE(values != nullptr);
		uint32_t wrong = 0;
		for (uint32_t i = 0; i < kCount; i++)
			if (values[i] != (i < 7u * 64u ? i * 3u + 7u : 0u))
				wrong++;
		CHECK(wrong == 0u);

		device.DestroyPipeline(pipeline);
		device.DestroyShader(shader);
		device.DestroyBuffer(arguments);
		device.DestroyBuffer(target);
	}

	TEST_CASE("rhi gpu: indirect draws read their counts from a buffer, an indexed one too, and a zero-instance one draws nothing")
	{
		Gpu gpu;
		VulkanRhiDevice& device = gpu.Rhi;
		constexpr uint32_t kSize = 8;
		constexpr uint32_t kFirst = 0xFF0000FFu, kSecond = 0xFF00FF00u, kNever = 0xFFFF0000u;

		TextureDesc colourDesc;
		colourDesc.Width = kSize;
		colourDesc.Height = kSize;
		colourDesc.PixelFormat = Format::R8G8B8A8_UNORM;
		colourDesc.Usage |= rhi::TextureUsage::ColorTarget;
		const TextureHandle colour = device.CreateTexture(colourDesc, nullptr, 0, "indirect target");

		// Three full-screen triangles, one value each.
		struct Vertex
		{
			float Position[2];
			uint32_t Value;
		};
		const Vertex vertices[9] = {
			{ { -1.0f, -1.0f }, kFirst }, { { 3.0f, -1.0f }, kFirst }, { { -1.0f, 3.0f }, kFirst },
			{ { -1.0f, -1.0f }, kSecond }, { { 3.0f, -1.0f }, kSecond }, { { -1.0f, 3.0f }, kSecond },
			{ { -1.0f, -1.0f }, kNever }, { { 3.0f, -1.0f }, kNever }, { { -1.0f, 3.0f }, kNever },
		};
		BufferDesc vertexDesc;
		vertexDesc.Size = sizeof vertices;
		vertexDesc.HostVisible = true;
		vertexDesc.Usage = BufferUsage::Vertex;
		const BufferHandle vertexBuffer = device.CreateBuffer(vertexDesc, "indirect vertices");
		device.SetBufferData(vertexBuffer, vertices, sizeof vertices, 0);
		const uint32_t indices[3] = { 0, 1, 2 };
		BufferDesc indexDesc;
		indexDesc.Size = sizeof indices;
		indexDesc.HostVisible = true;
		indexDesc.Usage = BufferUsage::Index;
		const BufferHandle indexBuffer = device.CreateBuffer(indexDesc, "indirect indices");
		device.SetBufferData(indexBuffer, indices, sizeof indices, 0);

		// The first triangle; the second through the index buffer (vertex
		// offset 3); the third with no instances.
		const uint32_t args[13] = {
			3, 1, 0, 0,
			3, 1, 0, 3, 0,
			3, 0, 6, 0,
		};
		BufferDesc argumentsDesc;
		argumentsDesc.Size = sizeof args;
		argumentsDesc.HostVisible = true;
		argumentsDesc.Usage = BufferUsage::Indirect;
		const BufferHandle arguments = device.CreateBuffer(argumentsDesc, "draw arguments");
		device.SetBufferData(arguments, args, sizeof args, 0);

		const ShaderHandle vertex = device.CreateShader(std::span<const uint32_t>(kRhiSelftestUintVertSpirv), ShaderStage::Vertex, "rhi_selftest_uint.vert");
		const ShaderHandle fragment = device.CreateShader(std::span<const uint32_t>(kRhiSelftestUintFragSpirv), ShaderStage::Fragment, "rhi_selftest_uint.frag");
		PipelineStateDesc desc;
		desc.VertexShader = vertex;
		desc.FragmentShader = fragment;
		desc.VertexStride = sizeof(Vertex);
		const PipelineStateDesc::Attribute attributes[] = {
			{ 0, Format::R32G32_SFLOAT, offsetof(Vertex, Position) },
			{ 1, Format::R32_UINT, offsetof(Vertex, Value) },
		};
		desc.VertexAttributes = attributes;
		desc.EnableBlend = false;
		desc.ColorAttachmentFormats[0] = Format::R8G8B8A8_UNORM;
		desc.ColorAttachmentCount = 1;
		const PipelineHandle pipeline = device.CreatePipeline(desc, "indirect draws");
		REQUIRE(IsValid(pipeline));

		BufferDesc readbackDesc;
		readbackDesc.Size = kSize * kSize * 4;
		readbackDesc.HostVisible = true;
		readbackDesc.Usage = BufferUsage::TransferDst;
		const BufferHandle readback = device.CreateBuffer(readbackDesc, "indirect readback");
		gpu.BeginFrame(1);

		rg::TransientTexturePool pool;
		rg::RenderGraph graph(pool);
		const rg::RGTexture colourTarget = graph.Import(colour, TextureState::Undefined);
		const rg::RGBuffer argumentsRg = graph.ImportBuffer(arguments, BufferState::Undefined);
		const rg::RGBuffer readbackTarget = graph.ImportBuffer(readback, BufferState::Undefined);
		auto& draw = graph.AddPass("Draw");
		draw.Read(argumentsRg, BufferState::Indirect);
		draw.Write(colourTarget, TextureState::RenderTarget);
		draw.SetExecute([=](CommandList& list, const rg::PassResources&) {
			AttachmentDesc attachments;
			attachments.Colors[0] = colour;
			list.BeginRendering({ &attachments, 1 });
			list.SetViewport(0.0f, 0.0f, (float)kSize, (float)kSize, 0.0f, 1.0f);
			list.SetScissor(0, 0, kSize, kSize);
			list.BindPipeline(pipeline);
			list.BindVertexBuffer(vertexBuffer, 0);
			list.BindIndexBuffer(indexBuffer, 0);
			list.DrawIndirect(arguments, 0);
			list.DrawIndexedIndirect(arguments, 16);
			list.DrawIndirect(arguments, 36);
			list.EndRendering();
		});
		auto& copy = graph.AddPass("Copy");
		copy.Read(colourTarget, TextureState::TransferSrc);
		copy.Write(readbackTarget, BufferState::TransferDst);
		copy.SetExecute([=](CommandList& list, const rg::PassResources&) { list.CopyTextureToBuffer(colour, readback, kSize, kSize, 0); });
		auto& host = graph.AddPass("Readback");
		host.Write(readbackTarget, BufferState::HostRead);
		graph.Compile();

		gpu.Submit([&](VulkanCommandList& list) { graph.Execute(device, list); });

		const uint8_t* pixels = static_cast<const uint8_t*>(device.GetBufferMappedData(readback));
		REQUIRE(pixels != nullptr);
		uint32_t wrong = 0;
		for (uint32_t i = 0; i < kSize * kSize; i++)
		{
			uint32_t texel;
			std::memcpy(&texel, pixels + i * 4, sizeof texel);
			if (texel != kSecond)
				wrong++;
		}
		CAPTURE(pixels[0]);
		CAPTURE(pixels[1]);
		CHECK(wrong == 0u);

		device.DestroyPipeline(pipeline);
		device.DestroyShader(vertex);
		device.DestroyShader(fragment);
		device.DestroyBuffer(vertexBuffer);
		device.DestroyBuffer(indexBuffer);
		device.DestroyBuffer(arguments);
		device.DestroyBuffer(readback);
		device.DestroyTexture(colour);
	}

	TEST_CASE("rhi gpu: a pipeline's alpha factors blend the alpha apart from the colour: One/One sums it while the colour is replaced")
	{
		Gpu gpu;
		VulkanRhiDevice& device = gpu.Rhi;
		constexpr uint32_t kSize = 4;
		// R 0x40, G 0x20, B 0x10, A 0x30: drawn twice, the colour stays and
		// the alpha doubles.
		constexpr uint32_t kValue = 0x30102040u, kExpected = 0x60102040u;

		TextureDesc colourDesc;
		colourDesc.Width = kSize;
		colourDesc.Height = kSize;
		colourDesc.PixelFormat = Format::R8G8B8A8_UNORM;
		colourDesc.Usage |= rhi::TextureUsage::ColorTarget;
		const TextureHandle colour = device.CreateTexture(colourDesc, nullptr, 0, "alpha blend target");

		struct Vertex
		{
			float Position[2];
			uint32_t Value;
		};
		const Vertex vertices[6] = {
			{ { -1.0f, -1.0f }, kValue }, { { 3.0f, -1.0f }, kValue }, { { -1.0f, 3.0f }, kValue },
			{ { -1.0f, -1.0f }, kValue }, { { 3.0f, -1.0f }, kValue }, { { -1.0f, 3.0f }, kValue },
		};
		BufferDesc vertexDesc;
		vertexDesc.Size = sizeof vertices;
		vertexDesc.HostVisible = true;
		vertexDesc.Usage = BufferUsage::Vertex;
		const BufferHandle vertexBuffer = device.CreateBuffer(vertexDesc, "alpha blend vertices");
		device.SetBufferData(vertexBuffer, vertices, sizeof vertices, 0);

		const ShaderHandle vertex = device.CreateShader(std::span<const uint32_t>(kRhiSelftestUintVertSpirv), ShaderStage::Vertex, "rhi_selftest_uint.vert");
		const ShaderHandle fragment = device.CreateShader(std::span<const uint32_t>(kRhiSelftestUintFragSpirv), ShaderStage::Fragment, "rhi_selftest_uint.frag");
		PipelineStateDesc desc;
		desc.VertexShader = vertex;
		desc.FragmentShader = fragment;
		desc.VertexStride = sizeof(Vertex);
		const PipelineStateDesc::Attribute attributes[] = {
			{ 0, Format::R32G32_SFLOAT, offsetof(Vertex, Position) },
			{ 1, Format::R32_UINT, offsetof(Vertex, Value) },
		};
		desc.VertexAttributes = attributes;
		desc.EnableBlend = true;
		desc.ColorBlendSrc = BlendFactor::One;
		desc.ColorBlendDst = BlendFactor::Zero;
		desc.AlphaBlendSrc = BlendFactor::One;
		desc.AlphaBlendDst = BlendFactor::One;
		desc.ColorAttachmentFormats[0] = Format::R8G8B8A8_UNORM;
		desc.ColorAttachmentCount = 1;
		const PipelineHandle pipeline = device.CreatePipeline(desc, "alpha blend");
		REQUIRE(IsValid(pipeline));

		BufferDesc readbackDesc;
		readbackDesc.Size = kSize * kSize * 4;
		readbackDesc.HostVisible = true;
		readbackDesc.Usage = BufferUsage::TransferDst;
		const BufferHandle readback = device.CreateBuffer(readbackDesc, "alpha blend readback");
		gpu.BeginFrame(1);

		rg::TransientTexturePool pool;
		rg::RenderGraph graph(pool);
		const rg::RGTexture colourTarget = graph.Import(colour, TextureState::Undefined);
		const rg::RGBuffer readbackTarget = graph.ImportBuffer(readback, BufferState::Undefined);
		auto& draw = graph.AddPass("Draw");
		draw.Write(colourTarget, TextureState::RenderTarget);
		draw.SetExecute([=](CommandList& list, const rg::PassResources&) {
			AttachmentDesc attachments;
			attachments.Colors[0] = colour;
			attachments.LoadColor = true;
			list.BeginRendering({ &attachments, 1 });
			list.SetViewport(0.0f, 0.0f, (float)kSize, (float)kSize, 0.0f, 1.0f);
			list.SetScissor(0, 0, kSize, kSize);
			list.BindPipeline(pipeline);
			list.BindVertexBuffer(vertexBuffer, 0);
			list.Draw(6, 1, 0, 0);
			list.EndRendering();
		});
		auto& copy = graph.AddPass("Copy");
		copy.Read(colourTarget, TextureState::TransferSrc);
		copy.Write(readbackTarget, BufferState::TransferDst);
		copy.SetExecute([=](CommandList& list, const rg::PassResources&) { list.CopyTextureToBuffer(colour, readback, kSize, kSize, 0); });
		auto& host = graph.AddPass("Readback");
		host.Write(readbackTarget, BufferState::HostRead);
		graph.Compile();

		gpu.Submit([&](VulkanCommandList& list) { graph.Execute(device, list); });

		const uint8_t* pixels = static_cast<const uint8_t*>(device.GetBufferMappedData(readback));
		REQUIRE(pixels != nullptr);
		uint32_t wrong = 0;
		for (uint32_t i = 0; i < kSize * kSize; i++)
		{
			uint32_t texel;
			std::memcpy(&texel, pixels + i * 4, sizeof texel);
			if (texel != kExpected)
				wrong++;
		}
		CAPTURE(pixels[0]);
		CAPTURE(pixels[3]);
		CHECK(wrong == 0u);

		device.DestroyPipeline(pipeline);
		device.DestroyShader(vertex);
		device.DestroyShader(fragment);
		device.DestroyBuffer(vertexBuffer);
		device.DestroyBuffer(readback);
		device.DestroyTexture(colour);
	}

	TEST_CASE("rhi gpu: a destroyed texture stays resolvable to records, and its bindless index live, until the retire queue frees it")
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
		// The owner sees it gone; a record still resolves the handle.
		device.DestroyTexture(texture);
		device.DrainRetireQueue();
		CHECK(device.IsBindlessIndexLive(index));
		CHECK(device.GetBindlessIndex(texture) == 0u);
		CHECK(device.GetTextureImage(texture) != VK_NULL_HANDLE);

		// Frames go by: each slot's record start resets it and applies the
		// tombstone write, and the frame's end drains the queue.
		for (uint32_t frame = 3; frame < 11; frame++)
		{
			gpu.BeginFrame(frame);
			device.DrainRetireQueue();
		}
		CHECK_FALSE(device.IsBindlessIndexLive(index));
		CHECK(device.GetTextureImage(texture) == VK_NULL_HANDLE);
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
		depthDesc.Usage |= rhi::TextureUsage::DepthTarget;
		const TextureHandle depth = device.CreateTexture(depthDesc, nullptr, 0, "compare depth");
		TextureDesc colourDesc;
		colourDesc.Width = kSize;
		colourDesc.Height = kSize;
		colourDesc.PixelFormat = Format::R8G8B8A8_UNORM;
		colourDesc.Usage |= rhi::TextureUsage::ColorTarget;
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
		copy.SetExecute([=](CommandList& list, const rg::PassResources&) { list.CopyTextureToBuffer(colour, readback, kSize, kSize, 0); });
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
		cubeDesc.Usage |= rhi::TextureUsage::ColorTarget;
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
		colourDesc.Usage |= rhi::TextureUsage::ColorTarget;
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
		copy.SetExecute([=](CommandList& list, const rg::PassResources&) { list.CopyTextureToBuffer(colour, readback, 3, 1, 0); });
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
		depthDesc.Usage |= rhi::TextureUsage::DepthTarget;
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
		targetDesc.Usage |= rhi::TextureUsage::ColorTarget;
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
		copy.SetExecute([=](CommandList& list, const rg::PassResources&) { list.CopyTextureToBuffer(target, readback, kWidth, 1, 0); });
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
	// Ray queries: a bottom level of one triangle, two instances in a top
	// level (one opaque, one alpha-tested), four rays from a compute shader.
	TEST_CASE("rhi gpu: a ray query hits an opaque triangle, an alpha-tested one only when it accepts the candidate, and a rebuilt one where it moved")
	{
		Gpu gpu;
		VulkanRhiDevice& device = gpu.Rhi;
		if (!device.SupportsRayQuery())
		{
			MESSAGE("the device has no ray queries: nothing to test");
			return;
		}

		// One triangle in z = 0 covering x, y in [-1, 1].
		const float vertices[] = { -1.0f, -1.0f, 0.0f, 3.0f, -1.0f, 0.0f, -1.0f, 3.0f, 0.0f };
		const uint32_t indices[] = { 0, 1, 2 };
		BufferDesc geometryDesc;
		geometryDesc.HostVisible = true;
		geometryDesc.Usage = BufferUsage::Vertex | BufferUsage::AccelerationInput;
		geometryDesc.Size = sizeof vertices;
		const BufferHandle vertexBuffer = device.CreateBuffer(geometryDesc, "triangle vertices");
		geometryDesc.Usage = BufferUsage::Index | BufferUsage::AccelerationInput;
		geometryDesc.Size = sizeof indices;
		const BufferHandle indexBuffer = device.CreateBuffer(geometryDesc, "triangle indices");
		device.SetBufferData(vertexBuffer, vertices, sizeof vertices);
		device.SetBufferData(indexBuffer, indices, sizeof indices);

		BottomLevelGeometry geometry;
		geometry.Vertices = vertexBuffer;
		geometry.VertexStride = 3 * sizeof(float);
		geometry.VertexCount = 3;
		geometry.Indices = indexBuffer;
		geometry.IndexCount = 3;
		const AccelerationStructureHandle opaque = device.CreateBottomLevel({ &geometry, 1 }, "opaque triangle");
		geometry.Opaque = false;
		const AccelerationStructureHandle masked = device.CreateBottomLevel({ &geometry, 1 }, "masked triangle");
		REQUIRE(IsValid(opaque));
		REQUIRE(IsValid(masked));
		CHECK(device.GetBottomLevelAddress(opaque) != 0);
		// An index offset off its alignment is refused.
		geometry.IndexOffset = 2;
		CHECK_FALSE(IsValid(device.CreateBottomLevel({ &geometry, 1 }, "refused")));
		geometry.IndexOffset = 0;
		geometry.Opaque = true;
		// A dynamic one, sized by the triangle, built in the frame from a
		// copy moved 5 along x.
		const AccelerationStructureHandle dynamic = device.CreateDynamicBottomLevel({ &geometry, 1 }, "moving triangle");
		REQUIRE(IsValid(dynamic));
		float moved[9];
		for (int i = 0; i < 9; i++)
			moved[i] = vertices[i] + (i % 3 == 0 ? 5.0f : 0.0f);
		geometryDesc.Usage = BufferUsage::Vertex | BufferUsage::AccelerationInput;
		geometryDesc.Size = sizeof moved;
		const BufferHandle movedBuffer = device.CreateBuffer(geometryDesc, "moved vertices");
		device.SetBufferData(movedBuffer, moved, sizeof moved);
		BottomLevelGeometry movedGeometry = geometry;
		movedGeometry.Vertices = movedBuffer;

		TopLevelInstance instances[3]{};
		for (int i = 0; i < 3; i++)
		{
			instances[i].Transform[0][0] = instances[i].Transform[1][1] = instances[i].Transform[2][2] = 1.0f;
			instances[i].CustomIndexAndMask = (uint32_t)i | (0xFFu << 24);
		}
		instances[0].BottomLevel = device.GetBottomLevelAddress(opaque);
		instances[1].Transform[0][3] = 10.0f; // the masked one at x = 10
		instances[1].BottomLevel = device.GetBottomLevelAddress(masked);
		instances[2].BottomLevel = device.GetBottomLevelAddress(dynamic);
		BufferDesc instanceDesc;
		instanceDesc.HostVisible = true;
		instanceDesc.Usage = BufferUsage::AccelerationInput;
		instanceDesc.Size = sizeof instances;
		const BufferHandle instanceBuffer = device.CreateBuffer(instanceDesc, "instances");
		device.SetBufferData(instanceBuffer, instances, sizeof instances);
		const AccelerationStructureHandle topLevel = device.CreateTopLevel(4, "scene");
		REQUIRE(IsValid(topLevel));

		const ShaderHandle shader = device.CreateShader(std::span<const uint32_t>(kRhiSelftestRayQueryCompSpirv), ShaderStage::Compute, "rhi_selftest_rayquery.comp");
		const ResourceSlot slots[] = {
			{ .Kind = ResourceKind::AccelerationStructure, .Name = "topLevel" },
			{ .Kind = ResourceKind::BufferRW, .Name = "out" },
		};
		ComputePipelineDesc desc;
		desc.ComputeShader = shader;
		desc.PushConstantSize = 2 * sizeof(uint32_t);
		desc.Resources = { slots, 0 };
		const PipelineHandle pipeline = device.CreateComputePipeline(desc, "trace");

		BufferDesc outDesc;
		outDesc.Size = 4 * sizeof(uint32_t);
		outDesc.HostVisible = true;
		outDesc.Usage = BufferUsage::Storage;
		const BufferHandle out = device.CreateBuffer(outDesc, "hits");
		const uint32_t sentinel[4] = { 99, 99, 99, 99 };
		device.SetBufferData(out, sentinel, sizeof sentinel);
		gpu.BeginFrame(1);
		gpu.BeginFrame(2);

		rg::TransientTexturePool pool;
		rg::RenderGraph graph(pool);
		const rg::RGBuffer result = graph.ImportBuffer(out, BufferState::Undefined);
		auto& trace = graph.AddPass("Build and trace");
		trace.Write(result, BufferState::ComputeWrite);
		trace.SetExecute([=](CommandList& list, const rg::PassResources&) {
			list.BuildBottomLevel(dynamic, { &movedGeometry, 1 });
			list.BuildTopLevel(topLevel, instanceBuffer, 0, 3);
			list.BindPipeline(pipeline);
			const ResourceBinding bindings[] = { ResourceBinding::Of(topLevel), ResourceBinding::Of(out) };
			list.SetResources(bindings);
			list.Dispatch(1, 1, 1);
		});
		auto& readback = graph.AddPass("Readback");
		readback.Write(result, BufferState::HostRead);
		graph.Compile();
		gpu.Submit([&](VulkanCommandList& list) { graph.Execute(device, list); });

		const uint32_t* hits = static_cast<const uint32_t*>(device.GetBufferMappedData(out));
		REQUIRE(hits != nullptr);
		CHECK(hits[0] == 1u); // the opaque instance
		CHECK(hits[1] == 0u); // the masked one, its candidate skipped
		CHECK(hits[2] == 2u); // the masked one, its candidate accepted
		CHECK(hits[3] == 3u); // the rebuilt one, moved under it

		device.DestroyPipeline(pipeline);
		device.DestroyShader(shader);
		device.DestroyAccelerationStructure(topLevel);
		device.DestroyAccelerationStructure(opaque);
		device.DestroyAccelerationStructure(masked);
		device.DestroyAccelerationStructure(dynamic);
		device.DestroyBuffer(movedBuffer);
		device.DestroyBuffer(instanceBuffer);
		device.DestroyBuffer(vertexBuffer);
		device.DestroyBuffer(indexBuffer);
		device.DestroyBuffer(out);
	}

	// Refits: a dynamic bottom level and a top level refit to moved
	// positions trace where they moved to, and a refit asked for with another
	// instance count rebuilds.
	TEST_CASE("rhi gpu: a refit follows moved vertices and instances, and another count rebuilds")
	{
		Gpu gpu;
		VulkanRhiDevice& device = gpu.Rhi;
		if (!device.SupportsRayQuery())
		{
			MESSAGE("the device has no ray queries: nothing to test");
			return;
		}

		const float vertices[] = { -1.0f, -1.0f, 0.0f, 3.0f, -1.0f, 0.0f, -1.0f, 3.0f, 0.0f };
		const uint32_t indices[] = { 0, 1, 2 };
		BufferDesc geometryDesc;
		geometryDesc.HostVisible = true;
		geometryDesc.Usage = BufferUsage::Vertex | BufferUsage::AccelerationInput;
		geometryDesc.Size = sizeof vertices;
		const BufferHandle staticVertices = device.CreateBuffer(geometryDesc, "static vertices");
		const BufferHandle movingVertices = device.CreateBuffer(geometryDesc, "moving vertices");
		geometryDesc.Usage = BufferUsage::Index | BufferUsage::AccelerationInput;
		geometryDesc.Size = sizeof indices;
		const BufferHandle indexBuffer = device.CreateBuffer(geometryDesc, "indices");
		device.SetBufferData(staticVertices, vertices, sizeof vertices);
		device.SetBufferData(indexBuffer, indices, sizeof indices);
		const auto moveTo = [&](float x) {
			float moved[9];
			for (int i = 0; i < 9; i++)
				moved[i] = vertices[i] + (i % 3 == 0 ? x : 0.0f);
			device.SetBufferData(movingVertices, moved, sizeof moved);
		};

		BottomLevelGeometry geometry;
		geometry.Vertices = staticVertices;
		geometry.VertexStride = 3 * sizeof(float);
		geometry.VertexCount = 3;
		geometry.Indices = indexBuffer;
		geometry.IndexCount = 3;
		const AccelerationStructureHandle still = device.CreateBottomLevel({ &geometry, 1 }, "still triangle");
		geometry.Vertices = movingVertices;
		const AccelerationStructureHandle dynamic = device.CreateDynamicBottomLevel({ &geometry, 1 }, "refit triangle");
		REQUIRE(IsValid(still));
		REQUIRE(IsValid(dynamic));

		TopLevelInstance instances[2]{};
		for (int i = 0; i < 2; i++)
		{
			instances[i].Transform[0][0] = instances[i].Transform[1][1] = instances[i].Transform[2][2] = 1.0f;
			instances[i].CustomIndexAndMask = (uint32_t)i | (0xFFu << 24);
		}
		instances[0].BottomLevel = device.GetBottomLevelAddress(still);
		instances[1].BottomLevel = device.GetBottomLevelAddress(dynamic);
		BufferDesc instanceDesc;
		instanceDesc.HostVisible = true;
		instanceDesc.Usage = BufferUsage::AccelerationInput;
		instanceDesc.Size = sizeof instances;
		const BufferHandle instanceBuffer = device.CreateBuffer(instanceDesc, "instances");
		const AccelerationStructureHandle topLevel = device.CreateTopLevel(2, "refit scene");
		REQUIRE(IsValid(topLevel));

		const ShaderHandle shader = device.CreateShader(std::span<const uint32_t>(kRhiSelftestRayQueryCompSpirv), ShaderStage::Compute, "rhi_selftest_rayquery.comp");
		const ResourceSlot slots[] = {
			{ .Kind = ResourceKind::AccelerationStructure, .Name = "topLevel" },
			{ .Kind = ResourceKind::BufferRW, .Name = "out" },
		};
		ComputePipelineDesc desc;
		desc.ComputeShader = shader;
		desc.PushConstantSize = 2 * sizeof(uint32_t);
		desc.Resources = { slots, 0 };
		const PipelineHandle pipeline = device.CreateComputePipeline(desc, "trace");
		BufferDesc outDesc;
		outDesc.Size = 4 * sizeof(uint32_t);
		outDesc.HostVisible = true;
		outDesc.Usage = BufferUsage::Storage;
		const BufferHandle out = device.CreateBuffer(outDesc, "hits");
		gpu.BeginFrame(1);
		gpu.BeginFrame(2);

		// One frame: the builds, then the four rays up z at x = 0, 10, 10, 5
		// (the shader's; nothing here is alpha-tested); returns what each hit
		// (the instance + 1, 0: nothing).
		uint32_t frame = 3;
		const auto trace = [&](AccelerationBuild how, uint32_t count) {
			const uint32_t sentinel[4] = { 99, 99, 99, 99 };
			device.SetBufferData(out, sentinel, sizeof sentinel);
			device.SetBufferData(instanceBuffer, instances, sizeof instances);
			gpu.BeginFrame(frame++);
			rg::TransientTexturePool pool;
			rg::RenderGraph graph(pool);
			const rg::RGBuffer result = graph.ImportBuffer(out, BufferState::Undefined);
			auto& pass = graph.AddPass("Build and trace");
			pass.Write(result, BufferState::ComputeWrite);
			pass.SetExecute([=](CommandList& list, const rg::PassResources&) {
				BottomLevelGeometry moving = geometry;
				list.BuildBottomLevel(dynamic, { &moving, 1 }, how);
				list.BuildTopLevel(topLevel, instanceBuffer, 0, count, how);
				list.BindPipeline(pipeline);
				const ResourceBinding bindings[] = { ResourceBinding::Of(topLevel), ResourceBinding::Of(out) };
				list.SetResources(bindings);
				list.Dispatch(1, 1, 1);
			});
			auto& readback = graph.AddPass("Readback");
			readback.Write(result, BufferState::HostRead);
			graph.Compile();
			gpu.Submit([&](VulkanCommandList& list) { graph.Execute(device, list); });
			const uint32_t* hits = static_cast<const uint32_t*>(device.GetBufferMappedData(out));
			return std::vector<uint32_t>(hits, hits + 4);
		};
		// Built: the still triangle under x = 0, the moving one under x = 10.
		moveTo(10.0f);
		CHECK(trace(AccelerationBuild::Refit, 2) == std::vector<uint32_t>{ 1u, 2u, 2u, 0u });
		// Refit: the moving triangle to x = 5, the still one's instance to x = 10.
		moveTo(5.0f);
		instances[0].Transform[0][3] = 10.0f;
		CHECK(trace(AccelerationBuild::Refit, 2) == std::vector<uint32_t>{ 0u, 1u, 1u, 2u });
		// Another count: rebuilt (the moving one's instance dropped).
		CHECK(trace(AccelerationBuild::Refit, 1) == std::vector<uint32_t>{ 0u, 1u, 1u, 0u });
		// And refit again at that count.
		instances[0].Transform[0][3] = 5.0f;
		CHECK(trace(AccelerationBuild::Refit, 1) == std::vector<uint32_t>{ 0u, 0u, 0u, 1u });
		device.DestroyPipeline(pipeline);
		device.DestroyShader(shader);
		device.DestroyAccelerationStructure(topLevel);
		device.DestroyAccelerationStructure(still);
		device.DestroyAccelerationStructure(dynamic);
		device.DestroyBuffer(instanceBuffer);
		device.DestroyBuffer(staticVertices);
		device.DestroyBuffer(movingVertices);
		device.DestroyBuffer(indexBuffer);
		device.DestroyBuffer(out);
	}

	// The validation layer's errors a sink buffered.
	static std::vector<std::string> ValidationErrors(const ValidationSink& sink)
	{
		std::vector<std::string> errors;
#if defined(HEARTH_GPU_DEBUG)
		for (const std::string& message : sink.Snapshot().ValidationMessages)
			if (message.rfind("[ERROR]", 0) == 0)
				errors.push_back(message);
#else
		(void)sink;
#endif
		return errors;
	}

	// The graph's acceleration-structure barrier on a real device: a top
	// level built in one pass and traced in the next through the graph's
	// declared states, with the barrier between them derived (not the
	// build's own), and the validation layer reporting nothing - the
	// states' stage and access masks are legal together.
	TEST_CASE("rhi gpu: a top level built in one pass and traced in the next through the graph's barrier, clean under validation")
	{
		ValidationSink sink;
		Gpu gpu(&sink);
		VulkanRhiDevice& device = gpu.Rhi;
		if (!device.SupportsRayQuery())
		{
			MESSAGE("the device has no ray queries: nothing to test");
			return;
		}
		if (!device.GetVulkan()->IsValidationEnabled())
			MESSAGE("no validation: the trace and the barriers are checked, the masks are not");

		const float vertices[] = { -1.0f, -1.0f, 0.0f, 3.0f, -1.0f, 0.0f, -1.0f, 3.0f, 0.0f };
		const uint32_t indices[] = { 0, 1, 2 };
		BufferDesc geometryDesc;
		geometryDesc.HostVisible = true;
		geometryDesc.Usage = BufferUsage::Vertex | BufferUsage::AccelerationInput;
		geometryDesc.Size = sizeof vertices;
		const BufferHandle vertexBuffer = device.CreateBuffer(geometryDesc, "vertices");
		geometryDesc.Usage = BufferUsage::Index | BufferUsage::AccelerationInput;
		geometryDesc.Size = sizeof indices;
		const BufferHandle indexBuffer = device.CreateBuffer(geometryDesc, "indices");
		device.SetBufferData(vertexBuffer, vertices, sizeof vertices);
		device.SetBufferData(indexBuffer, indices, sizeof indices);
		BottomLevelGeometry geometry;
		geometry.Vertices = vertexBuffer;
		geometry.VertexStride = 3 * sizeof(float);
		geometry.VertexCount = 3;
		geometry.Indices = indexBuffer;
		geometry.IndexCount = 3;
		const AccelerationStructureHandle triangle = device.CreateBottomLevel({ &geometry, 1 }, "triangle");
		const AccelerationStructureHandle topLevel = device.CreateTopLevel(1, "graph scene");
		REQUIRE(IsValid(triangle));
		REQUIRE(IsValid(topLevel));

		TopLevelInstance instance{};
		instance.Transform[0][0] = instance.Transform[1][1] = instance.Transform[2][2] = 1.0f;
		instance.CustomIndexAndMask = 0u | (0xFFu << 24);
		instance.BottomLevel = device.GetBottomLevelAddress(triangle);
		BufferDesc instanceDesc;
		instanceDesc.HostVisible = true;
		instanceDesc.Usage = BufferUsage::AccelerationInput;
		instanceDesc.Size = sizeof instance;
		const BufferHandle instanceBuffer = device.CreateBuffer(instanceDesc, "instance");

		const ShaderHandle shader = device.CreateShader(std::span<const uint32_t>(kRhiSelftestRayQueryCompSpirv), ShaderStage::Compute, "rhi_selftest_rayquery.comp");
		const ResourceSlot slots[] = {
			{ .Kind = ResourceKind::AccelerationStructure, .Name = "topLevel" },
			{ .Kind = ResourceKind::BufferRW, .Name = "out" },
		};
		ComputePipelineDesc desc;
		desc.ComputeShader = shader;
		desc.PushConstantSize = 2 * sizeof(uint32_t);
		desc.Resources = { slots, 0 };
		const PipelineHandle pipeline = device.CreateComputePipeline(desc, "trace");
		BufferDesc outDesc;
		outDesc.Size = 4 * sizeof(uint32_t);
		outDesc.HostVisible = true;
		outDesc.Usage = BufferUsage::Storage;
		const BufferHandle out = device.CreateBuffer(outDesc, "hits");
		gpu.BeginFrame(1);
		gpu.BeginFrame(2);

		// Two frames: the first finds the structure never built (imported
		// Undefined), the second as the first frame left it (carried in
		// RayQueryRead, rebuilt in place) - the engine's shape.
		AccelerationState carried = AccelerationState::Undefined;
		for (uint32_t frame = 3; frame < 5; frame++)
		{
			INFO("frame " << frame);
			const uint32_t sentinel[4] = { 99, 99, 99, 99 };
			device.SetBufferData(out, sentinel, sizeof sentinel);
			device.SetBufferData(instanceBuffer, &instance, sizeof instance);
			gpu.BeginFrame(frame);
			rg::TransientTexturePool pool;
			rg::RenderGraph graph(pool);
			const rg::RGAccelerationStructure scene = graph.ImportAccelerationStructure(topLevel, carried);
			const rg::RGBuffer result = graph.ImportBuffer(out, BufferState::Undefined);
			auto& build = graph.AddPass("Build");
			build.Write(scene, AccelerationState::Build);
			build.SetExecute([=](CommandList& list, const rg::PassResources& resources) {
				list.BuildTopLevel(resources.GetAccelerationStructure(scene), instanceBuffer, 0, 1);
			});
			auto& trace = graph.AddPass("Trace");
			trace.Read(scene, AccelerationState::RayQueryRead);
			trace.Write(result, BufferState::ComputeWrite);
			trace.SetExecute([=](CommandList& list, const rg::PassResources& resources) {
				list.BindPipeline(pipeline);
				const ResourceBinding bindings[] = { ResourceBinding::Of(resources.GetAccelerationStructure(scene)), ResourceBinding::Of(out) };
				list.SetResources(bindings);
				list.Dispatch(1, 1, 1);
			});
			auto& readback = graph.AddPass("Readback");
			readback.Write(result, BufferState::HostRead);
			graph.Compile();
			// The derived barriers: into the build, then the build to the
			// ray query.
			std::vector<std::pair<std::string, std::string>> derived;
			for (const rg::RenderGraph::CompiledBarrier& barrier : graph.GetCompiledBarriers())
				if (barrier.IsAcceleration)
					derived.push_back({ barrier.FromName(), barrier.ToName() });
			REQUIRE(derived.size() == 2);
			CHECK(derived[0].first == std::string(AccelerationStateName(carried)));
			CHECK(derived[1] == std::make_pair(std::string("Build"), std::string("RayQueryRead")));
			gpu.Submit([&](VulkanCommandList& list) { graph.Execute(device, list); });
			carried = graph.GetFinalState(scene);
			CHECK(carried == AccelerationState::RayQueryRead);
			const uint32_t* hits = static_cast<const uint32_t*>(device.GetBufferMappedData(out));
			// The rays at x = 0, 10, 10 and 5 (the shader's): the triangle
			// covers x in [-1, 2) at y = 0, so only the first hits.
			CHECK(std::vector<uint32_t>(hits, hits + 4) == std::vector<uint32_t>{ 1u, 0u, 0u, 0u });
		}
		device.WaitIdle();
		const std::vector<std::string> errors = ValidationErrors(sink);
		for (const std::string& error : errors)
			MESSAGE(error);
		CHECK(errors.empty());
		device.DestroyPipeline(pipeline);
		device.DestroyShader(shader);
		device.DestroyAccelerationStructure(topLevel);
		device.DestroyAccelerationStructure(triangle);
		device.DestroyBuffer(instanceBuffer);
		device.DestroyBuffer(vertexBuffer);
		device.DestroyBuffer(indexBuffer);
		device.DestroyBuffer(out);
	}

	// A readback, delivered at the Poll after the GPU is done (never inside
	// the call).
	static std::vector<uint8_t> ReadBack(VulkanRhiDevice& device, TextureHandle texture, TextureState state, uint32_t& width, uint32_t& height)
	{
		bool done = false, ok = false;
		std::vector<uint8_t> pixels;
		device.ReadTextureAsync(texture, state, [&](bool success, std::vector<uint8_t> texels, uint32_t w, uint32_t h) {
			done = true;
			ok = success;
			pixels = std::move(texels);
			width = w;
			height = h;
		});
		CHECK_FALSE(done);
		device.WaitIdle();
		device.Poll();
		CHECK(done);
		CHECK(ok);
		return pixels;
	}

	TEST_CASE("rhi gpu: a 2D array and a cube array sample a chosen layer through their resource slots")
	{
		Gpu gpu;
		VulkanRhiDevice& device = gpu.Rhi;

		// Three layers, red 50, 100, 150; two cubes, cube 1's +X red 0.5.
		TextureDesc arrayDesc;
		arrayDesc.ArrayLayers = 3;
		const TextureHandle array = device.CreateTexture(arrayDesc, nullptr, 0, "array");
		for (uint32_t layer = 0; layer < 3; layer++)
		{
			const uint8_t texel[4] = { (uint8_t)(50 * (layer + 1)), 0, 0, 255 };
			device.SetTextureSubresource(array, 0, layer, texel, sizeof texel);
		}
		TextureDesc cubesDesc;
		cubesDesc.PixelFormat = Format::R16G16B16A16_SFLOAT;
		cubesDesc.Cube = true;
		cubesDesc.ArrayLayers = 2;
		const TextureHandle cubes = device.CreateTexture(cubesDesc, nullptr, 0, "cube array");
		for (uint32_t layer = 0; layer < 12; layer++)
		{
			const uint16_t texel[4] = { ToHalf(layer == 6 ? 0.5f : 0.0f), 0, 0, ToHalf(1.0f) };
			device.SetTextureSubresource(cubes, 0, layer, texel, sizeof texel);
		}
		// A view of cube 1 alone is a cube; a 2D view of one layer of each.
		const TextureHandle cubeOne = device.CreateTextureView(cubes, { .BaseLayer = 6, .LayerCount = 6, .Dimension = TextureDimension::Cube }, "cube 1");
		CHECK(IsValid(cubeOne));
		TextureDesc targetDesc;
		targetDesc.Width = 2;
		targetDesc.Usage |= TextureUsage::ColorTarget;
		const TextureHandle target = device.CreateTexture(targetDesc, nullptr, 0, "results");

		const ShaderHandle vertex = device.CreateShader(std::span<const uint32_t>(kRhiSelftestFullscreenSpirv), ShaderStage::Vertex, "rhi_selftest_fullscreen.vert");
		const ShaderHandle fragment = device.CreateShader(std::span<const uint32_t>(kRhiSelftestArraysFragSpirv), ShaderStage::Fragment, "rhi_selftest_arrays.frag");
		const ResourceSlot slots[] = {
			{ .Kind = ResourceKind::Texture, .Dimension = TextureDimension::Texture2DArray, .Name = "array" },
			{ .Kind = ResourceKind::Texture, .Dimension = TextureDimension::CubeArray, .Name = "cube array" },
		};
		PipelineStateDesc desc;
		desc.VertexShader = vertex;
		desc.FragmentShader = fragment;
		desc.EnableBlend = false;
		desc.ColorAttachmentFormats[0] = Format::R8G8B8A8_UNORM;
		desc.PushConstantSize = 2 * sizeof(uint32_t);
		desc.PushConstantStages = kPushStageFragment;
		desc.Resources = { slots, 0 };
		const PipelineHandle pipeline = device.CreatePipeline(desc, "arrays");
		gpu.BeginFrame(1);
		gpu.BeginFrame(2);

		rg::TransientTexturePool pool;
		rg::RenderGraph graph(pool);
		const rg::RGTexture colourTarget = graph.Import(target, TextureState::Undefined);
		auto& draw = graph.AddPass("Arrays");
		draw.Write(colourTarget, TextureState::RenderTarget);
		draw.SetExecute([=](CommandList& list, const rg::PassResources&) {
			AttachmentDesc attachments;
			attachments.Colors[0] = target;
			list.BeginRendering({ &attachments, 1 });
			list.SetViewport(0.0f, 0.0f, 2.0f, 1.0f, 0.0f, 1.0f);
			list.SetScissor(0, 0, 2, 1);
			list.BindPipeline(pipeline);
			const ResourceBinding bindings[] = { ResourceBinding::Of(array), ResourceBinding::Of(cubes) };
			list.SetResources(bindings);
			list.Draw(3, 1, 0, 0);
			list.EndRendering();
		});
		graph.Compile();
		gpu.Submit([&](VulkanCommandList& list) { graph.Execute(device, list); });

		uint32_t width = 0, height = 0;
		const std::vector<uint8_t> pixels = ReadBack(device, target, TextureState::RenderTarget, width, height);
		REQUIRE(pixels.size() == 8u);
		CHECK(width == 2u);
		CHECK(pixels[0] == 150);
		// 0.5 converts to 127 or 128 (UNORM rounding is the driver's).
		CAPTURE((int)pixels[4]);
		CHECK(std::abs((int)pixels[4] - 128) <= 1);

		device.DestroyPipeline(pipeline);
		device.DestroyShader(vertex);
		device.DestroyShader(fragment);
		device.DestroyTexture(cubeOne);
		for (const TextureHandle texture : { array, cubes, target })
			device.DestroyTexture(texture);
	}

	TEST_CASE("rhi gpu: a 3D texture's levels upload whole and sample through a volume slot, filtered across slices and levels and repeated")
	{
		Gpu gpu;
		VulkanRhiDevice& device = gpu.Rhi;

		// 8x8x8 R8 with every level: level 0 holds z * 28 + y * 3 + x (each
		// axis tells apart), levels 1..3 one value each.
		constexpr uint32_t kSize = 8;
		TextureDesc volumeDesc;
		volumeDesc.Width = kSize;
		volumeDesc.Height = kSize;
		volumeDesc.Depth = kSize;
		volumeDesc.MipLevels = 4;
		volumeDesc.PixelFormat = Format::R8_UNORM;
		const TextureHandle volume = device.CreateTexture(volumeDesc, nullptr, 0, "volume");
		REQUIRE(IsValid(volume));
		const auto texel = [](uint32_t x, uint32_t y, uint32_t z) { return (float)(z * 28 + y * 3 + x); };
		std::vector<uint8_t> level0(kSize * kSize * kSize);
		for (uint32_t z = 0; z < kSize; z++)
			for (uint32_t y = 0; y < kSize; y++)
				for (uint32_t x = 0; x < kSize; x++)
					level0[(z * kSize + y) * kSize + x] = (uint8_t)texel(x, y, z);
		device.SetTextureSubresource(volume, 0, 0, level0.data(), level0.size());
		const uint8_t levelValues[4] = { 0, 230, 240, 250 };
		for (uint32_t mip = 1; mip < 4; mip++)
		{
			const uint32_t extent = kSize >> mip;
			const std::vector<uint8_t> level((size_t)extent * extent * extent, levelValues[mip]);
			device.SetTextureSubresource(volume, mip, 0, level.data(), level.size());
		}
		// A view from level 1 is a volume of its own.
		const TextureHandle coarse = device.CreateTextureView(volume, { .BaseMip = 1, .MipCount = 3, .Dimension = TextureDimension::Texture3D }, "volume from level 1");
		REQUIRE(IsValid(coarse));

		// Each point: the coordinate, the level, and the value it reads (in
		// 8-bit steps).
		const auto centre = [](uint32_t i) { return ((float)i + 0.5f) / (float)kSize; };
		struct Probe
		{
			float Point[4];
			float Expected;
		};
		const Probe probes[] = {
			{ { centre(1), centre(2), centre(3), 0.0f }, texel(1, 2, 3) },
			{ { centre(7), centre(0), centre(5), 0.0f }, texel(7, 0, 5) },
			{ { centre(0), centre(7), centre(7), 0.0f }, texel(0, 7, 7) },
			{ { centre(4), centre(4), centre(0), 0.0f }, texel(4, 4, 0) },
			{ { 0.5f, 0.5f, 0.5f, 1.0f }, 230.0f },
			{ { 0.5f, 0.5f, 0.5f, 2.0f }, 240.0f },
			{ { 0.5f, 0.5f, 0.5f, 3.0f }, 250.0f },
			// Between levels 1 and 2.
			{ { 0.5f, 0.5f, 0.5f, 1.5f }, 235.0f },
			// Halfway between slices 3 and 4.
			{ { centre(1), centre(2), 0.5f, 0.0f }, (texel(1, 2, 3) + texel(1, 2, 4)) / 2.0f },
			// On the volume's edge in z, repeat blends slice 7 with slice 0.
			{ { centre(0), centre(0), 0.0f, 0.0f }, (texel(0, 0, 7) + texel(0, 0, 0)) / 2.0f },
			// Past the volume in x and z, repeat wraps.
			{ { 1.0f + centre(0), centre(0), 1.0f + centre(3), 0.0f }, texel(0, 0, 3) },
		};
		constexpr uint32_t kProbes = (uint32_t)std::size(probes);

		BufferDesc pointsDesc;
		pointsDesc.Size = kProbes * 4 * sizeof(float);
		pointsDesc.HostVisible = true;
		pointsDesc.Usage = BufferUsage::Storage;
		const BufferHandle points = device.CreateBuffer(pointsDesc, "points");
		std::vector<float> pointData;
		for (const Probe& probe : probes)
			pointData.insert(pointData.end(), probe.Point, probe.Point + 4);
		device.SetBufferData(points, pointData.data(), pointsDesc.Size);
		BufferDesc outDesc;
		outDesc.Size = kProbes * sizeof(float);
		outDesc.HostVisible = true;
		outDesc.Usage = BufferUsage::Storage;
		const BufferHandle whole = device.CreateBuffer(outDesc, "whole volume samples");
		const BufferHandle fromLevel1 = device.CreateBuffer(outDesc, "level 1 view samples");
		const std::vector<float> zeros(kProbes, -1.0f);
		device.SetBufferData(whole, zeros.data(), outDesc.Size);
		device.SetBufferData(fromLevel1, zeros.data(), outDesc.Size);

		const SamplerHandle repeat = device.CreateSampler({ .Linear = true, .Repeat = true }, "trilinear repeat");
		const ShaderHandle shader = device.CreateShader(std::span<const uint32_t>(kRhiSelftestVolumeSpirv), ShaderStage::Compute, "rhi_selftest_volume.comp");
		const ResourceSlot slots[] = {
			{ .Kind = ResourceKind::Texture, .Dimension = TextureDimension::Texture3D, .Name = "volume" },
			{ .Kind = ResourceKind::Buffer, .Name = "points" },
			{ .Kind = ResourceKind::BufferRW, .Name = "out" },
		};
		ComputePipelineDesc desc;
		desc.ComputeShader = shader;
		desc.PushConstantSize = 7 * sizeof(uint32_t);
		desc.Resources = { slots, 4 * sizeof(uint32_t) };
		const PipelineHandle pipeline = device.CreateComputePipeline(desc, "volume");
		// The texture-and-sampler pairs' entries exist before the record
		// starts that bring the set up to date.
		CHECK(device.ResourceSetEntry(volume, repeat, 0) != device.ResourceSetEntry(volume, {}, 0));
		device.ResourceSetEntry(coarse, repeat, 0);
		gpu.BeginFrame(1);
		gpu.BeginFrame(2);

		rg::TransientTexturePool pool;
		rg::RenderGraph graph(pool);
		const rg::RGBuffer pointsIn = graph.ImportBuffer(points, BufferState::Undefined);
		const rg::RGBuffer wholeOut = graph.ImportBuffer(whole, BufferState::Undefined);
		const rg::RGBuffer levelOut = graph.ImportBuffer(fromLevel1, BufferState::Undefined);
		auto& sample = graph.AddPass("Sample volume");
		sample.Read(pointsIn, BufferState::ComputeRead);
		sample.Write(wholeOut, BufferState::ComputeWrite);
		sample.Write(levelOut, BufferState::ComputeWrite);
		sample.SetExecute([=](CommandList& list, const rg::PassResources&) {
			list.BindPipeline(pipeline);
			const uint32_t push[4] = { kProbes, 0, 0, 0 };
			list.PushConstants(kPushStageCompute, 0, push, sizeof push);
			const ResourceBinding wholeBindings[] = { ResourceBinding::Of(volume, repeat), ResourceBinding::Of(points), ResourceBinding::Of(whole) };
			list.SetResources(wholeBindings);
			list.Dispatch(1, 1, 1);
			const ResourceBinding levelBindings[] = { ResourceBinding::Of(coarse, repeat), ResourceBinding::Of(points), ResourceBinding::Of(fromLevel1) };
			list.SetResources(levelBindings);
			list.Dispatch(1, 1, 1);
		});
		auto& readback = graph.AddPass("Readback");
		readback.Write(wholeOut, BufferState::HostRead);
		readback.Write(levelOut, BufferState::HostRead);
		graph.Compile();
		gpu.Submit([&](VulkanCommandList& list) { graph.Execute(device, list); });

		const float* sampled = static_cast<const float*>(device.GetBufferMappedData(whole));
		REQUIRE(sampled != nullptr);
		for (uint32_t i = 0; i < kProbes; i++)
		{
			CAPTURE(i);
			CAPTURE(sampled[i] * 255.0f);
			CHECK(std::abs(sampled[i] * 255.0f - probes[i].Expected) <= 1.0f);
		}
		// The view's level 0 is the texture's level 1, and its levels end
		// where the texture's do.
		const float* viewSampled = static_cast<const float*>(device.GetBufferMappedData(fromLevel1));
		REQUIRE(viewSampled != nullptr);
		CHECK(std::abs(viewSampled[0] * 255.0f - 230.0f) <= 1.0f);
		CHECK(std::abs(viewSampled[4] * 255.0f - 240.0f) <= 1.0f);
		CHECK(std::abs(viewSampled[6] * 255.0f - 250.0f) <= 1.0f);

		// A volume is not read back.
		bool readDone = false, readOk = true;
		device.ReadTextureAsync(volume, TextureState::ShaderRead, [&](bool ok, std::vector<uint8_t>, uint32_t, uint32_t) {
			readDone = true;
			readOk = ok;
		});
		device.Poll();
		CHECK(readDone);
		CHECK_FALSE(readOk);

		device.DestroyPipeline(pipeline);
		device.DestroyShader(shader);
		device.DestroySampler(repeat);
		device.DestroyTexture(coarse);
		device.DestroyTexture(volume);
		for (const BufferHandle buffer : { points, whole, fromLevel1 })
			device.DestroyBuffer(buffer);
	}

	// Storage textures: a compute pass writes two volumes through write-only
	// StorageTexture slots, the graph moves them from StorageWrite to
	// ShaderRead, and a second pass reads them through volume slots.
	TEST_CASE("rhi gpu: a compute pass writes 3D storage textures (rgba16f, r32f) that a second pass samples, clean under validation")
	{
		ValidationSink sink;
		Gpu gpu(&sink);
		VulkanRhiDevice& device = gpu.Rhi;
		CHECK(device.GetLimits().StorageTexturesPerStage >= 4u);

		constexpr uint32_t kSize = 8;
		TextureDesc volumeDesc;
		volumeDesc.Width = kSize;
		volumeDesc.Height = kSize;
		volumeDesc.Depth = kSize;
		volumeDesc.PixelFormat = Format::R16G16B16A16_SFLOAT;
		volumeDesc.Usage = TextureUsage::Sampled | TextureUsage::Storage | TextureUsage::CopySrc;
		const TextureHandle volume = device.CreateTexture(volumeDesc, nullptr, 0, "storage volume");
		TextureDesc scalarDesc = volumeDesc;
		scalarDesc.Usage = TextureUsage::Sampled | TextureUsage::Storage;
		scalarDesc.PixelFormat = Format::R32_SFLOAT;
		const TextureHandle scalar = device.CreateTexture(scalarDesc, nullptr, 0, "storage scalar volume");
		TextureDesc sampledDesc = volumeDesc;
		sampledDesc.Usage = TextureUsage::Sampled;
		const TextureHandle sampledOnly = device.CreateTexture(sampledDesc, nullptr, 0, "sampled volume");
		TextureDesc flatDesc = volumeDesc;
		flatDesc.Depth = 1;
		const TextureHandle flat = device.CreateTexture(flatDesc, nullptr, 0, "storage 2D");
		REQUIRE(IsValid(volume));
		REQUIRE(IsValid(scalar));

		// A storage slot takes a texture made for storage, in its format and
		// dimension; each storage texture has its own entry.
		const ResourceSlot volumeSlot = { .Kind = ResourceKind::StorageTexture, .Dimension = TextureDimension::Texture3D, .Name = "volume",
			.StorageFormat = Format::R16G16B16A16_SFLOAT };
		const ResourceSlot scalarSlot = { .Kind = ResourceKind::StorageTexture, .Dimension = TextureDimension::Texture3D, .Name = "scalar",
			.StorageFormat = Format::R32_SFLOAT };
		const ResourceSlot flatSlot = { .Kind = ResourceKind::StorageTexture, .Dimension = TextureDimension::Texture2D, .Name = "flat",
			.StorageFormat = Format::R16G16B16A16_SFLOAT };
		uint32_t volumeIndex = ~0u, scalarIndex = ~0u, flatIndex = ~0u, refused = 0;
		std::string error;
		CHECK(device.ResolveResource(volumeSlot, ResourceBinding::Of(volume), volumeIndex, error));
		CHECK(device.ResolveResource(scalarSlot, ResourceBinding::Of(scalar), scalarIndex, error));
		CHECK(device.ResolveResource(flatSlot, ResourceBinding::Of(flat), flatIndex, error));
		CHECK(volumeIndex != scalarIndex);
		CHECK(flatIndex != volumeIndex);
		CHECK_FALSE(device.ResolveResource(volumeSlot, ResourceBinding::Of(scalar), refused, error)); // another format
		CHECK_FALSE(device.ResolveResource(volumeSlot, ResourceBinding::Of(sampledOnly), refused, error)); // not for storage
		CHECK_FALSE(device.ResolveResource(volumeSlot, ResourceBinding::Of(flat), refused, error)); // another dimension

		const ShaderHandle writeShader = device.CreateShader(std::span<const uint32_t>(kRhiSelftestStorageWriteSpirv), ShaderStage::Compute, "rhi_selftest_storage_write.comp");
		const ShaderHandle readShader = device.CreateShader(std::span<const uint32_t>(kRhiSelftestStorageReadSpirv), ShaderStage::Compute, "rhi_selftest_storage_read.comp");
		const ResourceSlot writeSlots[] = { volumeSlot, scalarSlot };
		ComputePipelineDesc writeDesc;
		writeDesc.ComputeShader = writeShader;
		writeDesc.PushConstantSize = 6 * sizeof(uint32_t);
		writeDesc.Resources = { writeSlots, 4 * sizeof(uint32_t) };
		const PipelineHandle writePipeline = device.CreateComputePipeline(writeDesc, "storage write");
		const ResourceSlot readSlots[] = {
			{ .Kind = ResourceKind::Texture, .Dimension = TextureDimension::Texture3D, .Name = "volume" },
			{ .Kind = ResourceKind::TextureUnfilterable, .Dimension = TextureDimension::Texture3D, .Name = "scalar" },
			{ .Kind = ResourceKind::BufferRW, .Name = "out" },
		};
		ComputePipelineDesc readDesc;
		readDesc.ComputeShader = readShader;
		readDesc.PushConstantSize = 7 * sizeof(uint32_t);
		readDesc.Resources = { readSlots, 4 * sizeof(uint32_t) };
		const PipelineHandle readPipeline = device.CreateComputePipeline(readDesc, "storage read");

		constexpr uint32_t kCells = kSize * kSize * kSize;
		BufferDesc outDesc;
		outDesc.Size = (kCells + 1) * 4 * sizeof(float);
		outDesc.HostVisible = true;
		outDesc.Usage = BufferUsage::Storage;
		const BufferHandle out = device.CreateBuffer(outDesc, "storage samples");
		const std::vector<float> fill((kCells + 1) * 4, -1.0f);
		device.SetBufferData(out, fill.data(), outDesc.Size);
		gpu.BeginFrame(1);
		gpu.BeginFrame(2);

		rg::TransientTexturePool pool;
		rg::RenderGraph graph(pool);
		const rg::RGTexture volumeIn = graph.Import(volume, TextureState::ShaderRead);
		const rg::RGTexture scalarIn = graph.Import(scalar, TextureState::ShaderRead);
		const rg::RGBuffer outBuffer = graph.ImportBuffer(out, BufferState::Undefined);
		auto& write = graph.AddPass("Store volumes");
		write.Write(volumeIn, TextureState::StorageWrite);
		write.Write(scalarIn, TextureState::StorageWrite);
		write.SetExecute([=](CommandList& list, const rg::PassResources&) {
			list.BindPipeline(writePipeline);
			const uint32_t push[4] = { kSize, 0, 0, 0 };
			list.PushConstants(kPushStageCompute, 0, push, sizeof push);
			const ResourceBinding bindings[] = { ResourceBinding::Of(volume), ResourceBinding::Of(scalar) };
			list.SetResources(bindings);
			list.Dispatch(kSize / 4, kSize / 4, kSize / 4);
		});
		auto& read = graph.AddPass("Sample volumes");
		read.Read(volumeIn, TextureState::ShaderRead);
		read.Read(scalarIn, TextureState::ShaderRead);
		read.Write(outBuffer, BufferState::ComputeWrite);
		read.SetExecute([=](CommandList& list, const rg::PassResources&) {
			list.BindPipeline(readPipeline);
			const uint32_t push[4] = { kSize, 0, 0, 0 };
			list.PushConstants(kPushStageCompute, 0, push, sizeof push);
			const ResourceBinding bindings[] = { ResourceBinding::Of(volume), ResourceBinding::Of(scalar), ResourceBinding::Of(out) };
			list.SetResources(bindings);
			list.Dispatch((kCells + 1 + 63) / 64, 1, 1);
		});
		auto& readback = graph.AddPass("Readback");
		readback.Write(outBuffer, BufferState::HostRead);
		// The whole volume copied out: rows at the copy pitch, slices one
		// after another.
		const uint32_t volumePitch = CopyRowPitch(kSize * 8, device.GetLimits());
		BufferDesc copyDesc;
		copyDesc.Size = (uint64_t)volumePitch * kSize * kSize;
		copyDesc.Usage = BufferUsage::Readback | BufferUsage::TransferDst;
		const BufferHandle volumeCopy = device.CreateBuffer(copyDesc, "volume copy");
		const rg::RGBuffer copyOut = graph.ImportBuffer(volumeCopy, BufferState::Undefined);
		auto& copyPass = graph.AddPass("Copy volume");
		copyPass.Read(volumeIn, TextureState::TransferSrc);
		copyPass.Write(copyOut, BufferState::TransferDst);
		copyPass.SetExecute([=](CommandList& list, const rg::PassResources&) { list.CopyTextureToBuffer(volume, volumeCopy, kSize, kSize, volumePitch, kSize); });
		auto& copyRead = graph.AddPass("Copy readback");
		copyRead.Write(copyOut, BufferState::HostRead);
		graph.Compile();
		uint32_t intoWrite = 0, intoRead = 0;
		for (const auto& barrier : graph.GetCompiledBarriers())
		{
			intoWrite += !barrier.IsBuffer && barrier.From == TextureState::ShaderRead && barrier.To == TextureState::StorageWrite;
			intoRead += !barrier.IsBuffer && barrier.From == TextureState::StorageWrite && barrier.To == TextureState::ShaderRead;
		}
		CHECK(intoWrite == 2u);
		CHECK(intoRead == 2u);
		gpu.Submit([&](VulkanCommandList& list) { graph.Execute(device, list); });
		CHECK(graph.GetFinalState(volumeIn) == TextureState::TransferSrc);

		const float* values = static_cast<const float*>(device.GetBufferMappedData(out));
		REQUIRE(values != nullptr);
		uint32_t wrong = 0;
		for (uint32_t i = 0; i < kCells; i++)
		{
			const float x = (float)(i % kSize), y = (float)((i / kSize) % kSize), z = (float)(i / (kSize * kSize));
			const float* v = values + i * 4;
			if (v[0] != x || v[1] != y || v[2] != z || v[3] != (float)i + 0.25f)
				wrong++;
		}
		CHECK(wrong == 0u);
		{
			const uint8_t* copied = static_cast<const uint8_t*>(device.GetBufferMappedData(volumeCopy));
			REQUIRE(copied != nullptr);
			uint32_t copyWrong = 0;
			for (uint32_t i = 0; i < kCells; i++)
			{
				const uint32_t x = i % kSize, y = (i / kSize) % kSize, z = i / (kSize * kSize);
				uint16_t h[4];
				std::memcpy(h, copied + ((size_t)z * kSize + y) * volumePitch + (size_t)x * 8, sizeof h);
				if (HalfToFloat(h[0]) != (float)x || HalfToFloat(h[1]) != (float)y || HalfToFloat(h[2]) != (float)z || HalfToFloat(h[3]) != 1.0f)
					copyWrong++;
			}
			CHECK(copyWrong == 0u);
		}
		// Filtered across the cells, in x alone.
		const float* filtered = values + kCells * 4;
		CHECK(std::abs(filtered[0] - 1.5f) <= 1.0e-3f);
		CHECK(std::abs(filtered[1] - 2.0f) <= 1.0e-3f);
		CHECK(std::abs(filtered[2] - 3.0f) <= 1.0e-3f);
		CHECK(std::abs(filtered[3] - 1.0f) <= 1.0e-3f);

		device.WaitIdle();
		const std::vector<std::string> errors = ValidationErrors(sink);
		for (const std::string& message : errors)
			MESSAGE(message);
		CHECK(errors.empty());

		// A destroyed storage texture's entry is recycled through the retire
		// queue, once every slot's set has dropped it, to the next one made.
		device.DestroyTexture(flat);
		for (uint32_t frame = 3; frame < 11; frame++)
		{
			gpu.BeginFrame(frame);
			device.DrainRetireQueue();
		}
		const TextureHandle again = device.CreateTexture(flatDesc, nullptr, 0, "storage 2D again");
		uint32_t againIndex = ~0u;
		CHECK(device.ResolveResource(flatSlot, ResourceBinding::Of(again), againIndex, error));
		CHECK(againIndex == flatIndex);

		device.DestroyPipeline(writePipeline);
		device.DestroyPipeline(readPipeline);
		device.DestroyShader(writeShader);
		device.DestroyShader(readShader);
		for (const TextureHandle texture : { volume, scalar, sampledOnly, again })
			device.DestroyTexture(texture);
device.DestroyBuffer(volumeCopy);
				device.DestroyBuffer(out);
	}

	TEST_CASE("rhi gpu: the device says how much of its memory is in use, and a texture counts")
	{
		Gpu gpu;
		VulkanRhiDevice& device = gpu.Rhi;
		const VideoMemory before = device.GetVideoMemory();
		if (before.Budget == 0) // a driver that does not say
		{
			CHECK(before.Used == 0);
			return;
		}
		// Written, so that a driver that waits for the first use counts it.
		const std::vector<uint8_t> texels(4096 * 4096 * 4, 0x55);
		TextureDesc desc;
		desc.Width = desc.Height = 4096;
		const TextureHandle texture = device.CreateTexture(desc, texels.data(), texels.size(), "64 MB");
		CHECK(device.GetVideoMemory().Used >= before.Used + texels.size() / 2);
		device.DestroyTexture(texture);

		// Small ones share the allocator's blocks. Gone, they no longer count,
		// though it keeps the blocks.
		desc.Width = desc.Height = 512;
		std::vector<TextureHandle> small;
		for (int i = 0; i < 48; i++)
			small.push_back(device.CreateTexture(desc, texels.data(), 512 * 512 * 4, "1 MB"));
		const uint64_t full = device.GetVideoMemory().Used;
		for (const TextureHandle handle : small)
			device.DestroyTexture(handle);
		for (uint32_t frame = 3; frame < 11; frame++)
		{
			gpu.BeginFrame(frame);
			device.DrainRetireQueue();
		}
		CHECK(device.GetVideoMemory().Used + 40 * 1024 * 1024 <= full);
	}

	TEST_CASE("rhi gpu: copies move texture regions (colour and part of a depth texture), a depth clear value lands, async reads return texels and bytes")
	{
		Gpu gpu;
		VulkanRhiDevice& device = gpu.Rhi;
		CHECK(device.SupportsFormat(Format::R8G8B8A8_UNORM, TextureUsage::Sampled | TextureUsage::ColorTarget | TextureUsage::CopySrc));
		CHECK(device.SupportsFormat(Format::D32_SFLOAT, TextureUsage::DepthTarget));
		CHECK_FALSE(device.SupportsFormat(Format::D32_SFLOAT, TextureUsage::ColorTarget));

		// A 4x4 source whose texel (x, y) is red 16x + 4y; a cleared target.
		std::vector<uint8_t> texels(4 * 4 * 4);
		for (uint32_t y = 0; y < 4; y++)
			for (uint32_t x = 0; x < 4; x++)
			{
				uint8_t* t = &texels[(y * 4 + x) * 4];
				t[0] = (uint8_t)(16 * x + 4 * y), t[1] = 0, t[2] = 0, t[3] = 255;
			}
		TextureDesc sourceDesc;
		sourceDesc.Width = 4;
		sourceDesc.Height = 4;
		const TextureHandle source = device.CreateTexture(sourceDesc, texels.data(), texels.size(), "copy source");
		TextureDesc colourDesc = sourceDesc;
		colourDesc.Usage |= TextureUsage::ColorTarget;
		const TextureHandle colour = device.CreateTexture(colourDesc, nullptr, 0, "copy target");
		TextureDesc depthDesc;
		depthDesc.Width = 2;
		depthDesc.Height = 2;
		depthDesc.PixelFormat = Format::D32_SFLOAT;
		depthDesc.Usage |= TextureUsage::DepthTarget;
		const TextureHandle depthA = device.CreateTexture(depthDesc, nullptr, 0, "depth a");
		const TextureHandle depthB = device.CreateTexture(depthDesc, nullptr, 0, "depth b");

		rg::TransientTexturePool pool;
		rg::RenderGraph graph(pool);
		const rg::RGTexture src = graph.Import(source, TextureState::ShaderRead);
		const rg::RGTexture dst = graph.Import(colour, TextureState::Undefined);
		const rg::RGTexture a = graph.Import(depthA, TextureState::Undefined);
		const rg::RGTexture b = graph.Import(depthB, TextureState::Undefined);
		auto& clearColour = graph.AddPass("Clear colour");
		clearColour.Write(dst, TextureState::RenderTarget);
		clearColour.SetExecute([=](CommandList& list, const rg::PassResources&) {
			AttachmentDesc attachments;
			attachments.Colors[0] = colour;
			list.BeginRendering({ &attachments, 1 });
			list.EndRendering();
		});
		auto& clearA = graph.AddPass("Clear depth a to 0.25");
		clearA.Write(a, TextureState::DepthWrite);
		clearA.SetExecute([=](CommandList& list, const rg::PassResources&) {
			AttachmentDesc attachments;
			attachments.ColorCount = 0;
			attachments.Depth = depthA;
			attachments.DepthClearValue = 0.25f;
			list.BeginRendering({ &attachments, 1 });
			list.EndRendering();
		});
		auto& clearB = graph.AddPass("Clear depth b to 1");
		clearB.Write(b, TextureState::DepthWrite);
		clearB.SetExecute([=](CommandList& list, const rg::PassResources&) {
			AttachmentDesc attachments;
			attachments.ColorCount = 0;
			attachments.Depth = depthB;
			list.BeginRendering({ &attachments, 1 });
			list.EndRendering();
		});
		auto& copyColour = graph.AddPass("Copy a colour region");
		copyColour.Read(src, TextureState::TransferSrc);
		copyColour.Write(dst, TextureState::TransferDst);
		copyColour.SetExecute([=](CommandList& list, const rg::PassResources&) {
			list.CopyTexture(source, colour, { .SrcX = 1, .SrcY = 1, .DstX = 2, .DstY = 0, .Width = 2, .Height = 2 });
		});
		auto& copyDepth = graph.AddPass("Copy one depth texel");
		copyDepth.Read(a, TextureState::TransferSrc);
		copyDepth.Write(b, TextureState::TransferDst);
		copyDepth.SetExecute([=](CommandList& list, const rg::PassResources&) {
			list.CopyTexture(depthA, depthB, { .DstX = 1, .DstY = 1, .Width = 1, .Height = 1 });
		});
		graph.Compile();
		gpu.Submit([&](VulkanCommandList& list) { graph.Execute(device, list); });

		uint32_t width = 0, height = 0;
		const std::vector<uint8_t> copied = ReadBack(device, colour, TextureState::TransferDst, width, height);
		REQUIRE(copied.size() == 64u);
		// (2, 0) <- (1, 1) = 20, (3, 0) <- (2, 1) = 36, (2, 1) <- (1, 2) = 24, (3, 1) <- (2, 2) = 40;
		// the rest stays cleared (0).
		CHECK(copied[(0 * 4 + 2) * 4] == 20);
		CHECK(copied[(0 * 4 + 3) * 4] == 36);
		CHECK(copied[(1 * 4 + 2) * 4] == 24);
		CHECK(copied[(1 * 4 + 3) * 4] == 40);
		CHECK(copied[(0 * 4 + 0) * 4] == 0);
		CHECK(copied[(3 * 4 + 3) * 4] == 0);

		const std::vector<uint8_t> depthBytes = ReadBack(device, depthB, TextureState::TransferDst, width, height);
		REQUIRE(depthBytes.size() == 16u);
		float depth[4];
		std::memcpy(depth, depthBytes.data(), sizeof depth);
		CHECK(depth[0] == 1.0f);
		CHECK(depth[3] == 0.25f);

		BufferDesc bufferDesc;
		bufferDesc.Size = 16;
		bufferDesc.HostVisible = true;
		bufferDesc.Usage = BufferUsage::Storage | BufferUsage::TransferSrc;
		const BufferHandle buffer = device.CreateBuffer(bufferDesc, "read me");
		const uint32_t words[4] = { 11, 22, 33, 44 };
		device.SetBufferData(buffer, words, sizeof words);
		bool done = false;
		std::vector<uint8_t> bytes;
		device.ReadBufferAsync(buffer, 4, 8, [&](bool ok, std::vector<uint8_t> read) {
			done = ok;
			bytes = std::move(read);
		});
		device.WaitIdle();
		device.Poll();
		REQUIRE(done);
		REQUIRE(bytes.size() == 8u);
		uint32_t read[2];
		std::memcpy(read, bytes.data(), sizeof read);
		CHECK(read[0] == 22u);
		CHECK(read[1] == 33u);

		device.DestroyBuffer(buffer);
		for (const TextureHandle texture : { source, colour, depthA, depthB })
			device.DestroyTexture(texture);
	}

	TEST_CASE("rhi gpu: a texture's own sampler is replaced, and a view's apart from its texture's")
	{
		Gpu gpu;
		VulkanRhiDevice& device = gpu.Rhi;
		TextureDesc desc;
		desc.Width = 2;
		desc.Height = 2;
		const std::vector<uint8_t> texels(16, 255);
		const TextureHandle texture = device.CreateTexture(desc, texels.data(), texels.size(), "sampled");
		SamplerDesc nearestDesc;
		nearestDesc.Linear = false;
		nearestDesc.Repeat = false;
		const SamplerHandle nearest = device.CreateSampler(nearestDesc, "nearest clamp");
		SamplerDesc repeatDesc;
		repeatDesc.Anisotropy = true;
		const SamplerHandle repeat = device.CreateSampler(repeatDesc, "linear repeat");

		// A set entry without a sampler of its own carries the texture's.
		CHECK(device.ResourceSetEntry(texture, {}, 0) != device.ResourceSetEntry(texture, nearest, 0));
		device.SetTextureSampler(texture, nearest);
		CHECK(device.ResourceSetEntry(texture, {}, 0) == device.ResourceSetEntry(texture, nearest, 0));

		// A view made afterwards starts with it; replacing the view's leaves
		// the texture's.
		const TextureHandle view = device.CreateTextureView(texture, {}, "view");
		CHECK(device.ResourceSetEntry(view, {}, 0) == device.ResourceSetEntry(view, nearest, 0));
		device.SetTextureSampler(view, repeat);
		CHECK(device.ResourceSetEntry(view, {}, 0) == device.ResourceSetEntry(view, repeat, 0));
		CHECK(device.ResourceSetEntry(texture, {}, 0) == device.ResourceSetEntry(texture, nearest, 0));

		device.DestroyTexture(view);
		device.DestroyTexture(texture);
		device.DestroySampler(nearest);
		device.DestroySampler(repeat);
	}

	// ---- Block-compressed textures ----------------------------------------------

	// A block's bits, from the lowest of its first byte.
	static uint32_t BlockBits(const uint8_t* block, uint32_t first, uint32_t count)
	{
		uint32_t value = 0;
		for (uint32_t i = 0; i < count; ++i)
			value |= (uint32_t)((block[(first + i) / 8] >> ((first + i) % 8)) & 1u) << i;
		return value;
	}

	// How far from the exact fraction a GPU blends BC4's two endpoints, as a
	// share of their distance: NVIDIA's weights are of 257, 96 where 2/5
	// asks for 102.8. An endpoint itself, a 0 and a 1 are exact. One that
	// blends in 8 bits rounds down besides.
	static constexpr float kBc4WeightError = 0.027f;

	// One texel of a BC4 block (a channel of BC5), and in `slack` how far a
	// GPU's may be from it.
	static float DecodeBc4(const uint8_t* block, uint32_t x, uint32_t y, float& slack)
	{
		const float a = block[0], b = block[1];
		const uint32_t index = BlockBits(block, 16 + 3 * (y * 4 + x), 3);
		if (index < 2)
			return (index == 0 ? a : b) / 255.0f;
		if (block[0] > block[1] || index < 6)
			slack = (kBc4WeightError * std::abs(a - b) + 0.5f) / 255.0f;
		if (block[0] > block[1])
			return (a * (float)(8 - index) + b * (float)(index - 1)) / (7.0f * 255.0f);
		return index == 6 ? 0.0f : index == 7 ? 1.0f : (a * (float)(6 - index) + b * (float)(index - 1)) / (5.0f * 255.0f);
	}

	// One texel of a BC7 block of mode 6 (one pair of RGBA endpoints, four
	// index bits a texel), which decodes to exact 8-bit values.
	static void DecodeBc7Mode6(const uint8_t* block, uint32_t x, uint32_t y, uint8_t texel[4])
	{
		static constexpr uint32_t kWeights[16] = { 0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64 };
		const uint32_t at = y * 4 + x;
		// The first texel's index leaves out its top bit, always 0.
		const uint32_t weight = kWeights[at == 0 ? BlockBits(block, 65, 3) : BlockBits(block, 64 + 4 * at, 4)];
		for (uint32_t channel = 0; channel < 4; ++channel)
		{
			const uint32_t first = BlockBits(block, 7 + 14 * channel, 7) << 1 | BlockBits(block, 63, 1);
			const uint32_t second = BlockBits(block, 14 + 14 * channel, 7) << 1 | BlockBits(block, 64, 1);
			texel[channel] = (uint8_t)((first * (64 - weight) + second * weight + 32) >> 6);
		}
	}

	static float SrgbToLinear(float c) { return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f); }

	// A level of random blocks the decoders above read, the same every run.
	static std::vector<uint8_t> RandomBlocks(Format format, uint32_t width, uint32_t height, uint32_t seed)
	{
		std::vector<uint8_t> bytes(BlockOf(format).LevelBytes(width, height));
		uint32_t state = seed * 2654435761u + 1u;
		for (uint8_t& byte : bytes)
		{
			state = state * 1664525u + 1013904223u;
			byte = (uint8_t)(state >> 24);
		}
		for (size_t block = 0; block < bytes.size(); block += BlockOf(format).Bytes)
		{
			if (format == Format::BC7_UNORM || format == Format::BC7_SRGB)
				bytes[block] = (uint8_t)((bytes[block] & 0x80u) | 0x40u);
			// One colour a block (a void extent), its 16 bits a channel an
			// 8-bit value's, for a GPU that decodes to 8.
			else if (format == Format::ASTC_4x4_UNORM || format == Format::ASTC_4x4_SRGB)
			{
				static constexpr uint8_t kVoidExtent[8] = { 0xFC, 0xFD, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF };
				std::memcpy(&bytes[block], kVoidExtent, sizeof kVoidExtent);
				for (size_t channel = block + 8; channel < block + 16; channel += 2)
					bytes[channel + 1] = bytes[channel];
			}
		}
		return bytes;
	}

	// The texel at (x, y) of a level, as the sampler gives it, and how far a
	// GPU's may be from it.
	static void DecodeTexel(Format format, const std::vector<uint8_t>& level, uint32_t width, uint32_t x, uint32_t y, float texel[4], float slack[4])
	{
		const FormatBlock layout = BlockOf(format);
		const uint8_t* block = &level[y / layout.Height * layout.RowBytes(width) + (size_t)(x / layout.Width) * layout.Bytes];
		texel[0] = texel[1] = texel[2] = 0.0f;
		texel[3] = 1.0f;
		slack[0] = slack[1] = slack[2] = slack[3] = 0.0f;
		if (format == Format::R8G8B8A8_UNORM)
		{
			for (uint32_t channel = 0; channel < 4; ++channel)
				texel[channel] = block[channel] / 255.0f;
		}
		else if (format == Format::BC4_UNORM)
			texel[0] = DecodeBc4(block, x % 4, y % 4, slack[0]);
		else if (format == Format::BC5_UNORM)
		{
			texel[0] = DecodeBc4(block, x % 4, y % 4, slack[0]);
			texel[1] = DecodeBc4(block + 8, x % 4, y % 4, slack[1]);
		}
		else if (format == Format::BC7_UNORM || format == Format::BC7_SRGB)
		{
			uint8_t bytes[4];
			DecodeBc7Mode6(block, x % 4, y % 4, bytes);
			for (uint32_t channel = 0; channel < 4; ++channel)
				texel[channel] = bytes[channel] / 255.0f;
		}
		else
		{
			for (uint32_t channel = 0; channel < 4; ++channel)
				texel[channel] = (float)(block[8 + 2 * channel] | block[9 + 2 * channel] << 8) / 65535.0f;
		}
		if (format == Format::BC7_SRGB || format == Format::ASTC_4x4_SRGB)
			for (uint32_t channel = 0; channel < 3; ++channel)
			{
				// A GPU's curve may be half an 8-bit step of the encoded
				// value off.
				const float linear = SrgbToLinear(texel[channel]);
				slack[channel] = SrgbToLinear(texel[channel] + 0.5f / 255.0f) - linear;
				texel[channel] = linear;
			}
	}

	// Fetches levels' texels in a compute shader and compares them with the
	// CPU's decode.
	class TexelReader
	{
	public:
		explicit TexelReader(Gpu& gpu) : m_Gpu(gpu)
		{
			VulkanRhiDevice& device = gpu.Rhi;
			m_Shader = device.CreateShader(std::span<const uint32_t>(kRhiSelftestTexelsSpirv), ShaderStage::Compute, "rhi_selftest_texels.comp");
			static constexpr ResourceSlot kSlots[] = {
				{ .Kind = ResourceKind::Texture, .Name = "texture" },
				{ .Kind = ResourceKind::BufferRW, .Name = "out" },
			};
			ComputePipelineDesc desc;
			desc.ComputeShader = m_Shader;
			desc.PushConstantSize = 10 * sizeof(uint32_t);
			desc.Resources = { kSlots, 8 * sizeof(uint32_t) };
			m_Pipeline = device.CreateComputePipeline(desc, "texels");
			BufferDesc outDesc;
			outDesc.Size = (uint64_t)kSide * kSide * 4 * sizeof(float);
			outDesc.HostVisible = true;
			outDesc.Usage = BufferUsage::Storage;
			m_Out = device.CreateBuffer(outDesc, "texels");
		}

		~TexelReader()
		{
			m_Gpu.Rhi.DestroyBuffer(m_Out);
			m_Gpu.Rhi.DestroyPipeline(m_Pipeline);
			m_Gpu.Rhi.DestroyShader(m_Shader);
		}

		// The largest difference of any channel between the level's texels
		// (at most kSide a side, spread over it) and its blocks' decode,
		// beyond a texel's slack.
		float WorstError(TextureHandle texture, Format format, uint32_t mip, uint32_t width, uint32_t height, const std::vector<uint8_t>& level)
		{
			VulkanRhiDevice& device = m_Gpu.Rhi;
			// The step is odd, so every place in a block is read.
			const uint32_t largest = std::max(width, height);
			const uint32_t step = largest <= kSide ? 1u : (largest / kSide) | 1u;
			const uint32_t columns = std::min(width / step + (step == 1 ? 0u : 1u), kSide), rows = std::min(height / step + (step == 1 ? 0u : 1u), kSide);
			m_Gpu.BeginFrame(++m_Frame);
			rg::TransientTexturePool pool;
			rg::RenderGraph graph(pool);
			const rg::RGTexture in = graph.Import(texture, TextureState::ShaderRead);
			const rg::RGBuffer out = graph.ImportBuffer(m_Out, BufferState::Undefined);
			auto& read = graph.AddPass("Read texels");
			read.Read(in, TextureState::ShaderRead);
			read.Write(out, BufferState::ComputeWrite);
			read.SetExecute([=, this](CommandList& list, const rg::PassResources&) {
				list.BindPipeline(m_Pipeline);
				const uint32_t push[8] = { columns, rows, mip, step, 0, 0, 0, 0 };
				list.PushConstants(kPushStageCompute, 0, push, sizeof push);
				const ResourceBinding bindings[] = { ResourceBinding::Of(texture), ResourceBinding::Of(m_Out) };
				list.SetResources(bindings);
				list.Dispatch(kSide / 64, (columns * rows + kSide - 1) / kSide, 1);
			});
			auto& readback = graph.AddPass("Readback");
			readback.Write(out, BufferState::HostRead);
			graph.Compile();
			m_Gpu.Submit([&](VulkanCommandList& list) { graph.Execute(device, list); });
			const float* values = static_cast<const float*>(device.GetBufferMappedData(m_Out));
			REQUIRE(values != nullptr);
			float worst = 0.0f;
			for (uint32_t y = 0; y < rows; ++y)
				for (uint32_t x = 0; x < columns; ++x)
				{
					float expected[4], slack[4];
					DecodeTexel(format, level, width, x * step, y * step, expected, slack);
					for (uint32_t channel = 0; channel < 4; ++channel)
						worst = std::max(worst, std::abs(values[(y * columns + x) * 4 + channel] - expected[channel]) - slack[channel]);
				}
			return worst;
		}

	private:
		static constexpr uint32_t kSide = 256;
		Gpu& m_Gpu;
		ShaderHandle m_Shader;
		PipelineHandle m_Pipeline;
		BufferHandle m_Out;
		uint32_t m_Frame = 0;
	};

	static constexpr Format kCompressedFormats[] = { Format::BC7_UNORM, Format::BC7_SRGB, Format::BC5_UNORM, Format::BC4_UNORM, Format::ASTC_4x4_UNORM,
		Format::ASTC_4x4_SRGB };
	static constexpr TextureUsage kUploaded = TextureUsage::Sampled | TextureUsage::CopySrc | TextureUsage::CopyDst;
	// Half a step of 8 bits, for the decoders that interpolate in 8 bits.
	static constexpr float kDecodeTolerance = 0.6f / 255.0f;

	static std::vector<std::vector<uint8_t>> RandomChain(Format format, uint32_t width, uint32_t height, uint32_t seed)
	{
		std::vector<std::vector<uint8_t>> levels;
		for (uint32_t mip = 0; mip == 0 || std::max(width, height) >> mip != 0; ++mip)
			levels.push_back(RandomBlocks(format, std::max(width >> mip, 1u), std::max(height >> mip, 1u), seed + mip));
		return levels;
	}

	TEST_CASE("rhi: a format's block gives the layout of its levels, regions and texels")
	{
		CHECK(BlockOf(Format::R8G8B8A8_UNORM).LevelBytes(17, 9) == 17u * 9u * 4u);
		CHECK(BlockOf(Format::R16G16B16A16_SFLOAT).LevelBytes(4, 4, 4) == 512u);
		CHECK(BlockOf(Format::BC7_SRGB).LevelBytes(17, 9) == 5u * 3u * 16u);
		CHECK(BlockOf(Format::BC4_UNORM).LevelBytes(1, 1) == 8u);
		CHECK(BlockOf(Format::BC5_UNORM).RowBytes(4096) == 16384u);
		CHECK(TexelBytes(Format::R16G16B16A16_SFLOAT) == 8u);
		CHECK(TexelBytes(Format::BC7_UNORM) == 0u);
		CHECK(TexelBytes(Format::D32_SFLOAT) == 0u);
		const FormatBlock block = BlockOf(Format::BC7_UNORM);
		CHECK(block.HoldsRegion(17, 9, 4, 4, 8, 4));
		CHECK(block.HoldsRegion(17, 9, 16, 8, 1, 1)); // ends at the edge
		CHECK_FALSE(block.HoldsRegion(17, 9, 2, 0, 4, 4));
		CHECK_FALSE(block.HoldsRegion(17, 9, 0, 0, 6, 4));
		CHECK_FALSE(block.HoldsRegion(17, 9, 16, 8, 4, 4)); // past the edge
		CHECK(BlockOf(Format::R8_UNORM).HoldsRegion(17, 9, 3, 1, 5, 2));
	}

	TEST_CASE("rhi gpu: block-compressed chains upload and sample as their blocks decode, at every size")
	{
		ValidationSink sink;
		Gpu gpu(&sink);
		VulkanRhiDevice& device = gpu.Rhi;
		{
			TexelReader reader(gpu);
			// The reader itself, on a texture with nothing to decode.
			const std::vector<std::vector<uint8_t>> plain = RandomChain(Format::R8G8B8A8_UNORM, 17, 9, 3);
			const TextureHandle control = device.CreateTextureFromBakedMips(17, 9, plain, Format::R8G8B8A8_UNORM, "control");
			CHECK(reader.WorstError(control, Format::R8G8B8A8_UNORM, 0, 17, 9, plain[0]) <= kDecodeTolerance);
			CHECK(reader.WorstError(control, Format::R8G8B8A8_UNORM, 2, 4, 2, plain[2]) <= kDecodeTolerance);
			device.DestroyTexture(control);
			uint32_t formats = 0;
			for (const Format format : kCompressedFormats)
			{
				CHECK_FALSE(device.SupportsFormat(format, TextureUsage::ColorTarget));
				CHECK_FALSE(device.SupportsFormat(format, TextureUsage::Storage));
				if (!device.SupportsFormat(format, kUploaded))
				{
					// Refused, not made in a format the GPU lacks.
					CHECK_FALSE(IsValid(device.CreateTextureFromBakedMips(4, 4, { RandomBlocks(format, 4, 4, 1) }, format, "not on this GPU")));
					continue;
				}
				++formats;
				struct Size
				{
					uint32_t Width, Height;
				};
				for (const Size size : { Size{ 1, 1 }, Size{ 17, 9 }, Size{ 4096, 4096 } })
				{
					const std::vector<std::vector<uint8_t>> levels = RandomChain(format, size.Width, size.Height, (uint32_t)format);
					const TextureHandle texture = device.CreateTextureFromBakedMips(size.Width, size.Height, levels, format, "compressed");
					REQUIRE(IsValid(texture));
					for (uint32_t mip = 0; mip < levels.size(); ++mip)
					{
						INFO("format " << (uint32_t)format << ", " << size.Width << "x" << size.Height << ", level " << mip);
						CHECK(reader.WorstError(texture, format, mip, std::max(size.Width >> mip, 1u), std::max(size.Height >> mip, 1u), levels[mip])
							<= kDecodeTolerance);
					}
					// Read back, the blocks are the ones sent.
					uint32_t width = 0, height = 0;
					CHECK(ReadBack(device, texture, TextureState::ShaderRead, width, height) == levels[0]);
					CHECK(width == size.Width);
					CHECK(height == size.Height);
					device.DestroyTexture(texture);
				}
			}
			CHECK(formats > 0u);
		}
		const std::vector<std::string> errors = ValidationErrors(sink);
		for (const std::string& message : errors)
			MESSAGE(message);
		CHECK(errors.empty());
	}

	// How a streamed texture changes its finest level: made again a level
	// larger or smaller, the levels both have copied on the GPU.
	TEST_CASE("rhi gpu: levels copy between textures of different sizes, inside an upload batch too")
	{
		ValidationSink sink;
		Gpu gpu(&sink);
		VulkanRhiDevice& device = gpu.Rhi;
		{
			TexelReader reader(gpu);
			for (const Format format : { Format::BC7_SRGB, Format::BC4_UNORM, Format::ASTC_4x4_UNORM, Format::R8G8B8A8_UNORM })
			{
				if (!device.SupportsFormat(format, kUploaded))
					continue;
				INFO("format " << (uint32_t)format);
				const std::vector<std::vector<uint8_t>> levels = RandomChain(format, 17, 9, 7);
				REQUIRE(levels.size() == 5u);
				const TextureHandle whole = device.CreateTextureFromBakedMips(17, 9, levels, format, "whole");
				const auto made = [&](uint32_t firstMip) {
					TextureDesc desc;
					desc.Width = 17u >> firstMip;
					desc.Height = 9u >> firstMip;
					desc.MipLevels = 5u - firstMip;
					desc.PixelFormat = format;
					return device.CreateTexture(desc, nullptr, 0, "resized");
				};
				// Compared level by level, read back through a view of each.
				const auto wrongLevels = [&](TextureHandle texture, uint32_t firstMip) {
					uint32_t wrong = 0;
					for (uint32_t mip = firstMip; mip < 5; ++mip)
					{
						TextureViewDesc viewDesc;
						viewDesc.BaseMip = mip - firstMip;
						const TextureHandle view = device.CreateTextureView(texture, viewDesc, "level");
						uint32_t width = 0, height = 0;
						wrong += ReadBack(device, view, TextureState::ShaderRead, width, height) != levels[mip];
						device.DestroyTexture(view);
					}
					return wrong;
				};
				if (format != Format::R8G8B8A8_UNORM)
				{
					// Down a level, and the source destroyed at once.
					const TextureHandle smaller = made(1);
					device.CopyTextureLevels(whole, 1, smaller, 0, 4);
					device.DestroyTexture(whole);
					CHECK(wrongLevels(smaller, 1) == 0u);
					// Back up: the kept levels copied and the new one uploaded in one batch.
					const TextureHandle larger = made(0);
					device.BeginUploadBatch();
					device.CopyTextureLevels(smaller, 0, larger, 1, 4);
					device.SetTextureSubresource(larger, 0, 0, levels[0].data(), levels[0].size());
					device.EndUploadBatch();
					CHECK(wrongLevels(larger, 0) == 0u);
					CHECK(reader.WorstError(larger, format, 0, 17, 9, levels[0]) <= kDecodeTolerance);
					CHECK(reader.WorstError(larger, format, 4, 1, 1, levels[4]) <= kDecodeTolerance);
					// Refused, and nothing changes: levels of another size, a
					// level past the chain, a texture onto itself, a source
					// made without CopySrc.
					TextureDesc closedDesc;
					closedDesc.Width = 17;
					closedDesc.Height = 9;
					closedDesc.MipLevels = 5;
					closedDesc.PixelFormat = format;
					closedDesc.Usage = TextureUsage::Sampled | TextureUsage::CopyDst;
					const TextureHandle closed = device.CreateTexture(closedDesc, nullptr, 0, "no CopySrc");
					device.CopyTextureLevels(closed, 0, larger, 0, 5);
					device.DestroyTexture(closed);
					device.CopyTextureLevels(smaller, 1, larger, 1, 1);
					device.CopyTextureLevels(smaller, 0, larger, 1, 5);
					device.CopyTextureLevels(larger, 1, larger, 1, 1);
					CHECK(wrongLevels(larger, 0) == 0u);
					device.DestroyTexture(smaller);
					device.DestroyTexture(larger);
				}
				else
				{
					// An uncompressed chain (made in the sampled state, as a
					// baked one is) copies the same way.
					const std::vector<std::vector<uint8_t>> coarse(levels.begin() + 1, levels.end());
					const std::vector<std::vector<uint8_t>> blank = { std::vector<uint8_t>(128), std::vector<uint8_t>(32), std::vector<uint8_t>(8), std::vector<uint8_t>(4) };
					const TextureHandle smaller = device.CreateTextureFromBakedMips(8, 4, blank, format, "blank");
					device.CopyTextureLevels(whole, 1, smaller, 0, 4);
					CHECK(wrongLevels(smaller, 1) == 0u);
					device.DestroyTexture(smaller);
					device.DestroyTexture(whole);
				}
			}
		}
		const std::vector<std::string> errors = ValidationErrors(sink);
		for (const std::string& message : errors)
			MESSAGE(message);
		CHECK(errors.empty());
	}

	// How a texture gets finer while it is drawn: a small image of its coarse
	// levels first, then the whole one filled out of sight and put behind the
	// same handle.
	TEST_CASE("rhi gpu: another image goes behind a texture, whose handle and bindless entry stay")
	{
		ValidationSink sink;
		Gpu gpu(&sink);
		VulkanRhiDevice& device = gpu.Rhi;
		{
			TexelReader reader(gpu);
			for (const Format format : { Format::BC7_SRGB, Format::BC5_UNORM, Format::ASTC_4x4_UNORM, Format::R8G8B8A8_UNORM })
			{
				if (!device.SupportsFormat(format, kUploaded))
					continue;
				INFO("format " << (uint32_t)format);
				const std::vector<std::vector<uint8_t>> levels = RandomChain(format, 17, 9, 11);
				REQUIRE(levels.size() == 5u);
				const TextureHandle texture = device.CreateTextureFromBakedMips(8, 4, { levels.begin() + 1, levels.end() }, format, "coarse");
				const uint32_t index = device.GetBindlessIndex(texture);
				CHECK(reader.WorstError(texture, format, 0, 8, 4, levels[1]) <= kDecodeTolerance);

				// The finest level arrives in two pieces, in two batches.
				const TextureHandle whole = device.CreateUnwrittenTexture(17, 9, 5, format, "whole");
				REQUIRE(IsValid(whole));
				device.CopyTextureLevels(texture, 0, whole, 1, 4);
				const uint64_t row = BlockOf(format).RowBytes(17);
				const uint64_t firstRows = BlockOf(format).Rows(4) * row;
				device.SetTextureRegion(whole, 0, 0, 0, 0, 17, 4, levels[0].data(), firstRows);
				device.BeginUploadBatch();
				device.SetTextureRegion(whole, 0, 0, 0, 4, 17, 5, levels[0].data() + firstRows, levels[0].size() - firstRows);
				device.EndUploadBatch();
				CHECK(reader.WorstError(texture, format, 0, 8, 4, levels[1]) <= kDecodeTolerance);
				REQUIRE(device.ReplaceTexture(texture, whole));
				CHECK(device.GetBindlessIndex(texture) == index);
				// Every level, the ones past the coarse image's count too.
				CHECK(reader.WorstError(texture, format, 0, 17, 9, levels[0]) <= kDecodeTolerance);
				CHECK(reader.WorstError(texture, format, 1, 8, 4, levels[1]) <= kDecodeTolerance);
				CHECK(reader.WorstError(texture, format, 4, 1, 1, levels[4]) <= kDecodeTolerance);

				// Another size and another format behind it, as a recook makes.
				const TextureHandle other = device.CreateTextureFromBakedMips(1, 1, { { 200, 100, 50, 255 } }, Format::R8G8B8A8_UNORM, "other");
				REQUIRE(device.ReplaceTexture(texture, other));
				CHECK(device.GetBindlessIndex(texture) == index);
				uint32_t width = 0, height = 0;
				CHECK(ReadBack(device, texture, TextureState::ShaderRead, width, height) == std::vector<uint8_t>{ 200, 100, 50, 255 });
				CHECK(width == 1u);

				// Refused, and nothing changes: itself, one with a view, a
				// target for storage, an array.
				CHECK(!device.ReplaceTexture(texture, texture));
				const TextureHandle viewed = device.CreateTextureFromBakedMips(1, 1, { { 1, 2, 3, 4 } }, "viewed");
				const TextureHandle view = device.CreateTextureView(viewed, {}, "view");
				CHECK(!device.ReplaceTexture(texture, viewed));
				CHECK(!device.ReplaceTexture(viewed, texture));
				device.DestroyTexture(view);
				device.DestroyTexture(viewed);
				TextureDesc desc;
				desc.ArrayLayers = 2;
				const TextureHandle array = device.CreateTexture(desc, nullptr, 0, "array");
				CHECK(!device.ReplaceTexture(texture, array));
				device.DestroyTexture(array);
				desc.ArrayLayers = 1;
				desc.Usage = TextureUsage::Sampled | TextureUsage::Storage;
				const TextureHandle storage = device.CreateTexture(desc, nullptr, 0, "storage");
				CHECK(!device.ReplaceTexture(texture, storage));
				device.DestroyTexture(storage);
				CHECK(ReadBack(device, texture, TextureState::ShaderRead, width, height) == std::vector<uint8_t>{ 200, 100, 50, 255 });
				device.DestroyTexture(texture);
			}
		}
		const std::vector<std::string> errors = ValidationErrors(sink);
		for (const std::string& message : errors)
			MESSAGE(message);
		CHECK(errors.empty());
	}

	TEST_CASE("rhi gpu: a block-compressed texture is copied, written and read back by whole blocks")
	{
		ValidationSink sink;
		Gpu gpu(&sink);
		VulkanRhiDevice& device = gpu.Rhi;
		const Format format = device.SupportsFormat(Format::BC7_UNORM, kUploaded) ? Format::BC7_UNORM : Format::ASTC_4x4_UNORM;
		REQUIRE(device.SupportsFormat(format, kUploaded));
		// 10x6: three blocks across, two down, the last of each partly past
		// the level's edge.
		std::vector<uint8_t> source = RandomBlocks(format, 10, 6, 1);
		std::vector<uint8_t> target = RandomBlocks(format, 10, 6, 2);
		REQUIRE(source.size() == 96u);
		TextureDesc desc;
		desc.Width = 10;
		desc.Height = 6;
		desc.PixelFormat = format;
		const TextureHandle from = device.CreateTexture(desc, source.data(), source.size(), "from");
		const TextureHandle to = device.CreateTexture(desc, target.data(), target.size(), "to");

		const uint32_t pitch = 256;
		BufferDesc copyDesc;
		copyDesc.Size = pitch * 2;
		copyDesc.Usage = BufferUsage::Readback | BufferUsage::TransferDst;
		const BufferHandle copied = device.CreateBuffer(copyDesc, "copied blocks");
		rg::TransientTexturePool pool;
		rg::RenderGraph graph(pool);
		const rg::RGTexture src = graph.Import(from, TextureState::ShaderRead);
		const rg::RGTexture dst = graph.Import(to, TextureState::ShaderRead);
		const rg::RGBuffer out = graph.ImportBuffer(copied, BufferState::Undefined);
		auto& copy = graph.AddPass("Copy one block");
		copy.Read(src, TextureState::TransferSrc);
		copy.Write(dst, TextureState::TransferDst);
		copy.SetExecute([=](CommandList& list, const rg::PassResources&) {
			list.CopyTexture(from, to, { .SrcX = 4, .SrcY = 0, .DstX = 0, .DstY = 0, .Width = 4, .Height = 4 });
		});
		auto& toBuffer = graph.AddPass("Copy to a buffer");
		toBuffer.Read(dst, TextureState::TransferSrc);
		toBuffer.Write(out, BufferState::TransferDst);
		toBuffer.SetExecute([=](CommandList& list, const rg::PassResources&) { list.CopyTextureToBuffer(to, copied, 10, 6, pitch); });
		auto& back = graph.AddPass("Back to sampled");
		back.Read(dst, TextureState::ShaderRead);
		back.Write(out, BufferState::HostRead);
		back.SetExecute([](CommandList&, const rg::PassResources&) {});
		graph.Compile();
		gpu.Submit([&](VulkanCommandList& list) { graph.Execute(device, list); });
		std::memcpy(&target[0], &source[16], 16);

		std::vector<uint8_t> rows;
		device.ReadBufferAsync(copied, 0, pitch * 2, [&](bool ok, std::vector<uint8_t> bytes) {
			if (ok)
				rows = std::move(bytes);
		});
		device.WaitIdle();
		device.Poll();
		REQUIRE(rows.size() == pitch * 2u);
		CHECK(std::memcmp(&rows[0], &target[0], 48) == 0);
		CHECK(std::memcmp(&rows[pitch], &target[48], 48) == 0);

		// The corner block, two texels wide and high in the level.
		device.SetTextureRegion(to, 0, 0, 8, 4, 2, 2, &source[80], 16);
		std::memcpy(&target[80], &source[80], 16);
		// Not on a block: refused.
		device.SetTextureRegion(to, 0, 0, 2, 0, 4, 4, &source[0], 16);
		uint32_t width = 0, height = 0;
		CHECK(ReadBack(device, to, TextureState::ShaderRead, width, height) == target);
		device.SetTextureData(to, source.data(), source.size());
		CHECK(ReadBack(device, to, TextureState::ShaderRead, width, height) == source);
		device.DestroyBuffer(copied);
		device.DestroyTexture(from);
		device.DestroyTexture(to);
		const std::vector<std::string> errors = ValidationErrors(sink);
		for (const std::string& message : errors)
			MESSAGE(message);
		CHECK(errors.empty());
	}

	TEST_CASE("rhi gpu: a depth layer copies onto another through copy states alone (the depth aspect from the format)")
	{
		Gpu gpu;
		VulkanRhiDevice& device = gpu.Rhi;
		TextureDesc desc;
		desc.Width = 2;
		desc.Height = 2;
		desc.PixelFormat = Format::D32_SFLOAT;
		desc.ArrayLayers = 2;
		desc.Usage = TextureUsage::Sampled | TextureUsage::DepthTarget | TextureUsage::CopySrc | TextureUsage::CopyDst;
		const TextureHandle atlas = device.CreateTexture(desc, nullptr, 0, "two-layer depth");
		TextureViewDesc layerDesc;
		const TextureHandle layer0 = device.CreateTextureView(atlas, layerDesc, "layer 0");
		layerDesc.BaseLayer = 1;
		const TextureHandle layer1 = device.CreateTextureView(atlas, layerDesc, "layer 1");

		gpu.Submit([&](VulkanCommandList& list) {
			TextureBarrier toWrite{ .Texture = layer1, .From = TextureState::DepthShaderRead, .To = TextureState::DepthWrite };
			const BarrierDesc writeBarrier{ .Textures = &toWrite, .TextureCount = 1 };
			list.Barrier({ &writeBarrier, 1 });
			AttachmentDesc attachments;
			attachments.ColorCount = 0;
			attachments.Depth = layer1;
			attachments.DepthClearValue = 0.25f;
			list.BeginRendering({ &attachments, 1 });
			list.EndRendering();
			TextureBarrier toCopy[2] = {
				{ .Texture = layer1, .From = TextureState::DepthWrite, .To = TextureState::TransferSrc },
				{ .Texture = layer0, .From = TextureState::DepthShaderRead, .To = TextureState::TransferDst },
			};
			const BarrierDesc copyBarrier{ .Textures = toCopy, .TextureCount = 2 };
			list.Barrier({ &copyBarrier, 1 });
			list.CopyTexture(layer1, layer0, {});
			// Neither state names depth: the aspect is the image's.
			TextureBarrier toRead{ .Texture = layer0, .From = TextureState::TransferDst, .To = TextureState::TransferSrc };
			const BarrierDesc readBarrier{ .Textures = &toRead, .TextureCount = 1 };
			list.Barrier({ &readBarrier, 1 });
		});
		uint32_t width = 0, height = 0;
		const std::vector<uint8_t> bytes = ReadBack(device, layer0, TextureState::TransferSrc, width, height);
		REQUIRE(bytes.size() == 16u);
		float depth[4];
		std::memcpy(depth, bytes.data(), sizeof depth);
		for (float value : depth)
			CHECK(value == 0.25f);
		device.DestroyTexture(layer1);
		device.DestroyTexture(layer0);
		device.DestroyTexture(atlas);
	}

	TEST_CASE("rhi gpu: a refused read is delivered at the next Poll, never inside the call")
	{
		Gpu gpu;
		VulkanRhiDevice& device = gpu.Rhi;
		bool textureDone = false, textureOk = true, bufferDone = false, bufferOk = true;
		device.ReadTextureAsync({}, TextureState::ShaderRead, [&](bool ok, std::vector<uint8_t>, uint32_t, uint32_t) {
			textureDone = true;
			textureOk = ok;
		});
		device.ReadBufferAsync({}, 0, 4, [&](bool ok, std::vector<uint8_t>) {
			bufferDone = true;
			bufferOk = ok;
		});
		CHECK_FALSE(textureDone);
		CHECK_FALSE(bufferDone);
		device.Poll();
		CHECK(textureDone);
		CHECK_FALSE(textureOk);
		CHECK(bufferDone);
		CHECK_FALSE(bufferOk);
	}


	TEST_CASE("rhi gpu: a texture starts in the state its description names (a depth atlas readable at once)")
	{
		Gpu gpu;
		VulkanRhiDevice& device = gpu.Rhi;
		TextureDesc desc;
		desc.Width = 2;
		desc.Height = 2;
		desc.PixelFormat = Format::D32_SFLOAT;
		desc.Usage = TextureUsage::Sampled | TextureUsage::DepthTarget | TextureUsage::CopySrc;
		desc.InitialState = TextureState::DepthRead;
		const TextureHandle atlas = device.CreateTexture(desc, nullptr, 0, "atlas");
		desc.ArrayLayers = 2;
		const TextureHandle layered = device.CreateTexture(desc, nullptr, 0, "layered atlas");
		uint32_t width = 0, height = 0;
		// A read names the state the texture is in: validation holds it to
		// the layout the creation left.
		CHECK(ReadBack(device, atlas, TextureState::DepthRead, width, height).size() == 16u);
		TextureViewDesc layer;
		layer.BaseLayer = 1;
		const TextureHandle second = device.CreateTextureView(layered, layer, "layer 1");
		CHECK(ReadBack(device, second, TextureState::DepthRead, width, height).size() == 16u);
		device.DestroyTexture(second);
		device.DestroyTexture(layered);
		device.DestroyTexture(atlas);
	}


	TEST_CASE("rhi gpu: a texture made with initial data keeps its format: 32-bit float texels read back as written")
	{
		Gpu gpu;
		VulkanRhiDevice& device = gpu.Rhi;
		constexpr uint32_t kSize = 5; // a row of 20 bytes: no 4-texel alignment to lean on
		std::vector<float> values(kSize * kSize);
		for (uint32_t i = 0; i < kSize * kSize; i++)
			values[i] = 0.125f * (float)i - 1.5f;
		TextureDesc desc;
		desc.Width = kSize;
		desc.Height = kSize;
		desc.PixelFormat = Format::R32_SFLOAT;
		desc.Usage = TextureUsage::Sampled | TextureUsage::CopySrc;
		desc.Sampler = SamplerKind::Nearest;
		const TextureHandle texture = device.CreateTexture(desc, values.data(), values.size() * sizeof(float), "float texels");
		REQUIRE(IsValid(texture));
		uint32_t width = 0, height = 0;
		const std::vector<uint8_t> bytes = ReadBack(device, texture, TextureState::ShaderRead, width, height);
		REQUIRE(bytes.size() == values.size() * sizeof(float));
		CHECK(std::memcmp(bytes.data(), values.data(), bytes.size()) == 0);
		device.DestroyTexture(texture);
	}

	TEST_CASE("rhi gpu: a region upload replaces a rectangle of a level and keeps the rest; one outside the level is refused")
	{
		Gpu gpu;
		VulkanRhiDevice& device = gpu.Rhi;
		constexpr uint32_t kWidth = 7, kHeight = 5; // odd rows: no alignment to lean on
		std::vector<float> values(kWidth * kHeight);
		for (uint32_t i = 0; i < kWidth * kHeight; i++)
			values[i] = (float)i;
		TextureDesc desc;
		desc.Width = kWidth;
		desc.Height = kHeight;
		desc.PixelFormat = Format::R32_SFLOAT;
		desc.Usage = TextureUsage::Sampled | TextureUsage::CopySrc;
		desc.Sampler = SamplerKind::Nearest;
		const TextureHandle texture = device.CreateTexture(desc, values.data(), values.size() * sizeof(float), "region texels");
		REQUIRE(IsValid(texture));

		// A 3 x 2 rectangle at (2, 1), then one at the far corner.
		const float block[6] = { -1.0f, -2.0f, -3.0f, -4.0f, -5.0f, -6.0f };
		device.SetTextureRegion(texture, 0, 0, 2, 1, 3, 2, block, sizeof block);
		for (uint32_t y = 0; y < 2; y++)
			for (uint32_t x = 0; x < 3; x++)
				values[(1 + y) * kWidth + 2 + x] = block[y * 3 + x];
		const float corner = 99.0f;
		device.SetTextureRegion(texture, 0, 0, kWidth - 1, kHeight - 1, 1, 1, &corner, sizeof corner);
		values[kWidth * kHeight - 1] = corner;
		// Past the edge, or the wrong byte count: refused, nothing written.
		const float wide[8] = {};
		device.SetTextureRegion(texture, 0, 0, kWidth - 2, 0, 4, 2, wide, sizeof wide);
		device.SetTextureRegion(texture, 0, 0, 0, 0, 2, 2, wide, sizeof wide);

		uint32_t width = 0, height = 0;
		const std::vector<uint8_t> bytes = ReadBack(device, texture, TextureState::ShaderRead, width, height);
		REQUIRE(bytes.size() == values.size() * sizeof(float));
		CHECK(std::memcmp(bytes.data(), values.data(), bytes.size()) == 0);
		device.DestroyTexture(texture);
	}

	TEST_CASE("rhi gpu: a pass with a render area clears and renders only that rectangle; an adopted view is an attachment, and a slot with its owner's bindless entry")
	{
		Gpu gpu;
		VulkanRhiDevice& device = gpu.Rhi;
		TextureDesc colourDesc;
		colourDesc.Width = 4;
		colourDesc.Height = 4;
		colourDesc.Usage = TextureUsage::Sampled | TextureUsage::ColorTarget | TextureUsage::CopySrc;
		const TextureHandle colour = device.CreateTexture(colourDesc, nullptr, 0, "area colour");
		TextureDesc depthDesc = colourDesc;
		depthDesc.PixelFormat = Format::D32_SFLOAT;
		depthDesc.Usage = TextureUsage::Sampled | TextureUsage::DepthTarget | TextureUsage::CopySrc;
		const TextureHandle depthOwner = device.CreateTexture(depthDesc, nullptr, 0, "area depth");
		// The depth reached through an adopted image and view (as a
		// swapchain's is): its size and view come with it.
		const TextureHandle depth = device.AdoptImageView(device.GetTextureImage(depthOwner), device.GetTextureView(depthOwner), 4, 4, true);
		CHECK(device.GetTextureSize(depth).width == 4u);
		CHECK(device.GetTextureView(depth) == device.GetTextureView(depthOwner));

		gpu.Submit([&](VulkanCommandList& list) {
			TextureBarrier toTargets[2] = {
				{ .Texture = colour, .From = TextureState::Undefined, .To = TextureState::RenderTarget },
				{ .Texture = depth, .From = TextureState::Undefined, .To = TextureState::DepthWrite },
			};
			const BarrierDesc targets{ .Textures = toTargets, .TextureCount = 2 };
			list.Barrier({ &targets, 1 });
			AttachmentDesc attachments;
			attachments.Colors[0] = colour;
			attachments.Depth = depth;
			list.BeginRendering({ &attachments, 1 });
			list.EndRendering();
			// The top-right quarter again: red and 0.25.
			attachments.ClearValues[0][0] = 1.0f;
			attachments.ClearValues[0][3] = 1.0f;
			attachments.DepthClearValue = 0.25f;
			attachments.RenderAreaX = 2;
			attachments.RenderAreaWidth = 2;
			attachments.RenderAreaHeight = 2;
			list.BeginRendering({ &attachments, 1 });
			list.EndRendering();
		});
		uint32_t width = 0, height = 0;
		const std::vector<uint8_t> pixels = ReadBack(device, colour, TextureState::RenderTarget, width, height);
		REQUIRE(pixels.size() == 64u);
		const auto red = [&](uint32_t x, uint32_t y) { return pixels[(y * 4 + x) * 4]; };
		CHECK(red(2, 0) == 255);
		CHECK(red(3, 1) == 255);
		CHECK(red(1, 0) == 0);
		CHECK(red(2, 2) == 0);
		const std::vector<uint8_t> bytes = ReadBack(device, depthOwner, TextureState::DepthWrite, width, height);
		REQUIRE(bytes.size() == 64u);
		float values[16];
		std::memcpy(values, bytes.data(), sizeof values);
		CHECK(values[2] == 0.25f);
		CHECK(values[7] == 0.25f);
		CHECK(values[1] == 1.0f);
		CHECK(values[10] == 1.0f);
		// Adopted with the owner's bindless slot, the view is a resource slot
		// too (the owner's sampler); without it, it is not.
		const TextureHandle sampled = device.AdoptImageView(device.GetTextureImage(depthOwner), device.GetTextureView(depthOwner), 4, 4, true,
			device.GetBindlessIndex(depthOwner));
		CHECK(device.GetBindlessIndex(depth) == 0u);
		CHECK(device.GetBindlessIndex(sampled) == device.GetBindlessIndex(depthOwner));
		const ResourceSlot depthSlot{ .Kind = ResourceKind::TextureUnfilterable, .Name = "Depth" };
		const ResourceSlot filterableSlot{ .Kind = ResourceKind::Texture, .Name = "Colour" };
		uint32_t owner = 0, packed = 0;
		std::string error;
		REQUIRE(device.ResolveTexture(depthSlot, ResourceBinding::Of(depthOwner), owner, error));
		CHECK(device.ResolveTexture(depthSlot, ResourceBinding::Of(sampled), packed, error));
		CHECK(packed == owner);
		CHECK_FALSE(device.ResolveTexture(filterableSlot, ResourceBinding::Of(sampled), packed, error));
		CHECK_FALSE(device.ResolveTexture(depthSlot, ResourceBinding::Of(depth), packed, error));
		// Releasing an adopted handle leaves the owner's view and slot alone.
		device.DestroyTexture(sampled);
		device.DestroyTexture(depth);
		CHECK(device.GetTextureView(depthOwner) != VK_NULL_HANDLE);
		device.DestroyTexture(depthOwner);
		device.DestroyTexture(colour);
	}

	TEST_CASE("rhi gpu: a uint vertex attribute reaches the shader as an integer, every bit kept")
	{
		Gpu gpu;
		VulkanRhiDevice& device = gpu.Rhi;
		constexpr uint32_t kSize = 8;
		// Above 2^24, where a float attribute would round it.
		constexpr uint32_t kValue = 0xFF804021u;

		CHECK_FALSE(device.SupportsFormat(Format::R32_UINT, TextureUsage::Sampled));

		TextureDesc colourDesc;
		colourDesc.Width = kSize;
		colourDesc.Height = kSize;
		colourDesc.PixelFormat = Format::R8G8B8A8_UNORM;
		colourDesc.Usage |= rhi::TextureUsage::ColorTarget;
		const TextureHandle colour = device.CreateTexture(colourDesc, nullptr, 0, "uint attribute target");

		struct Vertex
		{
			float Position[2];
			uint32_t Value;
		};
		const Vertex vertices[3] = { { { -1.0f, -1.0f }, kValue }, { { 3.0f, -1.0f }, kValue }, { { -1.0f, 3.0f }, kValue } };
		BufferDesc vertexDesc;
		vertexDesc.Size = sizeof vertices;
		vertexDesc.HostVisible = true;
		vertexDesc.Usage = BufferUsage::Vertex;
		const BufferHandle vertexBuffer = device.CreateBuffer(vertexDesc, "uint attribute vertices");
		device.SetBufferData(vertexBuffer, vertices, sizeof vertices, 0);

		const ShaderHandle vertex = device.CreateShader(std::span<const uint32_t>(kRhiSelftestUintVertSpirv), ShaderStage::Vertex, "rhi_selftest_uint.vert");
		const ShaderHandle fragment = device.CreateShader(std::span<const uint32_t>(kRhiSelftestUintFragSpirv), ShaderStage::Fragment, "rhi_selftest_uint.frag");
		PipelineStateDesc desc;
		desc.VertexShader = vertex;
		desc.FragmentShader = fragment;
		desc.VertexStride = sizeof(Vertex);
		const PipelineStateDesc::Attribute attributes[] = {
			{ 0, Format::R32G32_SFLOAT, offsetof(Vertex, Position) },
			{ 1, Format::R32_UINT, offsetof(Vertex, Value) },
		};
		desc.VertexAttributes = attributes;
		desc.EnableBlend = false;
		desc.ColorAttachmentFormats[0] = Format::R8G8B8A8_UNORM;
		desc.ColorAttachmentCount = 1;
		const PipelineHandle pipeline = device.CreatePipeline(desc, "uint attribute");
		REQUIRE(IsValid(pipeline));

		BufferDesc bufferDesc;
		bufferDesc.Size = kSize * kSize * 4;
		bufferDesc.HostVisible = true;
		bufferDesc.Usage = BufferUsage::TransferDst;
		const BufferHandle readback = device.CreateBuffer(bufferDesc, "uint attribute readback");
		gpu.BeginFrame(1);

		rg::TransientTexturePool pool;
		rg::RenderGraph graph(pool);
		const rg::RGTexture colourTarget = graph.Import(colour, TextureState::Undefined);
		const rg::RGBuffer readbackTarget = graph.ImportBuffer(readback, BufferState::Undefined);
		auto& draw = graph.AddPass("Draw");
		draw.Write(colourTarget, TextureState::RenderTarget);
		draw.SetExecute([=](CommandList& list, const rg::PassResources&) {
			AttachmentDesc attachments;
			attachments.Colors[0] = colour;
			list.BeginRendering({ &attachments, 1 });
			list.SetViewport(0.0f, 0.0f, (float)kSize, (float)kSize, 0.0f, 1.0f);
			list.SetScissor(0, 0, kSize, kSize);
			list.BindPipeline(pipeline);
			list.BindVertexBuffer(vertexBuffer, 0);
			list.Draw(3, 1, 0, 0);
			list.EndRendering();
		});
		auto& copy = graph.AddPass("Copy");
		copy.Read(colourTarget, TextureState::TransferSrc);
		copy.Write(readbackTarget, BufferState::TransferDst);
		copy.SetExecute([=](CommandList& list, const rg::PassResources&) { list.CopyTextureToBuffer(colour, readback, kSize, kSize, 0); });
		auto& host = graph.AddPass("Readback");
		host.Write(readbackTarget, BufferState::HostRead);
		graph.Compile();

		gpu.Submit([&](VulkanCommandList& list) { graph.Execute(device, list); });

		const uint8_t* pixels = static_cast<const uint8_t*>(device.GetBufferMappedData(readback));
		REQUIRE(pixels != nullptr);
		uint32_t wrong = 0;
		for (uint32_t i = 0; i < kSize * kSize; i++)
		{
			uint32_t texel;
			std::memcpy(&texel, pixels + i * 4, sizeof texel);
			if (texel != kValue)
				wrong++;
		}
		CAPTURE(pixels[0]);
		CAPTURE(pixels[3]);
		CHECK(wrong == 0u);

		device.DestroyPipeline(pipeline);
		device.DestroyShader(vertex);
		device.DestroyShader(fragment);
		device.DestroyBuffer(vertexBuffer);
		device.DestroyBuffer(readback);
		device.DestroyTexture(colour);
	}

	TEST_CASE("rhi gpu: a copy lands rows at a pitch, and a Readback buffer is read where it lies")
	{
		Gpu gpu;
		VulkanRhiDevice& device = gpu.Rhi;
		CHECK(device.GetLimits().CopyRowPitchAlignment == 1u);
		CHECK(CopyRowPitch(12, device.GetLimits()) == 12u);
		CHECK(CopyRowPitch(12, DeviceLimits{ .CopyRowPitchAlignment = 256 }) == 256u);

		constexpr uint32_t kWidth = 3, kHeight = 2, kPitch = 20;
		TextureDesc desc;
		desc.Width = kWidth;
		desc.Height = kHeight;
		desc.Usage |= TextureUsage::CopySrc;
		std::vector<uint8_t> texels(kWidth * kHeight * 4);
		for (size_t i = 0; i < texels.size(); i++)
			texels[i] = (uint8_t)(i + 1);
		const TextureHandle texture = device.CreateTexture(desc, texels.data(), texels.size(), "pitched source");
		BufferDesc bufferDesc;
		bufferDesc.Size = kPitch * kHeight;
		bufferDesc.Usage = BufferUsage::Readback | BufferUsage::TransferDst;
		const BufferHandle readback = device.CreateBuffer(bufferDesc, "pitched readback");
		gpu.BeginFrame(1);

		rg::TransientTexturePool pool;
		rg::RenderGraph graph(pool);
		const rg::RGTexture source = graph.Import(texture, TextureState::ShaderRead);
		const rg::RGBuffer target = graph.ImportBuffer(readback, BufferState::Undefined);
		auto& copy = graph.AddPass("Copy");
		copy.Read(source, TextureState::TransferSrc);
		copy.Write(target, BufferState::TransferDst);
		copy.SetExecute([=](CommandList& list, const rg::PassResources&) { list.CopyTextureToBuffer(texture, readback, kWidth, kHeight, kPitch); });
		auto& host = graph.AddPass("Readback");
		host.Write(target, BufferState::HostRead);
		graph.Compile();
		gpu.Submit([&](VulkanCommandList& list) { graph.Execute(device, list); });

		bool done = false;
		std::vector<uint8_t> bytes;
		device.ReadBufferAsync(readback, 0, kPitch * kHeight, [&](bool ok, std::vector<uint8_t> read) {
			done = ok;
			bytes = std::move(read);
		});
		CHECK_FALSE(done); // never inside the call
		device.WaitIdle();
		device.Poll();
		REQUIRE(done);
		REQUIRE(bytes.size() == kPitch * kHeight);
		for (uint32_t y = 0; y < kHeight; y++)
			for (uint32_t x = 0; x < kWidth * 4; x++)
			{
				CAPTURE(y);
				CAPTURE(x);
				CHECK(bytes[y * kPitch + x] == texels[y * kWidth * 4 + x]);
			}

		// An offset read of the second row, and a read of a buffer destroyed
		// before the Poll still delivers (it resolves until it retires).
		bool second = false;
		std::vector<uint8_t> row;
		device.ReadBufferAsync(readback, kPitch, kWidth * 4, [&](bool ok, std::vector<uint8_t> read) {
			second = ok;
			row = std::move(read);
		});
		device.DestroyBuffer(readback);
		device.Poll();
		REQUIRE(second);
		REQUIRE(row.size() == kWidth * 4);
		CHECK(row[0] == texels[kWidth * 4]);
		device.DestroyTexture(texture);
	}

	TEST_CASE("rhi gpu: a shadow slot binds a depth texture through its own comparison sampler, and a plain slot refuses that sampler")
	{
		Gpu gpu;
		VulkanRhiDevice& device = gpu.Rhi;
		TextureDesc depthDesc;
		depthDesc.PixelFormat = Format::D32_SFLOAT;
		depthDesc.Usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::DepthTarget;
		const TextureHandle depth = device.CreateTexture(depthDesc, nullptr, 0, "own sampler depth");
		const SamplerHandle nearest = device.CreateSampler({ .Linear = false, .Repeat = false }, "nearest");
		const SamplerHandle less = device.CreateSampler({ .Linear = false, .Repeat = false, .CompareEnable = true, .Compare = CompareOp::Less }, "less");
		const ResourceSlot shadow{ .Kind = ResourceKind::ShadowTexture, .Name = "shadow" };
		const ResourceSlot byValue{ .Kind = ResourceKind::TextureUnfilterable, .Name = "by value" };
		uint32_t own = 0, explicitValue = 0;
		std::string error;

		// Its own sampler does not compare yet: a shadow slot needs one given.
		CHECK_FALSE(device.ResolveResource(shadow, ResourceBinding::Of(depth), own, error));
		CHECK(device.ResolveResource(byValue, ResourceBinding::Of(depth), own, error));

		device.SetTextureSampler(depth, less, TextureState::DepthShaderRead);
		error.clear();
		CHECK(device.ResolveResource(shadow, ResourceBinding::Of(depth), own, error));
		CAPTURE(error);
		CHECK(device.ResolveResource(shadow, ResourceBinding::Of(depth, less), explicitValue, error));
		CHECK(own == explicitValue);
		// Read by value, it names a sampler that does not compare.
		CHECK_FALSE(device.ResolveResource(byValue, ResourceBinding::Of(depth), own, error));
		CHECK(device.ResolveResource(byValue, ResourceBinding::Of(depth, nearest), own, error));

		device.DestroySampler(nearest);
		device.DestroySampler(less);
		device.DestroyTexture(depth);
	}

} // namespace hearth::rhi_gpu_tests
