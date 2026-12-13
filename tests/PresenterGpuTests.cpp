// WindowPresenter on a real device (Mesa's lavapipe in CI), offscreen and
// driven through the backend-neutral Presenter: the clients' calls and their
// order, the frame slots, the park, a client's graph recorded into the
// frame's submit, the target read back, and the device request.

#include "hearth/rhi/DeviceRequest.h"
#include "hearth/rhi/Presenter.h"
#include "hearth/rhi/RenderGraph.h"
#include "hearth/rhi/vulkan/VulkanDevice.h"
#include "hearth/rhi/vulkan/VulkanRhiDevice.h"
#include "hearth/rhi/vulkan/WindowPresenter.h"

#include "GpuTestPool.h"
#include "hamr/test.h"
#include "loom/loom.h"

#include "shaders/rhi_selftest_fill.comp.h"

#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace hearth::presenter_gpu_tests {

	using namespace hearth::rhi;

	using gpu_tests::EnsurePool;

	// An offscreen device on its own (the presenter claims the window slot
	// and the main context).
	class Device
	{
	public:
		Device()
		{
			EnsurePool();
			Rhi.SetPipelineCacheFile("");
			Rhi.EnsureDevice(nullptr);
		}
		~Device()
		{
			Rhi.WaitIdle();
			Rhi.ShutdownDevice();
		}

		VulkanRhiDevice Rhi;
	};

	struct Call
	{
		std::string What;
		uint32_t Slot = 0;
	};

	// Logs every call (the record ones arrive on the submit thread).
	class LoggingClient : public FrameClient
	{
	public:
		bool WantsPark() override
		{
			Log("wants-park", 0);
			return ParkOnFrame == m_Frames;
		}
		void Parked() override { Log("parked", 0); }
		void Update(const FrameUpdate& update) override
		{
			m_Frames++;
			LastUpdate.Width = update.Width;
			LastUpdate.Height = update.Height;
			LastUpdate.Window = update.Window;
			LastUpdate.Offscreen = update.Offscreen;
			Log("update", update.FrameSlot);
		}
		void Publish(const WindowFrame& frame) override { Log("publish", frame.Slot); }
		void RecordTargets(const FrameRecord& record) override { Log("record-targets", record.Frame.Slot); }
		void RecordSwapchain(SwapchainGraph&, const FrameRecord& record) override { Log("record-swapchain", record.Frame.Slot); }
		void FrameRecorded(uint32_t frameSlot) override { Log("recorded", frameSlot); }

		std::vector<Call> Calls()
		{
			std::lock_guard lock(m_Mutex);
			return m_Calls;
		}

		struct
		{
			uint32_t Width = 0, Height = 0;
			hearth::platform::Window* Window = nullptr;
			bool Offscreen = false;
		} LastUpdate;
		uint32_t ParkOnFrame = ~0u;

	private:
		void Log(const char* what, uint32_t slot)
		{
			std::lock_guard lock(m_Mutex);
			m_Calls.push_back({ what, slot });
		}

		std::mutex m_Mutex;
		std::vector<Call> m_Calls;
		uint32_t m_Frames = 0;
	};

	std::vector<Call> Only(const std::vector<Call>& calls, const std::string& what)
	{
		std::vector<Call> out;
		for (const Call& call : calls)
			if (call.What == what)
				out.push_back(call);
		return out;
	}

	TEST_CASE("presenter gpu: an offscreen presenter calls its clients in order, frame after frame")
	{
		Device device;
		LoggingClient client;
		constexpr uint32_t kFrames = 5;
		uint32_t slotBase = 0;
		{
			WindowPresenterDesc desc;
			desc.IsMainWindow = true;
			desc.OffscreenWidth = 64;
			desc.OffscreenHeight = 32;
			WindowPresenter vulkanPresenter(device.Rhi, desc);
			CHECK(&device.Rhi.GetVulkan()->GetMainContext() == static_cast<VulkanWindowContext*>(&vulkanPresenter));
			// Everything below goes through the neutral interface.
			Presenter& presenter = vulkanPresenter;
			CHECK(presenter.IsOffscreen());
			CHECK(presenter.IsMainWindow());
			CHECK(presenter.IsLoopThread());
			CHECK(presenter.GetWindow() == nullptr);
			CHECK(presenter.TargetWidth() == 64u);
			CHECK(presenter.TargetHeight() == 32u);
			CHECK(presenter.TargetFormat() == Format::B8G8R8A8_UNORM);
			CHECK(presenter.DepthFormat() == Format::D32_SFLOAT);
			slotBase = presenter.GetWindowSlotBase();
			const WindowFrame windowFrame = presenter.MakeWindowFrame(slotBase + 1);
			CHECK(windowFrame.Slot == slotBase + 1);
			CHECK(windowFrame.SlotBase == slotBase);
			CHECK(windowFrame.WindowIndex == presenter.GetWindowIndex());
			CHECK(windowFrame.IsMain);

			FrameClient* clients[] = { &client };
			presenter.SetClients(clients);
			for (uint32_t frame = 0; frame < kFrames; frame++)
			{
				CHECK(presenter.GetCurrentFrameSlot() == slotBase + frame % kFramesInFlight);
				presenter.Present();
				CHECK(presenter.GetPreviousFrameSlot() == slotBase + frame % kFramesInFlight);
			}
			presenter.Stop();
		}
		// The main window's presenter leaves the main context on the way out.
		CHECK(device.Rhi.GetVulkan()->TryGetMainContext() == nullptr);

		CHECK(client.LastUpdate.Width == 64u);
		CHECK(client.LastUpdate.Height == 32u);
		CHECK(client.LastUpdate.Window == nullptr);
		CHECK(client.LastUpdate.Offscreen);

		const std::vector<Call> calls = client.Calls();
		const std::vector<Call> updates = Only(calls, "update");
		const std::vector<Call> publishes = Only(calls, "publish");
		const std::vector<Call> records = Only(calls, "record-targets");
		const std::vector<Call> recorded = Only(calls, "recorded");
		REQUIRE(updates.size() == kFrames);
		REQUIRE(publishes.size() == kFrames);
		REQUIRE(records.size() == kFrames);
		REQUIRE(recorded.size() == kFrames);
		CHECK(Only(calls, "record-swapchain").empty()); // offscreen: no swapchain graph
		CHECK(Only(calls, "parked").empty());
		for (uint32_t frame = 0; frame < kFrames; frame++)
		{
			const uint32_t slot = slotBase + frame % kFramesInFlight;
			CAPTURE(frame);
			CHECK(updates[frame].Slot == slot);
			CHECK(publishes[frame].Slot == slot);
			CHECK(records[frame].Slot == slot);
			CHECK(recorded[frame].Slot == slot);
		}

		// Each frame's loop calls in order, and each frame's record ends
		// before its slot is used again.
		uint32_t frame = 0;
		std::vector<std::string> loop;
		for (const Call& call : calls)
			if (call.What == "wants-park" || call.What == "update" || call.What == "publish")
				loop.push_back(call.What);
		REQUIRE(loop.size() == kFrames * 3);
		for (frame = 0; frame < kFrames; frame++)
		{
			CHECK(loop[frame * 3 + 0] == "wants-park");
			CHECK(loop[frame * 3 + 1] == "update");
			CHECK(loop[frame * 3 + 2] == "publish");
		}
		std::vector<std::string> submit;
		for (const Call& call : calls)
			if (call.What == "record-targets" || call.What == "recorded")
				submit.push_back(call.What);
		REQUIRE(submit.size() == kFrames * 2);
		for (frame = 0; frame < kFrames; frame++)
		{
			CHECK(submit[frame * 2 + 0] == "record-targets");
			CHECK(submit[frame * 2 + 1] == "recorded");
		}
	}

	TEST_CASE("presenter gpu: a client that wants the park gets it before the frame's update")
	{
		Device device;
		LoggingClient client;
		client.ParkOnFrame = 2;
		{
			WindowPresenterDesc desc;
			desc.IsMainWindow = true;
			WindowPresenter presenter(device.Rhi, desc);
			FrameClient* clients[] = { &client };
			presenter.SetClients(clients);
			for (uint32_t frame = 0; frame < 4; frame++)
				presenter.Present();
		}
		std::vector<std::string> loop;
		for (const Call& call : client.Calls())
			if (call.What != "record-targets" && call.What != "recorded")
				loop.push_back(call.What);
		// Frame 2 (the third): wants-park, parked, update, publish.
		REQUIRE(loop.size() == 13u);
		CHECK(loop[6] == "wants-park");
		CHECK(loop[7] == "parked");
		CHECK(loop[8] == "update");
		CHECK(Only(client.Calls(), "parked").size() == 1u);
	}

	constexpr uint32_t kCount = 256;

	// Fills a buffer from a compute pass in every frame's target record.
	class FillClient final : public FrameClient
	{
	public:
		FillClient(PipelineHandle pipeline, BufferHandle buffer, uint32_t bindlessIndex)
			: m_Pipeline(pipeline), m_Buffer(buffer), m_BindlessIndex(bindlessIndex) {}

		void RecordTargets(const FrameRecord& record) override
		{
			rg::RenderGraph graph(m_Pool);
			const rg::RGBuffer target = graph.ImportBuffer(m_Buffer, BufferState::Undefined);
			auto& fill = graph.AddPass("Fill");
			fill.Write(target, BufferState::ComputeWrite);
			fill.SetExecute([pipeline = m_Pipeline, index = m_BindlessIndex](CommandList& list, const rg::PassResources&) {
				const uint32_t push[2] = { index, kCount };
				list.BindPipeline(pipeline);
				list.BindGlobalSet();
				list.PushConstants(kPushStageCompute, 0, push, sizeof(push));
				list.Dispatch((kCount + 63) / 64, 1, 1);
			});
			auto& readback = graph.AddPass("Readback");
			readback.Write(target, BufferState::HostRead);
			graph.Compile();
			record.RecordGraph(graph);
			Records++;
		}

		uint32_t Records = 0;

	private:
		rg::TransientTexturePool m_Pool;
		PipelineHandle m_Pipeline;
		BufferHandle m_Buffer;
		uint32_t m_BindlessIndex = 0;
	};

	TEST_CASE("presenter gpu: a client's graph is recorded into the frame's submit")
	{
		Device device;
		VulkanRhiDevice& rhi = device.Rhi;
		const ShaderHandle shader = rhi.CreateShader(std::span<const uint32_t>(kRhiSelftestFillSpirv), ShaderStage::Compute, "rhi_selftest_fill.comp");
		ComputePipelineDesc pipelineDesc;
		pipelineDesc.ComputeShader = shader;
		pipelineDesc.PushConstantSize = 2 * sizeof(uint32_t);
		const PipelineHandle pipeline = rhi.CreateComputePipeline(pipelineDesc, "fill");

		BufferDesc bufferDesc;
		bufferDesc.Size = kCount * sizeof(uint32_t);
		bufferDesc.HostVisible = true;
		bufferDesc.Usage = BufferUsage::Storage;
		const BufferHandle buffer = rhi.CreateBuffer(bufferDesc, "fill target");
		const std::vector<uint32_t> zeros(kCount, 0u);
		rhi.SetBufferData(buffer, zeros.data(), bufferDesc.Size);
		const uint32_t bindlessIndex = rhi.GetBindlessIndex(buffer);

		FillClient client(pipeline, buffer, bindlessIndex);
		{
			WindowPresenterDesc desc;
			desc.IsMainWindow = true;
			WindowPresenter presenter(rhi, desc);
			FrameClient* clients[] = { &client };
			presenter.SetClients(clients);
			presenter.Present();
			presenter.Present();
			// Stop waits for the last frame's submit; the GPU then finishes it.
			presenter.Stop();
			rhi.WaitIdle();
		}
		CHECK(client.Records == 2u);

		const uint32_t* values = static_cast<const uint32_t*>(rhi.GetBufferMappedData(buffer));
		REQUIRE(values != nullptr);
		uint32_t wrong = 0;
		for (uint32_t i = 0; i < kCount; i++)
			if (values[i] != i * 3u + 7u)
				wrong++;
		CHECK(wrong == 0u);

		rhi.DestroyPipeline(pipeline);
		rhi.DestroyShader(shader);
		rhi.DestroyBuffer(buffer);
	}

#if defined(HEARTH_GPU_DEBUG)
	TEST_CASE("presenter gpu: a graph pass reports its pipeline statistics while they are on")
	{
		Device device;
		VulkanRhiDevice& rhi = device.Rhi;
		if (!rhi.SupportsPipelineStatistics())
		{
			MESSAGE("this device has no pipeline-statistics queries");
			return;
		}
		GpuFrameDebugSink sink;
		rhi.GetVulkan()->SetGpuFrameDebugSink(&sink);

		const ShaderHandle shader = rhi.CreateShader(std::span<const uint32_t>(kRhiSelftestFillSpirv), ShaderStage::Compute, "rhi_selftest_fill.comp");
		ComputePipelineDesc pipelineDesc;
		pipelineDesc.ComputeShader = shader;
		pipelineDesc.PushConstantSize = 2 * sizeof(uint32_t);
		const PipelineHandle pipeline = rhi.CreateComputePipeline(pipelineDesc, "fill");
		BufferDesc bufferDesc;
		bufferDesc.Size = kCount * sizeof(uint32_t);
		bufferDesc.HostVisible = true;
		bufferDesc.Usage = BufferUsage::Storage;
		const BufferHandle buffer = rhi.CreateBuffer(bufferDesc, "fill target");

		const auto fillPass = [&]() -> std::optional<GpuPassTiming> {
			for (const GpuPassTiming& pass : sink.Snapshot().PassTimings)
				if (pass.Name == "Fill")
					return pass;
			return std::nullopt;
		};

		FillClient client(pipeline, buffer, rhi.GetBindlessIndex(buffer));
		// A slot's results are read on the submit thread when the slot comes
		// round again, so after four frames and the stop (which waits for the
		// last submit) the second frame's are in the sink.
		const auto run = [&]() {
			WindowPresenterDesc desc;
			desc.IsMainWindow = true;
			WindowPresenter presenter(rhi, desc);
			FrameClient* clients[] = { &client };
			presenter.SetClients(clients);
			for (int frame = 0; frame < 4; frame++)
				presenter.Present();
			presenter.Stop();
			rhi.WaitIdle();
			return fillPass();
		};

		const std::optional<GpuPassTiming> off = run();
		REQUIRE(off.has_value());
		CHECK_FALSE(off->HasStatistics);

		rhi.SetPipelineStatistics(true);
		const std::optional<GpuPassTiming> on = run();
		REQUIRE(on.has_value());
		CHECK(on->HasStatistics);
		// 4 groups of 64: exactly the dispatched invocations, and no draw.
		CHECK(on->Statistics.ComputeInvocations == kCount);
		CHECK(on->Statistics.InputPrimitives == 0u);
		CHECK(on->Statistics.FragmentInvocations == 0u);

		rhi.SetPipelineStatistics(false);
		rhi.GetVulkan()->SetGpuFrameDebugSink(nullptr);
		rhi.DestroyPipeline(pipeline);
		rhi.DestroyShader(shader);
		rhi.DestroyBuffer(buffer);
	}
#endif // HEARTH_GPU_DEBUG

	// Clears the target to one colour and checks the target graph's
	// neutral accessors.
	class ClearClient final : public FrameClient
	{
	public:
		void RecordSwapchain(SwapchainGraph& swapchain, const FrameRecord& record) override
		{
			Swapchains++;
			SizeOk = swapchain.Width() == record.Width && swapchain.Height() == record.Height;
			FormatsOk = swapchain.ColourFormat() == Format::B8G8R8A8_UNORM && swapchain.DepthFormat() == Format::D32_SFLOAT;
			WindowOk = swapchain.Window() == nullptr;
		}
		bool ClearColour(uint32_t, float rgba[4]) override
		{
			rgba[0] = 1.0f;
			rgba[1] = 0.5f;
			rgba[2] = 0.0f;
			rgba[3] = 1.0f;
			return true;
		}

		uint32_t Swapchains = 0;
		bool SizeOk = false, FormatsOk = false, WindowOk = false;
	};

	TEST_CASE("presenter gpu: ReadTargetAsync reads the target the next frame leaves")
	{
		Device device;
		ClearClient client;
		bool delivered = false, ok = false;
		std::vector<uint8_t> pixels;
		uint32_t width = 0, height = 0;
		{
			WindowPresenterDesc desc;
			desc.IsMainWindow = true;
			desc.OffscreenWidth = 8;
			desc.OffscreenHeight = 4;
			desc.OffscreenImage = true;
			WindowPresenter vulkanPresenter(device.Rhi, desc);
			Presenter& presenter = vulkanPresenter;
			FrameClient* clients[] = { &client };
			presenter.SetClients(clients);
			presenter.ReadTargetAsync([&](bool readOk, std::vector<uint8_t> rgba, uint32_t w, uint32_t h) {
				delivered = true;
				ok = readOk;
				pixels = std::move(rgba);
				width = w;
				height = h;
			});
			// Nothing is read before the frame that follows the request.
			device.Rhi.Poll();
			CHECK_FALSE(delivered);
			presenter.Present();
			presenter.Stop();
			for (int i = 0; i < 100 && !delivered; i++)
			{
				device.Rhi.WaitIdle();
				device.Rhi.Poll();
			}
		}
		CHECK(client.Swapchains == 1u);
		CHECK(client.SizeOk);
		CHECK(client.FormatsOk);
		CHECK(client.WindowOk);
		REQUIRE(delivered);
		REQUIRE(ok);
		CHECK(width == 8u);
		CHECK(height == 4u);
		REQUIRE(pixels.size() == 8u * 4u * 4u);
		uint32_t wrong = 0;
		for (size_t i = 0; i < pixels.size(); i += 4)
		{
			// RGBA, opaque: the clear colour (0.5 rounds either way).
			if (pixels[i] != 255 || (pixels[i + 1] != 127 && pixels[i + 1] != 128) || pixels[i + 2] != 0 || pixels[i + 3] != 255)
				wrong++;
		}
		CHECK(wrong == 0u);
	}

	TEST_CASE("presenter gpu: RequestDevice hands the device over before it returns")
	{
		EnsurePool();
		std::unique_ptr<rhi::Device> device;
		bool called = false;
		DeviceRequest request;
		request.ApplicationName = "hearth_rhi_gpu_tests";
		RequestDevice(request, [&](std::unique_ptr<rhi::Device> ready) {
			called = true;
			device = std::move(ready);
		});
		CHECK(called);
		REQUIRE(device != nullptr);
		// A usable device: a buffer round-trips through it.
		BufferDesc desc;
		desc.Size = 16;
		desc.HostVisible = true;
		desc.Usage = BufferUsage::Storage;
		const BufferHandle buffer = device->CreateBuffer(desc, "request probe");
		CHECK(IsValid(buffer));
		device->DestroyBuffer(buffer);
		device->WaitIdle();
		static_cast<VulkanRhiDevice&>(*device).ShutdownDevice();
	}

} // namespace hearth::presenter_gpu_tests
