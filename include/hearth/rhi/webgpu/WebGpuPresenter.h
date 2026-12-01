#pragma once

// A canvas's frames on WebGPU (the Presenter of hearth/rhi/Presenter.h):
// the same FrameClient calls in the same order as the Vulkan presenter, on
// the device's thread (the browser's main thread). The frame slots cycle as
// natively, so a program's build/publish/record split holds on both; a
// frame's graphs record on loom workers (the loop thread helps) into lists
// carrying the frame's slot, and submit there in the compiled order. A
// frame is whole when Present returns (its record and its Submit; the GPU
// work completes later, in the queue's order), so nothing is ever in flight
// between two frames: the parks and the slot-free wait have nothing to
// wait for.
//
//     webgpu::WebGpuPresenter presenter(*device, {});
//     presenter.SetClients(clients);
//     // each frame (an emscripten_set_main_loop callback):
//     presenter.Present();

#include "hearth/rhi/Presenter.h"
#include "hearth/rhi/RenderGraph.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <thread>
#include <vector>

namespace hearth::rhi::webgpu {

	class CanvasSurface;
	class WebGpuCommandList;
	class WebGpuDevice;

	struct WebGpuPresenterDesc
	{
		// Offscreen: the frames draw into an image of this size instead of
		// the canvas (B8G8R8A8).
		bool Offscreen = false;
		uint32_t OffscreenWidth = 1280;
		uint32_t OffscreenHeight = 720;
		// The platform window the clients are told about (null: none).
		hearth::platform::Window* Window = nullptr;
		// The program's own pointer (its per-window object).
		void* Owner = nullptr;
		// False: every pass records on the loop thread, one after another.
		bool ParallelRecord = true;
		// Names for the profiler's task zones (optional; 0 = unnamed).
		std::function<uint32_t(const char*)> InternName;
	};

	class WebGpuPresenter final : public Presenter
	{
	public:
		// On the canvas the device was requested with (or offscreen). The
		// device's thread: it becomes the presenter's loop thread.
		WebGpuPresenter(WebGpuDevice& device, const WebGpuPresenterDesc& desc);
		~WebGpuPresenter() override;
		WebGpuPresenter(const WebGpuPresenter&) = delete;
		WebGpuPresenter& operator=(const WebGpuPresenter&) = delete;

		void SetClients(std::span<FrameClient* const> clients) override;
		// The frame: park, the target, update, publish, record, submit, and
		// the canvas let go. A zero-sized canvas skips the frame.
		void Present() override;
		void Stop() override;

		// Nothing is in flight between frames: both return at once.
		void WaitForRecordIdle() override {}
		void WaitForSubmitIdle() override {}

		// The canvas is the device's one window: the main one, window 0.
		bool IsMainWindow() const override { return true; }
		uint32_t GetCurrentFrameSlot() const override;
		uint32_t GetPreviousFrameSlot() const override;
		uint64_t GetFrameSubmitValueForSlot(uint32_t slot) const override;
		uint32_t GetWindowSlotBase() const override { return 0; }
		uint32_t GetWindowIndex() const override { return 0; }
		bool IsOffscreen() const override { return m_Offscreen; }
		bool IsLoopThread() const override { return std::this_thread::get_id() == m_LoopThread; }
		hearth::platform::Window* GetWindow() const override { return m_Window; }
		void* GetOwner() const override { return m_Owner; }
		uint32_t TargetWidth() const override { return m_Width; }
		uint32_t TargetHeight() const override { return m_Height; }
		Format TargetFormat() const override;
		Format DepthFormat() const override { return Format::D32_SFLOAT; }

		void ReadTargetAsync(TargetReadCallback done) override;

		// The frames presented so far (skipped ones not counted).
		uint64_t FramesPresented() const { return m_FramesPresented; }

	protected:
		rg::RGTexture ImportSwapchainDepth(rg::RenderGraph& graph) override;
		void BeginSwapchainRendering(CommandList& list, uint32_t imageIndex, bool clear) override;

	private:
		struct RecordJob
		{
			rg::RenderGraph* Graph = nullptr;
			uint32_t PassIndex = 0;
			WebGpuDevice* Device = nullptr;
			WebGpuCommandList* List = nullptr;
		};

		static void RecordPassTask(void* userData);
		void ParkForClients();
		void EnsureDepth(uint32_t width, uint32_t height);
		void RecordFrame(const WindowFrame& frame);
		void RecordGraph(rg::RenderGraph& graph, uint32_t slot);
		void RecordSwapchainGraph(const FrameRecord& record);
		void ReadTarget(TargetReadCallback done);

		WebGpuDevice& m_Device;
		std::unique_ptr<CanvasSurface> m_Surface; // null offscreen
		hearth::platform::Window* m_Window = nullptr;
		void* m_Owner = nullptr;
		std::function<uint32_t(const char*)> m_InternName;
		const bool m_Offscreen;
		const bool m_ParallelRecord;
		std::thread::id m_LoopThread;
		bool m_Stopped = false;

		std::vector<FrameClient*> m_Clients;
		uint32_t m_CurrentFrame = 0;
		uint64_t m_FrameLastValues[kFramesInFlight] = {};
		uint64_t m_FramesPresented = 0;

		// The frame's target (the canvas texture's handle, or the offscreen
		// image) and its size; read by the record workers.
		TextureHandle m_Target;
		uint32_t m_Width = 0, m_Height = 0;
		TextureHandle m_OffscreenColour;
		TextureState m_OffscreenColourState = TextureState::Undefined;
		TextureHandle m_Depth;
		TextureState m_DepthState = TextureState::Undefined;
		uint32_t m_DepthWidth = 0, m_DepthHeight = 0;

		// ReadTargetAsync's requests, read right after the next submit.
		std::vector<TargetReadCallback> m_TargetReads;

		rg::TransientTexturePool m_TransientPool;
		// Each slot's per-pass lists, reused frame after frame (a list
		// records one pass of one frame).
		std::vector<CommandListHandle> m_SlotLists[kFramesInFlight];
		uint32_t m_ListsUsed = 0;
		std::vector<RecordJob> m_RecordJobs;
		std::vector<CommandListHandle> m_SubmitLists;
	};

} // namespace hearth::rhi::webgpu
