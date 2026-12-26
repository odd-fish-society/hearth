#pragma once

// One window's frame on a Vulkan device (the Presenter of hearth/rhi/
// Presenter.h): its swapchain (none offscreen), its frame slots on the
// device, the dedicated submit thread that acquires, records, submits and
// presents, and the parks a program needs around them. What a frame draws
// comes from its FrameClients, called in registration order at fixed points
// of the frame.

#include "hearth/rhi/Presenter.h"
#include "hearth/rhi/RenderGraph.h"
#include "hearth/rhi/vulkan/VulkanDevice.h"
#include "hearth/rhi/vulkan/VulkanSwapchain.h"
#include "hearth/rhi/vulkan/VulkanWindowContext.h"

#include "loom/loom.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <span>
#include <utility>
#include <vector>

namespace hearth::platform { class Window; }

namespace hearth::rhi {

	class VulkanCommandList;
	class VulkanRhiDevice;

	struct WindowPresenterDesc
	{
		hearth::platform::Window* Window = nullptr; // null: offscreen (no surface, no present)
		bool IsMainWindow = false;
		uint32_t OffscreenWidth = 1280;             // the FrameUpdate size offscreen
		uint32_t OffscreenHeight = 720;
		// Offscreen only: the presenter owns a B8G8R8A8 colour and a D32
		// depth image at the offscreen size, and every frame records the
		// swapchain graph against them (the clients' RecordSwapchain draws
		// as it does into a window; there is no acquire and no present).
		// ReadOffscreenImage reads the colour back.
		bool OffscreenImage = false;
		// The program's own pointer (its per-window object), for the parks'
		// and the main window's callers.
		void* Owner = nullptr;
		// Names for the profiler's task zones (optional; 0 = unnamed).
		std::function<uint32_t(const char*)> InternName;
	};

	class WindowPresenter final : public Presenter, public VulkanWindowContext
	{
	public:
		// Claims a window slot on the device and starts the submit thread.
		// Loop thread (the thread that created the device).
		WindowPresenter(VulkanRhiDevice& device, const WindowPresenterDesc& desc);
		~WindowPresenter() override;
		WindowPresenter(const WindowPresenter&) = delete;
		WindowPresenter& operator=(const WindowPresenter&) = delete;

		void SetClients(std::span<FrameClient* const> clients) override;

		// The window's frame: park, rebuild, update, wait for the slot,
		// publish, hand the frame to the submit thread, drain the retire
		// queue. Loop thread.
		void Present() override;

		// Stops the submit thread and waits for the window's last frame.
		void Stop() override;

		void SetVsync(bool enabled) { m_Swapchain.SetVsync(enabled); }

		// The offscreen image's pixels as opaque RGBA8, row by row from the
		// top, after the last presented frame has finished on the GPU. False
		// without an offscreen image or before its first frame. Loop thread.
		bool ReadOffscreenImage(std::vector<uint8_t>& outRgba);
		bool HasOffscreenImage() const { return IsValid(m_OffscreenColour); }
		void ReadTargetAsync(TargetReadCallback done) override;

		void WaitForSubmitIdle() override;
		void WaitForRecordIdle() override;
		// The same over every live presenter on the device. Loop thread.
		static void WaitForAllRecordIdle(VulkanDevice& device);
		static void WaitForAllSubmitIdle(VulkanDevice& device);
		// The teardown park: every live secondary window stops acquiring and
		// finishes its frames. Loop thread, after the frame loop ended.
		static void ParkSecondaryWindowsForShutdown(VulkanDevice& device);

		// Presenter and VulkanWindowContext
		bool IsMainWindow() const override { return m_IsMainWindow; }
		uint32_t GetCurrentFrameSlot() const override;

		uint32_t GetPreviousFrameSlot() const override;
		uint64_t GetFrameSubmitValueForSlot(uint32_t slot) const override;
		uint32_t GetWindowSlotBase() const override { return m_WindowSlotBase; }
		uint32_t GetWindowIndex() const override { return m_WindowSlotBase / VulkanDevice::FramesInFlight; }
		bool IsOffscreen() const override { return m_Offscreen; }
		bool IsLoopThread() const override { return m_Device->IsGameThread(); }
		hearth::platform::Window* GetWindow() const override { return m_Window; }
		void* GetOwner() const override { return m_Owner; }
		uint32_t TargetWidth() const override { return GetTargetExtent().width; }
		uint32_t TargetHeight() const override { return GetTargetExtent().height; }
		/// The swapchain's colour format: half floats in extended linear output, else BGRA8 (an offscreen target's is BGRA8).
		Format TargetFormat() const override
		{
			return !m_Offscreen && m_Swapchain.GetOutput() == DisplayOutput::ExtendedLinear ? Format::R16G16B16A16_SFLOAT : Format::B8G8R8A8_UNORM;
		}
		/// Asks the swapchain for a display output, applied at the end of the next Present (an offscreen presenter ignores it).
		void RequestDisplayOutput(DisplayOutput output) override
		{
			if (!m_Offscreen)
				m_Swapchain.RequestOutput(output);
		}
		/// The output the swapchain presents in now (standard dynamic range offscreen).
		DisplayOutput GetDisplayOutput() const override { return m_Offscreen ? DisplayOutput::Sdr : m_Swapchain.GetOutput(); }
		/// Whether the swapchain's output request waits for the end of a Present.
		bool IsDisplayOutputPending() const override { return !m_Offscreen && m_Swapchain.HasPendingOutput(); }
		Format DepthFormat() const override { return Format::D32_SFLOAT; }

		// The extent the swapchain graph draws into (the swapchain's, or the
		// offscreen image's).
		VkExtent2D GetTargetExtent() const;
		VulkanSwapchain& GetSwapchain() { return m_Swapchain; }
		VulkanRhiDevice& GetRhiDevice() { return m_RhiDevice; }

	protected:
		rg::RGTexture ImportSwapchainDepth(rg::RenderGraph& graph) override;
		void BeginSwapchainRendering(CommandList& list, uint32_t imageIndex, bool clear) override;

	private:
		struct FrameSubmission
		{
			WindowPresenter* Presenter = nullptr;
			uint32_t Slot = 0;
			uint32_t FrameIndex = 0;
			// Raised by the enqueue, lowered after the record: the next
			// frame on this slot waits it (the slot-free condition).
			loom::CounterHandle RecordDone = loom::kInvalidCounter;
			// Raised by the enqueue, lowered after the present (a new counter
			// once the count has reached zero).
			loom::CounterHandle Complete = loom::kInvalidCounter;
			// The previous frame's per-pass buffers, freed at the slot's next
			// reset (the pool reset alone never recycles them).
			std::vector<std::pair<VkCommandPool, VkCommandBuffer>> RetireCommandBuffers;
		};
		struct RecordJob
		{
			rg::RenderGraph* Graph = nullptr;
			uint32_t PassIndex = 0;
			VulkanDevice* Device = nullptr;
			VulkanRhiDevice* RhiDevice = nullptr;
			uint32_t Slot = 0;
			bool* FirstClaim = nullptr;
			std::pair<VkCommandPool, VkCommandBuffer>* Out = nullptr;
		};

		static void FrameSubmitTask(void* userData);
		void ReadOffscreenImageAsync(TargetReadCallback done);
		static void RecordPassTask(void* userData);
		void ProcessSubmittedFrame(FrameSubmission& frame);
		void ParkForClients();
		void WaitForSlot();
		void Enqueue();
		void RecordSwapchainGraph(const FrameRecord& record, const std::function<void(rg::RenderGraph&)>& recordGraph);
		void EnsureDepthHandle();

		VulkanRhiDevice& m_RhiDevice;
		VulkanDevice* m_Device = nullptr;
		hearth::platform::Window* m_Window = nullptr;
		void* m_Owner = nullptr;
		std::function<uint32_t(const char*)> m_InternName;
		const bool m_IsMainWindow;
		const bool m_Offscreen;
		uint32_t m_OffscreenWidth = 0;
		uint32_t m_OffscreenHeight = 0;
		bool m_Stopped = false;

		VulkanSwapchain m_Swapchain;
		uint32_t m_WindowSlotBase = 0;
		uint32_t m_CurrentFrame = 0;
		std::vector<FrameClient*> m_Clients;

		rg::TransientTexturePool m_TransientPool;
		// The swapchain depth as a graph-tracked resource (re-adopted when
		// the swapchain recreates it), its layout carried across frames.
		TextureHandle m_DepthHandle;
		VkImageLayout m_DepthLayout = VK_IMAGE_LAYOUT_UNDEFINED;
		uint64_t m_AdoptedDepthGeneration = 0;
		// The offscreen image (OffscreenImage): the colour and its graph state
		// carried across frames (the depth is m_DepthHandle).
		TextureHandle m_OffscreenColour;
		TextureState m_OffscreenColourState = TextureState::Undefined;

		loom::DedicatedId m_SubmitThread = loom::kInvalidDedicated;
		FrameSubmission m_FrameSubmissions[VulkanDevice::FramesInFlight];
		// The record fan-out's scratch (the submit thread runs one frame at a
		// time).
		std::vector<std::pair<VkCommandPool, VkCommandBuffer>> m_GraphLists;
		std::vector<RecordJob> m_RecordJobs;
		std::vector<VkCommandBuffer> m_SubmitLists;
		uint32_t m_NextTrimmed = 0; // the record thread whose command pool gives back next
		// Offscreen frames' submit values (the swapchain keeps them when
		// there is one).
		std::atomic<uint64_t> m_FrameLastValues[VulkanDevice::FramesInFlight] = {};
		// ReadTargetAsync's requests, read after the next frame's enqueue.
		std::vector<TargetReadCallback> m_TargetReads;
	};

} // namespace hearth::rhi
