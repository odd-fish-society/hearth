#pragma once

// One window's frames, whatever the device: a presenter takes the window's
// target of the frame (a swapchain image, a canvas texture or an offscreen
// image), asks its FrameClients for what to draw at fixed points of the
// frame, records their graphs, submits and presents. The calls and their
// order are the same on every device; where they run differs (the Vulkan
// presenter records on a submit thread, the WebGPU one on the browser's
// main thread), and each FrameClient call says which threads it may be on.

#include "hearth/rhi/Format.h"
#include "hearth/rhi/RenderGraph.h"
#include "hearth/rhi/WindowFrame.h"

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace hearth::platform { class Window; }

namespace hearth::rhi {

	class CommandList;
	class Presenter;

	// The loop thread's update of one frame: the target's size is final,
	// before the wait for the frame slot's previous record.
	struct FrameUpdate
	{
		rhi::Presenter& Presenter;
		hearth::platform::Window* Window = nullptr; // null offscreen (and for a canvas)
		uint32_t Width = 0;                         // the target's size
		uint32_t Height = 0;
		uint32_t FrameSlot = 0;                     // the slot this frame publishes into
		uint32_t WindowIndex = 0;
		bool Offscreen = false;
	};

	// One frame's record.
	struct FrameRecord
	{
		const WindowFrame& Frame;
		uint32_t ImageIndex = 0; // the swapchain image (0 offscreen and on a canvas)
		uint32_t Width = 0;
		uint32_t Height = 0;
		bool Offscreen = false;
		// Records a graph the client built and compiled: its passes fan out
		// to the record workers and their lists join this frame's submit, in
		// call order.
		const std::function<void(rg::RenderGraph&)>& RecordGraph;
	};

	// The graph a frame builds over its target: the target is imported and
	// cleared before the clients add their passes, and the presenter ends
	// the graph (with the present transition where there is one).
	class SwapchainGraph
	{
	public:
		SwapchainGraph(Presenter& presenter, rg::RenderGraph& graph, rg::RGTexture image, uint32_t imageIndex)
			: m_Presenter(presenter), m_Graph(graph), m_Image(image), m_ImageIndex(imageIndex) {}

		rg::RenderGraph& Graph() { return m_Graph; }
		rg::RGTexture Image() const { return m_Image; }
		// The target's depth, imported on first use (a client's own imports
		// before it keep their order in the graph).
		rg::RGTexture Depth();
		bool HasDepth() const { return m_DepthImported; }
		hearth::platform::Window* Window() const;

		// The target's size in pixels and its formats.
		uint32_t Width() const;
		uint32_t Height() const;
		Format ColourFormat() const;
		Format DepthFormat() const;

		// Opens the target's rendering scope in a pass's list (colour and
		// depth loaded; the first pass clears them, the colour to the
		// clients' clear colour); the pass ends it (CommandList::EndRendering).
		void BeginRendering(CommandList& list, bool clear) const;

	private:
		Presenter& m_Presenter;
		rg::RenderGraph& m_Graph;
		rg::RGTexture m_Image;
		uint32_t m_ImageIndex = 0;
		rg::RGTexture m_Depth{};
		bool m_DepthImported = false;
	};

	// What a program adds to every frame of a window. Every call but the
	// record ones runs on the loop thread; the record ones run on the
	// presenter's record thread (the Vulkan submit thread, the browser's
	// main thread on WebGPU), never two at once for one presenter.
	class FrameClient
	{
	public:
		virtual ~FrameClient() = default;

		// Asked first each frame: work that needs every window's GPU work
		// idle (a shader or code reload). When any client wants it, every
		// window's records and submits are parked, then Parked() runs on
		// each client that wanted it.
		virtual bool WantsPark() { return false; }
		virtual void Parked() {}

		// The frame's size is final here; the slot's previous record may
		// still be running.
		virtual void Update(const FrameUpdate&) {}
		// The slot's previous record and its GPU work are done: the frame's
		// data goes into it (host-visible buffers may be written in place).
		virtual void Publish(const WindowFrame&) {}

		// Record thread: graphs of the client's own (offscreen targets).
		virtual void RecordTargets(const FrameRecord&) {}
		// Record thread: passes into the frame's target graph (every frame
		// that has a target - a window, a canvas or an offscreen image).
		virtual void RecordSwapchain(SwapchainGraph&, const FrameRecord&) {}
		// Record thread, after the target graph recorded (its final states
		// are known).
		virtual void SwapchainRecorded(const rg::RenderGraph&, const FrameRecord&) {}
		// Record thread, after every record of the frame, before the slot is
		// handed back to the loop thread.
		virtual void FrameRecorded(uint32_t frameSlot) { (void)frameSlot; }

		// The target's clear colour for a frame slot (any thread). The first
		// client that answers decides.
		virtual bool ClearColour(uint32_t frameSlot, float rgba[4]) { (void)frameSlot; (void)rgba; return false; }
	};

	// A frame's target as opaque RGBA8, row by row from the top (false: the
	// target could not be read).
	using TargetReadCallback = std::function<void(bool ok, std::vector<uint8_t> rgba, uint32_t width, uint32_t height)>;

	class Presenter
	{
	public:
		virtual ~Presenter() = default;

		/// Asks for the display output the window presents in; a surface that cannot present it keeps standard dynamic range. Loop thread. It applies at the end of the next Present (after that frame's record), so TargetFormat changes between two frames, never between a frame's build and its record.
		virtual void RequestDisplayOutput(DisplayOutput output) { (void)output; }
		/// The display output the window presents in now (TargetFormat follows it).
		virtual DisplayOutput GetDisplayOutput() const { return DisplayOutput::Sdr; }
		/// Whether a RequestDisplayOutput has not been applied yet (GetDisplayOutput still reports the output before it).
		virtual bool IsDisplayOutputPending() const { return false; }

		// The clients, in call order (replaced whole; loop thread, between
		// frames).
		virtual void SetClients(std::span<FrameClient* const> clients) = 0;
		// The window's frame. Loop thread.
		virtual void Present() = 0;
		// Finishes the window's last frame and presents no more. Called
		// before the program destroys anything the clients' records read;
		// the destructor calls it too.
		virtual void Stop() = 0;

		// Blocks until every frame in flight finished its record / was
		// submitted (presented included).
		virtual void WaitForRecordIdle() = 0;
		virtual void WaitForSubmitIdle() = 0;

		// Declared by the program when it made the window; never inferred
		// from a slot or an order.
		virtual bool IsMainWindow() const = 0;
		// The frame slot the loop thread is building, the one built before
		// it, and the timeline value of the last submit of a slot (0:
		// never). Loop thread.
		virtual uint32_t GetCurrentFrameSlot() const = 0;
		virtual uint32_t GetPreviousFrameSlot() const = 0;
		virtual uint64_t GetFrameSubmitValueForSlot(uint32_t slot) const = 0;
		// The window's first frame slot and its identity on the device.
		virtual uint32_t GetWindowSlotBase() const = 0;
		virtual uint32_t GetWindowIndex() const = 0;
		WindowFrame MakeWindowFrame(uint32_t slot) const
		{
			WindowFrame frame;
			frame.WindowIndex = GetWindowIndex();
			frame.Slot = slot;
			frame.SlotBase = GetWindowSlotBase();
			frame.IsMain = IsMainWindow();
			return frame;
		}

		virtual bool IsOffscreen() const = 0;
		virtual bool IsLoopThread() const = 0;
		// The platform window (null offscreen and for a canvas).
		virtual hearth::platform::Window* GetWindow() const = 0;
		// The program's own pointer (its per-window object).
		virtual void* GetOwner() const = 0;

		// The target the frame graph draws into: its size (the last frame's)
		// and formats.
		virtual uint32_t TargetWidth() const = 0;
		virtual uint32_t TargetHeight() const = 0;
		virtual Format TargetFormat() const = 0;
		virtual Format DepthFormat() const = 0;

		// Reads the target back as the next frame Present finishes leaves
		// it (its read queues right after that frame's submit, so a canvas
		// texture is read before the browser takes it). The callback runs
		// on the loop thread (Vulkan: at a later Device::Poll; WebGPU: from
		// the browser's event loop). Vulkan reads an offscreen image only (a
		// swapchain image is not a copy source): a windowed presenter
		// reports failure at once. Loop thread.
		virtual void ReadTargetAsync(TargetReadCallback done) = 0;

	protected:
		friend class SwapchainGraph;
		// The target's depth in the frame graph (imported in the state the
		// last frame left it in).
		virtual rg::RGTexture ImportSwapchainDepth(rg::RenderGraph& graph) = 0;
		// Opens the rendering scope over the target and its depth.
		virtual void BeginSwapchainRendering(CommandList& list, uint32_t imageIndex, bool clear) = 0;
	};

} // namespace hearth::rhi
