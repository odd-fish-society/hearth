#include "hearth/rhi/webgpu/WebGpuPresenter.h"

#include "hearth/Assert.h"
#include "hearth/Log.h"
#include "hearth/Zone.h"
#include "hearth/rhi/webgpu/CanvasSurface.h"
#include "hearth/rhi/webgpu/WebGpuCommandList.h"
#include "hearth/rhi/webgpu/WebGpuDevice.h"

#include "loom/loom.h"

#include <utility>

namespace hearth::rhi::webgpu {

	HEARTH_LOG_CATEGORY(LogWebGpu)

	WebGpuPresenter::WebGpuPresenter(WebGpuDevice& device, const WebGpuPresenterDesc& desc)
		: m_Device(device)
		, m_Window(desc.Window)
		, m_Owner(desc.Owner)
		, m_InternName(desc.InternName)
		, m_Offscreen(desc.Offscreen)
		, m_ParallelRecord(desc.ParallelRecord)
		, m_LoopThread(std::this_thread::get_id())
	{
		if (m_Offscreen)
		{
			HEARTH_ASSERT(desc.OffscreenWidth > 0 && desc.OffscreenHeight > 0, "an offscreen presenter needs a size");
			TextureDesc colour;
			colour.Width = desc.OffscreenWidth;
			colour.Height = desc.OffscreenHeight;
			colour.PixelFormat = Format::B8G8R8A8_UNORM;
			colour.Usage |= TextureUsage::ColorTarget;
			m_OffscreenColour = m_Device.CreateTexture(colour, nullptr, 0, "Offscreen Window Colour");
			m_Width = desc.OffscreenWidth;
			m_Height = desc.OffscreenHeight;
		}
		else
		{
			m_Surface = std::make_unique<CanvasSurface>(m_Device);
		}
	}

	WebGpuPresenter::~WebGpuPresenter()
	{
		Stop();
		for (std::vector<CommandListHandle>& lists : m_SlotLists)
		{
			for (const CommandListHandle list : lists)
				m_Device.DestroyCommandList(list);
			lists.clear();
		}
		if (IsValid(m_Depth))
			m_Device.DestroyTexture(m_Depth);
		if (IsValid(m_OffscreenColour))
			m_Device.DestroyTexture(m_OffscreenColour);
	}

	void WebGpuPresenter::SetClients(std::span<FrameClient* const> clients)
	{
		m_Clients.assign(clients.begin(), clients.end());
	}

	void WebGpuPresenter::Stop()
	{
		// Every frame ended inside its Present: there is nothing to finish.
		m_Stopped = true;
	}

	uint32_t WebGpuPresenter::GetCurrentFrameSlot() const
	{
		HEARTH_ASSERT(IsLoopThread(), "GetCurrentFrameSlot() off the loop thread - the frame index is the loop thread's");
		return m_CurrentFrame;
	}

	uint32_t WebGpuPresenter::GetPreviousFrameSlot() const
	{
		HEARTH_ASSERT(IsLoopThread(), "GetPreviousFrameSlot() off the loop thread - the frame index is the loop thread's");
		return (m_CurrentFrame + 1) % kFramesInFlight;
	}

	uint64_t WebGpuPresenter::GetFrameSubmitValueForSlot(uint32_t slot) const
	{
		HEARTH_ASSERT(IsLoopThread(), "GetFrameSubmitValueForSlot() off the loop thread");
		HEARTH_ASSERT(slot < kFramesInFlight, "GetFrameSubmitValueForSlot() with a slot outside this window's range");
		return slot < kFramesInFlight ? m_FrameLastValues[slot] : 0;
	}

	Format WebGpuPresenter::TargetFormat() const
	{
		return m_Surface ? m_Surface->TargetFormat() : Format::B8G8R8A8_UNORM;
	}

	void WebGpuPresenter::ParkForClients()
	{
		// No record or submit outlives its frame here, so a client that
		// wants the park has it at once.
		for (FrameClient* client : m_Clients)
		{
			if (client && client->WantsPark())
				client->Parked();
		}
	}

	void WebGpuPresenter::EnsureDepth(uint32_t width, uint32_t height)
	{
		if (IsValid(m_Depth) && m_DepthWidth == width && m_DepthHeight == height)
			return;
		// The old depth is the device's to free once the queue is past it.
		if (IsValid(m_Depth))
			m_Device.DestroyTexture(m_Depth);
		TextureDesc depth;
		depth.Width = width;
		depth.Height = height;
		depth.PixelFormat = Format::D32_SFLOAT;
		depth.Usage = TextureUsage::Sampled | TextureUsage::CopySrc | TextureUsage::DepthTarget;
		m_Depth = m_Device.CreateTexture(depth, nullptr, 0, "Window Depth");
		m_DepthState = TextureState::Undefined;
		m_DepthWidth = width;
		m_DepthHeight = height;
	}

	void WebGpuPresenter::Present()
	{
		HEARTH_ZONE_FUNCTION();
		HEARTH_ASSERT(IsLoopThread(), "Present() off the loop thread (the device's)");
		if (m_Stopped)
			return;

		ParkForClients();

		if (m_Offscreen)
			m_Target = m_OffscreenColour;
		else
		{
			// A zero-sized canvas, or no texture this frame: nothing to draw.
			if (!m_Surface->BeginFrame())
				return;
			m_Target = m_Surface->Target();
			m_Width = m_Surface->Width();
			m_Height = m_Surface->Height();
		}
		EnsureDepth(m_Width, m_Height);

		const uint32_t slot = m_CurrentFrame;
		const FrameUpdate update{ *this, m_Window, m_Width, m_Height, slot, GetWindowIndex(), m_Offscreen };
		for (FrameClient* client : m_Clients)
		{
			if (client)
				client->Update(update);
		}

		// The slot's previous record ended inside its own Present: the slot
		// is free, and the frame's data goes into it.
		const WindowFrame frame = MakeWindowFrame(slot);
		for (FrameClient* client : m_Clients)
		{
			if (client)
				client->Publish(frame);
		}

		RecordFrame(frame);

		{
			HEARTH_ZONE("Frame - Submit");
			m_FrameLastValues[slot] = m_Device.Submit(m_Device.GetQueue(QueueKind::Graphics), m_SubmitLists, {}, {});
		}
		for (TargetReadCallback& read : std::exchange(m_TargetReads, {}))
			ReadTarget(std::move(read));
		if (m_Surface)
			m_Surface->EndFrame();
		m_Target = {};
		++m_FramesPresented;
		m_CurrentFrame = (m_CurrentFrame + 1) % kFramesInFlight;
	}

	void WebGpuPresenter::RecordPassTask(void* userData)
	{
		RecordJob& job = *static_cast<RecordJob*>(userData);
		job.List->Begin();
		job.Graph->RecordPass(job.PassIndex, *job.Device, *job.List);
		job.List->End();
	}

	void WebGpuPresenter::RecordGraph(rg::RenderGraph& graph, uint32_t slot)
	{
		const uint32_t passCount = graph.GetCompiledPassCount();
		if (passCount == 0)
			return;

		// The slot's lists: one per pass of the frame, made on this thread
		// (the device's) before the fan-out.
		std::vector<CommandListHandle>& lists = m_SlotLists[slot];
		while (lists.size() < m_ListsUsed + passCount)
			lists.push_back(m_Device.CreateFrameCommandList(slot));

		m_RecordJobs.resize(passCount);
		for (uint32_t i = 0; i < passCount; i++)
		{
			WebGpuCommandList* list = static_cast<WebGpuCommandList*>(m_Device.GetCommandList(lists[m_ListsUsed + i]));
			m_RecordJobs[i] = { &graph, i, &m_Device, list };
		}

		if (m_ParallelRecord && passCount > 1 && loom::HasActivePool())
		{
			// The passes record on the workers, the loop thread helping; the
			// lists submit in the compiled order whichever finished first.
			loom::CounterHandle counter = loom::CreateCounter((int)passCount);
			for (uint32_t i = 0; i < passCount; i++)
			{
#if defined(HEARTH_GPU_DEBUG)
				const uint32_t nameId = m_InternName ? m_InternName(graph.GetCompiledPasses()[i].Name.c_str()) : 0;
				loom::Submit(loom::TaskDesc{ .fn = &WebGpuPresenter::RecordPassTask, .userData = &m_RecordJobs[i], .signals = counter, .nameId = nameId });
#else
				loom::Submit(loom::TaskDesc{ .fn = &WebGpuPresenter::RecordPassTask, .userData = &m_RecordJobs[i], .signals = counter });
#endif
			}
			loom::WaitFor(counter, loom::Help::WhileWaiting);
			loom::DestroyCounter(counter);
		}
		else
		{
			for (RecordJob& job : m_RecordJobs)
				RecordPassTask(&job);
		}

		for (uint32_t i = 0; i < passCount; i++)
			m_SubmitLists.push_back(lists[m_ListsUsed + i]);
		m_ListsUsed += passCount;
	}

	void WebGpuPresenter::RecordFrame(const WindowFrame& frame)
	{
		HEARTH_ZONE("Frame - Record");
		m_SubmitLists.clear();
		m_ListsUsed = 0;

		const uint32_t slot = frame.Slot;
		const std::function<void(rg::RenderGraph&)> recordGraph = [this, slot](rg::RenderGraph& graph) { RecordGraph(graph, slot); };
		const FrameRecord record{ frame, 0, m_Width, m_Height, m_Offscreen, recordGraph };

		// The clients' own graphs first (a viewport's content must exist
		// before the target's UI samples it), then the target's graph.
		for (FrameClient* client : m_Clients)
		{
			if (client)
				client->RecordTargets(record);
		}
		RecordSwapchainGraph(record);

		for (FrameClient* client : m_Clients)
		{
			if (client)
				client->FrameRecorded(slot);
		}
	}

	void WebGpuPresenter::RecordSwapchainGraph(const FrameRecord& record)
	{
		rg::RenderGraph graph(m_TransientPool);
		// The canvas gives a new texture each frame, its contents undefined;
		// the offscreen image keeps the state its last frame left it in.
		const rg::RGTexture image = graph.Import(m_Target, m_Offscreen ? m_OffscreenColourState : TextureState::Undefined);
		SwapchainGraph swapchain(*this, graph, image, 0);

		auto& clearPass = graph.AddPass("Clear Swapchain");
		clearPass.Write(image, TextureState::RenderTarget);
		clearPass.Write(swapchain.Depth(), TextureState::DepthWrite);
		clearPass.SetExecute([this](CommandList& list, const rg::PassResources&) {
			BeginSwapchainRendering(list, 0, true);
			list.EndRendering();
		});

		for (FrameClient* client : m_Clients)
		{
			if (client)
				client->RecordSwapchain(swapchain, record);
		}

		// No present transition: the browser shows the canvas texture once
		// the frame returns to it.
		graph.Compile();
		record.RecordGraph(graph);

		graph.RecordFinalStates();
		if (swapchain.HasDepth())
			m_DepthState = graph.GetFinalState(swapchain.Depth());
		if (m_Offscreen)
			m_OffscreenColourState = graph.GetFinalState(image);

		for (FrameClient* client : m_Clients)
		{
			if (client)
				client->SwapchainRecorded(graph, record);
		}
	}

	rg::RGTexture WebGpuPresenter::ImportSwapchainDepth(rg::RenderGraph& graph)
	{
		HEARTH_ASSERT(IsValid(m_Depth), "the window depth is missing at record (Present makes it)");
		return graph.Import(m_Depth, m_DepthState);
	}

	void WebGpuPresenter::BeginSwapchainRendering(CommandList& list, uint32_t, bool clear)
	{
		float clearColour[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
		for (FrameClient* client : m_Clients)
		{
			if (client && client->ClearColour(list.FrameSlot(), clearColour))
				break;
		}
		AttachmentDesc target;
		target.Colors[0] = m_Target;
		target.ColorCount = 1;
		target.LoadColor = clear;
		for (int c = 0; c < 4; ++c)
			target.ClearValues[0][c] = clearColour[c];
		target.Depth = m_Depth;
		target.LoadDepth = clear;
		target.DepthClearValue = 1.0f;
		list.BeginRendering({ &target, 1 });
	}

	void WebGpuPresenter::ReadTargetAsync(TargetReadCallback done)
	{
		HEARTH_ASSERT(IsLoopThread(), "a presenter's target is read on the loop thread");
		m_TargetReads.push_back(std::move(done));
	}

	void WebGpuPresenter::ReadTarget(TargetReadCallback done)
	{
		// The frame's submit is the queue's last: the read's copy follows it.
		const bool bgra = TargetFormat() == Format::B8G8R8A8_UNORM || TargetFormat() == Format::B8G8R8A8_SRGB;
		const TextureState state = m_Offscreen ? m_OffscreenColourState : TextureState::RenderTarget;
		m_Device.ReadTextureAsync(m_Target, state,
			[done = std::move(done), bgra](bool ok, std::vector<uint8_t> texels, uint32_t width, uint32_t height) {
				if (!ok)
				{
					done(false, {}, width, height);
					return;
				}
				std::vector<uint8_t> rgba(texels.size());
				for (size_t i = 0; i + 3 < texels.size(); i += 4)
				{
					rgba[i + 0] = texels[i + (bgra ? 2 : 0)];
					rgba[i + 1] = texels[i + 1];
					rgba[i + 2] = texels[i + (bgra ? 0 : 2)];
					rgba[i + 3] = 255; // a window presents opaque pixels
				}
				done(true, std::move(rgba), width, height);
			});
	}

} // namespace hearth::rhi::webgpu
