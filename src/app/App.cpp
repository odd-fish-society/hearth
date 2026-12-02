#include "hearth/App.h"

#include "hearth/Assert.h"
#include "hearth/Log.h"
#include "hearth/Version.h"
#include "hearth/platform/Window.h"
#include "hearth/rhi/DeviceRequest.h"
#if defined(HEARTH_PLATFORM_WEB)
#include "hearth/rhi/webgpu/WebGpuDevice.h"
#include "hearth/rhi/webgpu/WebGpuPresenter.h"
#else
#include "hearth/rhi/vulkan/VulkanRhiDevice.h"
#include "hearth/rhi/vulkan/WindowPresenter.h"
#endif

#include "loom/loom.h"

#include <blake3.h>

#if defined(HEARTH_PLATFORM_WEB)
#include <emscripten/emscripten.h>
#else
#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#include <stb_image_write.h>
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
#endif

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <optional>
#include <string_view>

namespace hearth {

	HEARTH_LOG_CATEGORY(LogApp)

	namespace {

		bool ParseUint(std::string_view text, uint64_t& out)
		{
			const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), out);
			return error == std::errc() && end == text.data() + text.size();
		}

		bool ParseSize(std::string_view text, uint32_t& width, uint32_t& height)
		{
			const size_t x = text.find('x');
			uint64_t w = 0, h = 0;
			if (x == std::string_view::npos || !ParseUint(text.substr(0, x), w) || !ParseUint(text.substr(x + 1), h)
				|| w == 0 || h == 0 || w > 16384 || h > 16384)
				return false;
			width = (uint32_t)w;
			height = (uint32_t)h;
			return true;
		}

#if !defined(HEARTH_PLATFORM_WEB)
		std::string JsonString(std::string_view text)
		{
			std::string out = "\"";
			for (const char c : text)
			{
				switch (c)
				{
				case '"': out += "\\\""; break;
				case '\\': out += "\\\\"; break;
				case '\n': out += "\\n"; break;
				case '\t': out += "\\t"; break;
				default:
					if ((unsigned char)c < 0x20)
					{
						char escape[8];
						std::snprintf(escape, sizeof(escape), "\\u%04x", (unsigned)(unsigned char)c);
						out += escape;
					}
					else
						out += c;
				}
			}
			return out + "\"";
		}
#endif

		std::string Blake3Hex(const std::vector<uint8_t>& bytes)
		{
			blake3_hasher hasher;
			blake3_hasher_init(&hasher);
			blake3_hasher_update(&hasher, bytes.data(), bytes.size());
			uint8_t hash[BLAKE3_OUT_LEN];
			blake3_hasher_finalize(&hasher, hash, BLAKE3_OUT_LEN);
			std::string hex;
			for (const uint8_t byte : hash)
			{
				char pair[3];
				std::snprintf(pair, sizeof(pair), "%02x", byte);
				hex += pair;
			}
			return hex;
		}

	} // namespace

#if defined(HEARTH_PLATFORM_WEB)
	// The capture for the page: the pixels go through a canvas into a PNG
	// data URL. A pointer reaches JS as a BigInt in wasm64; the slice copies
	// the pixels out of the shared heap (an ImageData cannot view it).
	EM_JS(void, hearth_report_capture, (int ok, const uint8_t* pixels, int width, int height, double frames, const char* blake3), {
		if (!ok) {
			globalThis.hearthCapture = { ok: false };
			return;
		}
		var start = Number(pixels);
		var bytes = new Uint8ClampedArray(HEAPU8.slice(start, start + width * height * 4));
		var canvas = document.createElement('canvas');
		canvas.width = width;
		canvas.height = height;
		canvas.getContext('2d').putImageData(new ImageData(bytes, width, height), 0, 0);
		globalThis.hearthCapture = { ok: true, width: width, height: height, frames: frames, blake3: UTF8ToString(Number(blake3)),
			png: canvas.toDataURL('image/png') };
	});

	EM_JS(void, hearth_report_exit, (int code), {
		globalThis.hearthExit = code;
	});
#endif

	const char* DisplayModeName(DisplayMode mode)
	{
		switch (mode)
		{
		case DisplayMode::Windowed: return "windowed";
		case DisplayMode::Hidden: return "hidden";
		case DisplayMode::Offscreen: return "offscreen";
		}
		return "?";
	}

	AppDesc App::ParseArgs(int argc, char** argv, AppDesc defaults)
	{
		AppDesc desc = std::move(defaults);
		std::vector<std::string> args(argv + (argc > 0 ? 1 : 0), argv + std::max(argc, 0));
		for (size_t i = 0; i < args.size(); i++)
		{
			std::string flag = args[i];
			std::string value;
			bool hasValue = false;
			if (const size_t eq = flag.find('='); flag.rfind("--", 0) == 0 && eq != std::string::npos)
			{
				value = flag.substr(eq + 1);
				flag.resize(eq);
				hasValue = true;
			}
			const auto takeValue = [&]() -> bool {
				if (hasValue)
					return true;
				if (i + 1 >= args.size())
					return false;
				value = args[++i];
				return true;
			};
			const auto fail = [&](const char* what) {
				if (desc.ArgError.empty())
					desc.ArgError = flag + ": " + what;
			};

			if (flag == "--display-mode")
			{
				if (!takeValue())
					fail("needs windowed, hidden or offscreen");
				else if (value == "windowed")
					desc.Display = DisplayMode::Windowed;
				else if (value == "hidden")
					desc.Display = DisplayMode::Hidden;
				else if (value == "offscreen")
					desc.Display = DisplayMode::Offscreen;
				else
					fail("needs windowed, hidden or offscreen");
			}
			else if (flag == "--render-target")
			{
				if (!takeValue() || !ParseSize(value, desc.RenderTargetWidth, desc.RenderTargetHeight))
					fail("needs WxH");
			}
			else if (flag == "--capture-ui")
			{
				if (!takeValue() || value.empty())
					fail("needs a path");
				else
					desc.CaptureUiPath = value;
			}
			else if (flag == "--fixed-dt")
			{
				char* end = nullptr;
				const double seconds = takeValue() ? std::strtod(value.c_str(), &end) : 0.0;
				if (!end || *end != '\0' || !(seconds > 0.0))
					fail("needs a positive number of seconds");
				else
					desc.FixedDelta = seconds;
			}
			else if (flag == "--frames" || flag == "--min-frames")
			{
				uint64_t count = 0;
				if (!takeValue() || !ParseUint(value, count))
					fail("needs a count");
				else
					(flag == "--frames" ? desc.FrameLimit : desc.MinFrames) = count;
			}
			else if (flag == "--platform")
			{
				const std::optional<platform::Backend> backend = takeValue() ? platform::ParseBackend(value) : std::nullopt;
				if (!backend)
					fail("needs a platform backend");
				else
					desc.PlatformBackend = *backend;
			}
			else
			{
				desc.Args.push_back(args[i]);
			}
		}
		return desc;
	}

	App::App(AppDesc desc)
		: m_Desc(std::move(desc))
	{
		const bool offscreen = IsOffscreen();
		platform::PlatformDesc platformDesc;
		platformDesc.Requested = offscreen ? platform::Backend::Null : m_Desc.PlatformBackend;
#if defined(HEARTH_PLATFORM_WEB)
		platformDesc.Requested = platform::Backend::Web;
#endif
		m_Platform = platform::Platform::Create(platformDesc);
		if (!offscreen)
		{
			platform::WindowDesc windowDesc;
			windowDesc.Title = m_Desc.Title;
			windowDesc.Width = m_Desc.Width;
			windowDesc.Height = m_Desc.Height;
			windowDesc.MinWidth = m_Desc.MinWidth;
			windowDesc.MinHeight = m_Desc.MinHeight;
			windowDesc.Center = m_Desc.Center;
			windowDesc.Visible = m_Desc.Display == DisplayMode::Windowed;
			m_Window = std::make_unique<platform::Window>(*m_Platform, windowDesc);
		}

		// A program that already runs a pool keeps it (loom has one at a
		// time); otherwise the App owns one.
		if (!loom::HasActivePool())
		{
			loom::PoolConfig poolConfig;
			poolConfig.workerCount = m_Desc.Workers;
#if defined(HEARTH_PLATFORM_WEB)
			if (poolConfig.workerCount < 0)
				poolConfig.workerCount = kWebWorkers;
#endif
			m_Pool = std::make_unique<loom::Pool>(poolConfig);
		}

		m_Capturing = !m_Desc.CaptureUiPath.empty();
		m_Loop.SetFixedDelta(m_Desc.FixedDelta);
		RegisterLoopClients();

		rhi::DeviceRequest request;
		request.Window = m_Window.get();
#if defined(HEARTH_PLATFORM_WEB)
		if (m_Window)
			request.Canvas = m_Window->CanvasSelector();
#endif
		// Natively the device (and with it the presenter) is here when this
		// returns; on the web it arrives from the browser's event loop.
		rhi::RequestDevice(request, [this](std::unique_ptr<rhi::Device> device) { OnDevice(std::move(device)); });
	}

	void App::OnDevice(std::unique_ptr<rhi::Device> device)
	{
		if (!device)
		{
			HEARTH_LOG_ERROR(LogApp, "{}: no GPU device", m_Desc.Title);
#if defined(HEARTH_PLATFORM_WEB)
			// Main's program never starts: the run ends here.
			if (m_Start)
			{
				hearth_report_exit(kExitNoDevice);
				delete this;
				emscripten_force_exit(kExitNoDevice);
			}
#endif
			return;
		}
		m_Device = std::move(device);
		const uint32_t offscreenWidth = m_Desc.RenderTargetWidth ? m_Desc.RenderTargetWidth : m_Desc.Width;
		const uint32_t offscreenHeight = m_Desc.RenderTargetHeight ? m_Desc.RenderTargetHeight : m_Desc.Height;
#if defined(HEARTH_PLATFORM_WEB)
		rhi::webgpu::WebGpuPresenterDesc presenterDesc;
		presenterDesc.Offscreen = IsOffscreen();
		presenterDesc.OffscreenWidth = offscreenWidth;
		presenterDesc.OffscreenHeight = offscreenHeight;
		presenterDesc.Window = m_Window.get();
		presenterDesc.Owner = this;
		m_Presenter = std::make_unique<rhi::webgpu::WebGpuPresenter>(static_cast<rhi::webgpu::WebGpuDevice&>(*m_Device), presenterDesc);
#else
		auto& vulkan = static_cast<rhi::VulkanRhiDevice&>(*m_Device);
		rhi::WindowPresenterDesc presenterDesc;
		presenterDesc.Window = m_Window.get();
		presenterDesc.IsMainWindow = true;
		presenterDesc.OffscreenWidth = offscreenWidth;
		presenterDesc.OffscreenHeight = offscreenHeight;
		presenterDesc.OffscreenImage = IsOffscreen();
		presenterDesc.Owner = this;
		auto presenter = std::make_unique<rhi::WindowPresenter>(vulkan, presenterDesc);
		presenter->SetVsync(m_Desc.Vsync);
		m_Presenter = std::move(presenter);
#endif
		ApplyClients();

#if defined(HEARTH_PLATFORM_WEB)
		if (m_Start)
		{
			if (!CheckRunnable())
			{
				hearth_report_exit(m_ExitCode);
				const int code = m_ExitCode;
				delete this;
				emscripten_force_exit(code);
				return;
			}
			m_Program = m_Start(*this);
			HEARTH_LOG_INFO(LogApp, "{}: {} {}x{}", m_Desc.Title, DisplayModeName(m_Desc.Display), FrameSize().first, FrameSize().second);
			emscripten_set_main_loop_arg(&App::BrowserFrame, this, 0, false);
		}
#endif
	}

	App::~App()
	{
		// The last frames finish, then everything that holds device objects
		// goes before the device.
		if (m_Presenter)
			m_Presenter->Stop();
		m_Presenter.reset();
		if (m_Device)
		{
			m_Device->WaitIdle();
#if !defined(HEARTH_PLATFORM_WEB)
			static_cast<rhi::VulkanRhiDevice&>(*m_Device).ShutdownDevice();
#endif
		}
		m_Device.reset();
		m_Pool.reset();
		m_Window.reset();
		m_Platform.reset();
	}

	int App::Main(AppDesc desc, StartFn start)
	{
#if defined(HEARTH_PLATFORM_WEB)
		// The App lives as long as its frames: the last one deletes it.
		App* app = new App(std::move(desc));
		app->m_Start = std::move(start);
		return 0;
#else
		App app(std::move(desc));
		if (!app.HasDevice())
			return kExitNoDevice;
		if (!app.CheckRunnable())
			return app.GetExitCode();
		std::unique_ptr<Program> program = start(app);
		const int code = app.Run();
		program.reset();
		return code;
#endif
	}

#if defined(HEARTH_PLATFORM_WEB)
	void App::BrowserFrame(void* userData)
	{
		App* app = static_cast<App*>(userData);
		if (app->m_Loop.RunFrame())
			return;
		emscripten_cancel_main_loop();
		const int code = app->m_ExitCode;
		HEARTH_LOG_INFO(LogApp, "{}: the run ended ({})", app->m_Desc.Title, code);
		app->m_Program.reset();
		delete app;
		hearth_report_exit(code);
		emscripten_force_exit(code);
	}
#endif

	std::unique_ptr<rhi::Presenter> App::CreateWindowPresenter(platform::Window& window, void* owner)
	{
#if defined(HEARTH_PLATFORM_WEB)
		(void)window;
		(void)owner;
		return nullptr;
#else
		rhi::WindowPresenterDesc desc;
		desc.Window = &window;
		desc.Owner = owner;
		auto presenter = std::make_unique<rhi::WindowPresenter>(static_cast<rhi::VulkanRhiDevice&>(*m_Device), desc);
		presenter->SetVsync(m_Desc.Vsync);
		return presenter;
#endif
	}

	void App::WaitForAllRecordIdle()
	{
#if defined(HEARTH_PLATFORM_WEB)
		// The canvas's frame is whole when Present returns: nothing records
		// between frames.
		if (m_Presenter)
			m_Presenter->WaitForRecordIdle();
#else
		if (m_Device)
			rhi::WindowPresenter::WaitForAllRecordIdle(*static_cast<rhi::VulkanRhiDevice&>(*m_Device).GetVulkan());
#endif
	}

	std::pair<uint32_t, uint32_t> App::FrameSize() const
	{
		if (!m_Window)
			return { m_Desc.RenderTargetWidth ? m_Desc.RenderTargetWidth : m_Desc.Width,
				m_Desc.RenderTargetHeight ? m_Desc.RenderTargetHeight : m_Desc.Height };
		const auto [width, height] = m_Window->FramebufferSize();
		return { (uint32_t)std::max(width, 0), (uint32_t)std::max(height, 0) };
	}

	App::HandlerId App::AddEventHandler(EventFn handler)
	{
		const HandlerId id = m_NextHandlerId++;
		m_EventHandlers.emplace_back(id, std::move(handler));
		return id;
	}

	void App::RemoveEventHandler(HandlerId id)
	{
		HEARTH_ASSERT(!m_Loop.InFrame(), "an event handler is removed between frames");
		std::erase_if(m_EventHandlers, [id](const auto& entry) { return entry.first == id; });
	}

	void App::PostEvent(platform::Event event)
	{
		m_Events.push_back(std::move(event));
	}

	void App::AddFrameClient(rhi::FrameClient& client)
	{
		HEARTH_ASSERT(!m_Loop.InFrame(), "a frame client is added between frames");
		m_FrameClients.push_back(&client);
		ApplyClients();
	}

	void App::RemoveFrameClient(rhi::FrameClient& client)
	{
		HEARTH_ASSERT(!m_Loop.InFrame(), "a frame client is removed between frames");
		// No record may still be calling it.
		if (m_Presenter)
			m_Presenter->WaitForSubmitIdle();
		std::erase(m_FrameClients, &client);
		ApplyClients();
	}

	void App::ApplyClients()
	{
		if (m_Presenter)
			m_Presenter->SetClients(m_FrameClients);
	}

	void App::Close()
	{
		m_Loop.Stop();
	}

	void App::Close(int exitCode)
	{
		m_ExitCode = exitCode;
		m_Loop.Stop();
	}

	void App::RegisterLoopClients()
	{
		m_Loop.Add(Phase::Pump, 100, "platform.pump", [this](const Frame&) {
			m_Platform->Pump();
			std::vector<platform::Event> events = m_Platform->TakeEvents();
			m_Events.insert(m_Events.end(), std::make_move_iterator(events.begin()), std::make_move_iterator(events.end()));
		}, { .RunsPaused = true });
		m_Loop.Add(Phase::Events, 100, "events.dispatch", [this](const Frame&) { DispatchEvents(); }, { .RunsPaused = true });
		// Before the present: the capture reads the frame this present makes.
		m_Loop.Add(Phase::Present, 50, "app.capture", [this](const Frame& frame) { Capture(frame); });
		m_Loop.Add(Phase::Present, 100, "window.present", [this](const Frame&) { m_Presenter->Present(); }, { .RunsPaused = true });
		// The device's arrived readbacks reach their callbacks (a capture's).
		m_Loop.Add(Phase::EndFrame, 100, "rhi.poll", [this](const Frame&) { m_Device->Poll(); }, { .RunsPaused = true });
		m_Loop.Add(Phase::EndFrame, 200, "app.stop", [this](const Frame& frame) {
			if (m_Desc.FrameLimit == 0 || frame.Index < m_Desc.FrameLimit || m_Loop.IsStopping())
				return;
			if (m_Capturing)
			{
				HEARTH_LOG_ERROR(LogApp, "render-target: the frame limit ({}) came before the capture", m_Desc.FrameLimit);
				Close(kExitNotSettled);
				return;
			}
			Close();
		}, { .RunsPaused = true });
	}

	void App::DispatchEvents()
	{
		// An event a handler posts waits for the next frame: the list is
		// swapped out first.
		std::vector<platform::Event> events;
		events.swap(m_Events);
		for (const platform::Event& event : events)
		{
			bool handled = false;
			for (const auto& [id, handler] : m_EventHandlers)
			{
				if (handler(event))
				{
					handled = true;
					break;
				}
			}
			if (!handled && event.Type == platform::EventType::WindowClose && event.Source == m_Window.get())
				Close();
		}
	}

	void App::Capture(const Frame& frame)
	{
		if (!m_Capturing || m_CaptureReading || m_Loop.IsStopping())
			return;
		if (frame.Index < std::max<uint64_t>(m_Desc.MinFrames, 2) || (m_CaptureReady && !m_CaptureReady()))
			return;
		// The read is of this frame's target, as its present leaves it.
		m_CaptureReading = true;
		const uint64_t frames = frame.Index;
		m_Presenter->ReadTargetAsync([this, frames](bool ok, std::vector<uint8_t> rgba, uint32_t width, uint32_t height) {
			if (!ok)
			{
				HEARTH_LOG_ERROR(LogApp, "render-target: the offscreen image could not be read back");
#if defined(HEARTH_PLATFORM_WEB)
				hearth_report_capture(0, nullptr, 0, 0, 0.0, "");
#endif
				Close(kExitNotSettled);
				return;
			}
			m_Capturing = false;
			WriteCapture(std::move(rgba), width, height, frames);
		});
	}

	void App::WriteCapture(std::vector<uint8_t> rgba, uint32_t width, uint32_t height, uint64_t frames)
	{
		const std::string hex = Blake3Hex(rgba);
		const std::string& path = m_Desc.CaptureUiPath;
#if defined(HEARTH_PLATFORM_WEB)
		hearth_report_capture(1, rgba.data(), (int)width, (int)height, (double)frames, hex.c_str());
		HEARTH_LOG_INFO(LogApp, "render-target: captured '{}' for the page ({} frames, {})", path, frames, hex);
#else
		if (!stbi_write_png(path.c_str(), (int)width, (int)height, 4, rgba.data(), (int)width * 4))
		{
			HEARTH_LOG_ERROR(LogApp, "render-target: '{}' could not be written", path);
			Close(kExitBadArguments);
			return;
		}
		std::ofstream sidecar(path + ".json");
		sidecar << "{\n"
				<< "  \"app\": " << JsonString(m_Desc.AppName.empty() ? m_Desc.Title : m_Desc.AppName) << ",\n"
				<< "  \"image\": " << JsonString(path) << ",\n"
				<< "  \"blake3\": \"" << hex << "\",\n"
				<< "  \"width\": " << width << ",\n"
				<< "  \"height\": " << height << ",\n"
				<< "  \"frames\": " << frames << ",\n"
				<< "  \"displayMode\": \"" << DisplayModeName(m_Desc.Display) << "\",\n"
				<< "  \"hearth\": \"" << HEARTH_VERSION_STRING << "\"\n"
				<< "}\n";
		HEARTH_LOG_INFO(LogApp, "render-target: wrote '{}' ({} frames)", path, frames);
#endif
		Close(kExitCaptured);
	}

	bool App::CheckRunnable()
	{
		if (!m_Desc.ArgError.empty())
		{
			HEARTH_LOG_ERROR(LogApp, "{}", m_Desc.ArgError);
			m_ExitCode = kExitBadArguments;
			return false;
		}
		if (m_Capturing && !IsOffscreen())
		{
			HEARTH_LOG_ERROR(LogApp, "--capture-ui needs --display-mode offscreen");
			m_ExitCode = kExitBadArguments;
			return false;
		}
		return true;
	}

	int App::Run()
	{
		if (!CheckRunnable())
			return m_ExitCode;
		HEARTH_LOG_INFO(LogApp, "{}: {} {}x{}", m_Desc.Title, DisplayModeName(m_Desc.Display), FrameSize().first, FrameSize().second);
		m_Loop.Run();
		return m_ExitCode;
	}

} // namespace hearth
