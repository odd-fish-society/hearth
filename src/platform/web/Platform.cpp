// The Platform on the browser (Emscripten's html5 API). The window system is
// the page: one canvas, whose events the Window's callbacks queue as they
// arrive, while Pump watches what has no event (the canvas's layout size,
// the device pixel ratio).

#include "hearth/platform/Platform.h"
#include "hearth/platform/Window.h"

#include "WebWindow.h"

#include "hearth/Assert.h"
#include "hearth/Log.h"

#include <emscripten/emscripten.h>
#include <emscripten/html5.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>

namespace hearth::platform {

	HEARTH_LOG_CATEGORY(LogPlatform)

	namespace {

		// The browser has one page per program, so one Platform; GLFW keeps
		// the native build's equivalent of this flag in its own state.
		bool s_PlatformExists = false;

		// The standard mapping's buttons (W3C Gamepad) in Hearth's order.
		constexpr int kStandardButtonOf[15] = {
			0,  // A
			1,  // B
			2,  // X
			3,  // Y
			4,  // LeftBumper
			5,  // RightBumper
			8,  // Back
			9,  // Start
			16, // Guide
			10, // LeftThumb
			11, // RightThumb
			12, // DpadUp
			15, // DpadRight
			13, // DpadDown
			14, // DpadLeft
		};

	} // namespace

	std::optional<Backend> ParseBackend(std::string_view name)
	{
		std::string lower(name);
		std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return (char)std::tolower(c); });
		if (lower == "x11") return Backend::X11;
		if (lower == "wayland") return Backend::Wayland;
		if (lower == "win32") return Backend::Win32;
		if (lower == "cocoa") return Backend::Cocoa;
		if (lower == "null") return Backend::Null;
		if (lower == "web") return Backend::Web;
		if (lower == "native" || lower == "any") return Backend::Any;
		return std::nullopt;
	}

	const char* BackendName(Backend backend)
	{
		switch (backend)
		{
		case Backend::Any: return "Any";
		case Backend::X11: return "X11";
		case Backend::Wayland: return "Wayland";
		case Backend::Win32: return "Win32";
		case Backend::Cocoa: return "Cocoa";
		case Backend::Null: return "Null";
		case Backend::Web: return "Web";
		}
		return "?";
	}

	std::unique_ptr<Platform> Platform::Create(const PlatformDesc& desc)
	{
		if (s_PlatformExists)
		{
			HEARTH_LOG_ERROR(LogPlatform, "a Platform already exists: there is one window system per process");
			return nullptr;
		}
		if (desc.Requested != Backend::Any && desc.Requested != Backend::Web)
			HEARTH_LOG_WARN(LogPlatform, "the {} window system is not in a web build - using the browser", BackendName(desc.Requested));
		s_PlatformExists = true;
		auto platform = std::unique_ptr<Platform>(new Platform(Backend::Web));
		platform->m_WebStartMs = emscripten_get_now();
		return platform;
	}

	Platform::Platform(Backend backend) : m_Backend(backend) {}

	Platform::~Platform()
	{
		HEARTH_ASSERT(m_WindowCount == 0, "the Platform outlived by a Window: destroy every Window first");
		s_PlatformExists = false;
	}

	Caps Platform::GetCaps() const
	{
		// One canvas, placed and sized by the page.
		Caps caps;
		caps.CanCreateOSWindows = false;
		return caps;
	}

	void Platform::Pump()
	{
		Window* window = m_WebWindow;
		if (!window)
			return;
		auto* state = static_cast<web::WindowState*>(window->m_Handle);
		double cssWidth = 0.0, cssHeight = 0.0;
		emscripten_get_element_css_size(Window::kCanvasSelector, &cssWidth, &cssHeight);
		const double scale = emscripten_get_device_pixel_ratio();
		const bool resized = cssWidth != state->CssWidth || cssHeight != state->CssHeight;
		const bool rescaled = scale != state->Scale;
		if (!resized && !rescaled)
			return;
		state->CssWidth = cssWidth;
		state->CssHeight = cssHeight;
		state->Scale = scale;
		// The drawing buffer follows the layout size at the device's pixel
		// density, as a window's framebuffer follows its size.
		emscripten_set_canvas_element_size(Window::kCanvasSelector, (int)std::lround(cssWidth * scale), (int)std::lround(cssHeight * scale));
		if (rescaled)
		{
			Event e;
			e.Type = EventType::WindowContentScale;
			e.Source = window;
			e.ScaleX = e.ScaleY = (float)scale;
			m_Events.push_back(std::move(e));
		}
		if (resized)
		{
			Event e;
			e.Type = EventType::WindowResize;
			e.Source = window;
			e.Width = (int)std::lround(cssWidth);
			e.Height = (int)std::lround(cssHeight);
			m_Events.push_back(std::move(e));
		}
	}

	std::vector<Event> Platform::TakeEvents()
	{
		std::vector<Event> events;
		events.swap(m_Events);
		return events;
	}

	double Platform::Time() const
	{
		return (emscripten_get_now() - m_WebStartMs) / 1000.0;
	}

	bool Platform::GetGamepad(int index, GamepadState& out) const
	{
		if (index < 0 || emscripten_sample_gamepad_data() != EMSCRIPTEN_RESULT_SUCCESS)
			return false;
		EmscriptenGamepadEvent pad;
		if (emscripten_get_gamepad_status(index, &pad) != EMSCRIPTEN_RESULT_SUCCESS || !pad.connected)
			return false;
		if (std::strcmp(pad.mapping, "standard") != 0 || pad.numButtons < 17 || pad.numAxes < 4)
			return false;
		for (int i = 0; i < 15; ++i)
			out.Buttons[i] = pad.digitalButton[kStandardButtonOf[i]];
		for (int i = 0; i < 4; ++i)
			out.Axes[i] = (float)pad.axis[i];
		// The standard mapping's triggers are buttons 6 and 7 (0..1); Hearth's
		// trigger axes rest at -1.
		out.Axes[4] = (float)(pad.analogButton[6] * 2.0 - 1.0);
		out.Axes[5] = (float)(pad.analogButton[7] * 2.0 - 1.0);
		return true;
	}

	std::string Platform::GetClipboard() const
	{
		// The browser's clipboard is asynchronous and asks the user; a frame
		// cannot wait for it.
		if (!m_WebClipboardLogged)
		{
			HEARTH_LOG_WARN(LogPlatform, "the clipboard is not available in a web build (reads are empty, writes are dropped)");
			m_WebClipboardLogged = true;
		}
		return {};
	}

	void Platform::SetClipboard(const std::string&)
	{
		GetClipboard();
	}

} // namespace hearth::platform
