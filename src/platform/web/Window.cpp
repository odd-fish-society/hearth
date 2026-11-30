// The Window on the browser: the page's canvas. Its html5 callbacks turn
// into Events on the Platform's queue as the browser delivers them (between
// frames, on the thread that made the window), and keep the state the
// browser cannot be asked for later (held keys and buttons, the cursor).

#include "hearth/platform/Window.h"

#include "WebWindow.h"

#include "hearth/Assert.h"
#include "hearth/Log.h"
#include "hearth/platform/Keys.h"

#include <emscripten/emscripten.h>
#include <emscripten/html5.h>

#include <algorithm>
#include <cmath>

// The CSS cursor names, in CursorShape's order; the last, "none", hides it.
EM_JS(void, hearth_web_set_cursor, (int index), {
	var canvas = document.querySelector("#canvas");
	if (canvas)
		canvas.style.cursor = ["default", "text", "crosshair", "pointer", "ew-resize", "ns-resize", "none"][index];
});

EM_JS(int, hearth_web_has_focus, (), {
	return document.hasFocus() ? 1 : 0;
});

// A canvas is not focusable without a tab index; with one, a click gives it
// the keyboard.
EM_JS(void, hearth_web_make_focusable, (), {
	var canvas = document.querySelector("#canvas");
	if (canvas && !canvas.hasAttribute("tabindex"))
		canvas.setAttribute("tabindex", "0");
});

EM_JS(void, hearth_web_focus, (), {
	var canvas = document.querySelector("#canvas");
	if (canvas)
		canvas.focus();
});

namespace hearth::platform {

	HEARTH_LOG_CATEGORY(LogPlatform)

	namespace {

		constexpr const char* kCanvas = Window::kCanvasSelector;

		int ModsOf(bool shift, bool ctrl, bool alt, bool meta)
		{
			return (shift ? mod::Shift : 0) | (ctrl ? mod::Control : 0) | (alt ? mod::Alt : 0) | (meta ? mod::Super : 0);
		}

		// The DOM's buttons (left, middle, right, back, forward) in Hearth's
		// order (left, right, middle, ...).
		int ButtonOf(unsigned short domButton)
		{
			switch (domButton)
			{
			case 0: return mouse::Left;
			case 1: return mouse::Middle;
			case 2: return mouse::Right;
			default: return domButton < web::kButtonCount ? (int)domButton : -1;
			}
		}

		// The one code point a key event types, or 0 (a named key such as
		// "Enter", or more than one code point).
		uint32_t TypedCodepoint(const char* utf8)
		{
			const auto* s = reinterpret_cast<const unsigned char*>(utf8);
			if (!s[0])
				return 0;
			uint32_t cp = 0;
			int length = 0;
			if (s[0] < 0x80) { cp = s[0]; length = 1; }
			else if ((s[0] & 0xE0) == 0xC0) { cp = s[0] & 0x1F; length = 2; }
			else if ((s[0] & 0xF0) == 0xE0) { cp = s[0] & 0x0F; length = 3; }
			else if ((s[0] & 0xF8) == 0xF0) { cp = s[0] & 0x07; length = 4; }
			else return 0;
			for (int i = 1; i < length; ++i)
			{
				if ((s[i] & 0xC0) != 0x80)
					return 0;
				cp = (cp << 6) | (s[i] & 0x3F);
			}
			if (s[length] != 0 || cp < 0x20 || cp == 0x7F)
				return 0;
			return cp;
		}

		void ApplyCursorStyle(CursorMode mode, std::optional<CursorShape> shape)
		{
			hearth_web_set_cursor(mode != CursorMode::Normal ? 6 : shape ? (int)*shape : 0);
		}

	} // namespace

	// The callbacks reach the Platform through the window (userData): the
	// queue needs no global.
	struct WindowCallbacks
	{
		static web::WindowState& StateOf(Window& window) { return *static_cast<web::WindowState*>(window.m_Handle); }

		static void Push(Window& window, Event event)
		{
			event.Source = &window;
			window.GetPlatform().m_Events.push_back(std::move(event));
		}

		static bool OnKey(int type, const EmscriptenKeyboardEvent* e, void* user)
		{
			Window& window = *static_cast<Window*>(user);
			web::WindowState& state = StateOf(window);
			const bool down = type == EMSCRIPTEN_EVENT_KEYDOWN;
			const int code = web::KeyFromCode(e->code);
			const int mods = ModsOf(e->shiftKey, e->ctrlKey, e->altKey, e->metaKey);
			if (code != key::Unknown)
			{
				if (!down && !state.Keys[code])
					return false; // pressed before the window existed, or released already (the blur)
				state.Keys[code] = down;
				Event event;
				event.Type = EventType::Key;
				event.KeyCode = code;
				event.Scancode = code;
				event.KeyAction = !down ? Action::Release : e->repeat ? Action::Repeat : Action::Press;
				event.Mods = mods;
				Push(window, std::move(event));
			}
			if (down && !e->ctrlKey && !e->metaKey)
			{
				if (const uint32_t cp = TypedCodepoint(e->key))
				{
					Event event;
					event.Type = EventType::Char;
					event.Codepoint = cp;
					Push(window, std::move(event));
				}
			}
			// The browser keeps its own shortcuts (reload, developer tools,
			// full screen, copy and paste): a held Ctrl or Meta, F5, F11 and
			// F12 go on to it. Everything else is the program's (Tab, the
			// arrows and Space would otherwise move the page).
			if (e->ctrlKey || e->metaKey || code == key::F5 || code == key::F11 || code == key::F12)
				return false;
			return code != key::Unknown;
		}

		static bool OnMouseButton(int type, const EmscriptenMouseEvent* e, void* user)
		{
			Window& window = *static_cast<Window*>(user);
			web::WindowState& state = StateOf(window);
			const int button = ButtonOf(e->button);
			if (button < 0)
				return false;
			const bool down = type == EMSCRIPTEN_EVENT_MOUSEDOWN;
			// A release is listened for on the whole page, so one outside
			// the canvas still ends a press that began on it.
			if (!down && !state.Buttons[button])
				return false;
			state.Buttons[button] = down;
			Event event;
			event.Type = EventType::MouseButton;
			event.Button = button;
			event.KeyAction = down ? Action::Press : Action::Release;
			event.Mods = ModsOf(e->shiftKey, e->ctrlKey, e->altKey, e->metaKey);
			Push(window, std::move(event));
			return down;
		}

		static bool OnMouseMove(int, const EmscriptenMouseEvent* e, void* user)
		{
			Window& window = *static_cast<Window*>(user);
			web::WindowState& state = StateOf(window);
			// Locked, the pointer has no position: its motion moves a
			// virtual cursor without bounds (the Disabled mode's meaning).
			if (state.PointerLocked)
			{
				state.CursorX += e->movementX;
				state.CursorY += e->movementY;
			}
			else
			{
				state.CursorX = e->targetX;
				state.CursorY = e->targetY;
			}
			Event event;
			event.Type = EventType::CursorMove;
			event.CursorX = state.CursorX;
			event.CursorY = state.CursorY;
			Push(window, std::move(event));
			return false;
		}

		static bool OnEnterLeave(int type, const EmscriptenMouseEvent*, void* user)
		{
			Event event;
			event.Type = EventType::CursorEnter;
			event.Entered = type == EMSCRIPTEN_EVENT_MOUSEENTER;
			Push(*static_cast<Window*>(user), std::move(event));
			return false;
		}

		static bool OnWheel(int, const EmscriptenWheelEvent* e, void* user)
		{
			// Notches, up positive: a line is a third of a notch, a page
			// one, and pixels are counted in hundreds (one notch of a
			// common mouse wheel).
			const double unit = e->deltaMode == DOM_DELTA_PIXEL ? 100.0 : e->deltaMode == DOM_DELTA_LINE ? 3.0 : 1.0;
			Event event;
			event.Type = EventType::Scroll;
			event.ScrollX = -e->deltaX / unit;
			event.ScrollY = -e->deltaY / unit;
			Push(*static_cast<Window*>(user), std::move(event));
			return true;
		}

		static bool OnFocus(int type, const EmscriptenFocusEvent*, void* user)
		{
			Window& window = *static_cast<Window*>(user);
			web::WindowState& state = StateOf(window);
			const bool focused = type == EMSCRIPTEN_EVENT_FOCUS;
			if (focused == state.Focused)
				return false;
			state.Focused = focused;
			Event event;
			event.Type = EventType::WindowFocus;
			event.Focused = focused;
			Push(window, std::move(event));
			// The page loses its key and button releases with the focus:
			// what was held is released now, so nothing sticks down.
			if (!focused)
			{
				for (int code = 0; code < web::kKeyCount; ++code)
				{
					if (!state.Keys[code])
						continue;
					state.Keys[code] = false;
					Event release;
					release.Type = EventType::Key;
					release.KeyCode = code;
					release.Scancode = code;
					release.KeyAction = Action::Release;
					Push(window, std::move(release));
				}
				for (int button = 0; button < web::kButtonCount; ++button)
				{
					if (!state.Buttons[button])
						continue;
					state.Buttons[button] = false;
					Event release;
					release.Type = EventType::MouseButton;
					release.Button = button;
					release.KeyAction = Action::Release;
					Push(window, std::move(release));
				}
			}
			return false;
		}

		static bool OnPointerLock(int, const EmscriptenPointerlockChangeEvent* e, void* user)
		{
			Window& window = *static_cast<Window*>(user);
			web::WindowState& state = StateOf(window);
			state.PointerLocked = e->isActive;
			// The user ends a lock (Escape) without asking the program: the
			// cursor is back, so the mode says so.
			if (!e->isActive && state.Mode == CursorMode::Disabled)
				state.Mode = CursorMode::Normal;
			return false;
		}

		static bool OnContextMenu(int, const EmscriptenMouseEvent*, void*)
		{
			return true; // the right button is the program's
		}

		static void Install(Window& window, bool install)
		{
			void* user = install ? &window : nullptr;
			emscripten_set_keydown_callback(EMSCRIPTEN_EVENT_TARGET_WINDOW, user, true, install ? OnKey : nullptr);
			emscripten_set_keyup_callback(EMSCRIPTEN_EVENT_TARGET_WINDOW, user, true, install ? OnKey : nullptr);
			emscripten_set_mousedown_callback(kCanvas, user, true, install ? OnMouseButton : nullptr);
			emscripten_set_mouseup_callback(EMSCRIPTEN_EVENT_TARGET_WINDOW, user, true, install ? OnMouseButton : nullptr);
			emscripten_set_mousemove_callback(kCanvas, user, true, install ? OnMouseMove : nullptr);
			emscripten_set_mouseenter_callback(kCanvas, user, true, install ? OnEnterLeave : nullptr);
			emscripten_set_mouseleave_callback(kCanvas, user, true, install ? OnEnterLeave : nullptr);
			emscripten_set_wheel_callback(kCanvas, user, true, install ? OnWheel : nullptr);
			emscripten_set_contextmenu_callback(kCanvas, user, true, install ? OnContextMenu : nullptr);
			emscripten_set_focus_callback(EMSCRIPTEN_EVENT_TARGET_WINDOW, user, true, install ? OnFocus : nullptr);
			emscripten_set_blur_callback(EMSCRIPTEN_EVENT_TARGET_WINDOW, user, true, install ? OnFocus : nullptr);
			emscripten_set_pointerlockchange_callback(EMSCRIPTEN_EVENT_TARGET_DOCUMENT, user, true, install ? OnPointerLock : nullptr);
		}
	};

	Window::Window(Platform& platform, const WindowDesc& desc) : m_Platform(platform), m_Title(desc.Title)
	{
		if (m_Platform.m_WebWindow)
		{
			HEARTH_LOG_ERROR(LogPlatform, "a web build has one window, on the page's {}", kCanvas);
			HEARTH_ASSERT(false, "a second Window in a web build");
			return;
		}
		double cssWidth = 0.0, cssHeight = 0.0;
		int bufferWidth = 0, bufferHeight = 0;
		if (emscripten_get_element_css_size(kCanvas, &cssWidth, &cssHeight) != EMSCRIPTEN_RESULT_SUCCESS)
		{
			HEARTH_LOG_ERROR(LogPlatform, "the page has no {} canvas", kCanvas);
			HEARTH_ASSERT(false, "no canvas for the window");
			return;
		}
		emscripten_get_canvas_element_size(kCanvas, &bufferWidth, &bufferHeight);
		// A canvas the page's style sizes keeps the page's size. An unstyled
		// one (laid out at its drawing buffer's size, the attributes') takes
		// the window's.
		if ((int)std::lround(cssWidth) == bufferWidth && (int)std::lround(cssHeight) == bufferHeight)
		{
			emscripten_set_element_css_size(kCanvas, desc.Width, desc.Height);
			emscripten_get_element_css_size(kCanvas, &cssWidth, &cssHeight);
		}
		auto* state = new web::WindowState();
		state->CssWidth = cssWidth;
		state->CssHeight = cssHeight;
		state->Scale = emscripten_get_device_pixel_ratio();
		state->Focused = hearth_web_has_focus() != 0;
		emscripten_set_canvas_element_size(kCanvas, (int)std::lround(cssWidth * state->Scale), (int)std::lround(cssHeight * state->Scale));
		m_Handle = state;
		m_Platform.m_WebWindow = this;
		++m_Platform.m_WindowCount;
		if (!desc.Title.empty())
			emscripten_set_window_title(desc.Title.c_str());
		hearth_web_make_focusable();
		WindowCallbacks::Install(*this, true);
	}

	Window::~Window()
	{
		if (!m_Handle)
			return;
		WindowCallbacks::Install(*this, false);
		auto* state = static_cast<web::WindowState*>(m_Handle);
		if (state->PointerLocked)
			emscripten_exit_pointerlock();
		if (m_Cursor || m_CursorShape || state->Mode != CursorMode::Normal)
			ApplyCursorStyle(CursorMode::Normal, std::nullopt);
		std::vector<Event>& events = m_Platform.m_Events;
		events.erase(std::remove_if(events.begin(), events.end(), [this](const Event& e) { return e.Source == this; }), events.end());
		delete state;
		m_Platform.m_WebWindow = nullptr;
		--m_Platform.m_WindowCount;
	}

	std::pair<int, int> Window::Size() const
	{
		double w = 0.0, h = 0.0;
		emscripten_get_element_css_size(kCanvas, &w, &h);
		return { (int)std::lround(w), (int)std::lround(h) };
	}

	void Window::SetSize(int width, int height)
	{
		// The next Pump sees the new layout size, resizes the drawing buffer
		// and reports it.
		emscripten_set_element_css_size(kCanvas, width, height);
	}

	std::pair<int, int> Window::FramebufferSize() const
	{
		int w = 0, h = 0;
		emscripten_get_canvas_element_size(kCanvas, &w, &h);
		return { w, h };
	}

	std::pair<float, float> Window::ContentScale() const
	{
		const float scale = (float)emscripten_get_device_pixel_ratio();
		return { scale, scale };
	}

	std::optional<std::pair<int, int>> Window::Position() const { return std::nullopt; }

	bool Window::SetPosition(int, int) { return false; }

	void Window::SetTitle(const std::string& title)
	{
		m_Title = title;
		emscripten_set_window_title(title.c_str());
	}

	bool Window::IsFocused() const
	{
		return m_Handle && static_cast<const web::WindowState*>(m_Handle)->Focused;
	}

	void Window::Focus()
	{
		hearth_web_focus();
	}

	bool Window::IsKeyDown(int key) const
	{
		return m_Handle && key >= 0 && key < web::kKeyCount && static_cast<const web::WindowState*>(m_Handle)->Keys[key];
	}

	bool Window::IsMouseButtonDown(int button) const
	{
		return m_Handle && button >= 0 && button < web::kButtonCount && static_cast<const web::WindowState*>(m_Handle)->Buttons[button];
	}

	std::pair<double, double> Window::CursorPosition() const
	{
		if (!m_Handle)
			return { 0.0, 0.0 };
		const auto* state = static_cast<const web::WindowState*>(m_Handle);
		return { state->CursorX, state->CursorY };
	}

	CursorMode Window::GetCursorMode() const
	{
		return m_Handle ? static_cast<const web::WindowState*>(m_Handle)->Mode : CursorMode::Normal;
	}

	void Window::SetCursorMode(CursorMode mode)
	{
		if (!m_Handle)
			return;
		auto* state = static_cast<web::WindowState*>(m_Handle);
		state->Mode = mode;
		if (mode == CursorMode::Disabled)
		{
			// A browser grants the lock only inside a user gesture, so the
			// request waits for the next input event when it comes outside
			// one.
			if (!state->PointerLocked)
				emscripten_request_pointerlock(kCanvas, true);
		}
		else if (state->PointerLocked)
		{
			emscripten_exit_pointerlock();
		}
		ApplyCursorStyle(mode, m_CursorShape);
	}

	void Window::SetCursorShape(std::optional<CursorShape> shape)
	{
		if (shape == m_CursorShape)
			return;
		m_CursorShape = shape;
		ApplyCursorStyle(GetCursorMode(), shape);
	}

} // namespace hearth::platform
