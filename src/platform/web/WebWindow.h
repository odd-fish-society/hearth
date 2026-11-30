#pragma once

// The web window's state, behind Window::m_Handle: what the browser does not
// let a program ask for at any time (held keys and buttons, the cursor, the
// focus), kept from its events.

#include "hearth/platform/Window.h"

#include <optional>

namespace hearth::platform::web {

	inline constexpr int kKeyCount = 349; // key::Menu + 1
	inline constexpr int kButtonCount = 8;

	struct WindowState
	{
		bool Keys[kKeyCount] = {};
		bool Buttons[kButtonCount] = {};
		double CursorX = 0.0, CursorY = 0.0;
		bool Focused = false;
		CursorMode Mode = CursorMode::Normal;
		bool PointerLocked = false;
		// What the last Pump saw, to report changes as events.
		double CssWidth = 0.0, CssHeight = 0.0;
		double Scale = 1.0;
	};

	// The DOM `KeyboardEvent.code` as a hearth/platform/Keys.h key
	// (key::Unknown for one with no Hearth code).
	int KeyFromCode(const char* code);

} // namespace hearth::platform::web
