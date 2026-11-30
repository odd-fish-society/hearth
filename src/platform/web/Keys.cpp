// DOM key codes to Hearth's. `KeyboardEvent.code` names the physical key by
// its place on a US keyboard, which is what Hearth's codes mean too.

#include "WebWindow.h"

#include "hearth/platform/Keys.h"

#include <cstring>

namespace hearth::platform::web {

	namespace {

		struct Entry
		{
			const char* Code;
			int Key;
		};

		constexpr Entry kNamed[] = {
			{ "Space", key::Space }, { "Quote", key::Apostrophe }, { "Comma", key::Comma }, { "Minus", key::Minus },
			{ "Period", key::Period }, { "Slash", key::Slash }, { "Semicolon", key::Semicolon }, { "Equal", key::Equal },
			{ "BracketLeft", key::LeftBracket }, { "Backslash", key::Backslash }, { "BracketRight", key::RightBracket },
			{ "Backquote", key::GraveAccent }, { "IntlBackslash", key::World2 },
			{ "Escape", key::Escape }, { "Enter", key::Enter }, { "Tab", key::Tab }, { "Backspace", key::Backspace },
			{ "Insert", key::Insert }, { "Delete", key::Delete }, { "ArrowRight", key::Right }, { "ArrowLeft", key::Left },
			{ "ArrowDown", key::Down }, { "ArrowUp", key::Up }, { "PageUp", key::PageUp }, { "PageDown", key::PageDown },
			{ "Home", key::Home }, { "End", key::End }, { "CapsLock", key::CapsLock }, { "ScrollLock", key::ScrollLock },
			{ "NumLock", key::NumLock }, { "PrintScreen", key::PrintScreen }, { "Pause", key::Pause },
			{ "NumpadDecimal", key::KeypadDecimal }, { "NumpadDivide", key::KeypadDivide },
			{ "NumpadMultiply", key::KeypadMultiply }, { "NumpadSubtract", key::KeypadSubtract },
			{ "NumpadAdd", key::KeypadAdd }, { "NumpadEnter", key::KeypadEnter }, { "NumpadEqual", key::KeypadEqual },
			{ "ShiftLeft", key::LeftShift }, { "ControlLeft", key::LeftControl }, { "AltLeft", key::LeftAlt },
			{ "MetaLeft", key::LeftSuper }, { "OSLeft", key::LeftSuper }, { "ShiftRight", key::RightShift },
			{ "ControlRight", key::RightControl }, { "AltRight", key::RightAlt }, { "MetaRight", key::RightSuper },
			{ "OSRight", key::RightSuper }, { "ContextMenu", key::Menu },
		};

		bool StartsWith(const char* text, const char* prefix, size_t& rest)
		{
			const size_t n = std::strlen(prefix);
			if (std::strncmp(text, prefix, n) != 0)
				return false;
			rest = n;
			return true;
		}

	} // namespace

	int KeyFromCode(const char* code)
	{
		if (!code || !*code)
			return key::Unknown;
		size_t at = 0;
		// "KeyA".."KeyZ", "Digit0".."Digit9", "Numpad0".."Numpad9", "F1".."F25".
		if (StartsWith(code, "Key", at) && code[at] >= 'A' && code[at] <= 'Z' && code[at + 1] == '\0')
			return key::A + (code[at] - 'A');
		if (StartsWith(code, "Digit", at) && code[at] >= '0' && code[at] <= '9' && code[at + 1] == '\0')
			return key::Num0 + (code[at] - '0');
		if (StartsWith(code, "Numpad", at) && code[at] >= '0' && code[at] <= '9' && code[at + 1] == '\0')
			return key::Keypad0 + (code[at] - '0');
		if (code[0] == 'F' && code[1] >= '1' && code[1] <= '9')
		{
			int n = 0;
			for (const char* c = code + 1; *c; ++c)
			{
				if (*c < '0' || *c > '9')
					return key::Unknown;
				n = n * 10 + (*c - '0');
			}
			return n >= 1 && n <= 25 ? key::F1 + (n - 1) : key::Unknown;
		}
		for (const Entry& entry : kNamed)
			if (std::strcmp(code, entry.Code) == 0)
				return entry.Key;
		return key::Unknown;
	}

} // namespace hearth::platform::web
