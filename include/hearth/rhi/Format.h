#pragma once

// Exactly the formats in use today, mapped 1:1 to the backend's pixel formats in the
// implementation. Extended on demand, never speculatively.

#include <cstdint>

namespace hearth::rhi {

	enum class Format : uint32_t
	{
		Undefined,

		B8G8R8A8_UNORM,
		B8G8R8A8_SRGB,
		R8G8B8A8_UNORM,
		R8G8B8A8_SRGB,
		R8_UNORM,
		D32_SFLOAT,

		// The G-buffer's GB1 octahedral normal,
		// the HDR SceneColor intermediate, and the velocity target.
		R16G16_UNORM,
		R16G16B16A16_SFLOAT,
		R16G16_SFLOAT,

		// The vertex attribute formats (extended on demand).
		R32G32B32_SFLOAT,
		R32G32B32A32_SFLOAT,
		R32G32_SFLOAT,
		R32_SFLOAT,
		// An integer attribute the shader reads as a uint; never a texture
		// (SupportsFormat says no for every texture use).
		R32_UINT,
	};

	// The bytes one texel of a sampled colour format takes, the row pitch
	// of an upload; 0 for a depth format (never uploaded).
	constexpr uint32_t TexelBytes(Format format)
	{
		switch (format)
		{
		case Format::R8_UNORM: return 1;
		case Format::B8G8R8A8_UNORM:
		case Format::B8G8R8A8_SRGB:
		case Format::R8G8B8A8_UNORM:
		case Format::R8G8B8A8_SRGB:
		case Format::R16G16_UNORM:
		case Format::R16G16_SFLOAT:
		case Format::R32_SFLOAT: return 4;
		case Format::R16G16B16A16_SFLOAT:
		case Format::R32G32_SFLOAT: return 8;
		case Format::R32G32B32_SFLOAT: return 12;
		case Format::R32G32B32A32_SFLOAT: return 16;
		case Format::Undefined:
		case Format::R32_UINT:
		case Format::D32_SFLOAT: return 0;
		}
		return 0;
	}

	// Whether every device filters a sampled colour format: WebGPU filters
	// neither the 32-bit floats nor the 16-bit normalized formats (it reads
	// them as unfilterable floats, through a nearest sampler and a
	// ResourceKind::TextureUnfilterable slot). Depth is never filtered.
	constexpr bool IsFilterableFormat(Format format)
	{
		switch (format)
		{
		case Format::R16G16_UNORM:
		case Format::R32_SFLOAT:
		case Format::R32G32_SFLOAT:
		case Format::R32G32B32_SFLOAT:
		case Format::R32G32B32A32_SFLOAT:
		case Format::R32_UINT:
		case Format::D32_SFLOAT:
		case Format::Undefined:
			return false;
		default:
			return true;
		}
	}

} // namespace hearth::rhi
