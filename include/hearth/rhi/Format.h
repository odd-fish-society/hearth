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

		// The block-compressed formats, 4x4 texels to a block: sampled and
		// copied, never rendered or stored to. A device has the BC ones,
		// the ASTC ones or both (SupportsFormat): every desktop GPU has BC,
		// phones have ASTC. BC5 is two channels, BC4 one.
		BC7_UNORM,
		BC7_SRGB,
		BC5_UNORM,
		BC4_UNORM,
		ASTC_4x4_UNORM,
		ASTC_4x4_SRGB,
	};

	// The unit a format stores texels in, and the layout of an upload or a
	// copy: tight rows of blocks, a level's last row and column whole
	// blocks whatever its size. A block is one texel for every format but
	// the compressed ones; Bytes is 0 for one no texture holds.
	struct FormatBlock
	{
		/// Texels across a block.
		uint32_t Width = 1;
		/// Texels down a block.
		uint32_t Height = 1;
		/// The bytes a block takes; 0 for a format no texture holds.
		uint32_t Bytes = 0;

		/// The blocks across a row of `width` texels.
		constexpr uint32_t Columns(uint32_t width) const { return (width + Width - 1) / Width; }
		/// The rows of blocks down `height` texels.
		constexpr uint32_t Rows(uint32_t height) const { return (height + Height - 1) / Height; }
		/// The bytes of a tight row of blocks across `width` texels.
		constexpr uint64_t RowBytes(uint32_t width) const { return (uint64_t)Columns(width) * Bytes; }
		// A whole level of `width` x `height` x `depth` texels.
		constexpr uint64_t LevelBytes(uint32_t width, uint32_t height, uint32_t depth = 1) const { return RowBytes(width) * Rows(height) * depth; }
		/// Whether a block is more than one texel.
		constexpr bool Compressed() const { return Width > 1; }
		// Whether a rectangle of a `levelWidth` x `levelHeight` level can be
		// written or copied alone: it lies inside, starts on a block, and
		// each side is whole blocks or ends at the level's edge.
		constexpr bool HoldsRegion(uint32_t levelWidth, uint32_t levelHeight, uint32_t x, uint32_t y, uint32_t width, uint32_t height) const
		{
			return width > 0 && height > 0 && (uint64_t)x + width <= levelWidth && (uint64_t)y + height <= levelHeight
				&& x % Width == 0 && y % Height == 0 && (width % Width == 0 || x + width == levelWidth)
				&& (height % Height == 0 || y + height == levelHeight);
		}
	};

	// How a format's texels are laid out (a depth format's as a readback
	// gives them).
	constexpr FormatBlock BlockOf(Format format)
	{
		switch (format)
		{
		case Format::R8_UNORM: return { 1, 1, 1 };
		case Format::B8G8R8A8_UNORM:
		case Format::B8G8R8A8_SRGB:
		case Format::R8G8B8A8_UNORM:
		case Format::R8G8B8A8_SRGB:
		case Format::R16G16_UNORM:
		case Format::R16G16_SFLOAT:
		case Format::R32_SFLOAT:
		case Format::D32_SFLOAT: return { 1, 1, 4 };
		case Format::R16G16B16A16_SFLOAT:
		case Format::R32G32_SFLOAT: return { 1, 1, 8 };
		case Format::R32G32B32_SFLOAT: return { 1, 1, 12 };
		case Format::R32G32B32A32_SFLOAT: return { 1, 1, 16 };
		case Format::BC4_UNORM: return { 4, 4, 8 };
		case Format::BC7_UNORM:
		case Format::BC7_SRGB:
		case Format::BC5_UNORM:
		case Format::ASTC_4x4_UNORM:
		case Format::ASTC_4x4_SRGB: return { 4, 4, 16 };
		case Format::Undefined:
		case Format::R32_UINT: return {};
		}
		return {};
	}

	/// Whether a format stores its texels in compressed blocks.
	constexpr bool IsBlockCompressed(Format format) { return BlockOf(format).Compressed(); }

	// The bytes one texel of a sampled colour format takes, the row pitch
	// of an upload; 0 for a depth format (never uploaded) and for a
	// block-compressed one (BlockOf).
	constexpr uint32_t TexelBytes(Format format)
	{
		const FormatBlock block = BlockOf(format);
		return format == Format::D32_SFLOAT || block.Compressed() ? 0 : block.Bytes;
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
