#pragma once

// Resource tables: one binding model for every device. A pipeline declares
// the resources its shaders read, slot by slot (ResourceLayout); a command
// list binds them in the same order (CommandList::SetResources), and each
// device binds them its own way:
//
//   - Vulkan: every resource already sits in the global bindless set, so a
//     slot becomes one uint the shader indexes the set with, pushed at the
//     layout's PushOffset (one uint per slot, in slot order).
//   - WebGPU: group 0 holds the slots' own bindings, numbered in slot
//     order: a texture slot is two (the texture, then its sampler), a
//     buffer slot one, a set of capacity C is 2C (C textures and samplers,
//     pairwise).
//
// A Vulkan texture slot's uint is a packed index: the image's slot in the
// sampled-image array (binding 2) in the low kResourceImageBits bits, the
// sampler's slot in the sampler array (binding 3) above them:
//
//     layout(set = 0, binding = 2) uniform texture2D u_Images[];
//     layout(set = 0, binding = 3) uniform sampler u_Samplers[];
//     vec4 SampleSlot(uint packed, vec2 uv)
//     {
//         return texture(sampler2D(u_Images[packed & 0xFFFFFu], u_Samplers[packed >> 20]), uv);
//     }
//
// A buffer slot's uint is the buffer's slot in the storage-buffer array
// (binding 1). A set slot pushes 0: the shader reads each entry's index
// from wherever the caller put it (Device::ResourceSetEntry).

#include "hearth/rhi/Types.h"

#include <cstdint>
#include <span>

namespace hearth::rhi {

	// How a texture is seen: one 2D level range of one layer, a cube (six
	// layers), an array of 2D layers, or an array of cubes (six layers each,
	// +X -X +Y -Y +Z -Z per cube).
	enum class TextureDimension : uint8_t
	{
		Texture2D,
		Cube,
		Texture2DArray,
		CubeArray,
	};

	inline const char* DimensionName(TextureDimension dimension)
	{
		switch (dimension)
		{
		case TextureDimension::Texture2D: return "2D";
		case TextureDimension::Cube: return "cube";
		case TextureDimension::Texture2DArray: return "2D array";
		case TextureDimension::CubeArray: return "cube array";
		}
		return "?";
	}

	enum class ResourceKind : uint8_t
	{
		// A filterable texture (the 8-bit and half-float colour formats) and
		// a filtering or nearest sampler.
		Texture,
		// Any colour texture, the 32-bit float formats included, or a depth
		// texture read as its stored values, with a non-filtering sampler.
		TextureUnfilterable,
		// A depth texture and a comparison sampler (SamplerDesc::CompareEnable).
		ShadowTexture,
		// A read-only storage buffer (BufferUsage::Storage), whole.
		Buffer,
		// A read-write storage buffer (BufferUsage::Storage), whole.
		BufferRW,
		// Capacity filterable textures and their samplers, indexed in the
		// shader (Device::ResourceSetCapacity, Device::ResourceSetEntry).
		TextureSet,
	};

	struct ResourceSlot
	{
		ResourceKind Kind = ResourceKind::Texture;
		TextureDimension Dimension = TextureDimension::Texture2D; // the texture kinds and TextureSet
		uint32_t Capacity = 0;                                    // TextureSet only
		const char* Name = nullptr;                               // for the logs
	};

	struct ResourceLayout
	{
		std::span<const ResourceSlot> Slots;
		// Vulkan: the byte offset in the push-constant block of the slots'
		// uints (4 bytes each, in slot order). The pipeline's push range
		// must cover them; the caller's own PushConstants stay below.
		uint32_t PushOffset = 0;
	};

	// One slot's resource: a texture (or a view) and its sampler for the
	// texture kinds - an invalid sampler is the texture's own (the one its
	// TextureDesc::Sampler chose); a buffer for the buffer kinds; for a set,
	// its textures in entry order, and their samplers (empty: each texture's
	// own; one: that sampler for every entry; else one per texture).
	struct ResourceBinding
	{
		TextureHandle Texture;
		SamplerHandle Sampler;
		BufferHandle Buffer;
		std::span<const TextureHandle> Set;
		std::span<const SamplerHandle> SetSamplers;

		static ResourceBinding Of(TextureHandle texture, SamplerHandle sampler = {})
		{
			ResourceBinding binding;
			binding.Texture = texture;
			binding.Sampler = sampler;
			return binding;
		}
		static ResourceBinding Of(BufferHandle buffer)
		{
			ResourceBinding binding;
			binding.Buffer = buffer;
			return binding;
		}
		static ResourceBinding OfSet(std::span<const TextureHandle> textures, std::span<const SamplerHandle> samplers = {})
		{
			ResourceBinding binding;
			binding.Set = textures;
			binding.SetSamplers = samplers;
			return binding;
		}
	};

	// The packed Vulkan texture index's split (see the top of this file).
	inline constexpr uint32_t kResourceImageBits = 20;
	inline constexpr uint32_t kResourceImageMask = (1u << kResourceImageBits) - 1u;
	inline constexpr uint32_t kResourceMaxSamplers = 1u << (32 - kResourceImageBits);

	// What one draw or dispatch may bind, per shader stage, and how big a
	// push block may be - queried, never assumed: the WebGPU device asks the
	// adapter for its maximums.
	struct DeviceLimits
	{
		uint32_t SampledTexturesPerStage = 0;
		uint32_t SamplersPerStage = 0;
		uint32_t StorageBuffersPerStage = 0;
		uint32_t PushConstantBytes = 0;
	};

} // namespace hearth::rhi
