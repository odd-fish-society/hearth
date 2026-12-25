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
// A Vulkan texture slot's uint is the texture's entry in the combined
// image-sampler array (binding 0, declared once per dimension the shader
// reads it as - sampler3D for a volume, sampler2DShadow for a shadow slot):
// the texture's own entry, or, for a binding that names another sampler,
// the entry the device made for that pair. One descriptor per sample - a
// separate image and sampler cost every sample a second fetch:
//
//     layout(set = 0, binding = 0) uniform sampler2D u_Textures[];
//     vec4 SampleSlot(uint index, vec2 uv) { return texture(u_Textures[index], uv); }
//
// A buffer slot's uint is the buffer's slot in the storage-buffer array
// (binding 1). A set slot pushes 0: the shader reads each entry's index
// from wherever the caller put it (Device::ResourceSetEntry). A storage
// texture slot's uint is the texture's entry in the storage-image array
// (binding 3, declared once per format and dimension the shader writes,
// with the format qualifier: WebGPU's translation needs it):
//
//     layout(set = 0, binding = 3, rgba16f) uniform writeonly image3D u_Volumes[];
//     imageStore(u_Volumes[index], cell, value);
//
// A WebGPU storage texture slot is one binding (a write-only storage
// texture of the slot's format and dimension).

#include "hearth/rhi/Format.h"
#include "hearth/rhi/Types.h"

#include <cstdint>
#include <span>

namespace hearth::rhi {

	// How a texture is seen: one 2D level range of one layer, a cube (six
	// layers), an array of 2D layers, an array of cubes (six layers each,
	// +X -X +Y -Y +Z -Z per cube), or a volume (TextureDesc::Depth above
	// one, filtered across its slices too). New values go at the end: hosts
	// store the numbers.
	enum class TextureDimension : uint8_t
	{
		Texture2D,
		Cube,
		Texture2DArray,
		CubeArray,
		Texture3D,
	};

	inline const char* DimensionName(TextureDimension dimension)
	{
		switch (dimension)
		{
		case TextureDimension::Texture2D: return "2D";
		case TextureDimension::Cube: return "cube";
		case TextureDimension::Texture2DArray: return "2D array";
		case TextureDimension::CubeArray: return "cube array";
		case TextureDimension::Texture3D: return "3D";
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
		/// A top level traced by ray queries (where Device::SupportsRayQuery).
		AccelerationStructure,
		/// A 2D or 3D texture a compute shader writes, write-only, at its first level: made with TextureUsage::Storage in the slot's StorageFormat, bound in TextureState::StorageWrite. WebGPU writes rgba16float, r32float, rgba32float and rgba8unorm this way (read-write storage is r32 formats only there).
		StorageTexture,
	};

	struct ResourceSlot
	{
		ResourceKind Kind = ResourceKind::Texture;
		TextureDimension Dimension = TextureDimension::Texture2D; // the texture kinds, TextureSet and StorageTexture (2D or 3D)
		uint32_t Capacity = 0;                                    // TextureSet only
		const char* Name = nullptr;                               // for the logs
		/// The texel format a StorageTexture slot writes (the shader's format qualifier); its texture must be made in it.
		Format StorageFormat = Format::Undefined;
	};

	struct ResourceLayout
	{
		std::span<const ResourceSlot> Slots;
		// Vulkan: the byte offset in the push-constant block of the slots'
		// uints (4 bytes each, in slot order). The pipeline's push range
		// must cover them; the caller's own PushConstants stay below.
		uint32_t PushOffset = 0;
	};

	/// One triangle geometry of a bottom level: each vertex starts with its position (three floats), the indices are 32-bit.
	struct BottomLevelGeometry
	{
		/// The vertex buffer (made with BufferUsage::AccelerationInput).
		BufferHandle Vertices;
		/// The first vertex's byte offset in it.
		uint64_t VertexOffset = 0;
		/// The bytes from one vertex to the next (12 or more; the position comes first).
		uint32_t VertexStride = 0;
		/// How many vertices the indices may name.
		uint32_t VertexCount = 0;
		/// The 32-bit index buffer (made with BufferUsage::AccelerationInput).
		BufferHandle Indices;
		/// The first index's byte offset in it (a multiple of 4).
		uint64_t IndexOffset = 0;
		/// How many indices: three per triangle.
		uint32_t IndexCount = 0;
		/// False: a ray query sees its triangles as candidates, which the shader accepts or skips (an alpha test); true: every hit is final.
		bool Opaque = true;
	};

	/// How a command list builds a structure it can rebuild (a dynamic bottom level, a top level).
	///
	/// A refit keeps the last build's tree and moves its boxes to this
	/// build's positions: much cheaper than a rebuild, but the tree was shaped
	/// for the positions it was built from, so rays slow as the geometry moves
	/// away from them - rebuild now and then. A refit needs the same inputs
	/// but for their positions: the same triangles (indices) and flags, or the
	/// same instances, none turned on or off (an instance with no bottom level
	/// stays without one). The structure falls back to a rebuild when its last
	/// command-list build had other counts, or it was never built.
	enum class AccelerationBuild : uint8_t
	{
		/// A fresh tree from the inputs.
		Rebuild,
		/// The last build's tree, its boxes moved to the inputs.
		Refit,
	};

	/// One instance of a top level, 64 bytes, laid out as Vulkan's VkAccelerationStructureInstanceKHR: the instance-to-world transform's three rows, then the shader's 24-bit custom index under an 8-bit visibility mask, then 24 unused bits under the flags, then the bottom level's address (Device::GetBottomLevelAddress).
	struct TopLevelInstance
	{
		/// The instance-to-world transform, row by row (the rotation and scale, then the translation in the last column).
		float Transform[3][4];
		/// The shader's custom index (24 bits) under the visibility mask (8 bits): index | (mask << 24).
		uint32_t CustomIndexAndMask = 0;
		/// The flags (TopLevelInstanceFlag) in the top 8 bits: flags << 24.
		uint32_t OffsetAndFlags = 0;
		/// The bottom level's address (Device::GetBottomLevelAddress).
		uint64_t BottomLevel = 0;
	};
	static_assert(sizeof(TopLevelInstance) == 64);

	/// A top-level instance's flags (shifted into TopLevelInstance::OffsetAndFlags' top byte).
	enum TopLevelInstanceFlag : uint32_t
	{
		/// Both faces of every triangle can be hit (no culling by winding).
		InstanceCullDisable = 0x1,
		/// Every geometry of the instance is opaque, whatever its own flag.
		InstanceForceOpaque = 0x4,
		/// Every geometry of the instance is a candidate, whatever its own flag.
		InstanceForceNoOpaque = 0x8,
	};

	// One slot's resource: a texture (or a view) and its sampler for the
	// texture kinds - an invalid sampler is the texture's own (the one its
	// TextureDesc::Sampler chose); a buffer for the buffer kinds; for a set,
	// its textures in entry order, and their samplers (empty: each texture's
	// own; one: that sampler for every entry; else one per texture).
	/// What one resource slot of a draw or dispatch binds: a texture (with an optional sampler of its own), a buffer, a top level, or a texture set's entries.
	struct ResourceBinding
	{
		TextureHandle Texture;
		SamplerHandle Sampler;
		BufferHandle Buffer;
		/// The top level an AccelerationStructure slot binds.
		AccelerationStructureHandle AccelerationStructure;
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
		static ResourceBinding Of(AccelerationStructureHandle topLevel)
		{
			ResourceBinding binding;
			binding.AccelerationStructure = topLevel;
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

	/// The GPU's own memory as the system sees it now (Device::GetVideoMemory).
	struct VideoMemory
	{
		/// What this program has in use, in bytes. Memory it holds and has
		/// nothing in is not counted.
		uint64_t Used = 0;
		/// What it may use before the system slows it down or moves things
		/// out: the heap less what other programs take. 0: not known.
		uint64_t Budget = 0;
	};

	// What one draw or dispatch may bind, per shader stage, and how big a
	// push block may be - queried, never assumed: the WebGPU device asks the
	// adapter for its maximums.
	struct DeviceLimits
	{
		uint32_t SampledTexturesPerStage = 0;
		uint32_t SamplersPerStage = 0;
		uint32_t StorageBuffersPerStage = 0;
		/// How many StorageTexture slots one stage may declare (WebGPU's default is 4).
		uint32_t StorageTexturesPerStage = 0;
		uint32_t PushConstantBytes = 0;
		// What a texture-to-buffer copy's row pitch must be a multiple of
		// (WebGPU 256 bytes; on Vulkan any pitch that is a whole number of
		// texels - 1 here).
		uint32_t CopyRowPitchAlignment = 1;
		// Whether a pipeline may draw its triangles' edges
		// (PolygonFillMode::Line; WebGPU draws them from an edge list).
		bool LineFill = false;
	};

	// The smallest row pitch for `rowBytes` the device's copies accept.
	inline uint32_t CopyRowPitch(uint32_t rowBytes, const DeviceLimits& limits)
	{
		const uint32_t align = limits.CopyRowPitchAlignment ? limits.CopyRowPitchAlignment : 1;
		return (rowBytes + align - 1) / align * align;
	}

} // namespace hearth::rhi
