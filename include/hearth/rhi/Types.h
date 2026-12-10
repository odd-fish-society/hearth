#pragma once

// The handle model. Every RHI resource is a generation-checked
// handle: { index, generation }. The generation bumps when a slot is
// freed, so a stale handle fails the validity check instead of
// aliasing a new resource. Slots are never reused until the retire
// queue releases them.

#include <cstdint>


namespace hearth::rhi {

	struct Handle
	{
		uint32_t Index = ~0u;
		uint32_t Generation = 0;

	protected:
		// Each handle type compares with its own kind only (its operator==).
		bool SameAs(const Handle& other) const { return Index == other.Index && Generation == other.Generation; }
	};

	// Distinct types, not aliases: a BufferHandle must not be passable
	// where a TextureHandle is expected. Two handles of one type are equal
	// when they name the same slot of the same generation.
	struct BufferHandle       : Handle { bool operator==(const BufferHandle& other) const { return SameAs(other); } };
	struct TextureHandle      : Handle { bool operator==(const TextureHandle& other) const { return SameAs(other); } };
	struct SamplerHandle      : Handle { bool operator==(const SamplerHandle& other) const { return SameAs(other); } };
	struct ShaderHandle       : Handle { bool operator==(const ShaderHandle& other) const { return SameAs(other); } };

	// The identity of a shader's source, chosen by the program (its asset
	// id, say): 128 bits, all zero for none. Pipelines built from the source
	// are found by it (Device::InvalidatePipelines).
	struct ShaderSourceId
	{
		uint64_t High = 0;
		uint64_t Low = 0;
		bool operator==(const ShaderSourceId&) const = default;
	};

	// A shader's identity: its source and the permutation variant key (0 =
	// no variants). Stored on the shader entry.
	struct ShaderIdentity
	{
		ShaderSourceId Source;
		uint64_t VariantKey = 0;
	};
	struct PipelineHandle     : Handle { bool operator==(const PipelineHandle& other) const { return SameAs(other); } };
	struct CommandListHandle  : Handle { bool operator==(const CommandListHandle& other) const { return SameAs(other); } };
	struct SwapchainHandle    : Handle { bool operator==(const SwapchainHandle& other) const { return SameAs(other); } };
	struct QueueHandle        : Handle { bool operator==(const QueueHandle& other) const { return SameAs(other); } };
	/// A bottom level (a mesh's triangles) or a top level (instances of bottom levels) that shaders trace rays against.
	struct AccelerationStructureHandle : Handle
	{
		/// Whether two handles name the same structure (same slot, same generation).
		bool operator==(const AccelerationStructureHandle& other) const { return SameAs(other); }
	};

	inline bool IsValid(const Handle& handle) { return handle.Index != ~0u; }

} // namespace hearth::rhi
