#pragma once

// The Device surface. One per process, owned by the program. Every
// create/destroy maps onto the Vulkan classes under hearth/rhi/vulkan (or,
// in a web build, the WebGPU ones under hearth/rhi/webgpu); destroy is
// deferred through the retire queue.

#include "hearth/rhi/Types.h"
#include "hearth/rhi/States.h"
#include "hearth/rhi/Format.h"
#include "hearth/rhi/BarrierDesc.h"
#include "hearth/rhi/Resources.h"

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace hearth::rhi {

	class CommandList;

	// A buffer's explicit usage - CreateBuffer creates exactly the flags it is
	// given (no fixed superset). A device-local buffer implies TransferDst:
	// UploadBufferViaStaging is the only way to fill it.
	enum class BufferUsage : uint16_t
	{
		None        = 0,
		Vertex      = 1 << 0,
		Index       = 1 << 1,
		Storage     = 1 << 2,
		TransferDst = 1 << 3,
		TransferSrc = 1 << 4, // a copy's source, a readback (ReadBufferAsync)
		// A copy's destination the CPU reads where it lies: ReadBufferAsync
		// reads it with no copy of its own (Vulkan: cached host memory;
		// WebGPU: a mappable buffer, which allows no use but TransferDst).
		// From the read's call until its callback, no work may write it.
		Readback    = 1 << 5,
		// The arguments of an indirect draw or dispatch (usually Storage too,
		// so a compute pass writes them).
		Indirect    = 1 << 6,
		/// Read by an acceleration structure's build: a bottom level's vertices and indices, or a top level's instances (where Device::SupportsRayQuery).
		AccelerationInput = 1 << 7,
	};

	constexpr BufferUsage operator|(BufferUsage a, BufferUsage b) { return (BufferUsage)((uint16_t)a | (uint16_t)b); }
	constexpr bool HasUsage(BufferUsage set, BufferUsage flag) { return ((uint16_t)set & (uint16_t)flag) != 0; }

	struct BufferDesc
	{
		uint64_t    Size = 0;
		bool        HostVisible = false;
		BufferUsage Usage = BufferUsage::None; // must be set (CreateBuffer asserts)
	};

	// What a texture is made for: exactly these uses (the default suits a
	// texture filled from the CPU and sampled).
	enum class TextureUsage : uint8_t
	{
		None        = 0,
		Sampled     = 1 << 0,
		ColorTarget = 1 << 1, // a colour attachment
		DepthTarget = 1 << 2, // a depth attachment (D32_SFLOAT)
		CopySrc     = 1 << 3, // CopyTexture's source, a readback
		CopyDst     = 1 << 4, // CopyTexture's destination, an upload
		Storage     = 1 << 5, // a compute shader's storage image
	};
	constexpr TextureUsage operator|(TextureUsage a, TextureUsage b) { return (TextureUsage)((uint8_t)a | (uint8_t)b); }
	constexpr TextureUsage& operator|=(TextureUsage& a, TextureUsage b) { return a = a | b; }
	constexpr bool HasUsage(TextureUsage set, TextureUsage flag) { return ((uint8_t)set & (uint8_t)flag) != 0; }

	struct TextureDesc
	{
		uint32_t Width = 1;
		uint32_t Height = 1;
		uint32_t MipLevels = 1;
		Format   PixelFormat = Format::R8G8B8A8_UNORM;
		TextureUsage Usage = TextureUsage::Sampled | TextureUsage::CopySrc | TextureUsage::CopyDst;
		// More than one: an array of that many layers (or, with Cube, of
		// that many cubes).
		uint32_t ArrayLayers = 1;
		// A cube: six square layers, +X -X +Y -Y +Z -Z, sampled as one
		// cube (colour formats only). A cube, an array, and a colour target
		// with more than one mip, is created in the sampled state, its
		// contents undefined until written (SetTextureSubresource, a copy,
		// or a pass rendering into a view of it); its default view is the
		// whole texture (a cube, a cube array, a 2D array) with every mip.
		bool     Cube = false;
		// More than one: a volume of that many slices (a 3D texture, sampled
		// as TextureDimension::Texture3D and filtered across its slices too).
		// Each mip halves the width, the height and the depth. Not a cube,
		// an array or an attachment; like a cube it is created in the
		// sampled state, its levels written with SetTextureSubresource
		// (layer 0, each the level's whole volume).
		uint32_t Depth = 1;
		SamplerKind Sampler = SamplerKind::Linear;
		// The state the texture is in when CreateTexture returns, every
		// subresource (its contents undefined): Undefined for one written
		// before it is read; a state a reader expects at once otherwise (a
		// shadow atlas a frame may sample before anything casts into it
		// starts in DepthRead). Vulkan moves it there at creation; WebGPU
		// tracks no states.
		TextureState InitialState = TextureState::Undefined;

		// Layers in all (a cube's six faces each).
		uint32_t Layers() const { return ArrayLayers * (Cube ? 6u : 1u); }

		// The TransientTexturePool's key-hit comparison (a changed desc
		// recreates the texture) - plain fieldwise equality.
		bool operator==(const TextureDesc& other) const
		{
			return Width == other.Width && Height == other.Height && MipLevels == other.MipLevels &&
				PixelFormat == other.PixelFormat && Usage == other.Usage && ArrayLayers == other.ArrayLayers &&
				Cube == other.Cube && Depth == other.Depth && Sampler == other.Sampler && InitialState == other.InitialState;
		}
		bool operator!=(const TextureDesc& other) const { return !(*this == other); }
	};

	// A part of a texture seen as a texture of its own (CreateTextureView):
	// mips [BaseMip, BaseMip + MipCount) of layers [BaseLayer, BaseLayer +
	// LayerCount). A colour attachment is one mip of one layer; a sampled
	// cube is six layers (of a cube or cube array, at a multiple of six); a
	// cube array a multiple of six; a 2D array any number. A 3D texture's
	// view is 3D (its one layer, all its slices); a 2D view of one of its
	// slices is refused.
	struct TextureViewDesc
	{
		uint32_t BaseMip = 0;
		uint32_t MipCount = 1;
		uint32_t BaseLayer = 0;
		uint32_t LayerCount = 1;
		TextureDimension Dimension = TextureDimension::Texture2D;
	};

	struct SamplerDesc
	{
		bool Linear = true;
		bool Repeat = true;
		bool Anisotropy = false;
		// A comparison sampler: a sample compares the reference value with
		// the texel (`Compare(reference, texel)`, 1 when it holds, else 0)
		// instead of returning it - a shadow map's depth test. Linear
		// filtering averages the neighbouring texels' results.
		bool CompareEnable = false;
		CompareOp Compare = CompareOp::Less;
	};

	struct PipelineStateDesc
	{
		ShaderHandle VertexShader;
		ShaderHandle FragmentShader;

		// Vertex layout: stride + one entry per attribute (location, format,
		// offset).
		uint32_t VertexStride = 0;
		struct Attribute { uint32_t Location = 0; Format PixelFormat = Format::Undefined; uint32_t Offset = 0; };
		std::span<const Attribute> VertexAttributes;

		bool     EnableBlend = true;
		// The colour-blend factors when EnableBlend is true. The default is
		// the classic SrcAlpha/OneMinusSrcAlpha (every pre-existing pipeline
		// keeps its behaviour); the PBR lighting passes set One/One for
		// additive SceneColor accumulation.
		BlendFactor ColorBlendSrc = BlendFactor::SrcAlpha;
		BlendFactor ColorBlendDst = BlendFactor::OneMinusSrcAlpha;
		bool     PreserveDestinationAlpha = false;
		/// The factor the source's alpha is blended by when EnableBlend is true and the destination alpha is not preserved.
		/// The default (One, with AlphaBlendDst Zero) lets the source's alpha replace the destination's; One/One sums it, for a target whose alpha holds an accumulated value like its colour.
		BlendFactor AlphaBlendSrc = BlendFactor::One;
		/// The factor the destination's alpha is blended by when EnableBlend is true and the destination alpha is not preserved.
		BlendFactor AlphaBlendDst = BlendFactor::Zero;
		bool     DepthTestEnable = false;
		bool     DepthWriteEnable = false;
		CompareOp DepthCompareOp = CompareOp::Less;
		// The hardware slope-scaled depth bias, part of the pipeline (a shadow
		// caster's). WebGPU takes the constant factor as an integer: it
		// rounds.
		bool     DepthBiasEnable = false;
		float    DepthBiasConstantFactor = 0.0f;
		float    DepthBiasSlopeFactor = 0.0f;
		PolygonFillMode PolygonMode = PolygonFillMode::Fill;
		// An ARRAY of colour attachment formats (MRT for the G-buffer
		// pass); single-colour pipelines set count 1.
		static constexpr uint32_t kMaxColorAttachments = 8;
		Format   ColorAttachmentFormats[kMaxColorAttachments] = {};
		uint32_t ColorAttachmentCount = 1;
		Format   DepthAttachmentFormat = Format::Undefined;

		uint32_t PushConstantSize = 0;
		uint32_t PushConstantStages = 1; // vertex = 1; VERTEX|FRAGMENT = 1 | 16

		// The resources the shaders read (Resources.h), bound per draw with
		// CommandList::SetResources. On Vulkan the slots' uints take
		// [Resources.PushOffset, + 4 x slots) of the push range.
		ResourceLayout Resources;
	};

	// A compute pipeline: one shader, the global bindless set at set 0 (as
	// every pipeline), a push-constant range for the compute stage
	// (kPushStageCompute) and its resources, as a graphics pipeline's.
	struct ComputePipelineDesc
	{
		ShaderHandle ComputeShader;
		uint32_t PushConstantSize = 0;
		ResourceLayout Resources;
	};

	enum class ShaderStage : uint8_t { Vertex, Fragment, Compute };

	// A shader in every form a backend may need. Vulkan reads the SPIR-V;
	// WebGPU, which takes no SPIR-V, reads the WGSL (one entry point per
	// stage, push constants as `@group(1) @binding(0) var<storage, read>`).
	struct ShaderDesc
	{
		std::span<const uint32_t> Spirv;
		std::string_view Wgsl;
		ShaderStage Stage = ShaderStage::Vertex;
		const char* DebugName = nullptr;
		const ShaderIdentity* Identity = nullptr;
	};

	// A readback's result: the texels in tightly packed rows of the
	// texture's format (or the buffer's bytes), or ok = false.
	using TextureReadCallback = std::function<void(bool ok, std::vector<uint8_t> pixels, uint32_t width, uint32_t height)>;
	using BufferReadCallback = std::function<void(bool ok, std::vector<uint8_t> bytes)>;

	class Device
	{
	public:
		virtual ~Device() = default;

		virtual BufferHandle CreateBuffer(const BufferDesc& desc, const char* debugName) = 0;
		// The handle is dead to its owner at once, but record-side
		// resolution continues until the retire frees it (in-flight draws
		// carry handles, not Refs) - a backend must not release the slot
		// immediately.
		virtual void DestroyBuffer(BufferHandle handle) = 0;
		// Writes a HostVisible buffer's bytes, from any thread: they reach
		// every piece of work submitted after the call (Vulkan writes the
		// mapped memory at once; WebGPU writes through the device thread's
		// queue, so a write from another thread waits there for the next
		// submit, in call order). Work already submitted that reads the
		// bytes must have completed (a frame slot's own buffers).
		virtual void SetBufferData(BufferHandle handle, const void* data, uint64_t size, uint64_t offset = 0) = 0;
		// A HostVisible buffer's bytes where the device keeps them mapped
		// (Vulkan); null on WebGPU, whose buffers are written through the
		// queue, and for any other buffer. A diagnostic's read of what was
		// written - the program's data path never reads GPU memory back
		// this way (ReadBufferAsync).
		virtual const void* GetBufferMappedData(BufferHandle handle) = 0;
		virtual void UploadBufferViaStaging(BufferHandle handle, const void* data, uint64_t size) = 0;
		// A storage buffer's slot in the bindless storage array (binding 1),
		// given at CreateBuffer to every buffer made with
		// BufferUsage::Storage and retired with it (~0u for any other).
		virtual uint32_t GetBindlessIndex(BufferHandle handle) = 0;

		virtual TextureHandle CreateTexture(const TextureDesc& desc, const void* initialData, uint64_t dataSize, const char* debugName) = 0;
		// The baked-mip path: every level already carries final pixels (the
		// cooker baked them); one buffer->image copy per level, no blits.
		// `format` is RGBA8 UNORM or sRGB (an sRGB one is decoded by the
		// sampler), or a block-compressed one the device has (SupportsFormat;
		// else logged and an invalid handle). On WebGPU a compressed
		// texture's width and height are whole blocks. The texture's own
		// sampler is trilinear, anisotropic and repeating.
		virtual TextureHandle CreateTextureFromBakedMips(uint32_t width, uint32_t height,
			const std::vector<std::vector<uint8_t>>& mipLevels, Format format, const char* debugName) = 0;
		// The same in RGBA8 UNORM.
		TextureHandle CreateTextureFromBakedMips(uint32_t width, uint32_t height,
			const std::vector<std::vector<uint8_t>>& mipLevels, const char* debugName)
		{
			return CreateTextureFromBakedMips(width, height, mipLevels, Format::R8G8B8A8_UNORM, debugName);
		}
		// The texture CreateTextureFromBakedMips makes, with `mipCount` levels
		// (at most the full chain) that hold nothing yet. Write every one
		// (SetTextureRegion, SetTextureSubresource, CopyTextureLevels) before
		// anything samples it: over several frames for a large one, then put
		// it behind the texture everything uses with ReplaceTexture.
		virtual TextureHandle CreateUnwrittenTexture(uint32_t width, uint32_t height, uint32_t mipCount, Format format, const char* debugName) = 0;
		// Wraps an image the CALLER owns (a framebuffer's colour
		// attachment) as a samplable texture - the RHI owns only the view +
		// bindless slot; DestroyTexture releases just those.
		virtual TextureHandle CreateTextureFromNativeImage(void* nativeImage, uint32_t width, uint32_t height, Format format) = 0;
		// Adopts an externally-owned image as a barrier target only
		// (no view, no bindless slot - the swapchain images). Destroy
		// releases the handle; nothing is destroyed.
		virtual TextureHandle AdoptExternalImage(void* nativeImage) = 0;
		virtual void DestroyTexture(TextureHandle handle) = 0;
		virtual void SetTextureData(TextureHandle handle, const void* data, uint64_t size) = 0;
		// One mip of one layer of a texture made with CreateTexture (a cube's
		// face, a level of a mip chain): its texels in tight rows of the
		// texture's format (BlockOf: rows of blocks for a compressed one).
		// For a 3D texture `layer` is 0 and
		// the data is the level's every slice, in order (width x height x
		// depth texels at that mip). The bytes reach the texture before any
		// work submitted after the call.
		virtual void SetTextureSubresource(TextureHandle handle, uint32_t mip, uint32_t layer, const void* data, uint64_t size) = 0;
		// A rectangle of one mip of one layer of a 2D texture made with
		// CreateTexture: `width` x `height` texels from (x, y), in tight rows
		// of the texture's format (BlockOf); the rest of the level keeps
		// its texels. A compressed texture's rectangle is whole blocks, or
		// ends at the level's edge. For editing part of a large texture (a terrain's tiles)
		// without sending the whole level. The bytes reach the texture
		// before any work submitted after the call; a rectangle outside the
		// level, or a 3D texture, is refused (logged).
		virtual void SetTextureRegion(TextureHandle handle, uint32_t mip, uint32_t layer, uint32_t x, uint32_t y, uint32_t width, uint32_t height,
			const void* data, uint64_t size) = 0;
		// A view of part of a texture (TextureViewDesc), a texture handle of
		// its own: an attachment, a sampled range, a bindless entry (on
		// Vulkan). Its size is the texture's at BaseMip. The render graph
		// tracks a view's subresources through the view's handle, apart from
		// the texture's: a pass that writes through a view hands those
		// subresources back through the same view. Destroy every view before
		// its texture.
		virtual TextureHandle CreateTextureView(TextureHandle texture, const TextureViewDesc& desc, const char* debugName) = 0;
		// Puts `with`'s image behind `texture`: the handle, its bindless entry
		// and its sampler stay, and everything that names them shows the new
		// image from the next work recorded. The sizes, levels and formats may
		// differ, the dimension may not. `with` is no texture after it, and
		// the image `texture` had is retired like a destroyed texture's. Both
		// are colour textures the device made, sampled now, without views and
		// not for storage; false (logged), with nothing changed, otherwise.
		virtual bool ReplaceTexture(TextureHandle texture, TextureHandle with) = 0;
		// Copies `mipCount` whole levels on the GPU, every layer: level
		// `srcMip` + i of `src` becomes level `dstMip` + i of `dst`. For a
		// texture made again with more or fewer levels, which keeps the ones
		// both have. Two different 2D, cube or array textures the device
		// made, of one format, whose levels match in size, both sampled now
		// (`src` with CopySrc); anything else is refused (logged). The
		// levels are in place before any work submitted after the call, and
		// `src` may be destroyed at once.
		virtual void CopyTextureLevels(TextureHandle src, uint32_t srcMip, TextureHandle dst, uint32_t dstMip, uint32_t mipCount) = 0;
		// The sampler a texture's (or a view's) own descriptor carries - the
		// one a resource binding without a sampler uses, and on Vulkan the
		// combined bindless entry shaders index - and the state draws sample
		// it in: ShaderRead for a colour texture; DepthShaderRead, or
		// DepthRead for a depth texture that is also bound for depth testing
		// (a shadow atlas at rest). A texture starts with the sampler its
		// creation chose.
		virtual void SetTextureSampler(TextureHandle texture, SamplerHandle sampler, TextureState sampledIn = TextureState::ShaderRead) = 0;
		// The texture's slot in the global bindless set (the per-draw push).
		virtual uint32_t GetBindlessIndex(TextureHandle handle) = 0;

		// How many entries a TextureSet slot may bind at once: Vulkan's
		// bindless table, or on WebGPU the slot's Capacity. A batch that
		// fills a set starts another.
		virtual uint32_t ResourceSetCapacity(const ResourceSlot& slot) = 0;
		// What a shader receives for the set entry at `position` holding
		// `texture` and `sampler` (invalid: the texture's own): on Vulkan
		// the packed global index (Resources.h), on WebGPU the position.
		virtual uint32_t ResourceSetEntry(TextureHandle texture, SamplerHandle sampler, uint32_t position) = 0;

		virtual DeviceLimits GetLimits() const = 0;
		// The thread the device belongs to (the program's loop thread):
		// resources are made and destroyed there.
		virtual bool IsDeviceThread() const = 0;
		// Whether a texture of `format` can be made for every use in
		// `usage` (WebGPU's R16G16_UNORM needs the adapter's
		// texture-formats-tier1, which the device asks for when offered). The
		// block-compressed formats are sampled and copied only, BC and ASTC
		// each where the GPU has them.
		virtual bool SupportsFormat(Format format, TextureUsage usage) const = 0;
		// The memory of the GPU's largest heap of its own, asked of the driver
		// at each call: once a second is plenty. Zeros where nothing says
		// (WebGPU, a driver without VK_EXT_memory_budget).
		virtual VideoMemory GetVideoMemory() const { return {}; }

		virtual SamplerHandle CreateSampler(const SamplerDesc& desc, const char* debugName) = 0;
		virtual void DestroySampler(SamplerHandle handle) = 0;

		virtual ShaderHandle CreateShader(std::span<const uint32_t> spirv, ShaderStage stage, const char* debugName, const ShaderIdentity* identity = nullptr) = 0;
		// The same from a ShaderDesc: the form a program that also builds
		// for WebGPU uses. A backend reading SPIR-V ignores the WGSL.
		virtual ShaderHandle CreateShaderFromDesc(const ShaderDesc& desc)
		{
			return CreateShader(desc.Spirv, desc.Stage, desc.DebugName, desc.Identity);
		}
		virtual void DestroyShader(ShaderHandle handle) = 0;

		// Every live shader created with
		// `name` as its debug name (its source file name, "post.frag") takes
		// the new code in place - the SPIR-V on Vulkan, the WGSL on WebGPU -
		// and every pipeline baking one is rebuilt in place: every shader and
		// pipeline handle stays valid. Identical code is a no-op. Vulkan
		// refuses a changed push-constant block or sampler binding (the CPU
		// side would have to change with it); WebGPU checks no layout, so a
		// pipeline that no longer builds keeps its old one, logged. Callers
		// hold the renderer idle (the hot-reload park).
		struct ShaderReloadResult
		{
			uint32_t Matched = 0;   // live shaders with the name
			uint32_t Shaders = 0;   // reloaded (0 with Matched > 0 = identical SPIR-V, or refused)
			uint32_t Pipelines = 0; // rebuilt
			std::string Refusal;    // why nothing changed ("" = not refused)
		};
		virtual ShaderReloadResult ReloadShader(std::string_view name, const ShaderDesc& code) = 0;

		// Destroys + evicts every cached pipeline that references
		// a shader from `source` (shader hot reload calls this
		// before the new shader handles exist).
		virtual void InvalidatePipelines(const ShaderSourceId& source) = 0;

		virtual PipelineHandle CreatePipeline(const PipelineStateDesc& desc, const char* debugName) = 0;
		// The same pipeline table, cache, invalidation and in-place shader
		// reload as CreatePipeline; DestroyPipeline releases it.
		virtual PipelineHandle CreateComputePipeline(const ComputePipelineDesc& desc, const char* debugName) = 0;
		virtual void DestroyPipeline(PipelineHandle handle) = 0;

		virtual CommandListHandle CreateCommandList(QueueHandle queue, uint32_t threadIndex) = 0;
		virtual void DestroyCommandList(CommandListHandle handle) = 0;
		virtual CommandList* GetCommandList(CommandListHandle handle) = 0;

		virtual QueueHandle GetQueue(QueueKind kind) = 0;

		// The upload batch. Uploads recorded between Begin and
		// End (the single-time-commands staging paths every loader uses)
		// are gathered into ONE submission at End - submitted without a
		// device waitIdle, so the frame that samples them is ordered after
		// them by the queue itself (the one-graphics-timeline invariant).
		// Loop-thread-only (the promotion runs at the frame boundary);
		// End is a no-op submit if nothing recorded.
		virtual void BeginUploadBatch() = 0;
		virtual void EndUploadBatch() = 0;

		// Submits on the graphics queue's timeline: every wait and signal
		// names that one semaphore, so several entries collapse to the
		// largest value. Signals a fresh value when none is given and
		// returns the value signalled.
		virtual uint64_t Submit(QueueHandle queue, std::span<const CommandListHandle> commandLists,
			std::span<const TimelineWait> waits, std::span<const TimelineSignal> signals) = 0;

		virtual void WaitIdle() = 0; // public use is dev-only; the device idles internally on shutdown
		// The largest submit value (Submit's, a presenter's
		// GetFrameSubmitValueForSlot) whose work the GPU has finished.
		virtual uint64_t GetCompletedSubmitValue() = 0;

		// Reads level 0 of a texture's first layer back - or, for a 2D view,
		// the view's level of its layer (one face of a cube, one layer of an
		// array) - after the work submitted so far, and calls `done` with it
		// later (never inside the call): on Vulkan at the Poll after the GPU
		// has finished the copy, on WebGPU once the browser has the bytes. A
		// view of a cube or an array, and a 3D texture, are refused (ok =
		// false). `current` is
		// the state the texture is in, and stays in (Vulkan's copy needs the
		// layout; WebGPU ignores it). Loop thread only.
		virtual void ReadTextureAsync(TextureHandle texture, TextureState current, TextureReadCallback done) = 0;
		// The same for `size` bytes of a buffer (made with
		// BufferUsage::TransferSrc) from `offset`. A Readback buffer is read
		// in place once the work submitted so far has finished, and must not
		// be written by any work submitted before the callback runs (WebGPU
		// maps it meanwhile; a write would race the read on Vulkan).
		virtual void ReadBufferAsync(BufferHandle buffer, uint64_t offset, uint64_t size, BufferReadCallback done) = 0;
		// Delivers the readbacks the GPU has finished. The program calls it
		// once a frame on the loop thread (a no-op on WebGPU, whose results
		// arrive from the browser).
		virtual void Poll() = 0;

		virtual SwapchainHandle CreateSwapchain(void* window) = 0;
		virtual void DestroySwapchain(SwapchainHandle handle) = 0;

		/// Whether the device can count what each graph pass pushes through the pipeline (GpuPassTiming::Statistics). False on WebGPU, and in a build without the GPU debug tools.
		virtual bool SupportsPipelineStatistics() const { return false; }
		/// Turns the per-pass pipeline statistics on or off from the next recorded frame. They cost a query per pass, so they are off until asked for. Loop thread.
		virtual void SetPipelineStatistics(bool enabled) { (void)enabled; }

		/// Whether shaders can trace rays (ray queries against acceleration structures). False on WebGPU, and on a Vulkan device without the acceleration-structure and ray-query extensions; the calls below then make nothing.
		virtual bool SupportsRayQuery() const { return false; }
		/// Builds a bottom level from triangle geometries, before any work submitted after the call (on the device's transient commands: loop thread). Its buffers may be destroyed afterwards. Invalid where ray queries are unsupported or the geometry is refused (logged).
		virtual AccelerationStructureHandle CreateBottomLevel(std::span<const BottomLevelGeometry> geometries, const char* debugName)
		{
			(void)geometries;
			(void)debugName;
			return {};
		}
		/// A bottom level for geometry that moves (a skinned mesh's vertices): sized for `geometries`' counts and built by CommandList::BuildBottomLevel, which must run before any top level names it in a frame. Loop thread.
		virtual AccelerationStructureHandle CreateDynamicBottomLevel(std::span<const BottomLevelGeometry> geometries, const char* debugName)
		{
			(void)geometries;
			(void)debugName;
			return {};
		}
		/// A top level for up to `maxInstances` instances, empty until CommandList::BuildTopLevel builds it. Loop thread.
		virtual AccelerationStructureHandle CreateTopLevel(uint32_t maxInstances, const char* debugName)
		{
			(void)maxInstances;
			(void)debugName;
			return {};
		}
		/// The address a TopLevelInstance names a bottom level by (0 for an invalid one).
		virtual uint64_t GetBottomLevelAddress(AccelerationStructureHandle bottomLevel)
		{
			(void)bottomLevel;
			return 0;
		}
		/// A buffer's device address, for a shader that reads it by address (GL_EXT_buffer_reference): one made with BufferUsage::AccelerationInput where ray queries are supported; 0 otherwise.
		virtual uint64_t GetBufferAddress(BufferHandle buffer)
		{
			(void)buffer;
			return 0;
		}
		/// Destroys an acceleration structure once the work that may read it has finished (the retire queue). Loop thread.
		virtual void DestroyAccelerationStructure(AccelerationStructureHandle handle) { (void)handle; }
	};

} // namespace hearth::rhi
