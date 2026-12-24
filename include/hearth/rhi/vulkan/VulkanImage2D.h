#pragma once

#include "hearth/rhi/vulkan/VulkanCommon.h"
#include "hearth/rhi/Device.h"

#include <cstdint>
#include <span>
#include <vector>

namespace hearth::rhi {

	class VulkanRhiDevice;

	inline VkImageViewType ToVkImageViewType(TextureDimension dimension)
	{
		switch (dimension)
		{
		case TextureDimension::Cube: return VK_IMAGE_VIEW_TYPE_CUBE;
		case TextureDimension::Texture2DArray: return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
		case TextureDimension::CubeArray: return VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
		case TextureDimension::Texture3D: return VK_IMAGE_VIEW_TYPE_3D;
		default: return VK_IMAGE_VIEW_TYPE_2D;
		}
	}

	// How a Vulkan format's texels are laid out (rhi::BlockOf); no bytes for
	// one the RHI has no format for.
	FormatBlock BlockOf(VkFormat format);

	// A sampled 2D image in the global bindless set: RGBA8 (the one
	// four-channel format every conformant driver supports; three-channel
	// formats are optional), with a full mip chain built by blits, or a
	// baked chain (RGBA8 or block-compressed) uploaded level by level, or a
	// render target of any format,
	// or a layered image (a cube, or a colour target with a mip chain) or a
	// volume of any colour format whose subresources are written one at a
	// time.
	// Its destruction is deferred through the device's retire queue, so an
	// in-flight frame may still sample it.
	class VulkanImage2D
	{
	public:
		// Zero-filled (a texture filled later through SetData).
		VulkanImage2D(VulkanRhiDevice& rhiDevice, uint32_t width, uint32_t height, bool srgb = false);
		// From its RGBA8 pixels (width * height * 4 bytes), the mip chain
		// built from them.
		VulkanImage2D(VulkanRhiDevice& rhiDevice, uint32_t width, uint32_t height, std::span<const uint8_t> rgba8, bool srgb = false);

		// A graph-transient RENDER TARGET - the image is created with the
		// requested format + colour/depth-attachment usage (+ SAMPLED, so
		// the lighting/post passes read it back), never uploaded. The
		// bindless entry is written for the format's own view (a nearest
		// sampler for depth targets - depth must never be linearly
		// filtered).
		VulkanImage2D(VulkanRhiDevice& rhiDevice, uint32_t width, uint32_t height, VkFormat format, bool depthTarget);
		// A layered image: `mipCount` levels of `layers` layers (`cube`: six
		// per cube - a cube, or a cube array), with exactly `usage`'s uses
		// (sampled always; a colour or a depth attachment, copies, storage).
		// It is transitioned to SHADER_READ_ONLY at creation, so it can be
		// sampled, uploaded to (UploadSubresource) or rendered into through
		// a view at once; its contents are undefined until written. Its
		// default view is the whole image (a cube, a cube array, a 2D array
		// or a 2D texture) and its sampler is trilinear and clamped over
		// every level (nearest for depth). A `depth` above one makes a 3D
		// image of one layer instead (no cube, no attachment), seen as a 3D
		// texture.
		VulkanImage2D(VulkanRhiDevice& rhiDevice, uint32_t width, uint32_t height, VkFormat format, uint32_t mipCount, uint32_t layers, bool cube,
			TextureUsage usage, uint32_t depth = 1);
		// Baked mip chain upload - every level
		// already has correct pixel data; this only issues one
		// buffer-to-image copy per level, no vkCmdBlitImage chain at all.
		// A firstMipCount of 0 (or >= the chain length) uploads the whole
		// chain; otherwise the coarse prefix uploads and every finer level
		// is filled by upscaling the finest resident level.
		VulkanImage2D(VulkanRhiDevice& rhiDevice, uint32_t width, uint32_t height, const std::vector<std::vector<uint8_t>>& mipLevels, uint32_t firstMipCount = 0,
			VkFormat format = VK_FORMAT_R8G8B8A8_UNORM);
		~VulkanImage2D();
		VulkanImage2D(const VulkanImage2D&) = delete;
		VulkanImage2D& operator=(const VulkanImage2D&) = delete;

		// Queues the image, its views and their bindless entries on the
		// retire queue now; the handles stay readable (a record of a frame
		// in flight resolves them) until the queue frees them, and the
		// destructor queues nothing more.
		void QueueDestruction();

		uint32_t GetWidth() const { return m_Width; }
		uint32_t GetHeight() const { return m_Height; }
		// A 3D image's slices at level 0 (1 for every other image).
		uint32_t GetVolumeDepth() const { return m_VolumeDepth; }

		// The whole image's RGBA8 pixels; the mip chain is rebuilt. A
		// block-compressed image takes its first level alone.
		void SetData(const void* data, uint32_t size);

		void UpdateBakedMips(uint32_t width, uint32_t height, const std::vector<std::vector<uint8_t>>& mipLevels);

		// Single-level in-place upload (the streaming follow-up batch).
		// Whole-image SHADER_READ -> TRANSFER_DST, one copy, whole image
		// back - the whole-image layout tracker stays true at every frame
		// boundary.
		void UploadMipLevel(uint32_t level, const std::vector<uint8_t>& pixels);
		// One mip of one layer, in tight rows of the image's format (a 3D
		// image's level: every slice, in order): that subresource
		// SHADER_READ -> TRANSFER_DST, the copy, and back. The image must be
		// sampled (not a plain render target, whose layouts the render graph
		// owns).
		void UploadSubresource(uint32_t mip, uint32_t layer, const void* data, uint64_t size);
		// A rectangle of one mip of one layer of a 2D image (tight rows),
		// the same transitions as UploadSubresource; the rest of the level
		// keeps its texels.
		void UploadRegion(uint32_t mip, uint32_t layer, uint32_t x, uint32_t y, uint32_t width, uint32_t height, const void* data, uint64_t size);
		// Whole levels of another sampled image of the same format, layers
		// and level sizes, copied on the GPU (Device::CopyTextureLevels,
		// which checks them); both stay sampled.
		void CopyLevelsFrom(const VulkanImage2D& source, uint32_t sourceMip, uint32_t mip, uint32_t mipCount);

		uint32_t GetMipLevels() const { return m_MipLevels; }
		uint32_t GetLayers() const { return m_Layers; }
		bool IsCube() const { return m_Cube; }
		// How the default view samples.
		TextureDimension GetViewDimension() const { return m_ViewDimension; }
		bool IsDepth() const { return m_Depth; }
		/// Whether the image can be a copy's source (TextureUsage::CopySrc; only a layered or compressed one can lack it).
		bool IsCopySource() const { return m_CopySource; }
		VkFormat GetFormat() const { return m_Format; }
		// The views made of it (VulkanRhiDevice::CreateTextureView), which
		// must all be gone before it is.
		uint32_t& ViewCount() { return m_ViewCount; }

		VkImageView GetImageView() const { return m_ImageView; }
		VkImage GetImage() const { return m_Image; }
		VkSampler GetSampler() const { return m_Sampler; }
		// Rewrites the image's bindless entries with `sampler` (one of the
		// device's AcquireSampler ones), promising `layout` at draw time;
		// views made afterwards inherit the sampler.
		void SetSampler(VkSampler sampler, VkImageLayout layout);
		VkImageLayout GetCurrentLayout() const { return m_CurrentLayout; }
		// Every subresource from the image's layout to `layout`, now (a
		// one-off submit before the call returns).
		void TransitionAll(VkImageLayout layout, VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess);

		// The image's slot in the global bindless set (assigned at
		// creation, written immediately, recycled through the retire queue).
		uint32_t GetBindlessIndex() const { return m_BindlessIndex; }
		// The `_SRGB` view's own bindless slot (equal to GetBindlessIndex
		// for linear textures - one entry).
		uint32_t GetBindlessIndexSrgb() const { return m_BindlessIndexSrgb; }
		bool IsSrgb() const { return m_Srgb; }
		/// A 2D or 3D image made with TextureUsage::Storage: its first level's slot in the storage-image binding (~0u for any other image).
		uint32_t GetStorageIndex() const { return m_StorageIndex; }
		/// The view the storage-image entry names (its first level; null for an image not made for storage).
		VkImageView GetStorageView() const { return m_StorageView; }

	private:
		// mipCount of 0 means "compute the full chain from width/height"
		// (the non-baked constructors); the baked-mip constructor passes
		// its own mip count explicitly, since that has to match however many
		// levels the cooker actually baked, not whatever a fresh log2
		// computation would produce.
		void CreateImage(uint32_t width, uint32_t height, uint32_t mipCount = 0);
		void CreateImageRenderTarget(uint32_t width, uint32_t height, VkFormat format, bool depthTarget);
		void CreateSampler();
		void AcquireBindlessSlot();
		void UploadAndGenerateMips(const void* pixels);
		// The streaming first promotion - copy the coarse prefix and blit
		// the finest resident level up into every finer level.
		void UploadPrefixAndFillMips(const std::vector<std::vector<uint8_t>>& mipLevels, uint32_t firstMipCount);
		// A staged copy into one subresource's box, between the sampled
		// layout and the transfer layout.
		void Upload(uint32_t mip, uint32_t layer, VkOffset3D offset, VkExtent3D extent, const void* data, uint64_t size);

	private:
		VulkanRhiDevice* m_RhiDevice = nullptr;
		uint32_t m_Width = 0, m_Height = 0;
		uint32_t m_VolumeDepth = 1;
		uint32_t m_MipLevels = 1;
		uint32_t m_Layers = 1;
		bool m_Cube = false;
		bool m_Depth = false;
		bool m_CopySource = true;
		TextureDimension m_ViewDimension = TextureDimension::Texture2D;
		uint32_t m_ViewCount = 0;
		uint32_t m_BindlessIndex = 0;
		uint32_t m_BindlessIndexSrgb = 0;
		uint32_t m_StorageIndex = ~0u;
		bool m_Srgb = false;
		bool m_DestructionQueued = false;

		VkImage m_Image = VK_NULL_HANDLE;
		VmaAllocation m_Allocation = VK_NULL_HANDLE;
		VkImageView m_ImageView = VK_NULL_HANDLE;
		VkImageView m_ImageViewSrgb = VK_NULL_HANDLE;
		VkImageView m_StorageView = VK_NULL_HANDLE;
		VkSampler m_Sampler = VK_NULL_HANDLE;

		VkFormat m_Format = VK_FORMAT_R8G8B8A8_UNORM;
		VkImageLayout m_CurrentLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	};

} // namespace hearth::rhi
