#include "hearth/rhi/vulkan/VulkanRhiDevice.h"

#include "hearth/Assert.h"
#include "hearth/Log.h"
#include "hearth/Zone.h"

#include <algorithm>
#include <vector>

// Acceleration structures for ray queries. A bottom level holds a mesh's
// triangles and is built once, on the device's transient commands; a top
// level holds instances of bottom levels and is rebuilt on a command list
// (each frame, typically) from an instance buffer the program writes. Ray
// queries trace top levels, which the global set's binding 2 names by index.
// What a command list builds (a dynamic bottom level, a top level) is made
// updatable, so a build may refit the last one instead.

namespace hearth::rhi {

	namespace {

		// Every stage a shader can read an acceleration structure in, and
		// every stage a build's inputs can be written by.
		constexpr VkPipelineStageFlags2 kShaderStages = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
			| VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;

		void MemoryBarrier(VkCommandBuffer commandBuffer, VkPipelineStageFlags2 srcStages, VkAccessFlags2 srcAccess, VkPipelineStageFlags2 dstStages,
			VkAccessFlags2 dstAccess)
		{
			VkMemoryBarrier2 barrier{};
			barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
			barrier.srcStageMask = srcStages;
			barrier.srcAccessMask = srcAccess;
			barrier.dstStageMask = dstStages;
			barrier.dstAccessMask = dstAccess;
			VkDependencyInfo dependency{};
			dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
			dependency.memoryBarrierCount = 1;
			dependency.pMemoryBarriers = &barrier;
			vkCmdPipelineBarrier2(commandBuffer, &dependency);
		}

		// A command list's builds: quick to build (they run every frame), and
		// updatable (a refit). Every build of a structure, and its creation's
		// size query, takes the same flags.
		constexpr VkBuildAccelerationStructureFlagsKHR kCommandListBuildFlags =
			VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;

	} // namespace

	bool VulkanRhiDevice::NoteAccelerationBuild(AccelerationStructureHandle handle, std::span<const uint32_t> shape, AccelerationBuild how)
	{
		std::unique_lock lock(m_AccelerationStructures.Mutex);
		VulkanAccelerationStructure* structure = m_AccelerationStructures.GetResolvableNoLock(handle);
		if (!structure)
			return false;
		const bool refit = how == AccelerationBuild::Refit && !structure->BuiltShape.empty()
			&& std::equal(shape.begin(), shape.end(), structure->BuiltShape.begin(), structure->BuiltShape.end());
		structure->BuiltShape.assign(shape.begin(), shape.end());
		return refit;
	}

	bool VulkanRhiDevice::CreateAccelerationBuffer(uint64_t size, VkBufferUsageFlags usage, uint64_t alignment, VkBuffer& buffer, VmaAllocation& allocation,
		uint64_t& address, const char* debugName)
	{
		VkBufferCreateInfo info{};
		info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
		info.size = std::max<uint64_t>(size, 1);
		info.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
		info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
		VmaAllocationCreateInfo allocationInfo{};
		allocationInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;
		if (vmaCreateBufferWithAlignment(m_Vulkan.GetAllocator(), &info, &allocationInfo, std::max<uint64_t>(alignment, 1), &buffer, &allocation, nullptr) != VK_SUCCESS)
		{
			HEARTH_LOG_ERROR(::hearth::LogVulkan, "'{}': could not allocate {} bytes for an acceleration structure", debugName ? debugName : "", size);
			buffer = VK_NULL_HANDLE;
			allocation = VK_NULL_HANDLE;
			return false;
		}
		m_Vulkan.SetObjectName(VK_OBJECT_TYPE_BUFFER, (uint64_t)buffer, debugName ? debugName : "Acceleration Structure Buffer");
		VkBufferDeviceAddressInfo addressInfo{};
		addressInfo.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
		addressInfo.buffer = buffer;
		address = vkGetBufferDeviceAddress(m_Vulkan.GetDevice(), &addressInfo);
		return true;
	}

	uint64_t VulkanRhiDevice::BufferDeviceAddress(BufferHandle handle) const
	{
		std::shared_lock lock(m_Buffers.Mutex);
		const VulkanBuffer* buffer = m_Buffers.GetResolvableNoLock(handle);
		if (!buffer || !buffer->HasDeviceAddress())
			return 0;
		VkBufferDeviceAddressInfo addressInfo{};
		addressInfo.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
		addressInfo.buffer = buffer->GetHandle();
		return vkGetBufferDeviceAddress(m_Vulkan.GetDevice(), &addressInfo);
	}

	bool VulkanRhiDevice::MakeTriangleGeometries(std::span<const BottomLevelGeometry> geometries, const char* name,
		std::vector<VkAccelerationStructureGeometryKHR>& vkGeometries, std::vector<VkAccelerationStructureBuildRangeInfoKHR>& ranges,
		std::vector<uint32_t>& primitiveCounts) const
	{
		vkGeometries.clear();
		ranges.clear();
		primitiveCounts.clear();
		vkGeometries.reserve(geometries.size());
		for (const BottomLevelGeometry& geometry : geometries)
		{
			const uint64_t vertices = BufferDeviceAddress(geometry.Vertices);
			const uint64_t indices = BufferDeviceAddress(geometry.Indices);
			if (vertices == 0 || indices == 0 || geometry.VertexCount == 0 || geometry.IndexCount < 3 || geometry.IndexCount % 3 != 0
				|| geometry.VertexStride < 12 || geometry.IndexOffset % 4 != 0)
			{
				HEARTH_LOG_ERROR(::hearth::LogVulkan,
					"'{}': a geometry is refused (its buffers need BufferUsage::AccelerationInput; at least one triangle of 32-bit indices, aligned; a stride of 12 bytes or more)",
					name);
				return false;
			}
			VkAccelerationStructureGeometryKHR vkGeometry{};
			vkGeometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
			vkGeometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
			vkGeometry.flags = geometry.Opaque ? VK_GEOMETRY_OPAQUE_BIT_KHR : VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR;
			VkAccelerationStructureGeometryTrianglesDataKHR& triangles = vkGeometry.geometry.triangles;
			triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
			triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
			triangles.vertexData.deviceAddress = vertices + geometry.VertexOffset;
			triangles.vertexStride = geometry.VertexStride;
			triangles.maxVertex = geometry.VertexCount - 1;
			triangles.indexType = VK_INDEX_TYPE_UINT32;
			triangles.indexData.deviceAddress = indices + geometry.IndexOffset;
			vkGeometries.push_back(vkGeometry);
			VkAccelerationStructureBuildRangeInfoKHR range{};
			range.primitiveCount = geometry.IndexCount / 3;
			ranges.push_back(range);
			primitiveCounts.push_back(range.primitiveCount);
		}
		return true;
	}

	AccelerationStructureHandle VulkanRhiDevice::CreateBottomLevel(std::span<const BottomLevelGeometry> geometries, const char* debugName)
	{
		HEARTH_ZONE_FUNCTION();
		if (!SupportsRayQuery() || geometries.empty())
			return {};
		const char* name = debugName ? debugName : "Bottom Level";

		std::vector<VkAccelerationStructureGeometryKHR> vkGeometries;
		std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges;
		std::vector<uint32_t> primitiveCounts;
		if (!MakeTriangleGeometries(geometries, name, vkGeometries, ranges, primitiveCounts))
			return {};

		VkAccelerationStructureBuildGeometryInfoKHR build{};
		build.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
		build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
		build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
		build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
		build.geometryCount = (uint32_t)vkGeometries.size();
		build.pGeometries = vkGeometries.data();
		VkAccelerationStructureBuildSizesInfoKHR sizes{};
		sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
		vkGetAccelerationStructureBuildSizesKHR(m_Vulkan.GetDevice(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build, primitiveCounts.data(), &sizes);

		auto structure = std::make_unique<VulkanAccelerationStructure>();
		uint64_t storageAddress = 0;
		if (!CreateAccelerationBuffer(sizes.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, 256, structure->Buffer,
				structure->Allocation, storageAddress, name))
			return {};
		VkBuffer scratch = VK_NULL_HANDLE;
		VmaAllocation scratchAllocation = VK_NULL_HANDLE;
		uint64_t scratchAddress = 0;
		if (!CreateAccelerationBuffer(sizes.buildScratchSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, m_Vulkan.GetAccelerationScratchAlignment(), scratch,
				scratchAllocation, scratchAddress, "Bottom Level Build Scratch"))
		{
			vmaDestroyBuffer(m_Vulkan.GetAllocator(), structure->Buffer, structure->Allocation);
			return {};
		}

		VkAccelerationStructureCreateInfoKHR create{};
		create.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
		create.buffer = structure->Buffer;
		create.size = sizes.accelerationStructureSize;
		create.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
		VulkanCheckResult(vkCreateAccelerationStructureKHR(m_Vulkan.GetDevice(), &create, nullptr, &structure->Handle), "vkCreateAccelerationStructureKHR",
			__FILE__, __LINE__);
		m_Vulkan.SetObjectName(VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR, (uint64_t)structure->Handle, name);

		build.dstAccelerationStructure = structure->Handle;
		build.scratchData.deviceAddress = scratchAddress;
		const VkAccelerationStructureBuildRangeInfoKHR* rangePointer = ranges.data();
		VkCommandBuffer commandBuffer = m_Vulkan.BeginSingleTimeCommands();
		// The geometry's uploads (earlier transfers on the same commands or
		// queue) before the build reads them; the build before any later
		// build or shader reads the structure.
		MemoryBarrier(commandBuffer, VK_PIPELINE_STAGE_2_TRANSFER_BIT | kShaderStages, VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
			VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT);
		vkCmdBuildAccelerationStructuresKHR(commandBuffer, 1, &build, &rangePointer);
		MemoryBarrier(commandBuffer, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
			VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | kShaderStages, VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
		m_Vulkan.EndSingleTimeCommands(commandBuffer);
		// The scratch outlives the build: an open upload batch frees it once
		// the batch's submission has passed, else the commands above have
		// already finished.
		if (!m_Vulkan.BatchRetireStaging(scratch, scratchAllocation))
			vmaDestroyBuffer(m_Vulkan.GetAllocator(), scratch, scratchAllocation);

		VkAccelerationStructureDeviceAddressInfoKHR addressInfo{};
		addressInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
		addressInfo.accelerationStructure = structure->Handle;
		structure->Address = vkGetAccelerationStructureDeviceAddressKHR(m_Vulkan.GetDevice(), &addressInfo);

		AccelerationStructureHandle handle = m_AccelerationStructures.Acquire();
		m_AccelerationStructures.Publish(handle, std::move(structure));
		return handle;
	}

	AccelerationStructureHandle VulkanRhiDevice::CreateDynamicBottomLevel(std::span<const BottomLevelGeometry> geometries, const char* debugName)
	{
		HEARTH_ZONE_FUNCTION();
		if (!SupportsRayQuery() || geometries.empty())
			return {};
		const char* name = debugName ? debugName : "Dynamic Bottom Level";
		std::vector<VkAccelerationStructureGeometryKHR> vkGeometries;
		std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges;
		std::vector<uint32_t> primitiveCounts;
		if (!MakeTriangleGeometries(geometries, name, vkGeometries, ranges, primitiveCounts))
			return {};
		VkAccelerationStructureBuildGeometryInfoKHR build{};
		build.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
		build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
		build.flags = kCommandListBuildFlags;
		build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
		build.geometryCount = (uint32_t)vkGeometries.size();
		build.pGeometries = vkGeometries.data();
		VkAccelerationStructureBuildSizesInfoKHR sizes{};
		sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
		vkGetAccelerationStructureBuildSizesKHR(m_Vulkan.GetDevice(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build, primitiveCounts.data(), &sizes);

		auto structure = std::make_unique<VulkanAccelerationStructure>();
		structure->Dynamic = true;
		structure->PrimitiveCounts = primitiveCounts;
		for (const BottomLevelGeometry& geometry : geometries)
			structure->VertexCounts.push_back(geometry.VertexCount);
		uint64_t storageAddress = 0;
		if (!CreateAccelerationBuffer(sizes.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, 256, structure->Buffer,
				structure->Allocation, storageAddress, name))
			return {};
		if (!CreateAccelerationBuffer(std::max(sizes.buildScratchSize, sizes.updateScratchSize), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
				m_Vulkan.GetAccelerationScratchAlignment(), structure->Scratch, structure->ScratchAllocation, structure->ScratchAddress,
				"Dynamic Bottom Level Build Scratch"))
		{
			vmaDestroyBuffer(m_Vulkan.GetAllocator(), structure->Buffer, structure->Allocation);
			return {};
		}
		VkAccelerationStructureCreateInfoKHR create{};
		create.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
		create.buffer = structure->Buffer;
		create.size = sizes.accelerationStructureSize;
		create.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
		VulkanCheckResult(vkCreateAccelerationStructureKHR(m_Vulkan.GetDevice(), &create, nullptr, &structure->Handle), "vkCreateAccelerationStructureKHR",
			__FILE__, __LINE__);
		m_Vulkan.SetObjectName(VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR, (uint64_t)structure->Handle, name);
		VkAccelerationStructureDeviceAddressInfoKHR addressInfo{};
		addressInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
		addressInfo.accelerationStructure = structure->Handle;
		structure->Address = vkGetAccelerationStructureDeviceAddressKHR(m_Vulkan.GetDevice(), &addressInfo);

		AccelerationStructureHandle handle = m_AccelerationStructures.Acquire();
		m_AccelerationStructures.Publish(handle, std::move(structure));
		return handle;
	}

	AccelerationStructureHandle VulkanRhiDevice::CreateTopLevel(uint32_t maxInstances, const char* debugName)
	{
		HEARTH_ZONE_FUNCTION();
		if (!SupportsRayQuery() || maxInstances == 0)
			return {};
		const char* name = debugName ? debugName : "Top Level";

		VkAccelerationStructureGeometryKHR geometry{};
		geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
		geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
		geometry.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
		VkAccelerationStructureBuildGeometryInfoKHR build{};
		build.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
		build.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
		build.flags = kCommandListBuildFlags;
		build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
		build.geometryCount = 1;
		build.pGeometries = &geometry;
		VkAccelerationStructureBuildSizesInfoKHR sizes{};
		sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
		vkGetAccelerationStructureBuildSizesKHR(m_Vulkan.GetDevice(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build, &maxInstances, &sizes);

		auto structure = std::make_unique<VulkanAccelerationStructure>();
		structure->TopLevel = true;
		structure->MaxInstances = maxInstances;
		uint64_t storageAddress = 0;
		if (!CreateAccelerationBuffer(sizes.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, 256, structure->Buffer,
				structure->Allocation, storageAddress, name))
			return {};
		if (!CreateAccelerationBuffer(std::max(sizes.buildScratchSize, sizes.updateScratchSize), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
				m_Vulkan.GetAccelerationScratchAlignment(), structure->Scratch, structure->ScratchAllocation, structure->ScratchAddress, "Top Level Build Scratch"))
		{
			vmaDestroyBuffer(m_Vulkan.GetAllocator(), structure->Buffer, structure->Allocation);
			return {};
		}
		VkAccelerationStructureCreateInfoKHR create{};
		create.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
		create.buffer = structure->Buffer;
		create.size = sizes.accelerationStructureSize;
		create.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
		VulkanCheckResult(vkCreateAccelerationStructureKHR(m_Vulkan.GetDevice(), &create, nullptr, &structure->Handle), "vkCreateAccelerationStructureKHR",
			__FILE__, __LINE__);
		m_Vulkan.SetObjectName(VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR, (uint64_t)structure->Handle, name);
		VkAccelerationStructureDeviceAddressInfoKHR addressInfo{};
		addressInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
		addressInfo.accelerationStructure = structure->Handle;
		structure->Address = vkGetAccelerationStructureDeviceAddressKHR(m_Vulkan.GetDevice(), &addressInfo);

		// Its index in binding 2: a fresh one, or one whose last structure's
		// retire has freed (no pending work names it), so every slot's set
		// takes the write now.
		{
			std::lock_guard lock(m_DescriptorLogMutex);
			if (!m_FreeAccelerationIndices.empty())
			{
				structure->DescriptorIndex = m_FreeAccelerationIndices.back();
				m_FreeAccelerationIndices.pop_back();
			}
			else if (m_NextAccelerationIndex < kBindlessAccelerationStructures)
				structure->DescriptorIndex = m_NextAccelerationIndex++;
			if (structure->DescriptorIndex == ~0u)
			{
				HEARTH_LOG_ERROR(::hearth::LogVulkan, "'{}': the {} top levels' descriptors are all in use", name, kBindlessAccelerationStructures);
				vkDestroyAccelerationStructureKHR(m_Vulkan.GetDevice(), structure->Handle, nullptr);
				vmaDestroyBuffer(m_Vulkan.GetAllocator(), structure->Buffer, structure->Allocation);
				vmaDestroyBuffer(m_Vulkan.GetAllocator(), structure->Scratch, structure->ScratchAllocation);
				return {};
			}
			VkWriteDescriptorSetAccelerationStructureKHR accelerationWrite{};
			accelerationWrite.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
			accelerationWrite.accelerationStructureCount = 1;
			accelerationWrite.pAccelerationStructures = &structure->Handle;
			VkWriteDescriptorSet writes[VulkanDevice::TotalFrameSlots]{};
			for (uint32_t slot = 0; slot < VulkanDevice::TotalFrameSlots; ++slot)
			{
				writes[slot].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
				writes[slot].pNext = &accelerationWrite;
				writes[slot].dstSet = m_GlobalSets[slot];
				writes[slot].dstBinding = kBindingAccelerationStructures;
				writes[slot].dstArrayElement = structure->DescriptorIndex;
				writes[slot].descriptorCount = 1;
				writes[slot].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
			}
			vkUpdateDescriptorSets(m_Vulkan.GetDevice(), VulkanDevice::TotalFrameSlots, writes, 0, nullptr);
		}

		AccelerationStructureHandle handle = m_AccelerationStructures.Acquire();
		m_AccelerationStructures.Publish(handle, std::move(structure));
		return handle;
	}

	uint64_t VulkanRhiDevice::GetBottomLevelAddress(AccelerationStructureHandle bottomLevel)
	{
		const VulkanAccelerationStructure* structure = m_AccelerationStructures.Get(bottomLevel);
		return structure && !structure->TopLevel ? structure->Address : 0;
	}

	bool VulkanRhiDevice::ResolveAccelerationStructure(AccelerationStructureHandle handle, VulkanAccelerationStructure& out) const
	{
		std::shared_lock lock(m_AccelerationStructures.Mutex);
		const VulkanAccelerationStructure* structure = m_AccelerationStructures.GetResolvableNoLock(handle);
		if (!structure)
			return false;
		out = *structure;
		return true;
	}

	void VulkanRhiDevice::DestroyAccelerationStructure(AccelerationStructureHandle handle)
	{
		VulkanAccelerationStructure* structure = m_AccelerationStructures.BeginRetire(handle);
		HEARTH_ASSERT(structure, "destroying an invalid/stale acceleration structure");
		if (!structure)
			return;
		RetireEntry entry;
		entry.Kind_ = RetireEntry::Kind::AccelerationStructure;
		entry.AccelerationStructure = structure->Handle;
		entry.AccelerationSlot = handle;
		entry.Buffer = structure->Buffer;
		entry.Allocation = structure->Allocation;
		entry.ScratchBuffer = structure->Scratch;
		entry.ScratchAllocation = structure->ScratchAllocation;
		entry.AccelerationIndex = structure->DescriptorIndex;
		QueueRetire(std::move(entry));
	}

	bool VulkanCommandList::BuildBottomLevel(AccelerationStructureHandle bottomLevel, std::span<const BottomLevelGeometry> geometries, AccelerationBuild how)
	{
		if (!m_Device->SupportsRayQuery())
			return false;
		VulkanRhiDevice::VulkanAccelerationStructure resolved;
		const bool found = m_Device->ResolveAccelerationStructure(bottomLevel, resolved);
		HEARTH_ASSERT(found && resolved.Dynamic, "BuildBottomLevel on something other than a live dynamic bottom level");
		std::vector<VkAccelerationStructureGeometryKHR> vkGeometries;
		std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges;
		std::vector<uint32_t> primitiveCounts;
		if (!found || !resolved.Dynamic || !m_Device->MakeTriangleGeometries(geometries, "BuildBottomLevel", vkGeometries, ranges, primitiveCounts))
			return false;
		// The sizes were fixed at creation: the same geometries, no more
		// triangles or vertices each.
		bool fits = primitiveCounts.size() == resolved.PrimitiveCounts.size() && geometries.size() == resolved.VertexCounts.size();
		for (size_t i = 0; fits && i < primitiveCounts.size(); ++i)
			fits = primitiveCounts[i] <= resolved.PrimitiveCounts[i] && geometries[i].VertexCount <= resolved.VertexCounts[i];
		HEARTH_ASSERT(fits, "BuildBottomLevel with more geometries, triangles or vertices than its creation");
		if (!fits)
		{
			HEARTH_LOG_ERROR(::hearth::LogVulkan, "BuildBottomLevel: refused (more geometries, triangles or vertices than the bottom level was made for)");
			return false;
		}
		// (A refit's triangles, vertices and flags are the last build's.)
		std::vector<uint32_t> shape;
		shape.reserve(geometries.size() * 3);
		for (size_t i = 0; i < geometries.size(); ++i)
		{
			shape.push_back(primitiveCounts[i]);
			shape.push_back(geometries[i].VertexCount);
			shape.push_back(geometries[i].Opaque ? 1u : 0u);
		}
		const bool refit = m_Device->NoteAccelerationBuild(bottomLevel, shape, how);
		VkAccelerationStructureBuildGeometryInfoKHR build{};
		build.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
		build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
		build.flags = kCommandListBuildFlags;
		build.mode = refit ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
		build.srcAccelerationStructure = refit ? resolved.Handle : VK_NULL_HANDLE;
		build.dstAccelerationStructure = resolved.Handle;
		build.geometryCount = (uint32_t)vkGeometries.size();
		build.pGeometries = vkGeometries.data();
		build.scratchData.deviceAddress = resolved.ScratchAddress;
		const VkAccelerationStructureBuildRangeInfoKHR* rangePointer = ranges.data();
		// The vertices' writes (a skinning dispatch, a copy) and every
		// earlier use of the structure and its scratch before the build;
		// the build before later builds (a top level) and rays.
		MemoryBarrier(m_CommandBuffer, VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_HOST_BIT | kShaderStages | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
			VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_HOST_WRITE_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR
				| VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
			VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
			VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT);
		vkCmdBuildAccelerationStructuresKHR(m_CommandBuffer, 1, &build, &rangePointer);
		MemoryBarrier(m_CommandBuffer, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
			VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | kShaderStages, VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
		return true;
	}

	void VulkanCommandList::BuildTopLevel(AccelerationStructureHandle topLevel, BufferHandle instances, uint64_t offset, uint32_t count, AccelerationBuild how)
	{
		if (!m_Device->SupportsRayQuery())
			return;
		VulkanRhiDevice::VulkanAccelerationStructure resolved;
		const VulkanRhiDevice::VulkanAccelerationStructure* structure =
			m_Device->ResolveAccelerationStructure(topLevel, resolved) ? &resolved : nullptr;
		const uint64_t instanceAddress = m_Device->BufferDeviceAddress(instances);
		HEARTH_ASSERT(structure && structure->TopLevel, "BuildTopLevel on something other than a live top level");
		HEARTH_ASSERT(instanceAddress != 0, "BuildTopLevel's instances need a buffer made with BufferUsage::AccelerationInput");
		HEARTH_ASSERT(offset % 16 == 0, "BuildTopLevel's instances start on a 16-byte boundary");
		if (!structure || !structure->TopLevel || instanceAddress == 0 || offset % 16 != 0)
		{
			HEARTH_LOG_ERROR(::hearth::LogVulkan, "BuildTopLevel: refused (not a live top level, instances without BufferUsage::AccelerationInput, or an offset off 16 bytes)");
			return;
		}
		if (count > structure->MaxInstances)
		{
			HEARTH_LOG_ERROR(::hearth::LogVulkan, "BuildTopLevel: {} instances for a top level of {} (clamped)", count, structure->MaxInstances);
			count = structure->MaxInstances;
		}

		VkAccelerationStructureGeometryKHR geometry{};
		geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
		geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
		geometry.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
		geometry.geometry.instances.data.deviceAddress = instanceAddress + offset;
		const uint32_t shape[] = { count };
		const bool refit = m_Device->NoteAccelerationBuild(topLevel, shape, how);
		VkAccelerationStructureBuildGeometryInfoKHR build{};
		build.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
		build.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
		build.flags = kCommandListBuildFlags;
		build.mode = refit ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
		build.srcAccelerationStructure = refit ? structure->Handle : VK_NULL_HANDLE;
		build.dstAccelerationStructure = structure->Handle;
		build.geometryCount = 1;
		build.pGeometries = &geometry;
		build.scratchData.deviceAddress = structure->ScratchAddress;
		VkAccelerationStructureBuildRangeInfoKHR range{};
		range.primitiveCount = count;
		const VkAccelerationStructureBuildRangeInfoKHR* rangePointer = &range;

		// The instances' writes (a compute pass, a copy, the host) and every
		// earlier read of the structure (the previous frame's rays) and use
		// of its scratch before the build; the build before later rays.
		MemoryBarrier(m_CommandBuffer, VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_HOST_BIT | kShaderStages | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
			VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_HOST_WRITE_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR
				| VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
			VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
			VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT);
		vkCmdBuildAccelerationStructuresKHR(m_CommandBuffer, 1, &build, &rangePointer);
		MemoryBarrier(m_CommandBuffer, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR, kShaderStages,
			VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
	}

} // namespace hearth::rhi
