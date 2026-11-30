#pragma once

// The WebGPU backend's once-per-process notices of what it cannot do.

namespace hearth::rhi::webgpu::detail {

	void NoteBindlessUnsupported();

} // namespace hearth::rhi::webgpu::detail
