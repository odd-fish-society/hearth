// The debug-marker and debug-group functions take a WGPUStringView by value,
// which the wasm ABI passes as a pointer; emdawnwebgpu's generated signature
// table leaves them out (it cannot spell a struct argument), so on wasm64
// that pointer reached them as a BigInt and makeStringFromStringView threw.
// Their signatures, as the generator would write them for the pointer (after
// library_webgpu.js):
addToLibrary({
  wgpuCommandEncoderInsertDebugMarker__sig: 'vpp',
  wgpuCommandEncoderPushDebugGroup__sig: 'vpp',
  wgpuComputePassEncoderInsertDebugMarker__sig: 'vpp',
  wgpuComputePassEncoderPushDebugGroup__sig: 'vpp',
  wgpuRenderBundleEncoderInsertDebugMarker__sig: 'vpp',
  wgpuRenderBundleEncoderPushDebugGroup__sig: 'vpp',
  wgpuRenderPassEncoderInsertDebugMarker__sig: 'vpp',
  wgpuRenderPassEncoderPushDebugGroup__sig: 'vpp',
});
