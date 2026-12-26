# Changelog

Each release is an annotated tag (`v0.x.0`, or `v0.x.y` for a release of
fixes only) whose message is the entry below. Versions before 1.0 may change
the API; every entry says what callers need to change.

## Unreleased

Block-compressed textures, level copies between textures, storage textures,
and 3D texture copies to buffers. A caller needs no change; a host that
lists the formats, resource kinds or texture states by number sees the new
values at the end. A streamed texture is made another way: `firstMipCount`,
`UploadTextureMip` and `UpdateTextureBakedMips` are gone, and
`CreateUnwrittenTexture` and `ReplaceTexture` do their work for every
format. A class implementing `rhi::CommandList` adds the `depth` parameter to
its `CopyTextureToBuffer`, and one implementing `rhi::Device` adds
`CopyTextureLevels` and those two. `VulkanImage2D::UploadSubresource` and
`UploadRegion` take no texel size any more: it is the image's format's.

- `rhi::Format` gains `BC7_UNORM`, `BC7_SRGB`, `BC5_UNORM`, `BC4_UNORM`,
  `ASTC_4x4_UNORM` and `ASTC_4x4_SRGB`, sampled and copied only.
  `Device::SupportsFormat` says which the GPU has: the Vulkan device enables
  `textureCompressionBC` and `textureCompressionASTC_LDR` where present, the
  WebGPU one asks for `texture-compression-bc` and
  `texture-compression-astc`. A texture in a format the GPU lacks is not
  made (logged).
- `rhi::BlockOf(Format)` gives a format's `FormatBlock`: the texels and
  bytes of a block (one texel for an uncompressed format), and from them a
  row's and a level's bytes and whether a rectangle is whole blocks. Every
  upload, copy and read of a compressed texture is in tight rows of blocks,
  a level's last row and column whole blocks whatever its size.
- `CreateTextureFromBakedMips` takes the compressed formats. On WebGPU a
  compressed texture's own size is whole blocks (WebGPU's rule).
- `Device::CopyTextureLevels` copies whole levels of one texture into
  another of the same format on the GPU, with the uploads and before any
  work submitted after it: what a texture made again with more or fewer
  levels keeps.
- `Device::ReplaceTexture` puts one texture's image behind another's handle:
  the handle, its bindless entry and its sampler stay, and the old image is
  retired. The size, the levels and the format may differ.
- `Device::CreateUnwrittenTexture` makes a baked chain's texture with levels
  that hold nothing yet, for filling over several frames.
- `Device::CreateTextureFromBakedMips` loses `firstMipCount`, and
  `UploadTextureMip` and `UpdateTextureBakedMips` are gone. They showed the
  coarse levels scaled up inside the full-size image, which no
  block-compressed texture can do and which held the full memory from the
  start. Make a texture of the coarse levels, fill the whole one, and
  replace the first with it.

- `Device::GetVideoMemory` says how much of the GPU's own memory the program
  uses and may use now, other programs' share taken off (`VideoMemory`;
  Vulkan with `VK_EXT_memory_budget`, zeros elsewhere).

- `CommandList::CopyTextureToBuffer` takes `depth`: a 3D texture copies that
  many slices from its first, each `height` rows after the last (Vulkan and
  WebGPU). It defaults to 1, and any other texture copies one slice as
  before; a 3D texture is no longer refused.

- `rhi::ResourceKind::StorageTexture`: a 2D or 3D texture a compute shader
  writes, write-only, at its first level. `ResourceSlot::StorageFormat`
  names the format the shader stores (its format qualifier); the bound
  texture must be made with `TextureUsage::Storage` in that format and
  dimension. WebGPU stores rgba16float, r32float, rgba32float and
  rgba8unorm this way.
- `rhi::TextureState::StorageWrite`: a compute pass's image stores (Vulkan:
  the GENERAL layout); the render graph derives its barriers like any
  state's.
- Vulkan: the global set gains binding 3, an array of storage images
  (`kBindlessStorageImages`, 1024) with its own index space, written,
  tombstoned and recycled like the other bindings. A texture made with
  `TextureUsage::Storage` gets its entry at creation (a view of its first
  level). The device enables `descriptorBindingStorageImageUpdateAfterBind`.
- WebGPU: a storage texture slot is one write-only storage-texture binding
  in group 0; a pipeline is refused over the adapter's per-stage limit.
- `DeviceLimits::StorageTexturesPerStage`.
- Vulkan: a freed storage buffer's tombstone write stays in the descriptor
  log until every slot's set has applied it (it was dropped with the
  buffer's other writes).
- A window's command pools give unused memory back, one pool a frame. A program
  whose passes change in length as things come and go no longer grows for
  minutes.

## 0.24.0

Acceleration structures in the render graph. A caller needs no change; a
`CommandList` implementation outside Hearth sees the new
`BarrierDesc::Accelerations` (and may ignore them without ray tracing).

- `rg::RenderGraph::ImportAccelerationStructure` and `PassBuilder::Read` /
  `Write` overloads take an acceleration structure in an
  `rhi::AccelerationState` (`Build`, `RayQueryRead`): a build is ordered
  before the ray queries that read it and the dependency between them is
  derived (a memory barrier on Vulkan, nothing on WebGPU), and a pass
  resolves the structure through `PassResources::GetAccelerationStructure`.
  The builds keep their own barriers.
- `BarrierDesc` carries `AccelerationBarrier`s; the frame debugger names
  their states.

## 0.23.0

Refits. A caller needs no change; a `CommandList` implementation outside
Hearth that overrides `BuildBottomLevel` or `BuildTopLevel` takes the new
parameter.

- `CommandList::BuildBottomLevel` and `BuildTopLevel` take an
  `AccelerationBuild` (`Rebuild`, the default, or `Refit`). A refit keeps the
  last build's tree and moves its boxes to this build's positions - a skinned
  mesh's new vertices, a top level's moved instances - much cheaper than a
  rebuild; the tree keeps the shape it was built for, so rebuild now and
  then. A refit needs the same triangles and flags, or the same instances
  with none turned on or off; a structure falls back to a rebuild when its
  last build had other counts or it was never built. Whether a build refits
  is decided when it is recorded, so record a structure's builds in the
  order the GPU runs them.
- Dynamic bottom levels and top levels are made updatable
  (`ALLOW_UPDATE`), with a scratch large enough for either build.

## 0.22.1

Fixes. A caller needs no change.

- A Vulkan presenter's publish now waits for the GPU work of the slot's last
  frame as well as its record. A client's `Publish` that wrote the slot's
  host-visible buffers in place could overwrite data that frame's passes were
  still reading while the GPU was the bottleneck, so the images changed with
  the GPU's load. `FrameClient::Publish` may now write in place.

## 0.22.0

Bottom levels rebuilt on a command list. A caller needs no change; a
`Device` or `CommandList` implementation outside Hearth gets the new
members' defaults.

- `Device::CreateDynamicBottomLevel(geometries, name)` sizes a bottom level
  for geometry that moves - a skinned mesh's vertices - and keeps its build
  scratch. `CommandList::BuildBottomLevel(bottomLevel, geometries)` rebuilds
  it from geometries of the same number and no more triangles or vertices
  each (this frame's vertex buffer), ordered after the vertices' writes and
  the structure's earlier uses, and before later builds and rays. It must
  run before any top level built in the same frame names the structure; it
  returns false (and logs) when it refuses, so the caller can hide the
  instances that name it.
- `BottomLevelGeometry`, `TopLevelInstance` and `TopLevelInstanceFlag` are
  declared in `Resources.h` (where `CommandList.h` sees them); `Device.h`
  still includes it.

## 0.21.0

Ray queries. A caller needs no change; a `Device` or `CommandList`
implementation outside Hearth gets the new members' defaults (no ray
queries). `BufferUsage` is 16 bits wide now: code that cast it to 8 bits
must widen the cast.

- `Device::SupportsRayQuery()` is true on a Vulkan device with
  `VK_KHR_acceleration_structure`, `VK_KHR_ray_query` and buffer device
  addresses (enabled where offered); shaders then trace rays with
  `GL_EXT_ray_query` from any stage. WebGPU has none.
- `CreateBottomLevel(geometries, name)` builds triangle geometries (a
  vertex buffer whose vertices start with three floats, 32-bit indices, an
  index range; opaque or alpha-testable) on the device's transient
  commands, before any work submitted after the call; an open upload batch
  takes the build too. `GetBottomLevelAddress` names it in an instance.
- `CreateTopLevel(maxInstances, name)` makes a top level;
  `CommandList::BuildTopLevel(topLevel, instances, offset, count)` rebuilds
  it from `TopLevelInstance` records (Vulkan's 64-byte layout: the
  transform's rows, the custom index and mask, the flags, the bottom
  level's address) written by the host, a copy or a shader. The call
  orders itself after those writes and the earlier rays, and before the
  later ones.
- `BufferUsage::AccelerationInput` marks a build's inputs;
  `Device::GetBufferAddress` gives their address to a shader that reads them
  (`GL_EXT_buffer_reference`), for an alpha test on the hit triangle.
- `ResourceKind::AccelerationStructure` binds a top level: on Vulkan the
  global set's binding 2, an array of 64 present only where ray queries
  are. `DestroyAccelerationStructure` retires a structure like a buffer.

## 0.20.0

High-dynamic-range presentation and per-channel alpha blending. A caller
needs no change; a `Presenter` or `Device` implementation outside Hearth
gets the new members' defaults (standard dynamic range only).

- `Presenter::RequestDisplayOutput(DisplayOutput)` asks for standard
  dynamic range or extended linear sRGB (scRGB: half floats in linear
  sRGB, 1.0 at 80 nits, above 1 brighter); `GetDisplayOutput` reports the
  output the window has and `IsDisplayOutputPending` whether a request
  waits. On Vulkan the swapchain takes R16G16B16A16_SFLOAT in
  `VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT` where the surface offers it
  (`VK_EXT_swapchain_colorspace` is enabled where the loader has it) and
  stays standard otherwise - XWayland, for one, offers no HDR format.
  `TargetFormat` follows the output. The change applies at the end of a
  `Present`, after that frame's record (which it waits for), so a frame's
  clients build and record against one format: a client that makes
  pipelines per format makes them for the new one at the next frame.
  WebGPU and offscreen presenters stay standard.
- `PipelineStateDesc::AlphaBlendSrc` / `AlphaBlendDst` blend the alpha
  channel by its own factors (One and Zero by default, as before): with
  One / One an accumulation target sums its alpha like its colour.
  `PreserveDestinationAlpha` still wins. Vulkan, WebGPU and the pipeline
  cache key carry them.

## 0.19.0

Texture region uploads. A caller needs no change; a `Device` implementation
outside Hearth must implement the new `SetTextureRegion`.

- `Device::SetTextureRegion(texture, mip, layer, x, y, width, height, data,
  size)` writes a rectangle of one mip of one layer of a 2D texture made
  with data (tight rows of the texture's texels) and keeps the rest of the
  level, so a large texture (a terrain's tiles) can be edited in part
  without sending the whole level. On Vulkan it copies through a staging
  buffer between the sampled layout and the transfer layout, as
  `SetTextureSubresource` does; on WebGPU it writes through the queue. A
  rectangle outside the level, the wrong byte count or a 3D texture is
  refused and logged. The bytes reach the texture before any work submitted
  after the call.

## 0.18.0

Sampled 3D textures. Existing callers don't need to change: a texture's
`Depth` defaults to 1, and `TextureDimension`'s values keep their numbers.

- Fixed: on Vulkan, `TextureState::ShaderRead` and `DepthShaderRead`
  covered only the fragment stage, so a compute or vertex shader reading a
  texture an earlier pass wrote was not ordered after the write. Both now
  cover the vertex, fragment and compute stages.
- `TextureDesc::Depth` above 1 makes a 3D (volume) texture on both devices,
  seen as the new `TextureDimension::Texture3D` (appended to the enum; its
  `DimensionName` is "3D"). It is one sampled volume - no cube, no array
  layers, no attachment - created in the sampled state; each mip halves the
  width, the height and the depth, and `SetTextureSubresource(texture, mip,
  0, ...)` writes a level whole: its width x height x depth texels, slice
  after slice. A resource slot of dimension `Texture3D` binds it, filtered
  across slices and levels by the texture's own sampler (clamped, as a
  cube's) or the binding's (a repeating one for a tiling volume): on Vulkan
  the shader declares the bindless array at binding 0 as `sampler3D[]`, on
  WebGPU the slot is `texture_3d<f32>`. A view of a 3D texture is 3D (a
  range of its levels). Texture copies and `ReadTextureAsync` refuse a 3D
  texture.
- On Vulkan, a layered texture's creation and `SetTextureSubresource` now
  hand it to vertex and compute shaders as well as fragment shaders.

## 0.17.0

Indirect draws and dispatches. Implementations of `CommandList` add
`DrawIndirect`, `DrawIndexedIndirect` and `DispatchIndirect`.

- `CommandList::DrawIndirect`, `DrawIndexedIndirect` and `DispatchIndirect`
  read their arguments (the plain forms' arguments, in order) from a buffer
  made with the new `BufferUsage::Indirect`, at a 4-byte-aligned offset: one
  draw per call on both devices. A pass that writes the arguments and the
  pass that reads them declare `BufferState::ComputeWrite` and
  `BufferState::Indirect`, and the render graph puts the barrier between.
  Keep `firstInstance` 0 (WebGPU without `indirect-first-instance` skips
  such a draw silently). A line-fill pipeline refuses an indirect draw on
  WebGPU, whose line emulation needs the counts on the CPU.
- Fixed: on Vulkan, a single-level texture of any format but RGBA8 made
  with `CreateTexture` (with or without initial data) was made RGBA8 - its
  data reinterpreted (a float or single-channel texture read garbage, an
  sRGB colour lost its decode). It is made in its own format now.

## 0.16.1

Docs with Lantern. Existing callers don't need to change.

- The docs are built with Lantern (`docs.cluau`: an overview page and the
  public headers' reference); CI runs `lantern check`, and each release
  attaches the docs database and publishes the site to GitHub Pages.

## 0.16.0

`hearth::App` on both devices, buffers read where they lie, copies at a
row pitch, render areas, and texture slots that cost one descriptor on
Vulkan. Implementations of `Device` add `IsDeviceThread`,
`GetCompletedSubmitValue` and `GetBufferMappedData`;
`CommandList::CopyTextureToBuffer` takes a `rowPitch` (0: tight rows, as
before) and `CommandList::SetDepthBias` is gone (the bias is the
pipeline's); `App::GetDevice` returns an `rhi::Device&` and
`App::GetPresenter` an `rhi::Presenter&`.

- A pass's attachments say whether their results are kept
  (`AttachmentDesc::StoreColor`/`StoreDepth`, default true) and may render
  one rectangle of them (`RenderAreaX/Y/Width/Height`: a cascade or a slice
  of a shadow atlas; empty = the whole attachment).
- The slope-scaled depth bias is part of the pipeline on both devices
  (WebGPU rounds the constant factor to an integer).
- `Format::R32_UINT`: an integer vertex attribute the shader reads as a uint
  (never a texture).
- A shadow slot binds the texture's own comparison sampler when the texture
  was made with one.
- Vulkan `AdoptImageView` takes the bindless slot the owner wrote for the
  view: the adopted handle is then a resource slot as well as a barrier
  target and an attachment (a swapchain's depth, sampled).

- `hearth::App` asks for its device through `rhi::RequestDevice` and makes
  the platform's presenter (Vulkan's `WindowPresenter`, or a
  `WebGpuPresenter` over the page's canvas); `hearth/app` builds for the
  web. `App::Main(desc, start)` is the portable entry: natively it runs to
  the end, in a browser it starts the program once the device is there and
  lets the browser drive the frames. `CreateWindowPresenter` (native only)
  and `WaitForAllRecordIdle` replace reaching into Vulkan's presenter.
- The capture reads back through `Presenter::ReadTargetAsync`, requested
  at `Present 50 app.capture` so it reads that frame (the sidecar's frame
  and hash are unchanged); `EndFrame 100 rhi.poll` delivers it. In a
  browser it goes to the page (`globalThis.hearthCapture`, and the exit
  code to `globalThis.hearthExit`). `kExitNoDevice` (4).
- `BufferUsage::Readback`: a buffer `ReadBufferAsync` reads in place
  (Vulkan: host-read cached memory; WebGPU: a map-read buffer).
- `CopyTextureToBuffer(..., rowPitch)` lands rows at a pitch;
  `DeviceLimits::CopyRowPitchAlignment` (Vulkan 1, WebGPU 256) and
  `rhi::CopyRowPitch`; `DeviceLimits::LineFill`.
- `WindowFrame.h`: `kMaxWindows`, `kTotalFrameSlots`.
- Vulkan resource tables: a texture slot is the texture's entry in the
  combined image-sampler array (binding 0, aliased per dimension and as a
  shadow sampler); a binding naming another sampler gets a pair entry,
  made on first use and retired with the texture. Bindings 2 and 3 (the
  separate images and samplers) are gone, with `kResourceImageBits`.
- `SetBufferData` from a thread other than the WebGPU device's queues the
  bytes for its next submit, in call order (the same guarantee as Vulkan's
  mapped write: visible to work submitted after the call).
- `rhi::IsFilterableFormat`: the colour formats every device filters
  (WebGPU filters neither the 32-bit floats nor the 16-bit normalized
  formats); the WebGPU binding check uses it.
- `WebGpuDevice::AdapterDescription`.
- Vulkan `DestroyTexture` retires the texture's slot like a buffer's: the
  handle is dead to its owner at once but still resolves record-side (its
  image, view and bindless index) until the retire queue frees it, so a
  frame another window published before the destroy records cleanly. The
  owned image is queued beside the slot, so both free at the same drain.
- Vulkan retire entries wait on every live window, not only the main one:
  each is tagged with every window's current frame slot and frees once all
  of them have reset past it (a window closing bumps its slots past every
  tag). A resource shared by windows - the UI's textures - is no longer
  freed under a slower window's frame.
- Every handle type compares with `==`.
- A WebGPU read cancelled by shutdown (a map aborted or its callback
  cancelled) logs at info, not as an error.

## 0.15.0

A texture's own sampler and starting state, streamed textures, and depth
copies through copy states. Implementations of `Device` add
`SetTextureSampler` and `UploadTextureMip`, and `CreateTextureFromBakedMips`
takes a `firstMipCount`; existing callers don't need to change.

- `Device::SetTextureSampler(texture, sampler, sampledIn)` replaces the
  sampler a texture or a view carries - the one a resource binding without
  a sampler uses - and says the state draws sample it in (`ShaderRead`,
  `DepthShaderRead`, or `DepthRead` for a depth texture also bound for
  depth testing). Vulkan rewrites the texture's bindless entry with it and
  that layout; WebGPU binds it as the default, and a comparison sampler
  lets a shadow slot bind the texture without naming one.
- `TextureDesc::InitialState`: the state a new texture is in when
  `CreateTexture` returns (Vulkan moves every subresource there at
  creation; WebGPU tracks no states).
- `CreateTextureFromBakedMips(..., firstMipCount)` uploads only the
  `firstMipCount` coarsest levels and fills every finer one from the
  finest of them (Vulkan filters it up; WebGPU repeats its texels);
  `UploadTextureMip(texture, mip, pixels)` replaces one level in place.
- Barriers take the aspect from the image: a depth texture's
  `TransferSrc`/`TransferDst` transitions are the depth aspect's.
- `ReadTextureAsync`/`ReadBufferAsync` never call back inside the call on
  either device: a refused read fails at the next `Poll` (the WebGPU
  device's `Poll` now delivers those).
- A sampler's anisotropy is capped at the device's limit (16x asked of a
  device that allows less was a validation error).
- Tests: the GPU suite replaces a texture's and a view's sampler, streams a
  texture's levels, copies a depth layer through copy states alone, starts
  a depth texture (and a layered one) in `DepthRead`, and delivers refused
  reads at `Poll`; the web smoke's shadow slot binds the depth through its
  own comparison sampler.

## 0.14.0

One presenter interface for Vulkan and WebGPU, a WebGPU presenter, and a
device request that works the same on both. Programs that include
`WindowPresenter.h` for the client types, use `SwapchainGraph::Extent()`,
`VulkanWindowFrame.h` or `CanvasPresenter` change.

- `hearth/rhi/Presenter.h` holds what a frame's clients see, for every
  device: `FrameClient`, `FrameUpdate`, `FrameRecord`, `SwapchainGraph` and
  the `Presenter` interface (clients, `Present`, `Stop`, the frame slots,
  the target's size and formats, the record and submit waits). The Vulkan
  `WindowPresenter` implements it, its behaviour unchanged.
  `SwapchainGraph::Extent()` gives way to `Width()`/`Height()` (and
  `ColourFormat()`/`DepthFormat()`), and `BeginRendering` takes any
  `CommandList&`.
- `WindowFrame` and `kFramesInFlight` move to `hearth/rhi/WindowFrame.h`
  (`VulkanDevice::FramesInFlight` is the same value).
- `webgpu::WebGpuPresenter`: a canvas's frames (or an offscreen image's)
  through the same client calls, on the browser's main thread. The frame
  slots cycle as on Vulkan, each graph's passes record on loom's workers
  into lists carrying the frame's slot (`WebGpuDevice::CreateFrameCommandList`),
  and the frame submits once; it owns a D32 depth at the target's size.
  `webgpu::CanvasPresenter` is now `webgpu::CanvasSurface`.
- `Presenter::ReadTargetAsync` reads the target the next frame leaves, as
  RGBA8 (on Vulkan an offscreen image; on WebGPU the canvas too).
- `rhi::RequestDevice(DeviceRequest, ready)` (`hearth/rhi/DeviceRequest.h`)
  asks for a device on either backend: Vulkan hands it over before
  returning, WebGPU from the browser's event loop. The request names the
  window or canvas, the application and engine names, the pipeline cache
  file and the debug sinks.
- WebGPU: a label begun outside a compute pass that a dispatch left open
  ends after that pass (it ended inside it, which WebGPU refuses).
- The web smoke sample runs its frames through a `WebGpuPresenter` and
  asks for its device through `rhi::RequestDevice`; it checks the client
  calls' order, the frame slots reaching every pass's list, the passes
  recorded on workers and the canvas depth. `build.sh` compiles loom and
  declares the debug-group functions' signatures that emdawnwebgpu's
  generated table leaves out (on wasm64 they threw).
- Tests: the presenter's GPU cases drive the Vulkan presenter through the
  neutral interface, read its target back with `ReadTargetAsync`, and ask
  for a device through `RequestDevice`.

## 0.13.0

Texture arrays, copies and readbacks on both devices, and WebGPU records
what Vulkan does. Callers that made render targets or reload shaders
change.

- `TextureDesc::Usage` (`TextureUsage`: `Sampled`, `ColorTarget`,
  `DepthTarget`, `CopySrc`, `CopyDst`, `Storage`) replaces the
  `RenderTarget` and `DepthTarget` bools: `RenderTarget = true` is
  `Usage |= TextureUsage::ColorTarget`, `DepthTarget = true` is
  `Usage |= TextureUsage::DepthTarget`. The default (sampled, copied from
  and to) is what a texture was before.
- `TextureDesc::ArrayLayers` makes a 2D array, or with `Cube` a cube array;
  `TextureDimension` gains `Texture2DArray` and `CubeArray` for views and
  resource slots (Vulkan enables `imageCubeArray`; its shaders alias
  `texture2DArray[]` and `textureCubeArray[]` on binding 2). A cube view may
  be any cube of a cube array.
- `CommandList::CopyTexture(src, dst, TextureCopy)` copies a rectangle of
  some layers of one mip. On WebGPU a depth copy of less than a whole
  subresource draws (WebGPU copies depth whole only).
- `Device::ReadTextureAsync(texture, current state, callback)` and
  `ReadBufferAsync(buffer, offset, size, callback)` on both devices, with
  `Device::Poll()` delivering Vulkan's at a frame boundary (WebGPU's arrive
  from the browser). `WebGpuDevice::ReadTextureAsync` gained the state
  argument. `BufferUsage::TransferSrc` makes a buffer readable.
- `AttachmentDesc::DepthClearValue` (default 1) on both devices.
- `Device::SupportsFormat(Format, TextureUsage)`; the WebGPU device asks for
  `texture-formats-tier1` (making `R16G16_UNORM` a render target) and
  `timestamp-query` when the adapter offers them.
- WebGPU: labels are debug groups; timed labels report each label's passes'
  GPU time to a `GpuTimingSink` (`WebGpuDevice::SetGpuTimingSink`); a
  `PolygonFillMode::Line` pipeline draws each triangle's edges as a line
  list; `ReloadShader` swaps WGSL in place and rebuilds every pipeline
  behind its handle.
- `Device::ReloadShader(name, ShaderDesc)` replaces the SPIR-V-only form:
  pass `ShaderDesc{ .Spirv = spirv }`.
- Vulkan: a single-level render target is also a copy destination.
- Tests: the GPU suite samples a 2D array and a cube array, copies a colour
  region and one depth texel, clears depth to 0.25, and reads textures and a
  buffer back asynchronously; the web smoke sample makes the same checks on
  WebGPU (plus line fill, a shader reload, an rg16unorm target with tier1,
  and the timed passes) and reports them in `hearthSmoke.checks`.

## 0.12.0

Resource tables: one way to bind textures, samplers and storage buffers on
both devices. Callers change where they bound resources by hand.

- `hearth/rhi/Resources.h`: a pipeline declares its resources slot by slot
  (`ResourceLayout` on `PipelineStateDesc::Resources` and
  `ComputePipelineDesc::Resources`: `Texture`, `TextureUnfilterable`,
  `ShadowTexture`, `Buffer`, `BufferRW`, `TextureSet`, 2D or cube), and
  `CommandList::SetResources` binds one `ResourceBinding` per slot after
  `BindPipeline`. A binding that does not suit its slot is an error on both
  devices. `Device::ResourceSetCapacity` and `ResourceSetEntry` say how many
  entries a set binds and what a shader receives for one; `GetLimits`
  reports the per-stage limits.
- Vulkan: the bindless set gains a sampled-image array (binding 2, the
  texture's own index) and a sampler array (binding 3) beside the combined
  one, so any texture pairs with any sampler. A slot's index is pushed at
  the layout's `PushOffset`; a texture's packs its image (low 20 bits) and
  its sampler. Samplers come from a cache keyed by their description
  (`VulkanRhiDevice::AcquireSampler`) and live as long as the device:
  `QueueTextureForDestruction` no longer takes a sampler, and a program
  that made its own `VkSampler` for a descriptor gets it from the cache.
- WebGPU: group 0 comes from the resource layout, for compute pipelines
  too (read-write storage buffers included); a texture without a sampler
  of its own binds the one its Vulkan descriptor would name. The device
  asks for the adapter's limits, and a layout over them is refused.
  `webgpu::BindingLayout`, `TextureBinding`, `BindTextures`,
  `BindStorageBuffers` and the `CreatePipeline` overloads taking them are
  gone: describe the same group 0 as a `ResourceLayout` (textures, then
  buffers, keeps the old numbering) and call `SetResources`.
  `CachedTextureGroups` is `CachedResourceGroups`.
- Storage buffers get their bindless index at `CreateBuffer`
  (`Device::GetBindlessIndex(BufferHandle)`); `WriteBindlessBuffer` and
  `AllocateBindlessBufferIndex` are gone.
- The WebGPU device logs the adapter it was given (vendor, architecture,
  device, kind), so a check can tell a GPU from SwiftShader.
- The render graph labels every pass, and a GPU scope's timing carries its
  nesting depth (`GpuPassTiming::Depth`): a frame's GPU time is the sum of
  its depth-0 scopes.
- Tests: the GPU suite binds every slot kind through a resource table (a
  cube, a set and an explicit sampler among them) and runs a compute table
  of a read-only and a read-write buffer; the web smoke sample draws
  through `SetResources`, samples a two-entry set and shows a buffer a
  compute pass wrote (eight cached groups).

## 0.11.0

A WebGPU unfilterable pair reads a depth texture: existing callers don't
need to change.

- WebGPU: a `TextureBindingKind::Unfilterable` pair accepts a depth texture
  (`D32_SFLOAT`), read as its stored values (`texture_2d<f32>` and
  `textureLoad`, WebGPU's unfilterable-float view of `depth32float`) - what
  a pass that copies or inspects depth needs, since WebGPU copies a depth
  texture only whole and a `Depth` pair only compares. It was refused at
  bind. The web smoke sample reads its depth texture back through one (the
  drawn half's 0.25 and the cleared half's 1.0), and caches five texture
  groups.

## 0.10.1

A fix: existing callers don't need to change.

- WebGPU: `ReadTextureAsync` of a 2D view reads the view's level of its
  layer - one face of a cube, one level of a chain. It copied level 0 of
  the texture's first layer whatever the handle named. A cube view is
  refused (logged). The web smoke sample reads its cube's +X face back
  through a view and reports whether the texel is the uploaded one.

## 0.10.0

Cube textures, mip-chained render targets and texture views, on both
devices - what image-based lighting needs. A WebGPU caller of
`webgpu::BindingLayout` changes its texture array (below); nothing else
changes for existing callers.

- `TextureDesc::Cube` makes six square faces (+X -X +Y -Y +Z -Z) sampled as
  one cube (colour formats). A cube, and a render target with `MipLevels`
  > 1, is created in the sampled state, its contents undefined until
  written; its default view is the cube, or every mip (on Vulkan, a
  trilinear clamped sampler over every level).
- `Device::SetTextureSubresource(texture, mip, layer, data, size)` uploads
  one level of one layer in tight rows of the format (`rhi::TexelBytes`);
  on Vulkan only that subresource changes layout.
- `Device::CreateTextureView(texture, TextureViewDesc, name)` makes a texture
  handle of a mip range and a layer range of a texture, 2D or a cube: one
  face's level to render into, a cube of a mip range to sample. On Vulkan
  it has its own bindless entry (a cube through the shaders' `samplerCube`
  alias of the bindless binding) and a barrier on it covers its range; the
  render graph tracks a view apart from its texture. Destroy every view
  before its texture (asserted).
- WebGPU: `webgpu::BindingLayout::Textures` is a span of `TextureBinding
  { Kind, Dimension }` (was `TextureBindingKind`): wrap each kind -
  `{ TextureBindingKind::Depth }` - and give a cube pair
  `TextureDimension::Cube` (`texture_cube<f32>`, `texture_depth_cube`). A
  bound texture's dimension must match its pair. Group 0 takes up to 16
  pairs (WebGPU's default per-stage limit; was 8).
- Tests: the GPU suite uploads a cube's faces, clears one face's level
  through a view and samples the cube and a cube view of that level; the
  web smoke sample does the same through a cube pair.

## 0.9.0

Shadow maps on both devices: comparison samplers, and on WebGPU, depth
textures and storage buffers in a pipeline's group 0. Two Vulkan
`BeginRendering` bugs are fixed. Existing callers don't need to change.

- `SamplerDesc::CompareEnable` and `Compare` make a comparison sampler: a
  sample compares the reference with the texel and returns 1 or 0 (linear
  filtering averages the neighbours' results). `VulkanRhiDevice::GetSampler`
  gives a sampler's Vulkan object, to write into a descriptor with a view.
- `WebGpuDevice::CreatePipeline(desc, webgpu::BindingLayout, name)` lays out
  group 0: texture pairs (`@binding(2i)`, `@binding(2i + 1)`) that are each
  `Filterable` (`texture_2d<f32>` + `sampler`), `Unfilterable` (+ a
  non-filtering sampler, for 32-bit float formats) or `Depth`
  (`texture_depth_2d` + `sampler_comparison`), then read-only storage
  buffers, bound with the new `WebGpuCommandList::BindStorageBuffers`. A
  bind that does not suit its pair (the format, or the sampler's filtering
  or comparison) skips the draw with an error. `CreatePipeline(desc,
  textureCount, name)` is the all-`Filterable` form, as before.
- Vulkan `BeginRendering` now renders one layer (the layer count was 0, a
  validation error for every caller), and a depth-only pass renders over
  its depth attachment (its render area was empty and the GPU hung).
- The web smoke sample draws a depth-only pass and samples it through a
  comparison sampler, its colours from a storage buffer; the GPU suite
  checks a LESS and a GREATER comparison sampler on one depth texel.

## 0.8.0

Hearth builds for the web: a browser platform and a WebGPU device, beside
GLFW and Vulkan, which stay the first tier. Existing callers don't need to
change.

- `Loop::RunFrame` runs one frame, the phases `Run` runs, for a program
  whose frames are driven from outside (a browser's animation callback).
  It returns whether the loop goes on, logs the order on its first call and
  never waits off the frame cap.
- On Kiln's `web` platform (Emscripten, wasm64 with threads; a Kiln 0.8
  workspace declares its tools) the build defines `HEARTH_PLATFORM_WEB`,
  and the platform is the browser through Emscripten's html5 API
  (`Backend::Web`): one window on the page's canvas
  (`Window::CanvasSelector()`), keys by their DOM `code`, the mouse, the
  wheel, focus, pointer lock, CSS cursors and standard-mapping gamepads.
  The clipboard is empty, and the Vulkan surface helpers are not declared.
- On the web the GPU layer is a WebGPU device (`hearth/rhi/webgpu/`, over
  Dawn's webgpu.h for Emscripten, from the host's `emdawnwebgpu` plugin).
  `webgpu::RequestDevice` hands the device over asynchronously; command
  lists record on any thread and `Submit` replays them on the device's
  thread; the timeline completes through the queue's work-done callback,
  and a lost device ends every wait. A `webgpu::CanvasPresenter` hands out
  each frame's canvas texture.
- Shaders can come as WGSL: `ShaderDesc` and `Device::CreateShaderFromDesc`
  (which other devices answer with the SPIR-V). On WebGPU, push constants
  are a storage buffer at `@group(1) @binding(0)`.
- Core WebGPU has no bindless set, so a pipeline made with
  `WebGpuDevice::CreatePipeline(desc, textureCount, name)` samples
  per-draw texture/sampler pairs from group 0, bound by
  `WebGpuCommandList::BindTextures` and cached as bind groups. What the
  device can't honour (shader reload, SPIR-V, labels, timestamps, dynamic
  depth bias) it says once in the log.
- `hearth_web_smoke` (`samples/web_smoke`) is the web build's smoke test:
  the canvas, the device and `RunFrame` frames.

## 0.7.0

Hearth uses loom 0.21.2 (from 0.9.0). Callers that use loom themselves
update their own calls (loom's CHANGELOG.md opens with what changed for
callers of 0.9.0); Hearth's own API is unchanged.

- loom is pinned at 0.21.2, for Kiln and for CMake. A host that runs its
  own pool, as `App` lets it, needs loom 0.21 or later: Hearth now names
  `loom::PoolConfig`, `HasActivePool` and `TaskDesc::profilerTag`.
- The presenter no longer raises its frame counters with a negative
  `Signal`, which loom now ignores (so the next signal ended the program):
  the enqueue raises the count with `AddToCounter`, and a counter that has
  reached zero is replaced by a new one. `Stop` destroys each slot's
  counters once the submit thread has finished, so a window that closes
  no longer leaves two counters live in the pool.
- loom builds with the sanitizer Hearth builds with, in Kiln and CMake: a
  thread sanitizer sees loom 0.21's futex waits only in instrumented code,
  and reported races on data its waits order.

## 0.6.0

Hearth builds with Kiln. Existing callers don't need to change.

- Hearth builds with [Kiln](https://github.com/odd-fish-society/kiln) 0.4
  or later (`kiln build hearth_tests hearth_platform_tests
  hearth_default_host_tests hearth_rhi_tests hearth_rhi_gpu_tests`), which
  fetches its libraries at their pins into the checkout's `.kiln/` folder.
  The `hearth` plugin's modules are `core`, `platform`, `rhi`, `app` and
  `default_host`; each suite is a target. The `headless` feature leaves out
  the platform and the GPU layer, `hearth_app` declares the app,
  `null_platform` builds GLFW's null platform only, and `no_zones` and
  `no_gpu_debug` match the CMake options. A Kiln 0.5.1 workspace can
  include Hearth's, and a plugin it already has for one of Hearth's
  libraries is used instead of Hearth's wrapper. The CMake build stays, at
  the same pins; its examples build in `build-cmake/`, because `build/`
  holds the Kiln targets.
- The suite's test library is hamr 0.2.1.
- The GPU suite's cases share one thread pool, so they pass in any order
  (an App case run first made pools whose new thread indices ran past the
  device's record command pools on a machine with few cores), and the
  app's capture cases write to a folder named for their process, so two
  builds' suites can run side by side.
- Hearth is under the Odd Fish Society License.

## 0.5.0

The app: the loop's owner for a program that is not an engine, and a
presenter that draws offscreen.

- `hearth::App` (`hearth/App.h`, the new `hearth::app` library): the
  platform, the main window, a thread pool (unless the program runs one),
  the device, the main window's presenter and the frame loop, with the
  pump, the event dispatch to the program's handlers, the present, the
  capture and the frame limit as loop clients. `App::ParseArgs` reads the
  shared flags (`--display-mode`, `--render-target`, `--capture-ui`,
  `--fixed-dt`, `--frames`, `--min-frames`, `--platform`) and keeps the
  rest for the program. `PostEvent` queues an event as the platform would
  (a script's input).
- The capture: `--capture-ui` (offscreen) writes the PNG and a sidecar
  with the BLAKE3 of its pixels, then exits 0; a frame limit reached first
  exits 3, an unreadable flag 2.
- `WindowPresenterDesc::OffscreenImage`: an offscreen presenter draws its
  frames into its own colour and depth images through the swapchain
  graph, so its clients' `RecordSwapchain` draws offscreen too;
  `ReadOffscreenImage` reads the colour back as RGBA8.
- `CreateTexture` makes standalone depth targets (`DepthTarget`,
  `D32_SFLOAT`).

Nothing changes for callers of 0.4. Hearth now fetches stb (for
`stb_image_write`); `-DHEARTH_STB_DIR=<dir>` uses a local checkout.

## 0.4.0

The frame loop: TinyEngine's run loop, as `hearth::Loop`.

- `hearth::Loop` (`hearth/Loop.h`): the frame loop. Fixed phases
  (BeginFrame, Pump, Events, Input, Update, Fixed, Simulate, Present,
  EndFrame) whose clients run in the order of their keys; the clock, the
  frame's number and delta (measured or pinned), the fixed steps with
  their per-frame cap, the frame cap; paused frames that run only the
  clients registered to run paused, from inside a running frame; a
  profiler zone per client; the order logged at the start.
- `hearth::core` gains its first source and becomes a static library.

Nothing changes for callers of 0.3 who link `hearth::core` through CMake;
a build that compiles Hearth's sources itself adds `src/core/*.cpp`.

## 0.3.0

A window's frame: TinyEngine's window presenter, as
`hearth::rhi::WindowPresenter`.

- `WindowPresenter`: one window's frame on the GPU. It owns the window's
  swapchain (none for an offscreen window), its frame slots on the device,
  the submit thread that acquires, records, submits and presents, and the
  parks that wait for every window.
- `FrameClient`: what a frame draws, supplied by the program as clients the
  presenter calls in order at fixed points: the park, the update, the
  publish, the target and swapchain records, and the end of the frame.
  `SwapchainGraph` is the swapchain's render graph, which the presenter
  opens with the clear and closes with the present transition.
- `VulkanDevice::TryGetGpuFrameDebugSink`: the frame-debug sink is
  optional, and the presenter writes frame data only when one is set.
- `hearth::default_host` is an object library, so it links whatever its
  place on the link line (as an archive, GNU ld dropped it when it came
  before `hearth::platform` or `hearth::rhi`).
- `hearth_rhi_gpu_tests` gains the presenter's cases: the clients' order
  and slots, the park, and a client's graph in the frame's submit.

Nothing changes for callers of 0.2: the presenter is new.

## 0.2.0

The GPU layer: TinyEngine's RHI, render graph and Vulkan device, as
`hearth::rhi`.

- `hearth::rhi`: the GPU layer, moved here from TinyEngine with its
  history. The RHI interface (`Device`, `CommandList`, states, formats,
  barriers), the render graph (`hearth::rg`), and their Vulkan 1.3
  implementation: the device and its graphics timeline, swapchains,
  pipelines and the pipeline cache (with its on-disk file), shader modules
  and reflection, buffers, `VulkanImage2D`, the per-slot bindless set and
  its write log, the retire queue.
- `VulkanWindowContext`: what the device needs from the program's windows.
- `GpuTimingSink` and the optional `GpuFrameDebugSink`: GPU timing and
  frame data for the program's profiler and frame debugger.
- `HEARTH_GPU_DEBUG`: the developer tools, on by default.
- New dependencies, fetched at pins: volk, the Vulkan Memory Allocator,
  loom, BLAKE3, SPIRV-Cross.
- The suite gains `hearth_rhi_tests` and `hearth_rhi_gpu_tests` (run on
  Mesa's lavapipe in CI).

Nothing changes for callers of 0.1: the new module is added beside
`hearth::core` and `hearth::platform`.

## 0.1.1

- GLFW is fetched at the fork's reworded commit (`21b45cdf`, the same
  tree): the fork's history was rewritten, and 0.1.0's commit can no
  longer be fetched, so 0.1.0 does not build from source.

Nothing changes for callers.

## 0.1.0

The first release: the base TinyEngine and Wisp stand on, as a library of
its own.

- The host seam (`hearth/Host.h`): logging, failed asserts, profiler zones
  and the GPU note, defined by the program at link time.
- `hearth/Log.h` (read-only categories, std::format lines),
  `hearth/Assert.h` and `hearth/Zone.h` on top of it.
- `hearth::default_host` for a program without a host of its own.
- `hearth::platform`: the window system on GLFW (TinyEngine's fork), the
  only Hearth code that includes it. `Platform` (one per process: the
  backend choice and its fallback, the event pump and queue, the clock,
  gamepads, the clipboard, the capabilities, Vulkan's instance extensions
  and present support) and `Window` (size, framebuffer size, content
  scale, position where the window system allows it, title, focus, key
  and button state, the cursor's position, mode and shape, a Vulkan
  surface, the program's own pointer). Events are values, each naming its
  window, taken in order after a pump. `hearth/platform/Keys.h` holds the
  key, mouse, modifier and gamepad codes (GLFW's values).
