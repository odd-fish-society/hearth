# Hearth

[![Linux](https://github.com/odd-fish-society/hearth/actions/workflows/linux.yml/badge.svg?branch=dev)](https://github.com/odd-fish-society/hearth/actions/workflows/linux.yml)
[![Windows: not supported](https://img.shields.io/badge/Windows-not%20supported-lightgrey)](#building)
[![macOS: not supported](https://img.shields.io/badge/macOS-not%20supported-lightgrey)](#building)

[![Release](https://img.shields.io/github/v/release/odd-fish-society/hearth)](https://github.com/odd-fish-society/hearth/releases/latest)

The base a real-time application stands on: the OS platform (windows,
events, input), the frame loop and the GPU layer, shared by an engine and
the tools around it. A game engine is one Hearth program; a small tool
window built with a UI library is another, with nothing else linked.

Hearth is being built in stages. Today it is the **host seam** (how Hearth
and the libraries on it log, assert, profile and report a GPU without
depending on the program's own logging, profiler or crash reporter) and the
**platform** (windows, events, input, the clipboard, gamepads, Vulkan
surfaces), the **frame loop** (fixed phases the program's steps register
into), the **GPU layer** (a Vulkan device behind a small RHI, a render
graph, and the presenter that runs a window's frame) and the **app** (all of
them put together for a program that is not an engine).

Hearth was written for [TinyEngine](https://github.com/Aosiee/TinyEngine)
and knows nothing about it.

## The host seam

A program defines a handful of free functions (`include/hearth/Host.h`),
resolved at link time. An engine routes them into its own log and
profiler; a program without either links `hearth::default_host` (lines on
stderr, a trap on a failed assert).

```cpp
#include "hearth/Assert.h"
#include "hearth/Log.h"
#include "hearth/Zone.h"

HEARTH_LOG_CATEGORY(LogVulkan)

void CreateDevice()
{
    HEARTH_ZONE_FUNCTION();
    HEARTH_LOG_INFO(LogVulkan, "{} queue families", familyCount);
    HEARTH_ASSERT(familyCount > 0, "no queue families");
}
```

- **Asserts** are checked where `HEARTH_ENABLE_ASSERTS` is defined (Debug
  in Hearth's own build); elsewhere the condition still runs and is
  discarded.
- **Zones** compile in where `HEARTH_ENABLE_ZONES` is defined (everywhere
  unless `-DHEARTH_NO_ZONES=ON`).
- **Categories** are read-only names, so declaring one creates no global
  anything can write.

## The frame loop

`hearth::Loop` (`include/hearth/Loop.h`, in `hearth::core`) runs frames in
fixed phases: BeginFrame, Pump, Events, Input, Update, Fixed, Simulate,
Present, EndFrame. A program registers each of its per-frame steps as a
client of a phase, ordered by a key; the loop owns the clock, the frame's
number and delta, the fixed-step accumulator and the frame cap.

```cpp
#include "hearth/Loop.h"

hearth::Loop loop;
loop.SetFixedStep(1.0 / 60.0, 8);   // at most 8 steps a frame; the rest is dropped
loop.SetFrameCap(1.0 / 144.0);
loop.Add(hearth::Phase::Pump, 100, "pump", [&](const hearth::Frame&) { platform.Pump(); }, { .RunsPaused = true });
loop.Add(hearth::Phase::Update, 100, "game.update", [&](const hearth::Frame& frame) { game.Update(frame.Delta); });
loop.AddFixed(100, "game.step", [&](const hearth::Frame&, const hearth::FixedStep& step) { game.Step(step.Step); });
loop.Add(hearth::Phase::Present, 100, "present", [&](const hearth::Frame&) { presenter.Present(); }, { .RunsPaused = true });
loop.Run();                         // until loop.Stop()
```

- **The order** is logged when the loop starts (`LogLoop`); a key another
  client of the phase holds, or a name another client holds, is refused.
  `Order()` lists it, so a program can check it against what it expects.
- **Fixed** runs its clients once per fixed step: none, one or several a
  frame, each seeing the step's tick and the time still to step.
- **Paused frames** (`RunPaused(keepPaused)`, called from a client) run
  every phase but Fixed and Simulate, with only the clients registered
  with `RunsPaused`: a script debugger keeps the window responsive this
  way while the simulation stands still.
- **Zones:** each client runs in a profiler zone named by it
  (`.Zone = false` opts out).
- **One frame at a time:** `RunFrame()` runs one frame of the same phases
  and returns false once the loop is stopping, for a program whose frames
  are driven from outside (a browser's animation callback). It never waits
  off the frame cap; that wait is `Run`'s, between its frames.
- `SetClock`, `SetSleep` and `SetFixedDelta` make a run deterministic (a
  capture) or testable.

## The platform

`hearth::platform` is the window system: one `Platform` per process, and
the `Window`s made from it. GLFW is its implementation and stays inside its
sources: nothing else, in Hearth or in a program on it, includes GLFW.

```cpp
#include "hearth/platform/Platform.h"
#include "hearth/platform/Window.h"

auto platform = hearth::platform::Platform::Create();
hearth::platform::Window window(*platform, { .Title = "Hello", .Width = 640, .Height = 400 });

for (bool running = true; running;)
{
    platform->Pump();
    for (const hearth::platform::Event& e : platform->TakeEvents())
        if (e.Type == hearth::platform::EventType::WindowClose)
            running = false;
}
```

- **Events are values**, each naming the window it came from, in the order
  the window system sent them.
- **The backend** is the platform's choice, or the one asked for
  (`Backend::X11`, `Wayland`, `Null` for headless runs and tests), with a
  fallback when the machine cannot provide it.
- **Capabilities** say what the window system allows: Wayland, for one,
  lets no program place its windows or read their positions.
- **On the web** (a build for Kiln's `web` platform, which defines
  `HEARTH_PLATFORM_WEB`) the platform is the browser, through Emscripten's
  html5 API: one window, the page's `#canvas` (`Window::CanvasSelector()`),
  its CSS size the window's size and the device pixel ratio its content
  scale; keys by their DOM `code`, the mouse, the wheel, focus, pointer lock
  for `CursorMode::Disabled`, CSS cursors and standard-mapping gamepads. The
  clipboard is empty there, and the Vulkan surface helpers do not exist.

## The GPU layer

`hearth::rhi` is a Vulkan 1.3 device behind a small interface
(`hearth/rhi/Device.h`, `CommandList.h`): buffers, images, samplers,
shaders, graphics and compute pipelines, command lists, submits on one
graphics timeline. `hearth::rg` is a render graph over it: passes declare
what they read and write, and the graph orders them, culls the unused ones
and derives every barrier.

```cpp
#include "hearth/rhi/RenderGraph.h"

rg::RenderGraph graph(pool);
rg::RGBuffer target = graph.ImportBuffer(buffer, rhi::BufferState::Undefined);
auto& fill = graph.AddPass("Fill");
fill.Write(target, rhi::BufferState::ComputeWrite);
fill.SetExecute([&](rhi::CommandList& list, const rg::PassResources&) {
    list.BindPipeline(pipeline);
    const rhi::ResourceBinding resources[] = { rhi::ResourceBinding::Of(buffer) };
    list.SetResources(resources);
    list.Dispatch(groups, 1, 1);
});
graph.Compile();
graph.Execute(device, list);
```

- **Resource tables** (`hearth/rhi/Resources.h`): a pipeline declares the
  resources its shaders read, slot by slot (textures and their samplers,
  depth by value or by comparison, read-only and read-write storage
  buffers, cubes, sets of textures, 2D and 3D storage textures a compute
  shader writes), and `CommandList::SetResources` binds
  them in that order on either device. Vulkan pushes each slot's index into
  the bindless set (a texture's packs its image and its sampler); WebGPU
  builds and caches the bind group. A slot that gets the wrong kind of
  resource is an error, the same on both.
- **One bindless set per frame slot.** Every texture, sampler, storage
  buffer and storage texture has an index in it (sampled images and samplers apart, so any
  texture pairs with any sampler); a write reaches a slot's set when that
  slot next starts recording, so writing a live index is always safe.
  Samplers are cached by their description and live as long as the device.
- **Cubes, mip chains and views.** `TextureDesc::Cube` makes six square
  faces (+X -X +Y -Y +Z -Z) sampled as one cube; a cube, or a render
  target with `MipLevels` > 1, starts in the sampled state.
  `SetTextureSubresource` uploads one level of one face, and
  `CreateTextureView` makes a texture of part of another - one face's
  level to render into, or a cube of a mip range to sample - with its own
  bindless index (a cube is sampled through `samplerCube`, aliasing the
  bindless textures' binding). The render graph tracks a view apart from
  its texture: a pass that writes through a view hands it back through the
  same view.
- **Textures are made for what they say** (`TextureDesc::Usage`: sampled,
  colour or depth target, copy source or destination, storage), and may be
  arrays of layers or of cubes (`ArrayLayers`), sampled as one slot.
  `SupportsFormat` says which formats a device can make for a use (on
  WebGPU, `R16G16_UNORM` needs the adapter's texture-formats-tier1, which
  the device asks for when offered). `TextureDesc::InitialState` is the
  state a new texture starts in (a shadow atlas a frame may sample before
  anything renders into it starts in `DepthRead`), and
  `Device::SetTextureSampler` replaces the sampler a texture or a view
  carries - the one a resource binding without a sampler uses (on WebGPU a
  comparison sampler lets a shadow slot bind the texture alone).
- **Streamed textures.** Show a small texture of the coarsest levels, fill
  the whole one out of sight (`CreateUnwrittenTexture`, `CopyTextureLevels`
  for the levels it has, `SetTextureRegion` over several frames for the
  rest), and put it behind the first with `ReplaceTexture`: the handle and
  the bindless entry stay, so nothing that names the texture changes.
- **Copies and readbacks on both devices.** `CommandList::CopyTexture`
  copies a region of a texture's layers (WebGPU draws a depth copy of less
  than a whole subresource); `Device::ReadTextureAsync` and
  `ReadBufferAsync` hand back texels or bytes later - on Vulkan at the
  `Poll` the program makes each frame once the GPU is done, on WebGPU from
  the browser - and never inside the call (a refused read fails at the
  next `Poll`).
- **WebGPU records what Vulkan does:** labels as debug groups, timed labels
  through pass timestamps (with `timestamp-query`) into the same
  `GpuTimingSink`, depth clear values, line-fill pipelines (as a line list
  of each triangle's edges), and `ReloadShader` with WGSL, rebuilding every
  pipeline behind its handle.
- **Nothing is destroyed while a frame may use it.** A destroyed object
  goes to the retire queue and is freed once its frame slot has been
  reset; a bindless index is reused only after every slot has seen it
  cleared.
- **A window's frame** is a `Presenter` (`hearth/rhi/Presenter.h`), the
  same on both devices: it takes the frame's target (a swapchain image, a
  canvas texture or an offscreen image), and what the frame draws comes
  from its `FrameClient`s, called in order at fixed points: an update on
  the loop thread, the publish into the frame's slot, then the record - the
  client's own graphs and its passes into the target's graph - and the
  submit. A client that needs every window's GPU work idle (a shader
  reload) asks for the park first. On Vulkan the presenter is a
  `WindowPresenter` (`hearth/rhi/vulkan/WindowPresenter.h`), whose submit
  thread acquires, records, submits and presents while the loop thread
  builds the next frame; on WebGPU it is a `webgpu::WebGpuPresenter`,
  which does all of it inside `Present` on the browser's main thread. Both
  cycle the same frame slots (`kFramesInFlight`) and record each graph's
  passes on loom's workers.

```cpp
class Scene final : public rhi::FrameClient
{
    void Update(const rhi::FrameUpdate& update) override { /* build the frame */ }
    void RecordSwapchain(rhi::SwapchainGraph& swapchain, const rhi::FrameRecord&) override
    {
        auto& pass = swapchain.Graph().AddPass("Scene");
        pass.Write(swapchain.Image(), rhi::TextureState::RenderTarget);
        pass.SetExecute([&swapchain](rhi::CommandList& list, const rg::PassResources&) {
            swapchain.BeginRendering(list, false);
            // draw
            list.EndRendering();
        });
    }
};

rhi::WindowPresenter presenter(device, { .Window = window, .IsMainWindow = true });
rhi::FrameClient* clients[] = { &scene, &ui };
presenter.SetClients(clients);
while (running)
    presenter.Present();
```
- **Offscreen**, a presenter has no swapchain. Given an offscreen image
  (`WindowPresenterDesc::OffscreenImage`, `WebGpuPresenterDesc::Offscreen`),
  it draws its frames into an image of its own (colour and depth) through
  the same target graph, so its clients draw as they do into a window.
  `ReadTargetAsync` reads the target the next frame leaves (an offscreen
  image on Vulkan, the canvas too on WebGPU); on Vulkan
  `ReadOffscreenImage` reads it at once.
- **A device is asked for** with `rhi::RequestDevice(request, ready)`
  (`hearth/rhi/DeviceRequest.h`), defined by the platform's backend: the
  Vulkan device is handed over before the call returns, the WebGPU one
  from the browser's event loop once the asking thread has returned to it,
  so a program that starts its rendering in the callback runs the same on
  both.
- **Developer tools** (validation layers, object names, debug labels, GPU
  timestamps for the program's profiler and frame debugger) build with
  `HEARTH_GPU_DEBUG` (`-DHEARTH_GPU_DEBUG=OFF` leaves them out).
- **On the web** the device is WebGPU (`hearth/rhi/webgpu/`, over Dawn's
  webgpu.h for Emscripten), a second tier beside Vulkan. A program asks for
  it (`rhi::RequestDevice`, or `webgpu::RequestDevice` for the WebGPU type
  itself) and returns to the browser, which hands it over on the same
  thread. Command lists record into CPU streams on any thread and `Submit`
  replays them on the device's thread; shaders are WGSL
  (`ShaderDesc::Wgsl`, through `CreateShaderFromDesc`), with push constants
  as a storage buffer at `@group(1) @binding(0)` and a pipeline's resource
  table as group 0. A `webgpu::WebGpuPresenter` drives a canvas's frames;
  a program recording by hand takes the canvas's texture of each frame
  from a `webgpu::CanvasSurface`. Core WebGPU has no bindless set:
  bindless indices are handed out but nothing samples through them, and
  the device says so once in the log, as it does for every other call it
  cannot honour (dynamic depth bias, SPIR-V, raw timestamp writes).

## The app

`hearth::App` (`hearth/App.h`, `hearth::app`) is all of the above for a
program that is not an engine: the platform, the main window, a thread
pool, the device (Vulkan natively, WebGPU in a browser), the main window's
presenter and the frame loop, plus the command-line flags such programs
share.

```cpp
#include "hearth/App.h"

int main(int argc, char** argv)
{
    hearth::App app(hearth::App::ParseArgs(argc, argv, { .Title = "Hello", .Width = 640, .Height = 400 }));
    app.AddFrameClient(scene);                                  // what the window draws
    app.AddEventHandler([&](const hearth::platform::Event& e) { return scene.OnEvent(e); });
    app.GetLoop().Add(hearth::Phase::Update, 100, "scene.update", [&](const hearth::Frame& f) { scene.Update(f.Delta); });
    return app.Run();
}
```

- **The flags:** `--display-mode windowed|hidden|offscreen`,
  `--render-target WxH`, `--capture-ui <png>`, `--fixed-dt <seconds>`,
  `--frames N`, `--min-frames N`, `--platform <backend>`. The rest stay in
  `AppDesc::Args` for the program.
- **Offscreen** there is no window and no display server: the platform is
  the null one and the frames draw into the presenter's offscreen image.
- **The capture:** `--capture-ui` (offscreen) writes the PNG of the first
  frame past `--min-frames` (and the program's `SetCaptureReady`), read
  back through `Presenter::ReadTargetAsync`, with a sidecar `<png>.json`
  holding the BLAKE3 of its pixels; the run exits 0. A frame limit reached
  first exits 3, a flag it cannot read 2.
- **In a browser:** the device arrives from the browser's event loop, so a
  program starts through `App::Main`, which makes the program once the
  device is there and lets the browser drive the frames:

  ```cpp
  int main(int argc, char** argv)
  {
      return hearth::App::Main(hearth::App::ParseArgs(argc, argv, { .Title = "Hello" }),
          [](hearth::App& app) { return std::make_unique<MyProgram>(app); }); // a hearth::App::Program
  }
  ```

  Natively Main runs to the end and returns the exit code. In a browser
  the capture goes to the page (`globalThis.hearthCapture`: the size, the
  frame, the BLAKE3 and a PNG data URL) and the exit code to
  `globalThis.hearthExit`; the page starts `App::kWebWorkers` threads before
  main (`-sPTHREAD_POOL_SIZE`) and keeps the runtime until the run ends
  (`-sEXIT_RUNTIME=1`). Torn-out windows (`CreateWindowPresenter`) are
  native only.

## Building

C++20 (`std::format`), GLFW (TinyEngine's fork, fetched at its pinned
commit) and Vulkan-Headers for the platform; volk, the Vulkan Memory
Allocator, loom, BLAKE3 and SPIRV-Cross for the GPU layer; stb_image_write
for the app's capture; and for the suite hamr's C++ test library. Linux is
what is checked today; GLFW's null platform alone needs no window-system
libraries (CI builds it so).

With [Kiln](https://github.com/odd-fish-society/kiln) 0.4 or later, which
fetches every dependency at the commit `kiln.workspace.cluau` pins into the
checkout's `.kiln/` folder:

```sh
kiln build hearth_tests hearth_platform_tests hearth_default_host_tests hearth_rhi_tests hearth_rhi_gpu_tests
B=.kiln/out/linux-release/bin
$B/hearth_tests && $B/hearth_platform_tests && $B/hearth_default_host_tests
$B/hearth_rhi_tests && $B/hearth_rhi_gpu_tests   # the second needs a Vulkan device
```

`--feature null_platform=1` builds GLFW with its null platform alone,
`--config dev` is a debug build, and `--config dev-asan`, `dev-ubsan`,
`dev-tsan` and `dev-asan-ubsan` build with the sanitizers they name.
`--feature no_zones=1` and `--feature no_gpu_debug=1` leave out the zones
and the GPU layer's developer tools (the `shipping` config leaves out
both), and `--feature werror=1` adds `-Wpedantic` and makes warnings errors,
as CI builds. `--dependency <name>=<dir>` builds against a local checkout.
The `hearth` plugin's modules are `hearth/core`, `hearth/platform`,
`hearth/rhi`, `hearth/app` (declared with `--feature hearth_app=1`, since
it needs stb natively) and `hearth/default_host`; `--feature headless=1` leaves out
the platform and the GPU layer, for a program without windows. A Kiln
workspace (Kiln 0.5.1 or later) includes Hearth's with
`workspaces = { { path = "libs/hearth" } }`; a plugin it already has for one
of Hearth's libraries (`glfw`, `vulkan_headers`, `volk`, `vma`, `loom`,
`blake3`, `spirv_cross`, `stb_image`, `hamr`) is used instead of Hearth's.

With CMake (3.20 or later), which fetches each dependency at the commit or
tag `CMakeLists.txt` pins:

```sh
cmake -S . -B build-cmake -DCMAKE_BUILD_TYPE=Release
cmake --build build-cmake
build-cmake/hearth_tests   # and the same binaries as above
```

`-DHEARTH_<NAME>_DIR=<dir>` uses a local checkout. A host build adds Hearth
with `add_subdirectory` and links `hearth::core`, `hearth::platform`,
`hearth::rhi` or `hearth::app` (plus `hearth::default_host` if it has no
host of its own).

For the web (Kiln's `web` platform, Emscripten, wasm64 with threads), the
workspace that includes Hearth's provides an `emdawnwebgpu` plugin (Dawn's
webgpu.h for Emscripten); `hearth_web_smoke` (`samples/web_smoke`) is the
web build's smoke test, a canvas cleared to a moving colour with two
triangles drawn through WGSL, built through such a workspace
(`kiln build hearth_web_smoke:web-release`) or directly with
`samples/web_smoke/build.sh <out-dir> <emdawnwebgpu_pkg> [em++]`. Served
cross-origin isolated, `index.html?offscreen` draws into a texture instead
of the canvas, and the page's `hearthSmoke` object reports the frames, a
read-back of the pixels and the input events it saw.

The GPU suite runs on any Vulkan 1.3 device; CI uses Mesa's lavapipe. The
full suite, side by side and in every configuration, runs through
[hamr](https://github.com/odd-fish-society/hamr): `hamr run` (`--tier
nightly` adds the sanitizers) builds with Kiln, or with CMake given
`--set builder=cmake`.

## Branches and releases

`main` holds releases only, each one tagged. New work is built on a stream
branched from `dev`, lands on `dev` once it passes locally, and is checked
there by CI; when enough has gathered, `dev` becomes the next release. See
[`CONTRIBUTING.md`](CONTRIBUTING.md).

## License

hearth is released under the Odd Fish Society License ([`LICENSE`](LICENSE)), which is
MIT with one added condition. A product that includes hearth credits it in its credits,
about box or documentation, as "Uses hearth - Copyright (c) 2026 Odd Fish Society /
Felipe Lara". A product that uses several Odd Fish Society libraries can credit them
together, on one line or several, such as "Uses kiln, cluau and wisp - Copyright (c)
2026 Odd Fish Society / Felipe Lara". No logo or splash screen is required.