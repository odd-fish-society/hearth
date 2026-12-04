---
title: Overview
section: guide
order: 0
---

Hearth is the base a real-time application stands on: the OS platform
(windows, events, input), the frame loop and the GPU layer, shared by an
engine and the tools around it. A game engine is one Hearth program; a small
tool window built with a UI library is another, with nothing else linked.

## The parts

| Part | Module | What it is |
|---|---|---|
| The host seam | `hearth/core` | how Hearth and the libraries on it log, assert, profile and report a GPU through free functions the program defines (`hearth/Host.h`, [[function:hearth::host::Log]] and its neighbours), resolved at link time; `hearth/default_host` writes lines to stderr for a program without its own |
| The frame loop | `hearth/core` | [[type:hearth::Loop]]: fixed phases (BeginFrame, Pump, Events, Input, Update, Fixed, Simulate, Present, EndFrame) that a program's per-frame steps register into, ordered by a key; the loop owns the clock, the frame's number and delta, the fixed step and the frame cap |
| The platform | `hearth/platform` | one [[type:hearth::platform::Platform]] per process and the [[type:hearth::platform::Window]]s made from it; [[type:hearth::platform::Event]]s are values naming the window they came from. GLFW stays inside its sources; in a browser the platform is the page |
| The GPU layer | `hearth/rhi` | a Vulkan 1.3 device (WebGPU in a browser) behind a small interface, [[type:hearth::rhi::Device]] and [[type:hearth::rhi::CommandList]]; [[type:hearth::rg::RenderGraph]] orders passes, culls the unused ones and derives every barrier; a window's frame is a [[type:hearth::rhi::Presenter]] driving its [[type:hearth::rhi::FrameClient]]s |
| The app | `hearth/app` | [[type:hearth::App]]: all of the above for a program that is not an engine, with the command-line flags such programs share (`--display-mode`, `--render-target`, `--capture-ui`, `--fixed-dt`, `--frames`, `--min-frames`) |

## A frame loop

```cpp
#include "hearth/Loop.h"

hearth::Loop loop;
loop.SetFixedStep(1.0 / 60.0, 8);   // at most 8 steps a frame; the rest is dropped
loop.Add(hearth::Phase::Pump, 100, "pump", [&](const hearth::Frame&) { platform.Pump(); }, { .RunsPaused = true });
loop.Add(hearth::Phase::Update, 100, "game.update", [&](const hearth::Frame& frame) { game.Update(frame.Delta); });
loop.AddFixed(100, "game.step", [&](const hearth::Frame&, const hearth::FixedStep& step) { game.Step(step.Step); });
loop.Add(hearth::Phase::Present, 100, "present", [&](const hearth::Frame&) { presenter.Present(); }, { .RunsPaused = true });
loop.Run();                         // until loop.Stop()
```

## A program on the app

```cpp
#include "hearth/App.h"

int main(int argc, char** argv)
{
    hearth::App app(hearth::App::ParseArgs(argc, argv, { .Title = "Hello", .Width = 640, .Height = 400 }));
    app.AddFrameClient(scene);                                  // what the window draws
    app.GetLoop().Add(hearth::Phase::Update, 100, "scene.update", [&](const hearth::Frame& f) { scene.Update(f.Delta); });
    return app.Run();
}
```

Offscreen (`--display-mode offscreen`) there is no window and no display
server: the frames draw into the presenter's offscreen image, and
`--capture-ui <png>` writes the first settled frame with a sidecar holding
the BLAKE3 of its pixels.

The README covers each part at length, building with Kiln or CMake, and the
web build.
