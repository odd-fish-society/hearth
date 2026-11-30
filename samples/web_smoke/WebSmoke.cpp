// The web build's smoke test: the platform's canvas window, the WebGPU
// device, and frames driven by the browser through Loop::RunFrame. Each
// frame clears the canvas to a colour that changes with time and draws two
// triangles from one vertex buffer, coloured and placed by push constants.
//
// What it does is reported to the page for a test to check: `hearthSmoke`
// holds the frame count, the last clear colour, the triangles' colours and
// the input events seen; setting `hearthSmoke.paused = true` holds the clear
// colour, and `hearthSmoke.readRequest = true` reads the next frame back
// through WebGpuDevice::ReadTextureAsync into `hearthSmoke.probes` (pixels
// at the corners, the centre and the triangles' centres).
//
// With `?offscreen` in the page's URL the frames draw into a texture of the
// device's instead of the canvas (headless browsers whose canvas does not
// present can still be checked that way).

#include "hearth/Log.h"
#include "hearth/Loop.h"
#include "hearth/platform/Platform.h"
#include "hearth/platform/Window.h"
#include "hearth/rhi/webgpu/CanvasPresenter.h"
#include "hearth/rhi/webgpu/WebGpuDevice.h"

#include <emscripten/emscripten.h>

#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

HEARTH_LOG_CATEGORY(LogSmoke)

EM_JS(void, smoke_init, (), {
	globalThis.hearthSmoke = { frames: 0, clear: [0, 0, 0], triangles: [], events: [], paused: false, ready: false };
});

EM_JS(void, smoke_report_frame, (int frames, float r, float g, float b), {
	const s = globalThis.hearthSmoke;
	s.frames = frames;
	s.clear = [r, g, b];
	s.ready = true;
});

EM_JS(void, smoke_report_triangle, (float r, float g, float b, float x), {
	globalThis.hearthSmoke.triangles.push({ color: [r, g, b], ndcX: x });
});

// A pointer reaches JS as a BigInt in wasm64: Number() takes either.
EM_JS(void, smoke_report_event, (const char* text), {
	globalThis.hearthSmoke.events.push(UTF8ToString(Number(text)));
});

EM_JS(int, smoke_paused, (), {
	return globalThis.hearthSmoke.paused ? 1 : 0;
});

EM_JS(int, smoke_take_read_request, (), {
	const s = globalThis.hearthSmoke;
	if (!s.readRequest)
		return 0;
	s.readRequest = false;
	s.probes = null;
	return 1;
});

EM_JS(void, smoke_report_probe, (int x, int y, int r, int g, int b, int a, float clearR, float clearG, float clearB), {
	const s = globalThis.hearthSmoke;
	s.probes = s.probes || [];
	s.probes.push({ x: x, y: y, rgba: [r, g, b, a], clear: [clearR, clearG, clearB] });
});

EM_JS(void, smoke_report_read_done, (int ok, int width, int height), {
	globalThis.hearthSmoke.read = { ok: ok != 0, width: width, height: height };
});

EM_JS(int, smoke_offscreen, (), {
	return new URLSearchParams(location.search).has("offscreen") ? 1 : 0;
});

namespace {

	using namespace hearth;
	namespace rhi = hearth::rhi;
	namespace webgpu = hearth::rhi::webgpu;

	// One module, both stages: each stage takes its own entry point.
	constexpr const char* kShader = R"(
struct Push {
	color : vec4f,
	offset : vec4f,
}
@group(1) @binding(0) var<storage, read> pc : Push;

@vertex fn vs(@location(0) position : vec2f) -> @builtin(position) vec4f {
	return vec4f(position + pc.offset.xy, 0.0, 1.0);
}

@fragment fn fs() -> @location(0) vec4f {
	return pc.color;
}
)";

	struct Push
	{
		float Color[4];
		float Offset[4];
	};

	// The two triangles: colour, and where their centre lands in clip space.
	constexpr Push kTriangles[2] = {
		{ { 1.0f, 0.5f, 0.0f, 1.0f }, { -0.5f, 0.0f, 0.0f, 0.0f } },
		{ { 0.0f, 0.25f, 1.0f, 1.0f }, { 0.5f, 0.0f, 0.0f, 0.0f } },
	};

	struct Smoke
	{
		std::unique_ptr<platform::Platform> Platform;
		std::unique_ptr<platform::Window> Window;
		std::unique_ptr<webgpu::WebGpuDevice> Device;
		std::unique_ptr<webgpu::CanvasPresenter> Presenter;
		rhi::PipelineHandle Pipeline;
		rhi::BufferHandle Vertices;
		rhi::CommandListHandle List;
		// The offscreen target, with ?offscreen.
		rhi::TextureHandle Offscreen;
		uint32_t Width = 0, Height = 0;
		Loop Frames;
		float Clear[3] = { 0.0f, 0.0f, 0.0f };
		int Drawn = 0;
	};

	void Report(const char* text)
	{
		std::printf("event %s\n", text);
		smoke_report_event(text);
	}

	void Pump(Smoke& smoke)
	{
		smoke.Platform->Pump();
		char line[160];
		for (const platform::Event& e : smoke.Platform->TakeEvents())
		{
			switch (e.Type)
			{
			case platform::EventType::Key:
				std::snprintf(line, sizeof line, "key %d %s mods %d", e.KeyCode,
					e.KeyAction == platform::Action::Press ? "press" : e.KeyAction == platform::Action::Repeat ? "repeat" : "release", e.Mods);
				break;
			case platform::EventType::Char: std::snprintf(line, sizeof line, "char %u", e.Codepoint); break;
			case platform::EventType::MouseButton:
				std::snprintf(line, sizeof line, "button %d %s", e.Button, e.KeyAction == platform::Action::Press ? "press" : "release");
				break;
			case platform::EventType::CursorMove: std::snprintf(line, sizeof line, "cursor %.0f %.0f", e.CursorX, e.CursorY); break;
			case platform::EventType::Scroll: std::snprintf(line, sizeof line, "scroll %.2f %.2f", e.ScrollX, e.ScrollY); break;
			case platform::EventType::WindowResize: std::snprintf(line, sizeof line, "resize %d %d", e.Width, e.Height); break;
			case platform::EventType::WindowFocus: std::snprintf(line, sizeof line, "focus %d", e.Focused ? 1 : 0); break;
			case platform::EventType::WindowContentScale: std::snprintf(line, sizeof line, "scale %.2f", e.ScaleX); break;
			case platform::EventType::CursorEnter: std::snprintf(line, sizeof line, "enter %d", e.Entered ? 1 : 0); break;
			default: std::snprintf(line, sizeof line, "other %d", (int)e.Type); break;
			}
			Report(line);
		}
	}

	void Present(Smoke& smoke, const Frame& frame)
	{
		if (!smoke_paused())
		{
			const double t = frame.Time;
			smoke.Clear[0] = (float)(0.5 + 0.5 * std::sin(t * 2.0));
			smoke.Clear[1] = (float)(0.5 + 0.5 * std::sin(t * 2.0 + 2.0));
			smoke.Clear[2] = (float)(0.5 + 0.5 * std::sin(t * 2.0 + 4.0));
		}
		const bool offscreen = rhi::IsValid(smoke.Offscreen);
		if (!offscreen && !smoke.Presenter->BeginFrame())
			return;
		const rhi::TextureHandle frameTarget = offscreen ? smoke.Offscreen : smoke.Presenter->Target();
		smoke.Width = offscreen ? smoke.Width : smoke.Presenter->Width();
		smoke.Height = offscreen ? smoke.Height : smoke.Presenter->Height();
		rhi::CommandList& list = *smoke.Device->GetCommandList(smoke.List);
		list.Begin();
		rhi::AttachmentDesc target;
		target.Colors[0] = frameTarget;
		target.ColorCount = 1;
		target.LoadColor = true;
		target.ClearValues[0][0] = smoke.Clear[0];
		target.ClearValues[0][1] = smoke.Clear[1];
		target.ClearValues[0][2] = smoke.Clear[2];
		target.ClearValues[0][3] = 1.0f;
		list.BeginRendering({ &target, 1 });
		// Vulkan's y-up viewport: the device draws it the same on WebGPU.
		const float w = (float)smoke.Width, h = (float)smoke.Height;
		list.SetViewport(0.0f, h, w, -h);
		list.SetScissor(0, 0, (uint32_t)w, (uint32_t)h);
		list.BindPipeline(smoke.Pipeline);
		list.BindVertexBuffer(smoke.Vertices);
		for (const Push& triangle : kTriangles)
		{
			list.PushConstants(rhi::kPushStageVertex | rhi::kPushStageFragment, 0, &triangle, sizeof triangle);
			list.Draw(3);
		}
		list.EndRendering();
		list.End();
		const rhi::CommandListHandle lists[] = { smoke.List };
		smoke.Device->Submit(smoke.Device->GetQueue(rhi::QueueKind::Graphics), lists, {}, {});
		if (smoke_take_read_request())
		{
			const float clear[3] = { smoke.Clear[0], smoke.Clear[1], smoke.Clear[2] };
			const bool bgra = smoke.Device->GetTexture(frameTarget) && wgpuTextureGetFormat(smoke.Device->GetTexture(frameTarget)) == WGPUTextureFormat_BGRA8Unorm;
			smoke.Device->ReadTextureAsync(frameTarget, [clear, bgra](bool ok, std::vector<uint8_t> pixels, uint32_t width, uint32_t height) {
				if (ok)
				{
					const uint32_t probes[][2] = {
						{ 2, 2 }, { width - 3, 2 }, { 2, height - 3 }, { width - 3, height - 3 }, { width / 2, height / 2 },
						{ width / 4, height / 2 }, { width * 3 / 4, height / 2 },
					};
					for (const auto& p : probes)
					{
						const uint8_t* px = pixels.data() + ((size_t)p[1] * width + p[0]) * 4;
						smoke_report_probe((int)p[0], (int)p[1], bgra ? px[2] : px[0], px[1], bgra ? px[0] : px[2], px[3], clear[0], clear[1], clear[2]);
					}
				}
				smoke_report_read_done(ok ? 1 : 0, (int)width, (int)height);
			});
		}
		if (!offscreen)
			smoke.Presenter->EndFrame();
		smoke_report_frame(++smoke.Drawn, smoke.Clear[0], smoke.Clear[1], smoke.Clear[2]);
	}

	void Start(Smoke& smoke)
	{
		webgpu::WebGpuDevice& device = *smoke.Device;
		smoke.Presenter = std::make_unique<webgpu::CanvasPresenter>(device);

		rhi::ShaderDesc vertex;
		vertex.Wgsl = kShader;
		vertex.Stage = rhi::ShaderStage::Vertex;
		vertex.DebugName = "smoke.vert";
		rhi::ShaderDesc fragment = vertex;
		fragment.Stage = rhi::ShaderStage::Fragment;
		fragment.DebugName = "smoke.frag";

		const rhi::PipelineStateDesc::Attribute attributes[] = { { 0, rhi::Format::R32G32_SFLOAT, 0 } };
		rhi::PipelineStateDesc desc;
		desc.VertexShader = device.CreateShaderFromDesc(vertex);
		desc.FragmentShader = device.CreateShaderFromDesc(fragment);
		desc.VertexStride = 2 * sizeof(float);
		desc.VertexAttributes = attributes;
		desc.EnableBlend = false;
		if (smoke_offscreen())
		{
			smoke.Width = 320;
			smoke.Height = 200;
			rhi::TextureDesc offscreen;
			offscreen.Width = smoke.Width;
			offscreen.Height = smoke.Height;
			offscreen.PixelFormat = rhi::Format::R8G8B8A8_UNORM;
			offscreen.RenderTarget = true;
			smoke.Offscreen = device.CreateTexture(offscreen, nullptr, 0, "smoke.offscreen");
		}
		desc.ColorAttachmentFormats[0] = rhi::IsValid(smoke.Offscreen) ? rhi::Format::R8G8B8A8_UNORM : smoke.Presenter->TargetFormat();
		desc.ColorAttachmentCount = 1;
		desc.PushConstantSize = sizeof(Push);
		desc.PushConstantStages = rhi::kPushStageVertex | rhi::kPushStageFragment;
		smoke.Pipeline = device.CreatePipeline(desc, "smoke");

		const float vertices[] = { -0.25f, -0.25f, 0.25f, -0.25f, 0.0f, 0.25f };
		smoke.Vertices = device.CreateBuffer({ sizeof vertices, false, rhi::BufferUsage::Vertex }, "smoke.vertices");
		device.SetBufferData(smoke.Vertices, vertices, sizeof vertices, 0);
		smoke.List = device.CreateCommandList(device.GetQueue(rhi::QueueKind::Graphics), 0);

		for (const Push& triangle : kTriangles)
			smoke_report_triangle(triangle.Color[0], triangle.Color[1], triangle.Color[2], triangle.Offset[0]);

		smoke.Frames.Add(Phase::Pump, 100, "smoke.pump", [&smoke](const Frame&) { Pump(smoke); });
		smoke.Frames.Add(Phase::Present, 100, "smoke.present", [&smoke](const Frame& frame) { Present(smoke, frame); });
		emscripten_set_main_loop_arg([](void* user) {
			if (!static_cast<Smoke*>(user)->Frames.RunFrame())
				emscripten_cancel_main_loop();
		}, &smoke, 0, false);
		HEARTH_LOG_INFO(LogSmoke, "running: {}x{} canvas, drawing into {}", smoke.Window->FramebufferSize().first,
			smoke.Window->FramebufferSize().second, rhi::IsValid(smoke.Offscreen) ? "an offscreen texture" : "the canvas");
	}

} // namespace

int main()
{
	smoke_init();
	// The program's state lives as long as the page (main returns to the
	// browser, which drives every frame after).
	auto* smoke = new Smoke();
	smoke->Platform = platform::Platform::Create();
	if (!smoke->Platform)
		return 1;
	smoke->Window = std::make_unique<platform::Window>(*smoke->Platform, platform::WindowDesc{ .Title = "Hearth web smoke", .Width = 320, .Height = 200 });
	webgpu::RequestDevice(smoke->Window->CanvasSelector(), [smoke](std::unique_ptr<webgpu::WebGpuDevice> device) {
		if (!device)
			return;
		smoke->Device = std::move(device);
		Start(*smoke);
	});
	return 0;
}
