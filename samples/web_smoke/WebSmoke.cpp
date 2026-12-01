// The web build's smoke test: the platform's canvas window, the WebGPU
// device, and frames driven by the browser through Loop::RunFrame. Each
// frame clears the canvas to a colour that changes with time, draws two
// triangles from one vertex buffer, coloured and placed by push constants,
// and two textured quads through group 0's per-draw textures: an sRGB
// texture with a box-filtered mip chain, magnified (its four quadrants),
// and a UNORM one whose levels differ, drawn at 8x8 pixels (its level 3).
// Before that, a depth-only pass draws a quad over the left half of a depth
// texture; a third quad samples it through a comparison sampler and takes
// its two colours from a storage buffer (the shadowed one where the depth
// pass drew, the lit one elsewhere). And a cube: its six faces uploaded
// one by one (RGBA16F), the second level of its +Y face cleared through a
// 2D view, and a small quad sampling the cube's +X face at level 0 on its
// left half and +Y at level 1 on its right; a read-back of the +X face
// through a 2D view reports its first texel (`faceRead`). A last quad reads
// the depth texture's stored values through an unfilterable pair (the drawn
// depth on its left half, the cleared one on its right). Every draw binds
// its textures and buffers through a resource table (SetResources): one
// quad samples a two-entry texture set (each entry with its own sampler),
// and another reads a storage buffer that a compute dispatch wrote from
// another (a read-only and a read-write slot).
//
// What it does is reported to the page for a test to check: `hearthSmoke`
// holds the frame count, the last clear colour, the resource bind groups
// the device has cached (eight, however many frames), the input events seen and
// `expected`, the pixels to check (`clear` for the clear colour); setting
// `hearthSmoke.paused = true` holds the clear colour, and
// `hearthSmoke.readRequest = true` reads the next frame back through
// WebGpuDevice::ReadTextureAsync into `hearthSmoke.probes` (each with what
// it got and what it wants).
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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

HEARTH_LOG_CATEGORY(LogSmoke)

EM_JS(void, smoke_init, (), {
	globalThis.hearthSmoke = { frames: 0, clear: [0, 0, 0], expected: [], events: [], paused: false, ready: false };
});

EM_JS(void, smoke_report_frame, (int frames, float r, float g, float b, int resourceGroups), {
	const s = globalThis.hearthSmoke;
	s.frames = frames;
	s.resourceGroups = resourceGroups;
	s.clear = [r, g, b];
	s.ready = true;
});

EM_JS(void, smoke_report_expected, (int x, int y, int r, int g, int b, int clear), {
	globalThis.hearthSmoke.expected.push({ x: x, y: y, rgb: clear ? "clear" : [r, g, b] });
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

EM_JS(void, smoke_report_probe, (int x, int y, int r, int g, int b, int a, int wantR, int wantG, int wantB), {
	const s = globalThis.hearthSmoke;
	s.probes = s.probes || [];
	const want = [wantR, wantG, wantB];
	const ok = [r, g, b].every((v, i) => Math.abs(v - want[i]) <= 2);
	s.probes.push({ x: x, y: y, rgba: [r, g, b, a], want: want, ok: ok });
});

EM_JS(void, smoke_report_read_done, (int ok, int width, int height), {
	globalThis.hearthSmoke.read = { ok: ok != 0, width: width, height: height };
});

// The cube's +X face read back through a 2D view of it: its first texel
// (half floats) and whether that is the uploaded colour.
EM_JS(void, smoke_report_face_read, (int ok, int r, int g, int b, int a, int match), {
	globalThis.hearthSmoke.faceRead = { ok: ok != 0, texel: [r, g, b, a], match: match != 0 };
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

	// Group 0's one texture and sampler, as a one-slot resource layout
	// numbers them (the texture, then its sampler). The push block places
	// the unit quad: offset.xy its centre, offset.zw its half size.
	constexpr const char* kTexturedShader = R"(
struct Push {
	color : vec4f,
	offset : vec4f,
}
@group(1) @binding(0) var<storage, read> pc : Push;
@group(0) @binding(0) var tex : texture_2d<f32>;
@group(0) @binding(1) var samp : sampler;

struct Varyings {
	@builtin(position) position : vec4f,
	@location(0) uv : vec2f,
}

@vertex fn vs(@location(0) position : vec2f, @location(1) uv : vec2f) -> Varyings {
	var out : Varyings;
	out.position = vec4f(position * pc.offset.zw + pc.offset.xy, 0.0, 1.0);
	out.uv = uv;
	return out;
}

@fragment fn fs(in : Varyings) -> @location(0) vec4f {
	return textureSample(tex, samp, in.uv);
}
)";

	// A depth-only pass: the quad at depth color.x.
	constexpr const char* kDepthShader = R"(
struct Push {
	color : vec4f,
	offset : vec4f,
}
@group(1) @binding(0) var<storage, read> pc : Push;

@vertex fn vs(@location(0) position : vec2f) -> @builtin(position) vec4f {
	return vec4f(position * pc.offset.zw + pc.offset.xy, pc.color.x, 1.0);
}
)";

	// The depth texture through a comparison sampler (LESS against the
	// reference color.x) and the colours from a storage buffer: group 0 is
	// a ShadowTexture slot, then a Buffer slot.
	constexpr const char* kCompareShader = R"(
struct Push {
	color : vec4f,
	offset : vec4f,
}
struct Colours {
	lit : vec4f,
	shadowed : vec4f,
}
@group(1) @binding(0) var<storage, read> pc : Push;
@group(0) @binding(0) var depthTexture : texture_depth_2d;
@group(0) @binding(1) var compareSampler : sampler_comparison;
@group(0) @binding(2) var<storage, read> colours : Colours;

struct Varyings {
	@builtin(position) position : vec4f,
	@location(0) uv : vec2f,
}

@vertex fn vs(@location(0) position : vec2f, @location(1) uv : vec2f) -> Varyings {
	var out : Varyings;
	out.position = vec4f(position * pc.offset.zw + pc.offset.xy, 0.0, 1.0);
	out.uv = uv;
	return out;
}

@fragment fn fs(in : Varyings) -> @location(0) vec4f {
	let lit = textureSampleCompareLevel(depthTexture, compareSampler, in.uv, pc.color.x);
	return mix(colours.shadowed, colours.lit, lit);
}
)";

	// The depth texture's stored values through an unfilterable pair: the
	// left half shows a texel of its drawn half, the right half one of its
	// cleared half.
	constexpr const char* kDepthReadShader = R"(
struct Push {
	color : vec4f,
	offset : vec4f,
}
@group(1) @binding(0) var<storage, read> pc : Push;
@group(0) @binding(0) var depthValues : texture_2d<f32>;
@group(0) @binding(1) var depthSampler : sampler;

struct Varyings {
	@builtin(position) position : vec4f,
	@location(0) uv : vec2f,
}

@vertex fn vs(@location(0) position : vec2f, @location(1) uv : vec2f) -> Varyings {
	var out : Varyings;
	out.position = vec4f(position * pc.offset.zw + pc.offset.xy, 0.0, 1.0);
	out.uv = uv;
	return out;
}

@fragment fn fs(in : Varyings) -> @location(0) vec4f {
	let x = select(48, 16, in.uv.x < 0.5);
	let depth = textureLoad(depthValues, vec2i(x, 32), 0).r;
	return vec4f(depth, depth, depth, 1.0);
}
)";

	// The cube through a cube pair: the left half reads +X at level 0, the
	// right half +Y at level 1.
	constexpr const char* kCubeShader = R"(
struct Push {
	color : vec4f,
	offset : vec4f,
}
@group(1) @binding(0) var<storage, read> pc : Push;
@group(0) @binding(0) var cube : texture_cube<f32>;
@group(0) @binding(1) var cubeSampler : sampler;

struct Varyings {
	@builtin(position) position : vec4f,
	@location(0) uv : vec2f,
}

@vertex fn vs(@location(0) position : vec2f, @location(1) uv : vec2f) -> Varyings {
	var out : Varyings;
	out.position = vec4f(position * pc.offset.zw + pc.offset.xy, 0.0, 1.0);
	out.uv = uv;
	return out;
}

@fragment fn fs(in : Varyings) -> @location(0) vec4f {
	if (in.uv.x < 0.5) {
		return textureSampleLevel(cube, cubeSampler, vec3f(1.0, 0.0, 0.0), 0.0);
	}
	return textureSampleLevel(cube, cubeSampler, vec3f(0.0, 1.0, 0.0), 1.0);
}
)";

	// A two-entry texture set: the left half reads entry 0, the right half
	// entry 1, each through its own sampler (the textures' own).
	constexpr const char* kSetShader = R"(
struct Push {
	color : vec4f,
	offset : vec4f,
}
@group(1) @binding(0) var<storage, read> pc : Push;
@group(0) @binding(0) var t0 : texture_2d<f32>;
@group(0) @binding(1) var s0 : sampler;
@group(0) @binding(2) var t1 : texture_2d<f32>;
@group(0) @binding(3) var s1 : sampler;

struct Varyings {
	@builtin(position) position : vec4f,
	@location(0) uv : vec2f,
}

@vertex fn vs(@location(0) position : vec2f, @location(1) uv : vec2f) -> Varyings {
	var out : Varyings;
	out.position = vec4f(position * pc.offset.zw + pc.offset.xy, 0.0, 1.0);
	out.uv = uv;
	return out;
}

@fragment fn fs(in : Varyings) -> @location(0) vec4f {
	if (in.uv.x < 0.5) {
		return textureSampleLevel(t0, s0, vec2f(0.25, 0.25), 0.0);
	}
	return textureSampleLevel(t1, s1, vec2f(0.75, 0.25), 0.0);
}
)";

	// A compute pass doubles a read-only buffer into a read-write one
	// (2v + 1); a quad shows the result as its colour.
	constexpr const char* kComputeShader = R"(
struct Values {
	v : array<u32>,
}
@group(0) @binding(0) var<storage, read> source : Values;
@group(0) @binding(1) var<storage, read_write> result : Values;

@compute @workgroup_size(4) fn main(@builtin(global_invocation_id) id : vec3u) {
	result.v[id.x] = source.v[id.x] * 2u + 1u;
}
)";
	constexpr const char* kComputedShader = R"(
struct Push {
	color : vec4f,
	offset : vec4f,
}
struct Values {
	v : array<u32>,
}
@group(1) @binding(0) var<storage, read> pc : Push;
@group(0) @binding(0) var<storage, read> values : Values;

@vertex fn vs(@location(0) position : vec2f, @location(1) uv : vec2f) -> @builtin(position) vec4f {
	return vec4f(position * pc.offset.zw + pc.offset.xy, 0.0, 1.0);
}

@fragment fn fs() -> @location(0) vec4f {
	return vec4f(f32(values.v[0]), f32(values.v[1]), f32(values.v[2]), 255.0) / 255.0;
}
)";

	struct Push
	{
		float Color[4];
		float Offset[4];
	};

	// The set quad, bottom right (x 256..304, y 150..180), and the computed
	// quad, right of centre (x 272..304, y 90..110), with the values the
	// dispatch doubles.
	constexpr Push kSetQuad = { {}, { 0.75f, -0.65f, 0.15f, 0.15f } };
	constexpr Push kComputedQuad = { {}, { 0.85f, 0.0f, 0.1f, 0.1f } };
	constexpr uint32_t kComputeSource[4] = { 50, 100, 20, 0 };

	// The cube quad, top right (x 256..304, y 10..40 of 320x200); its faces'
	// colours at level 0, and what the clear writes into +Y's level 1.
	constexpr Push kCubeQuad = { {}, { 0.75f, 0.75f, 0.15f, 0.15f } };
	constexpr uint32_t kCubeSize = 4;
	constexpr float kCubeFaces[6][4] = {
		{ 1.0f, 0.25f, 0.0f, 1.0f }, { 0.0f, 0.0f, 0.0f, 1.0f }, { 0.0f, 0.0f, 0.0f, 1.0f },
		{ 0.0f, 0.0f, 0.0f, 1.0f }, { 0.0f, 0.0f, 0.0f, 1.0f }, { 0.0f, 0.0f, 0.0f, 1.0f },
	};
	constexpr float kCubeClear[4] = { 0.25f, 0.5f, 1.0f, 1.0f };

	// An IEEE half from a float that one represents exactly (the colours
	// above).
	uint16_t ToHalf(float value)
	{
		uint32_t bits;
		std::memcpy(&bits, &value, sizeof bits);
		const uint32_t sign = (bits >> 16) & 0x8000u;
		const int32_t exponent = (int32_t)((bits >> 23) & 0xffu) - 127 + 15;
		const uint32_t mantissa = bits & 0x7fffffu;
		if (value == 0.0f)
			return (uint16_t)sign;
		return (uint16_t)(sign | ((uint32_t)exponent << 10) | (mantissa >> 13));
	}

	// The depth pass covers the left half of the depth texture at 0.25 (the
	// rest stays cleared to 1); the compare quad, below the triangles,
	// compares 0.5 with it.
	constexpr Push kDepthQuad = { { 0.25f, 0.0f, 0.0f, 0.0f }, { -0.5f, 0.0f, 0.5f, 1.0f } };
	constexpr Push kCompareQuad = { { 0.5f, 0.0f, 0.0f, 0.0f }, { 0.0f, -0.65f, 0.5f, 0.2f } };
	constexpr float kCompareColours[2][4] = { { 0.2f, 0.8f, 0.3f, 1.0f }, { 0.6f, 0.1f, 0.5f, 1.0f } }; // lit, shadowed
	constexpr uint32_t kDepthSize = 64;
	// The depth-read quad, bottom left (x 16..64, y 150..180).
	constexpr Push kDepthReadQuad = { {}, { -0.75f, -0.65f, 0.15f, 0.15f } };

	// The two triangles: colour, and where their centre lands in clip space.
	constexpr Push kTriangles[2] = {
		{ { 1.0f, 0.5f, 0.0f, 1.0f }, { -0.5f, 0.0f, 0.0f, 0.0f } },
		{ { 0.0f, 0.25f, 1.0f, 1.0f }, { 0.5f, 0.0f, 0.0f, 0.0f } },
	};

	// The quads: the sRGB texture magnified over 128x80 pixels, and the
	// UNORM one at 8x8 (of a 320x200 target).
	constexpr Push kQuads[2] = {
		{ {}, { -0.5f, 0.5f, 0.4f, 0.4f } },
		{ {}, { 0.5f, 0.5f, 4.0f / 160.0f, 4.0f / 100.0f } },
	};

	constexpr uint32_t kTextureSize = 64;
	constexpr uint8_t kQuadrants[4][3] = { { 200, 40, 40 }, { 40, 200, 40 }, { 40, 40, 200 }, { 230, 230, 230 } };
	constexpr uint8_t kLevelColours[3][3] = { { 255, 0, 0 }, { 0, 255, 0 }, { 60, 90, 220 } };

	using Level = std::vector<uint8_t>;

	// The engine's textures: RGBA8 with a 2x2 box-filtered chain down to 1x1.
	std::vector<Level> QuadrantChain()
	{
		std::vector<Level> levels(1, Level(kTextureSize * kTextureSize * 4));
		for (uint32_t y = 0; y < kTextureSize; ++y)
			for (uint32_t x = 0; x < kTextureSize; ++x)
			{
				const uint8_t* c = kQuadrants[(y >= kTextureSize / 2 ? 2 : 0) + (x >= kTextureSize / 2 ? 1 : 0)];
				uint8_t* px = &levels[0][(y * kTextureSize + x) * 4];
				px[0] = c[0], px[1] = c[1], px[2] = c[2], px[3] = 255;
			}
		for (uint32_t size = kTextureSize / 2; size >= 1; size /= 2)
		{
			const Level& above = levels.back();
			Level level(size * size * 4);
			for (uint32_t y = 0; y < size; ++y)
				for (uint32_t x = 0; x < size; ++x)
					for (uint32_t c = 0; c < 4; ++c)
					{
						const uint32_t s = size * 2;
						const uint32_t sum = above[((2 * y) * s + 2 * x) * 4 + c] + above[((2 * y) * s + 2 * x + 1) * 4 + c]
							+ above[((2 * y + 1) * s + 2 * x) * 4 + c] + above[((2 * y + 1) * s + 2 * x + 1) * 4 + c];
						level[(y * size + x) * 4 + c] = (uint8_t)((sum + 2) / 4);
					}
			levels.push_back(std::move(level));
		}
		return levels;
	}

	// Every level one colour (level 2 and below the same), so a draw shows
	// which level it sampled.
	std::vector<Level> LevelChain()
	{
		std::vector<Level> levels;
		for (uint32_t size = kTextureSize, index = 0; size >= 1; size /= 2, ++index)
		{
			const uint8_t* c = kLevelColours[std::min(index, 2u)];
			Level level(size * size * 4);
			for (uint32_t i = 0; i < size * size; ++i)
				level[i * 4 + 0] = c[0], level[i * 4 + 1] = c[1], level[i * 4 + 2] = c[2], level[i * 4 + 3] = 255;
			levels.push_back(std::move(level));
		}
		return levels;
	}

	int SrgbToLinearByte(uint8_t value)
	{
		const double c = value / 255.0;
		return (int)std::lround((c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4)) * 255.0);
	}

	struct Probe
	{
		uint32_t X, Y;
		int Rgb[3];
		bool Clear;
	};

	// What a 320x200 frame shows: the clear colour away from everything,
	// the triangles' colours, the sRGB quadrants decoded to linear, and
	// level 3 of the level-coloured texture.
	std::vector<Probe> Probes(uint32_t width, uint32_t height)
	{
		std::vector<Probe> probes = {
			{ 2, 2, {}, true }, { width - 3, 2, {}, true }, { 2, height - 3, {}, true }, { width - 3, height - 3, {}, true },
			{ width / 2, height / 2, {}, true },
		};
		for (const Push& triangle : kTriangles)
			probes.push_back({ (uint32_t)std::lround((triangle.Offset[0] + 1.0) / 2.0 * width), height / 2,
				{ (int)std::lround(triangle.Color[0] * 255), (int)std::lround(triangle.Color[1] * 255), (int)std::lround(triangle.Color[2] * 255) }, false });
		const uint32_t quadrantX[2] = { 48, 112 }, quadrantY[2] = { 30, 70 };
		for (uint32_t q = 0; q < 4; ++q)
			probes.push_back({ quadrantX[q % 2], quadrantY[q / 2],
				{ SrgbToLinearByte(kQuadrants[q][0]), SrgbToLinearByte(kQuadrants[q][1]), SrgbToLinearByte(kQuadrants[q][2]) }, false });
		probes.push_back({ 240, 50, { kLevelColours[2][0], kLevelColours[2][1], kLevelColours[2][2] }, false });
		// The compare quad spans x 80..240, y 145..185: shadowed on its left
		// half, lit on its right.
		const auto byte = [](float v) { return (int)std::lround(v * 255.0f); };
		probes.push_back({ 120, 165, { byte(kCompareColours[1][0]), byte(kCompareColours[1][1]), byte(kCompareColours[1][2]) }, false });
		probes.push_back({ 200, 165, { byte(kCompareColours[0][0]), byte(kCompareColours[0][1]), byte(kCompareColours[0][2]) }, false });
		probes.push_back({ 266, 25, { byte(kCubeFaces[0][0]), byte(kCubeFaces[0][1]), byte(kCubeFaces[0][2]) }, false });
		probes.push_back({ 294, 25, { byte(kCubeClear[0]), byte(kCubeClear[1]), byte(kCubeClear[2]) }, false });
		probes.push_back({ 28, 165, { byte(kDepthQuad.Color[0]), byte(kDepthQuad.Color[0]), byte(kDepthQuad.Color[0]) }, false });
		probes.push_back({ 52, 165, { 255, 255, 255 }, false });
		// The set: entry 0 is the level-coloured texture at level 0, entry 1
		// the quadrants' top right (decoded to linear).
		probes.push_back({ 266, 165, { kLevelColours[0][0], kLevelColours[0][1], kLevelColours[0][2] }, false });
		probes.push_back({ 294, 165, { SrgbToLinearByte(kQuadrants[1][0]), SrgbToLinearByte(kQuadrants[1][1]), SrgbToLinearByte(kQuadrants[1][2]) }, false });
		probes.push_back({ 288, 100, { (int)kComputeSource[0] * 2 + 1, (int)kComputeSource[1] * 2 + 1, (int)kComputeSource[2] * 2 + 1 }, false });
		return probes;
	}

	struct Smoke
	{
		std::unique_ptr<platform::Platform> Platform;
		std::unique_ptr<platform::Window> Window;
		std::unique_ptr<webgpu::WebGpuDevice> Device;
		std::unique_ptr<webgpu::CanvasPresenter> Presenter;
		rhi::PipelineHandle Pipeline;
		rhi::BufferHandle Vertices;
		rhi::PipelineHandle TexturedPipeline;
		rhi::BufferHandle Quad;
		rhi::TextureHandle Textures[2];
		rhi::SamplerHandle Sampler;
		rhi::PipelineHandle DepthPipeline;
		rhi::PipelineHandle ComparePipeline;
		rhi::TextureHandle Depth;
		rhi::SamplerHandle CompareSampler;
		rhi::PipelineHandle DepthReadPipeline;
		rhi::SamplerHandle NearestSampler;
		rhi::BufferHandle Colours;
		rhi::PipelineHandle CubePipeline;
		rhi::TextureHandle Cube;
		rhi::TextureHandle CubeFaceView; // +Y, level 1
		rhi::TextureHandle CubeXView;    // +X, level 0 (read back)
		rhi::PipelineHandle SetPipeline;
		rhi::PipelineHandle ComputePipeline;
		rhi::PipelineHandle ComputedPipeline;
		rhi::BufferHandle ComputeSource;
		rhi::BufferHandle ComputeResult;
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

		list.BindPipeline(smoke.ComputePipeline);
		const rhi::ResourceBinding compute[] = { rhi::ResourceBinding::Of(smoke.ComputeSource), rhi::ResourceBinding::Of(smoke.ComputeResult) };
		list.SetResources(compute);
		list.Dispatch(1, 1, 1);

		rhi::AttachmentDesc cubeFace;
		cubeFace.Colors[0] = smoke.CubeFaceView;
		cubeFace.ColorCount = 1;
		cubeFace.LoadColor = true;
		for (int c = 0; c < 4; ++c)
			cubeFace.ClearValues[0][c] = kCubeClear[c];
		list.BeginRendering({ &cubeFace, 1 });
		list.EndRendering();

		rhi::AttachmentDesc depthTarget;
		depthTarget.ColorCount = 0;
		depthTarget.Depth = smoke.Depth;
		depthTarget.LoadDepth = true;
		list.BeginRendering({ &depthTarget, 1 });
		list.SetViewport(0.0f, (float)kDepthSize, (float)kDepthSize, -(float)kDepthSize);
		list.SetScissor(0, 0, kDepthSize, kDepthSize);
		list.BindPipeline(smoke.DepthPipeline);
		list.BindVertexBuffer(smoke.Quad);
		list.PushConstants(rhi::kPushStageVertex, 0, &kDepthQuad, sizeof kDepthQuad);
		list.Draw(6);
		list.EndRendering();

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
		list.BindPipeline(smoke.TexturedPipeline);
		list.BindVertexBuffer(smoke.Quad);
		for (uint32_t i = 0; i < 2; ++i)
		{
			const rhi::ResourceBinding texture[] = { rhi::ResourceBinding::Of(smoke.Textures[i], smoke.Sampler) };
			list.SetResources(texture);
			list.PushConstants(rhi::kPushStageVertex | rhi::kPushStageFragment, 0, &kQuads[i], sizeof kQuads[i]);
			list.Draw(6);
		}
		list.BindPipeline(smoke.ComparePipeline);
		const rhi::ResourceBinding compareResources[] = { rhi::ResourceBinding::Of(smoke.Depth, smoke.CompareSampler), rhi::ResourceBinding::Of(smoke.Colours) };
		list.SetResources(compareResources);
		list.PushConstants(rhi::kPushStageVertex | rhi::kPushStageFragment, 0, &kCompareQuad, sizeof kCompareQuad);
		list.Draw(6);
		list.BindPipeline(smoke.CubePipeline);
		const rhi::ResourceBinding cube[] = { rhi::ResourceBinding::Of(smoke.Cube, smoke.Sampler) };
		list.SetResources(cube);
		list.PushConstants(rhi::kPushStageVertex | rhi::kPushStageFragment, 0, &kCubeQuad, sizeof kCubeQuad);
		list.Draw(6);
		list.BindPipeline(smoke.DepthReadPipeline);
		const rhi::ResourceBinding depthValues[] = { rhi::ResourceBinding::Of(smoke.Depth, smoke.NearestSampler) };
		list.SetResources(depthValues);
		list.PushConstants(rhi::kPushStageVertex | rhi::kPushStageFragment, 0, &kDepthReadQuad, sizeof kDepthReadQuad);
		list.Draw(6);
		list.BindPipeline(smoke.SetPipeline);
		const rhi::TextureHandle setEntries[] = { smoke.Textures[1], smoke.Textures[0] };
		const rhi::ResourceBinding set[] = { rhi::ResourceBinding::OfSet(setEntries) };
		list.SetResources(set);
		list.PushConstants(rhi::kPushStageVertex | rhi::kPushStageFragment, 0, &kSetQuad, sizeof kSetQuad);
		list.Draw(6);
		list.BindPipeline(smoke.ComputedPipeline);
		const rhi::ResourceBinding computed[] = { rhi::ResourceBinding::Of(smoke.ComputeResult) };
		list.SetResources(computed);
		list.PushConstants(rhi::kPushStageVertex | rhi::kPushStageFragment, 0, &kComputedQuad, sizeof kComputedQuad);
		list.Draw(6);
		list.EndRendering();
		list.End();
		const rhi::CommandListHandle lists[] = { smoke.List };
		smoke.Device->Submit(smoke.Device->GetQueue(rhi::QueueKind::Graphics), lists, {}, {});
		if (smoke_take_read_request())
		{
			smoke.Device->ReadTextureAsync(smoke.CubeXView, [](bool ok, std::vector<uint8_t> texels, uint32_t width, uint32_t) {
				uint16_t texel[4] = {};
				const bool read = ok && width == kCubeSize && texels.size() >= sizeof texel;
				if (read)
					std::memcpy(texel, texels.data(), sizeof texel);
				bool match = read;
				for (uint32_t c = 0; c < 4; ++c)
					match = match && texel[c] == ToHalf(kCubeFaces[0][c]);
				smoke_report_face_read(read ? 1 : 0, texel[0], texel[1], texel[2], texel[3], match ? 1 : 0);
			});
			const int clear[3] = { (int)std::lround(smoke.Clear[0] * 255), (int)std::lround(smoke.Clear[1] * 255), (int)std::lround(smoke.Clear[2] * 255) };
			const bool bgra = smoke.Device->GetTexture(frameTarget) && wgpuTextureGetFormat(smoke.Device->GetTexture(frameTarget)) == WGPUTextureFormat_BGRA8Unorm;
			smoke.Device->ReadTextureAsync(frameTarget, [clear, bgra](bool ok, std::vector<uint8_t> pixels, uint32_t width, uint32_t height) {
				if (ok)
				{
					for (const Probe& p : Probes(width, height))
					{
						const uint8_t* px = pixels.data() + ((size_t)p.Y * width + p.X) * 4;
						const int* want = p.Clear ? clear : p.Rgb;
						smoke_report_probe((int)p.X, (int)p.Y, bgra ? px[2] : px[0], px[1], bgra ? px[0] : px[2], px[3], want[0], want[1], want[2]);
					}
				}
				smoke_report_read_done(ok ? 1 : 0, (int)width, (int)height);
			});
		}
		if (!offscreen)
			smoke.Presenter->EndFrame();
		smoke_report_frame(++smoke.Drawn, smoke.Clear[0], smoke.Clear[1], smoke.Clear[2], (int)smoke.Device->CachedResourceGroups());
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

		rhi::ShaderDesc texturedVertex;
		texturedVertex.Wgsl = kTexturedShader;
		texturedVertex.Stage = rhi::ShaderStage::Vertex;
		texturedVertex.DebugName = "smoke_textured.vert";
		rhi::ShaderDesc texturedFragment = texturedVertex;
		texturedFragment.Stage = rhi::ShaderStage::Fragment;
		texturedFragment.DebugName = "smoke_textured.frag";
		const rhi::PipelineStateDesc::Attribute quadAttributes[] = {
			{ 0, rhi::Format::R32G32_SFLOAT, 0 },
			{ 1, rhi::Format::R32G32_SFLOAT, 2 * sizeof(float) },
		};
		rhi::PipelineStateDesc textured = desc;
		textured.VertexShader = device.CreateShaderFromDesc(texturedVertex);
		textured.FragmentShader = device.CreateShaderFromDesc(texturedFragment);
		textured.VertexStride = 4 * sizeof(float);
		textured.VertexAttributes = quadAttributes;
		const rhi::ResourceSlot texturedSlots[] = { { .Kind = rhi::ResourceKind::Texture, .Name = "texture" } };
		textured.Resources.Slots = texturedSlots;
		smoke.TexturedPipeline = device.CreatePipeline(textured, "smoke_textured");

		// Two triangles; the top of the quad (clip-space y = 1) is the
		// texture's first row.
		const float quad[] = {
			-1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 0.0f, -1.0f, -1.0f, 0.0f, 1.0f,
			-1.0f, -1.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 1.0f, -1.0f, 1.0f, 1.0f,
		};
		smoke.Quad = device.CreateBuffer({ sizeof quad, false, rhi::BufferUsage::Vertex }, "smoke.quad");
		device.SetBufferData(smoke.Quad, quad, sizeof quad, 0);
		smoke.Textures[0] = device.CreateTextureFromBakedMips(kTextureSize, kTextureSize, QuadrantChain(), rhi::Format::R8G8B8A8_SRGB, "smoke.quadrants");
		smoke.Textures[1] = device.CreateTextureFromBakedMips(kTextureSize, kTextureSize, LevelChain(), rhi::Format::R8G8B8A8_UNORM, "smoke.levels");
		smoke.Sampler = device.CreateSampler({ .Linear = true, .Repeat = true }, "smoke.sampler");

		rhi::ShaderDesc depthVertex;
		depthVertex.Wgsl = kDepthShader;
		depthVertex.Stage = rhi::ShaderStage::Vertex;
		depthVertex.DebugName = "smoke_depth.vert";
		const rhi::PipelineStateDesc::Attribute depthAttributes[] = { { 0, rhi::Format::R32G32_SFLOAT, 0 } };
		rhi::PipelineStateDesc depthDesc;
		depthDesc.VertexShader = device.CreateShaderFromDesc(depthVertex);
		depthDesc.VertexStride = 4 * sizeof(float);
		depthDesc.VertexAttributes = depthAttributes;
		depthDesc.EnableBlend = false;
		depthDesc.ColorAttachmentCount = 0;
		depthDesc.DepthTestEnable = true;
		depthDesc.DepthWriteEnable = true;
		depthDesc.DepthCompareOp = rhi::CompareOp::Less;
		depthDesc.DepthAttachmentFormat = rhi::Format::D32_SFLOAT;
		depthDesc.PushConstantSize = sizeof(Push);
		depthDesc.PushConstantStages = rhi::kPushStageVertex;
		smoke.DepthPipeline = device.CreatePipeline(depthDesc, "smoke_depth");

		rhi::ShaderDesc compareVertex;
		compareVertex.Wgsl = kCompareShader;
		compareVertex.Stage = rhi::ShaderStage::Vertex;
		compareVertex.DebugName = "smoke_compare.vert";
		rhi::ShaderDesc compareFragment = compareVertex;
		compareFragment.Stage = rhi::ShaderStage::Fragment;
		compareFragment.DebugName = "smoke_compare.frag";
		rhi::PipelineStateDesc compare = textured;
		compare.VertexShader = device.CreateShaderFromDesc(compareVertex);
		compare.FragmentShader = device.CreateShaderFromDesc(compareFragment);
		const rhi::ResourceSlot compareSlots[] = {
			{ .Kind = rhi::ResourceKind::ShadowTexture, .Name = "depth" },
			{ .Kind = rhi::ResourceKind::Buffer, .Name = "colours" },
		};
		compare.Resources.Slots = compareSlots;
		smoke.ComparePipeline = device.CreatePipeline(compare, "smoke_compare");

		rhi::TextureDesc depthTexture;
		depthTexture.Width = kDepthSize;
		depthTexture.Height = kDepthSize;
		depthTexture.PixelFormat = rhi::Format::D32_SFLOAT;
		depthTexture.DepthTarget = true;
		smoke.Depth = device.CreateTexture(depthTexture, nullptr, 0, "smoke.depth");
		smoke.CompareSampler = device.CreateSampler({ .Linear = false, .Repeat = false, .CompareEnable = true, .Compare = rhi::CompareOp::Less },
			"smoke.compareSampler");
		rhi::ShaderDesc depthReadVertex;
		depthReadVertex.Wgsl = kDepthReadShader;
		depthReadVertex.Stage = rhi::ShaderStage::Vertex;
		depthReadVertex.DebugName = "smoke_depth_read.vert";
		rhi::ShaderDesc depthReadFragment = depthReadVertex;
		depthReadFragment.Stage = rhi::ShaderStage::Fragment;
		depthReadFragment.DebugName = "smoke_depth_read.frag";
		rhi::PipelineStateDesc depthRead = textured;
		depthRead.VertexShader = device.CreateShaderFromDesc(depthReadVertex);
		depthRead.FragmentShader = device.CreateShaderFromDesc(depthReadFragment);
		const rhi::ResourceSlot depthReadSlots[] = { { .Kind = rhi::ResourceKind::TextureUnfilterable, .Name = "depth values" } };
		depthRead.Resources.Slots = depthReadSlots;
		smoke.DepthReadPipeline = device.CreatePipeline(depthRead, "smoke_depth_read");
		smoke.NearestSampler = device.CreateSampler({ .Linear = false, .Repeat = false }, "smoke.nearestSampler");
		smoke.Colours = device.CreateBuffer({ sizeof kCompareColours, false, rhi::BufferUsage::Storage }, "smoke.colours");
		device.SetBufferData(smoke.Colours, kCompareColours, sizeof kCompareColours, 0);

		rhi::ShaderDesc cubeVertex;
		cubeVertex.Wgsl = kCubeShader;
		cubeVertex.Stage = rhi::ShaderStage::Vertex;
		cubeVertex.DebugName = "smoke_cube.vert";
		rhi::ShaderDesc cubeFragment = cubeVertex;
		cubeFragment.Stage = rhi::ShaderStage::Fragment;
		cubeFragment.DebugName = "smoke_cube.frag";
		rhi::PipelineStateDesc cubeDesc = textured;
		cubeDesc.VertexShader = device.CreateShaderFromDesc(cubeVertex);
		cubeDesc.FragmentShader = device.CreateShaderFromDesc(cubeFragment);
		const rhi::ResourceSlot cubeSlots[] = { { .Kind = rhi::ResourceKind::Texture, .Dimension = rhi::TextureDimension::Cube, .Name = "cube" } };
		cubeDesc.Resources.Slots = cubeSlots;
		smoke.CubePipeline = device.CreatePipeline(cubeDesc, "smoke_cube");

		rhi::TextureDesc cubeTexture;
		cubeTexture.Width = kCubeSize;
		cubeTexture.Height = kCubeSize;
		cubeTexture.MipLevels = 2;
		cubeTexture.PixelFormat = rhi::Format::R16G16B16A16_SFLOAT;
		cubeTexture.RenderTarget = true;
		cubeTexture.Cube = true;
		smoke.Cube = device.CreateTexture(cubeTexture, nullptr, 0, "smoke.cube");
		for (uint32_t face = 0; face < 6; ++face)
		{
			std::vector<uint16_t> texels(kCubeSize * kCubeSize * 4);
			for (uint32_t i = 0; i < kCubeSize * kCubeSize; ++i)
				for (uint32_t c = 0; c < 4; ++c)
					texels[i * 4 + c] = ToHalf(kCubeFaces[face][c]);
			device.SetTextureSubresource(smoke.Cube, 0, face, texels.data(), texels.size() * sizeof(uint16_t));
		}
		smoke.CubeFaceView = device.CreateTextureView(smoke.Cube, { .BaseMip = 1, .MipCount = 1, .BaseLayer = 2, .LayerCount = 1 }, "smoke.cube.+Y.1");
		smoke.CubeXView = device.CreateTextureView(smoke.Cube, { .BaseMip = 0, .MipCount = 1, .BaseLayer = 0, .LayerCount = 1 }, "smoke.cube.+X.0");

		rhi::ShaderDesc setVertex;
		setVertex.Wgsl = kSetShader;
		setVertex.Stage = rhi::ShaderStage::Vertex;
		setVertex.DebugName = "smoke_set.vert";
		rhi::ShaderDesc setFragment = setVertex;
		setFragment.Stage = rhi::ShaderStage::Fragment;
		setFragment.DebugName = "smoke_set.frag";
		rhi::PipelineStateDesc setDesc = textured;
		setDesc.VertexShader = device.CreateShaderFromDesc(setVertex);
		setDesc.FragmentShader = device.CreateShaderFromDesc(setFragment);
		const rhi::ResourceSlot setSlots[] = { { .Kind = rhi::ResourceKind::TextureSet, .Capacity = 2, .Name = "set" } };
		setDesc.Resources.Slots = setSlots;
		smoke.SetPipeline = device.CreatePipeline(setDesc, "smoke_set");
		if (device.ResourceSetCapacity(setSlots[0]) != 2 || device.ResourceSetEntry(smoke.Textures[0], {}, 1) != 1)
			HEARTH_LOG_ERROR(LogSmoke, "a set slot's capacity or entry index is not WebGPU's");

		rhi::ShaderDesc computeShader;
		computeShader.Wgsl = kComputeShader;
		computeShader.Stage = rhi::ShaderStage::Compute;
		computeShader.DebugName = "smoke_double.comp";
		rhi::ComputePipelineDesc computeDesc;
		computeDesc.ComputeShader = device.CreateShaderFromDesc(computeShader);
		const rhi::ResourceSlot computeSlots[] = {
			{ .Kind = rhi::ResourceKind::Buffer, .Name = "source" },
			{ .Kind = rhi::ResourceKind::BufferRW, .Name = "result" },
		};
		computeDesc.Resources.Slots = computeSlots;
		smoke.ComputePipeline = device.CreateComputePipeline(computeDesc, "smoke_double");
		smoke.ComputeSource = device.CreateBuffer({ sizeof kComputeSource, false, rhi::BufferUsage::Storage }, "smoke.computeSource");
		device.SetBufferData(smoke.ComputeSource, kComputeSource, sizeof kComputeSource, 0);
		smoke.ComputeResult = device.CreateBuffer({ sizeof kComputeSource, false, rhi::BufferUsage::Storage }, "smoke.computeResult");
		rhi::ShaderDesc computedVertex;
		computedVertex.Wgsl = kComputedShader;
		computedVertex.Stage = rhi::ShaderStage::Vertex;
		computedVertex.DebugName = "smoke_computed.vert";
		rhi::ShaderDesc computedFragment = computedVertex;
		computedFragment.Stage = rhi::ShaderStage::Fragment;
		computedFragment.DebugName = "smoke_computed.frag";
		rhi::PipelineStateDesc computedDesc = textured;
		computedDesc.VertexShader = device.CreateShaderFromDesc(computedVertex);
		computedDesc.FragmentShader = device.CreateShaderFromDesc(computedFragment);
		const rhi::ResourceSlot computedSlots[] = { { .Kind = rhi::ResourceKind::Buffer, .Name = "values" } };
		computedDesc.Resources.Slots = computedSlots;
		smoke.ComputedPipeline = device.CreatePipeline(computedDesc, "smoke_computed");

		for (const Probe& p : Probes(320, 200))
			smoke_report_expected((int)p.X, (int)p.Y, p.Rgb[0], p.Rgb[1], p.Rgb[2], p.Clear ? 1 : 0);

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
