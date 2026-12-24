// The web build's smoke test: the platform's canvas window, the WebGPU
// device (asked for through rhi::RequestDevice), and frames driven by the
// browser through Loop::RunFrame, each one a WebGpuPresenter frame whose
// one client is the smoke: its offscreen work is a graph of its own
// (RecordTargets) and its draws a pass over the canvas (RecordSwapchain),
// recorded on loom's workers. The presenter's own checks (`presenter.*`)
// are the client calls' order, the frame slots cycling and reaching every
// pass's list, the passes recorded off the main thread, and the canvas's
// depth. Each frame clears the canvas to a colour that changes with time
// (the presenter's clear, asked of the client), draws two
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
// another (a read-only and a read-write slot). Offscreen checks, read back
// with ReadTextureAsync / ReadBufferAsync on a read request and reported in
// `hearthSmoke.checks` (name, ok, what was read): a 2D array's and a cube
// array's chosen layer, a colour copy of a region, a depth copy of part of a
// texture (WebGPU's draw path) onto one cleared to a depth clear value, a
// buffer read, two rows copied at the device's 256-byte pitch into a
// Readback buffer and read where they lie, a render area's clear of part of a colour and a depth target,
// a line-fill quad's edges, a uint vertex attribute's every bit, a shader
// reloaded in place, (with
// texture-formats-tier1) an rg16unorm target, and each block-compressed
// format the adapter has (`compressed.<format>`: a chain uploaded and
// sampled, its levels copied into a smaller texture, one block copied and
// one written, rows of blocks copied to a buffer). The main pass is a timed label:
// `hearthSmoke.timedPasses` counts the GPU times the device reported.
//
// What it does is reported to the page for a test to check: `hearthSmoke`
// holds the frame count, the last clear colour, the resource bind groups
// the device has cached (nine, however many frames), the input events seen and
// `expected`, the pixels to check (`clear` for the clear colour); setting
// `hearthSmoke.paused = true` holds the clear colour, and
// `hearthSmoke.readRequest = true` reads the next frame back through
// Presenter::ReadTargetAsync into `hearthSmoke.probes` (each with what it
// got and what it wants).
//
// With `?offscreen` in the page's URL the presenter draws into an image of
// its own instead of the canvas (headless browsers whose canvas does not
// present can still be checked that way).

#include "hearth/Log.h"
#include "hearth/Loop.h"
#include "hearth/platform/Platform.h"
#include "hearth/platform/Window.h"
#include "hearth/rhi/DeviceRequest.h"
#include "hearth/rhi/webgpu/WebGpuPresenter.h"
#include "hearth/rhi/webgpu/WebGpuDevice.h"

#include <emscripten/emscripten.h>

#include <atomic>

#include "loom/loom.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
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

EM_JS(void, smoke_report_check, (const char* name, int ok, const char* detail), {
	const s = globalThis.hearthSmoke;
	s.checks = s.checks || {};
	s.checks[UTF8ToString(Number(name))] = { ok: ok != 0, detail: UTF8ToString(Number(detail)) };
});

EM_JS(void, smoke_report_timing, (int count, int tier1, int timestamps), {
	const s = globalThis.hearthSmoke;
	s.timedPasses = count;
	s.tier1 = tier1 != 0;
	s.timestampQuery = timestamps != 0;
});

EM_JS(int, smoke_offscreen, (), {
	return new URLSearchParams(location.search).has("offscreen") ? 1 : 0;
});

namespace {

	using namespace hearth;
	namespace rhi = hearth::rhi;
	namespace rg = hearth::rg;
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

	// The offscreen checks' full-screen shaders (no vertex buffer).
	// Pixel 0: layer 2 of a 2D array; pixel 1: cube 1's +X of a cube array.
	constexpr const char* kArraysShader = R"(
@group(0) @binding(0) var layers : texture_2d_array<f32>;
@group(0) @binding(1) var layersSampler : sampler;
@group(0) @binding(2) var cubes : texture_cube_array<f32>;
@group(0) @binding(3) var cubesSampler : sampler;

@vertex fn vs(@builtin(vertex_index) i : u32) -> @builtin(position) vec4f {
	let corner = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
	return vec4f(corner * 2.0 - 1.0, 0.0, 1.0);
}

@fragment fn fs(@builtin(position) at : vec4f) -> @location(0) vec4f {
	if (at.x < 1.0) {
		return vec4f(textureSampleLevel(layers, layersSampler, vec2f(0.5), 2, 0.0).r, 0.0, 0.0, 1.0);
	}
	return vec4f(textureSampleLevel(cubes, cubesSampler, vec3f(1.0, 0.0, 0.0), 1, 0.0).r, 0.0, 0.0, 1.0);
}
)";
	// A compressed chain's finest level on the left pixel, and on the right
	// one a level its smaller copy holds.
	constexpr const char* kCompressedShader = R"(
@group(0) @binding(0) var whole : texture_2d<f32>;
@group(0) @binding(1) var wholeSampler : sampler;
@group(0) @binding(2) var smaller : texture_2d<f32>;
@group(0) @binding(3) var smallerSampler : sampler;

@vertex fn vs(@builtin(vertex_index) i : u32) -> @builtin(position) vec4f {
	let corner = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
	return vec4f(corner * 2.0 - 1.0, 0.0, 1.0);
}

@fragment fn fs(@builtin(position) at : vec4f) -> @location(0) vec4f {
	if (at.x < 1.0) {
		return vec4f(textureLoad(whole, vec2i(1, 2), 0).r, 0.0, 0.0, 1.0);
	}
	return vec4f(textureLoad(smaller, vec2i(1, 0), 2).r, 0.0, 0.0, 1.0);
}
)";
	// White lines: a line-fill pipeline's quad edges.
	constexpr const char* kLinesShader = R"(
@vertex fn vs(@location(0) position : vec2f) -> @builtin(position) vec4f {
	return vec4f(position, 0.0, 1.0);
}

@fragment fn fs() -> @location(0) vec4f {
	return vec4f(1.0);
}
)";
	// A uint vertex attribute's bytes as the colour (R the lowest).
	constexpr const char* kUintShader = R"(
struct Out {
	@builtin(position) position : vec4f,
	@location(0) @interpolate(flat) value : u32,
}

@vertex fn vs(@location(0) position : vec2f, @location(1) value : u32) -> Out {
	return Out(vec4f(position, 0.0, 1.0), value);
}

@fragment fn fs(@location(0) @interpolate(flat) value : u32) -> @location(0) vec4f {
	return unpack4x8unorm(value);
}
)";
	// Above 2^24, where a float attribute would round it.
	constexpr uint32_t kUintValue = 0xFF804021u;
	// A colour the reload replaces.
	constexpr const char* kReloadBefore = R"(
@vertex fn vs(@builtin(vertex_index) i : u32) -> @builtin(position) vec4f {
	let corner = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
	return vec4f(corner * 2.0 - 1.0, 0.0, 1.0);
}

@fragment fn fs() -> @location(0) vec4f {
	return vec4f(1.0, 0.0, 0.0, 1.0);
}
)";
	constexpr const char* kReloadAfter = R"(
@vertex fn vs(@builtin(vertex_index) i : u32) -> @builtin(position) vec4f {
	let corner = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
	return vec4f(corner * 2.0 - 1.0, 0.0, 1.0);
}

@fragment fn fs() -> @location(0) vec4f {
	return vec4f(10.0 / 255.0, 200.0 / 255.0, 30.0 / 255.0, 1.0);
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

	// Counts the GPU times the device reports for timed labels.
	struct SmokeTiming final : rhi::GpuTimingSink
	{
		explicit SmokeTiming(int* count) : Count(count) {}
		int* Count = nullptr;
		uint32_t CurrentFrameIndex() const override { return 0; }
		void PlotValue(const char*, double) override {}
		void GpuPassPair(uint64_t, uint64_t, uint32_t, const char*, bool) override { ++*Count; }
	};

	struct Smoke
	{
		std::unique_ptr<platform::Platform> Platform;
		std::unique_ptr<platform::Window> Window;
		std::unique_ptr<webgpu::WebGpuDevice> Device;
		std::unique_ptr<webgpu::WebGpuPresenter> Presenter;
		std::unique_ptr<rhi::FrameClient> Client;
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
		// The offscreen checks.
		rhi::TextureHandle Layers, CubeLayers, ArraysTarget;
		rhi::PipelineHandle ArraysPipeline;
		rhi::TextureHandle CopySource, CopyTarget, DepthA, DepthB;
		// A colour and a depth cleared whole, then a quarter of each again.
		rhi::TextureHandle AreaColour, AreaDepth;
		rhi::TextureHandle LinesTarget;
		rhi::BufferHandle LinesVertices, LinesIndices;
		rhi::PipelineHandle LinesPipeline;
		rhi::TextureHandle UintTarget;
		rhi::BufferHandle UintVertices;
		rhi::PipelineHandle UintPipeline;
		rhi::TextureHandle ReloadTarget;
		rhi::PipelineHandle ReloadPipeline;
		rhi::TextureHandle Rg16Target;
		// One block-compressed format the adapter has: a 16x8 chain, the
		// 8x4 texture its other levels were copied into, a level one of its
		// blocks is copied and one written into, and what they are read by.
		struct CompressedCheck
		{
			rhi::Format Format = rhi::Format::Undefined;
			const char* Name = "";
			std::vector<std::vector<uint8_t>> Levels;
			rhi::TextureHandle Whole, Smaller, SmallerLast, Target, Drawn;
			rhi::BufferHandle Rows;
			rhi::PipelineHandle Pipeline;
			// What is still to be read, and whether all so far was right.
			int Reads = 4;
			bool Good = true;
			std::string Detail;
		};
		std::vector<std::unique_ptr<CompressedCheck>> Compressed;
		bool CompressedSizeRefused = false;
		bool CompressedReplaced = true;
		// Two rows of the copy source at the device's copy pitch, read where
		// they lie; the copy records until the read starts.
		rhi::BufferHandle PitchedRead;
		uint32_t PitchedPitch = 0;
		std::atomic<bool> PitchedReadStarted{ false };
		std::string ReloadResult;
		rhi::BufferHandle ComputeSource;
		rhi::BufferHandle ComputeResult;
		rg::TransientTexturePool Transients;
		std::thread::id MainThread;
		uint32_t Width = 0, Height = 0;
		Loop Frames;
		float Clear[3] = { 0.0f, 0.0f, 0.0f };
		int Drawn = 0;
		int TimedPasses = 0;
		SmokeTiming Timing{ &TimedPasses };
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

	rhi::PipelineHandle FullscreenPipeline(webgpu::WebGpuDevice& device, const char* wgsl, const char* name, rhi::Format format,
		std::span<const rhi::ResourceSlot> slots)
	{
		rhi::ShaderDesc vertex;
		vertex.Wgsl = wgsl;
		vertex.Stage = rhi::ShaderStage::Vertex;
		vertex.DebugName = name;
		rhi::ShaderDesc fragment = vertex;
		fragment.Stage = rhi::ShaderStage::Fragment;
		rhi::PipelineStateDesc desc;
		desc.VertexShader = device.CreateShaderFromDesc(vertex);
		desc.FragmentShader = device.CreateShaderFromDesc(fragment);
		desc.EnableBlend = false;
		desc.ColorAttachmentFormats[0] = format;
		desc.Resources.Slots = slots;
		return device.CreatePipeline(desc, name);
	}

	// A level of blocks of one value each: `first` and one more for every
	// block after the first.
	std::vector<uint8_t> ValueBlocks(rhi::Format format, uint32_t width, uint32_t height, uint32_t first)
	{
		const rhi::FormatBlock layout = rhi::BlockOf(format);
		std::vector<uint8_t> bytes(layout.LevelBytes(width, height));
		for (size_t at = 0; at < bytes.size(); at += layout.Bytes)
		{
			uint8_t* block = &bytes[at];
			const uint32_t value = first + (uint32_t)(at / layout.Bytes);
			switch (format)
			{
			case rhi::Format::BC4_UNORM: block[0] = block[1] = (uint8_t)value; break;
			case rhi::Format::BC5_UNORM: block[0] = block[1] = block[8] = block[9] = (uint8_t)value; break;
			case rhi::Format::BC7_UNORM:
			case rhi::Format::BC7_SRGB:
			{
				// Mode 6: eight 7-bit endpoints from bit 7, then their two
				// low bits; every index 0.
				block[0] = 0x40;
				const auto put = [block](uint32_t bit, uint32_t bits, uint32_t count) {
					for (uint32_t i = 0; i < count; ++i)
						block[(bit + i) / 8] |= (uint8_t)(((bits >> i) & 1u) << ((bit + i) % 8));
				};
				for (uint32_t endpoint = 0; endpoint < 8; ++endpoint)
					put(7 + 7 * endpoint, value >> 1, 7);
				put(63, value & 1u, 1);
				put(64, value & 1u, 1);
				break;
			}
			default:
				// ASTC's void extent: one colour, 16 bits a channel.
				block[0] = 0xFC;
				block[1] = 0xFD;
				for (uint32_t i = 2; i < 8; ++i)
					block[i] = 0xFF;
				for (uint32_t i = 8; i < 16; ++i)
					block[i] = (uint8_t)value;
				break;
			}
		}
		return bytes;
	}

	constexpr uint32_t CompressedValue(uint32_t mip) { return 40 + 40 * mip; }

	void CreateCompressedChecks(Smoke& smoke)
	{
		webgpu::WebGpuDevice& device = *smoke.Device;
		static const rhi::ResourceSlot slots[] = {
			{ .Kind = rhi::ResourceKind::Texture, .Name = "whole" },
			{ .Kind = rhi::ResourceKind::Texture, .Name = "smaller" },
		};
		const std::pair<rhi::Format, const char*> formats[] = {
			{ rhi::Format::BC7_UNORM, "compressed.bc7" }, { rhi::Format::BC7_SRGB, "compressed.bc7srgb" },
			{ rhi::Format::BC5_UNORM, "compressed.bc5" }, { rhi::Format::BC4_UNORM, "compressed.bc4" },
			{ rhi::Format::ASTC_4x4_UNORM, "compressed.astc" }, { rhi::Format::ASTC_4x4_SRGB, "compressed.astcsrgb" },
		};
		for (const auto& [format, name] : formats)
		{
			if (!device.SupportsFormat(format, rhi::TextureUsage::Sampled | rhi::TextureUsage::CopySrc | rhi::TextureUsage::CopyDst))
				continue;
			auto check = std::make_unique<Smoke::CompressedCheck>();
			check->Format = format;
			check->Name = name;
			for (uint32_t mip = 0; mip < 5; ++mip)
				check->Levels.push_back(ValueBlocks(format, std::max(16u >> mip, 1u), std::max(8u >> mip, 1u), CompressedValue(mip)));
			// Made as a streamed texture is: its coarse levels, then the
			// whole chain put behind them.
			check->Whole = device.CreateTextureFromBakedMips(8, 4, { check->Levels.begin() + 1, check->Levels.end() }, format, name);
			const rhi::TextureHandle whole = device.CreateUnwrittenTexture(16, 8, 5, format, name);
			device.CopyTextureLevels(check->Whole, 0, whole, 1, 4);
			device.SetTextureRegion(whole, 0, 0, 0, 0, 16, 8, check->Levels[0].data(), check->Levels[0].size());
			smoke.CompressedReplaced = device.ReplaceTexture(check->Whole, whole) && !device.ReplaceTexture(check->Whole, check->Whole) && smoke.CompressedReplaced;
			rhi::TextureDesc desc;
			desc.Width = 8;
			desc.Height = 4;
			desc.MipLevels = 4;
			desc.PixelFormat = format;
			check->Smaller = device.CreateTexture(desc, nullptr, 0, name);
			device.CopyTextureLevels(check->Whole, 1, check->Smaller, 0, 4);
			// Refused, and the copied level stays: a source without CopySrc.
			rhi::TextureDesc closed = desc;
			closed.Usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::CopyDst;
			const rhi::TextureHandle uncopied = device.CreateTexture(closed, nullptr, 0, "smoke.noCopySrc");
			device.CopyTextureLevels(uncopied, 0, check->Smaller, 0, 4);
			device.DestroyTexture(uncopied);
			rhi::TextureViewDesc last;
			last.BaseMip = 2;
			check->SmallerLast = device.CreateTextureView(check->Smaller, last, name);
			desc.Width = 16;
			desc.Height = 8;
			desc.MipLevels = 1;
			check->Target = device.CreateTexture(desc, check->Levels[0].data(), check->Levels[0].size(), name);
			// The last block of the target becomes the second one's.
			device.SetTextureRegion(check->Target, 0, 0, 12, 4, 4, 4, &check->Levels[0][rhi::BlockOf(format).Bytes], rhi::BlockOf(format).Bytes);
			rhi::TextureDesc drawn;
			drawn.Width = 2;
			drawn.Usage |= rhi::TextureUsage::ColorTarget;
			check->Drawn = device.CreateTexture(drawn, nullptr, 0, name);
			rhi::BufferDesc rows;
			rows.Size = 512;
			rows.Usage = rhi::BufferUsage::Readback | rhi::BufferUsage::TransferDst;
			check->Rows = device.CreateBuffer(rows, name);
			check->Pipeline = FullscreenPipeline(device, kCompressedShader, name, rhi::Format::R8G8B8A8_UNORM, slots);
			// Not whole blocks: refused by name before WebGPU sees it.
			desc.Width = 10;
			if (smoke.Compressed.empty())
				smoke.CompressedSizeRefused = !rhi::IsValid(device.CreateTexture(desc, nullptr, 0, "smoke.partialBlocks"));
			smoke.Compressed.push_back(std::move(check));
		}
	}

	void RecordCompressedChecks(Smoke& smoke, rhi::CommandList& list)
	{
		for (const auto& check : smoke.Compressed)
		{
			// The second block of the chain's finest level over the target's third.
			list.CopyTexture(check->Whole, check->Target, { .SrcX = 4, .DstX = 8, .Width = 4, .Height = 4 });
			if (!smoke.PitchedReadStarted.load(std::memory_order_acquire))
				list.CopyTextureToBuffer(check->Whole, check->Rows, 16, 8, 256);
			rhi::AttachmentDesc colour;
			colour.Colors[0] = check->Drawn;
			list.BeginRendering({ &colour, 1 });
			list.SetViewport(0.0f, 0.0f, 2.0f, 1.0f);
			list.SetScissor(0, 0, 2, 1);
			list.BindPipeline(check->Pipeline);
			const rhi::ResourceBinding bindings[] = { rhi::ResourceBinding::Of(check->Whole), rhi::ResourceBinding::Of(check->Smaller) };
			list.SetResources(bindings);
			list.Draw(3);
			list.EndRendering();
		}
	}

	void CreateChecks(Smoke& smoke)
	{
		CreateCompressedChecks(smoke);
		webgpu::WebGpuDevice& device = *smoke.Device;
		rhi::TextureDesc colour1x1;
		colour1x1.Usage |= rhi::TextureUsage::ColorTarget;

		// Three layers, red 50, 100, 150; two cubes, cube 1's +X red 0.5.
		rhi::TextureDesc layers;
		layers.ArrayLayers = 3;
		smoke.Layers = device.CreateTexture(layers, nullptr, 0, "smoke.layers");
		for (uint32_t layer = 0; layer < 3; ++layer)
		{
			const uint8_t texel[4] = { (uint8_t)(50 * (layer + 1)), 0, 0, 255 };
			device.SetTextureSubresource(smoke.Layers, 0, layer, texel, sizeof texel);
		}
		rhi::TextureDesc cubes;
		cubes.PixelFormat = rhi::Format::R16G16B16A16_SFLOAT;
		cubes.Cube = true;
		cubes.ArrayLayers = 2;
		smoke.CubeLayers = device.CreateTexture(cubes, nullptr, 0, "smoke.cubeLayers");
		for (uint32_t layer = 0; layer < 12; ++layer)
		{
			const uint16_t texel[4] = { ToHalf(layer == 6 ? 0.5f : 0.0f), 0, 0, ToHalf(1.0f) };
			device.SetTextureSubresource(smoke.CubeLayers, 0, layer, texel, sizeof texel);
		}
		rhi::TextureDesc arraysTarget = colour1x1;
		arraysTarget.Width = 2;
		smoke.ArraysTarget = device.CreateTexture(arraysTarget, nullptr, 0, "smoke.arraysTarget");
		static const rhi::ResourceSlot arraySlots[] = {
			{ .Kind = rhi::ResourceKind::Texture, .Dimension = rhi::TextureDimension::Texture2DArray, .Name = "layers" },
			{ .Kind = rhi::ResourceKind::Texture, .Dimension = rhi::TextureDimension::CubeArray, .Name = "cubes" },
		};
		smoke.ArraysPipeline = FullscreenPipeline(device, kArraysShader, "smoke_arrays", rhi::Format::R8G8B8A8_UNORM, arraySlots);

		// A 4x4 source whose texel (x, y) is red 16x + 4y; a cleared target;
		// two depth textures cleared to 0.25 and 1.
		std::vector<uint8_t> texels(4 * 4 * 4);
		for (uint32_t y = 0; y < 4; ++y)
			for (uint32_t x = 0; x < 4; ++x)
			{
				uint8_t* t = &texels[(y * 4 + x) * 4];
				t[0] = (uint8_t)(16 * x + 4 * y), t[1] = 0, t[2] = 0, t[3] = 255;
			}
		rhi::TextureDesc copy;
		copy.Width = copy.Height = 4;
		smoke.CopySource = device.CreateTexture(copy, texels.data(), texels.size(), "smoke.copySource");
		smoke.PitchedPitch = rhi::CopyRowPitch(4 * 4, device.GetLimits());
		rhi::BufferDesc pitched;
		pitched.Size = (uint64_t)smoke.PitchedPitch * 2;
		pitched.Usage = rhi::BufferUsage::Readback | rhi::BufferUsage::TransferDst;
		smoke.PitchedRead = device.CreateBuffer(pitched, "smoke.pitchedRead");
		copy.Usage |= rhi::TextureUsage::ColorTarget;
		smoke.CopyTarget = device.CreateTexture(copy, nullptr, 0, "smoke.copyTarget");
		rhi::TextureDesc depth;
		depth.Width = depth.Height = 2;
		depth.PixelFormat = rhi::Format::D32_SFLOAT;
		depth.Usage |= rhi::TextureUsage::DepthTarget;
		smoke.DepthA = device.CreateTexture(depth, nullptr, 0, "smoke.depthA");
		smoke.DepthB = device.CreateTexture(depth, nullptr, 0, "smoke.depthB");
		rhi::TextureDesc area = copy;
		smoke.AreaColour = device.CreateTexture(area, nullptr, 0, "smoke.areaColour");
		area.PixelFormat = rhi::Format::D32_SFLOAT;
		area.Usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::DepthTarget | rhi::TextureUsage::CopySrc;
		smoke.AreaDepth = device.CreateTexture(area, nullptr, 0, "smoke.areaDepth");

		// A quad of corners at +-0.375 of an 8x8 target: its edges run
		// through texel centres (row 2 at the top, a diagonal from (2, 2)).
		rhi::TextureDesc lines = colour1x1;
		lines.Width = lines.Height = 8;
		smoke.LinesTarget = device.CreateTexture(lines, nullptr, 0, "smoke.linesTarget");
		const float corners[] = { -0.375f, 0.375f, 0.375f, 0.375f, 0.375f, -0.375f, -0.375f, -0.375f };
		const uint32_t indices[] = { 0, 1, 2, 2, 3, 0 };
		smoke.LinesVertices = device.CreateBuffer({ sizeof corners, false, rhi::BufferUsage::Vertex }, "smoke.linesVertices");
		device.SetBufferData(smoke.LinesVertices, corners, sizeof corners, 0);
		smoke.LinesIndices = device.CreateBuffer({ sizeof indices, false, rhi::BufferUsage::Index }, "smoke.linesIndices");
		device.SetBufferData(smoke.LinesIndices, indices, sizeof indices, 0);
		rhi::ShaderDesc linesVertex;
		linesVertex.Wgsl = kLinesShader;
		linesVertex.Stage = rhi::ShaderStage::Vertex;
		linesVertex.DebugName = "smoke_lines";
		rhi::ShaderDesc linesFragment = linesVertex;
		linesFragment.Stage = rhi::ShaderStage::Fragment;
		const rhi::PipelineStateDesc::Attribute lineAttributes[] = { { 0, rhi::Format::R32G32_SFLOAT, 0 } };
		rhi::PipelineStateDesc linesDesc;
		linesDesc.VertexShader = device.CreateShaderFromDesc(linesVertex);
		linesDesc.FragmentShader = device.CreateShaderFromDesc(linesFragment);
		linesDesc.VertexStride = 2 * sizeof(float);
		linesDesc.VertexAttributes = lineAttributes;
		linesDesc.EnableBlend = false;
		linesDesc.ColorAttachmentFormats[0] = rhi::Format::R8G8B8A8_UNORM;
		linesDesc.PolygonMode = rhi::PolygonFillMode::Line;
		smoke.LinesPipeline = device.CreatePipeline(linesDesc, "smoke_lines");

		// A full-screen triangle whose vertices carry kUintValue.
		smoke.UintTarget = device.CreateTexture(colour1x1, nullptr, 0, "smoke.uintTarget");
		struct UintVertex
		{
			float Position[2];
			uint32_t Value;
		};
		const UintVertex uintVertices[3] = { { { -1.0f, -1.0f }, kUintValue }, { { 3.0f, -1.0f }, kUintValue }, { { -1.0f, 3.0f }, kUintValue } };
		smoke.UintVertices = device.CreateBuffer({ sizeof uintVertices, false, rhi::BufferUsage::Vertex }, "smoke.uintVertices");
		device.SetBufferData(smoke.UintVertices, uintVertices, sizeof uintVertices, 0);
		rhi::ShaderDesc uintVertex;
		uintVertex.Wgsl = kUintShader;
		uintVertex.Stage = rhi::ShaderStage::Vertex;
		uintVertex.DebugName = "smoke_uint";
		rhi::ShaderDesc uintFragment = uintVertex;
		uintFragment.Stage = rhi::ShaderStage::Fragment;
		const rhi::PipelineStateDesc::Attribute uintAttributes[] = {
			{ 0, rhi::Format::R32G32_SFLOAT, offsetof(UintVertex, Position) },
			{ 1, rhi::Format::R32_UINT, offsetof(UintVertex, Value) },
		};
		rhi::PipelineStateDesc uintDesc;
		uintDesc.VertexShader = device.CreateShaderFromDesc(uintVertex);
		uintDesc.FragmentShader = device.CreateShaderFromDesc(uintFragment);
		uintDesc.VertexStride = sizeof(UintVertex);
		uintDesc.VertexAttributes = uintAttributes;
		uintDesc.EnableBlend = false;
		uintDesc.ColorAttachmentFormats[0] = rhi::Format::R8G8B8A8_UNORM;
		smoke.UintPipeline = device.CreatePipeline(uintDesc, "smoke_uint");

		smoke.ReloadTarget = device.CreateTexture(colour1x1, nullptr, 0, "smoke.reloadTarget");
		smoke.ReloadPipeline = FullscreenPipeline(device, kReloadBefore, "smoke_reload", rhi::Format::R8G8B8A8_UNORM, {});

		if (device.SupportsFormat(rhi::Format::R16G16_UNORM, rhi::TextureUsage::ColorTarget))
		{
			rhi::TextureDesc rg16 = colour1x1;
			rg16.PixelFormat = rhi::Format::R16G16_UNORM;
			smoke.Rg16Target = device.CreateTexture(rg16, nullptr, 0, "smoke.rg16");
		}
	}

	void RecordChecks(Smoke& smoke, rhi::CommandList& list)
	{
		list.BeginLabel("smoke.checks", true);
		RecordCompressedChecks(smoke, list);
		rhi::AttachmentDesc colour;
		colour.Colors[0] = smoke.ArraysTarget;
		list.BeginRendering({ &colour, 1 });
		list.SetViewport(0.0f, 0.0f, 2.0f, 1.0f);
		list.SetScissor(0, 0, 2, 1);
		list.BindPipeline(smoke.ArraysPipeline);
		const rhi::ResourceBinding arrays[] = { rhi::ResourceBinding::Of(smoke.Layers), rhi::ResourceBinding::Of(smoke.CubeLayers) };
		list.SetResources(arrays);
		list.Draw(3);
		list.EndRendering();

		colour.Colors[0] = smoke.CopyTarget;
		list.BeginRendering({ &colour, 1 });
		list.EndRendering();
		list.CopyTexture(smoke.CopySource, smoke.CopyTarget, { .SrcX = 1, .SrcY = 1, .DstX = 2, .DstY = 0, .Width = 2, .Height = 2 });
		if (!smoke.PitchedReadStarted.load(std::memory_order_acquire))
			list.CopyTextureToBuffer(smoke.CopySource, smoke.PitchedRead, 4, 2, smoke.PitchedPitch);
		rhi::AttachmentDesc depth;
		depth.ColorCount = 0;
		depth.Depth = smoke.DepthA;
		depth.DepthClearValue = 0.25f;
		list.BeginRendering({ &depth, 1 });
		list.EndRendering();
		depth.Depth = smoke.DepthB;
		depth.DepthClearValue = 1.0f;
		list.BeginRendering({ &depth, 1 });
		list.EndRendering();
		list.CopyTexture(smoke.DepthA, smoke.DepthB, { .DstX = 1, .DstY = 1, .Width = 1, .Height = 1 });

		rhi::AttachmentDesc area;
		area.Colors[0] = smoke.AreaColour;
		area.Depth = smoke.AreaDepth;
		list.BeginRendering({ &area, 1 });
		list.EndRendering();
		// The top-right quarter: red and 0.25, the rest kept.
		area.ClearValues[0][0] = 1.0f;
		area.ClearValues[0][3] = 1.0f;
		area.DepthClearValue = 0.25f;
		area.RenderAreaX = 2;
		area.RenderAreaWidth = 2;
		area.RenderAreaHeight = 2;
		list.BeginRendering({ &area, 1 });
		list.EndRendering();

		colour.Colors[0] = smoke.LinesTarget;
		list.BeginRendering({ &colour, 1 });
		list.SetViewport(0.0f, 0.0f, 8.0f, 8.0f);
		list.SetScissor(0, 0, 8, 8);
		list.BindPipeline(smoke.LinesPipeline);
		list.BindVertexBuffer(smoke.LinesVertices);
		list.BindIndexBuffer(smoke.LinesIndices);
		list.DrawIndexed(6);
		list.EndRendering();

		colour.Colors[0] = smoke.UintTarget;
		list.BeginRendering({ &colour, 1 });
		list.SetViewport(0.0f, 0.0f, 1.0f, 1.0f);
		list.SetScissor(0, 0, 1, 1);
		list.BindPipeline(smoke.UintPipeline);
		list.BindVertexBuffer(smoke.UintVertices);
		list.Draw(3);
		list.EndRendering();

		colour.Colors[0] = smoke.ReloadTarget;
		list.BeginRendering({ &colour, 1 });
		list.SetViewport(0.0f, 0.0f, 1.0f, 1.0f);
		list.SetScissor(0, 0, 1, 1);
		list.BindPipeline(smoke.ReloadPipeline);
		list.Draw(3);
		list.EndRendering();

		if (rhi::IsValid(smoke.Rg16Target))
		{
			colour.Colors[0] = smoke.Rg16Target;
			colour.ClearValues[0][0] = 0.5f;
			colour.ClearValues[0][1] = 0.25f;
			list.BeginRendering({ &colour, 1 });
			list.EndRendering();
		}
		list.EndLabel();
	}

	void Check(const char* name, bool ok, const std::string& detail)
	{
		smoke_report_check(name, ok ? 1 : 0, detail.c_str());
	}

	void ReadCompressedChecks(Smoke& smoke)
	{
		webgpu::WebGpuDevice& device = *smoke.Device;
		if (!smoke.Compressed.empty())
		{
			Check("compressed.partialBlocksRefused", smoke.CompressedSizeRefused, "10x8");
			Check("compressed.replaced", smoke.CompressedReplaced, "the whole chain behind its coarse levels");
		}
		for (const auto& owned : smoke.Compressed)
		{
			Smoke::CompressedCheck* check = owned.get();
			const auto done = [check](const char* what, bool good) {
				check->Good = check->Good && good;
				check->Detail += std::string(check->Detail.empty() ? "" : ", ") + what + (good ? " ok" : " WRONG");
				if (--check->Reads == 0)
					Check(check->Name, check->Good, check->Detail);
			};
			device.ReadTextureAsync(check->Drawn, rhi::TextureState::RenderTarget, [check, done](bool ok, std::vector<uint8_t> px, uint32_t, uint32_t) {
				const auto expected = [check](uint32_t mip) {
					const float value = (float)CompressedValue(mip) / 255.0f;
					const bool srgb = check->Format == rhi::Format::BC7_SRGB || check->Format == rhi::Format::ASTC_4x4_SRGB;
					return (int)std::lround(255.0f * (srgb ? std::pow((value + 0.055f) / 1.055f, 2.4f) : value));
				};
				done("sampled", ok && px.size() == 8 && std::abs((int)px[0] - expected(0)) <= 1 && std::abs((int)px[4] - expected(3)) <= 1);
			});
			// A 2x1 level is one whole block.
			device.ReadTextureAsync(check->SmallerLast, rhi::TextureState::ShaderRead, [check, done](bool ok, std::vector<uint8_t> px, uint32_t width, uint32_t height) {
				done("level copy", ok && width == 2 && height == 1 && px == check->Levels[3]);
			});
			device.ReadTextureAsync(check->Target, rhi::TextureState::TransferDst, [check, done](bool ok, std::vector<uint8_t> px, uint32_t, uint32_t) {
				const uint32_t bytes = rhi::BlockOf(check->Format).Bytes;
				std::vector<uint8_t> expected = check->Levels[0];
				std::memcpy(&expected[2 * bytes], &check->Levels[0][bytes], bytes);
				std::memcpy(&expected[7 * bytes], &check->Levels[0][bytes], bytes);
				done("blocks", ok && px == expected);
			});
			device.ReadBufferAsync(check->Rows, 0, 512, [check, done](bool ok, std::vector<uint8_t> bytes) {
				const size_t row = rhi::BlockOf(check->Format).RowBytes(16);
				done("rows", ok && bytes.size() == 512 && std::memcmp(&bytes[0], &check->Levels[0][0], row) == 0
					&& std::memcmp(&bytes[256], &check->Levels[0][row], row) == 0);
			});
		}
	}

	void ReadChecks(Smoke& smoke)
	{
		webgpu::WebGpuDevice& device = *smoke.Device;
		device.ReadTextureAsync(smoke.ArraysTarget, rhi::TextureState::RenderTarget, [](bool ok, std::vector<uint8_t> px, uint32_t, uint32_t) {
			const bool good = ok && px.size() == 8 && px[0] == 150 && std::abs((int)px[4] - 128) <= 1;
			Check("arrays", good, ok && px.size() == 8 ? std::to_string(px[0]) + "," + std::to_string(px[4]) : "no read");
		});
		device.ReadTextureAsync(smoke.CopyTarget, rhi::TextureState::TransferDst, [](bool ok, std::vector<uint8_t> px, uint32_t, uint32_t) {
			const auto at = [&px](uint32_t x, uint32_t y) { return (int)px[(y * 4 + x) * 4]; };
			const bool good = ok && px.size() == 64 && at(2, 0) == 20 && at(3, 0) == 36 && at(2, 1) == 24 && at(3, 1) == 40 && at(0, 0) == 0;
			Check("copy", good, ok && px.size() == 64 ? std::to_string(at(2, 0)) + "," + std::to_string(at(3, 0)) + "," + std::to_string(at(2, 1)) + ","
				+ std::to_string(at(3, 1)) : "no read");
		});
		device.ReadTextureAsync(smoke.DepthB, rhi::TextureState::TransferDst, [](bool ok, std::vector<uint8_t> px, uint32_t, uint32_t) {
			float depth[4] = {};
			if (ok && px.size() == sizeof depth)
				std::memcpy(depth, px.data(), sizeof depth);
			const bool good = ok && depth[0] == 1.0f && depth[1] == 1.0f && depth[2] == 1.0f && depth[3] == 0.25f;
			Check("depthCopy", good, std::to_string(depth[0]) + "," + std::to_string(depth[3]));
		});
		device.ReadTextureAsync(smoke.AreaColour, rhi::TextureState::RenderTarget, [](bool ok, std::vector<uint8_t> px, uint32_t, uint32_t) {
			const auto at = [&px](uint32_t x, uint32_t y) { return (int)px[(y * 4 + x) * 4]; };
			const bool good = ok && px.size() == 64 && at(2, 0) == 255 && at(3, 1) == 255 && at(1, 0) == 0 && at(2, 2) == 0;
			Check("areaClear", good, ok && px.size() == 64 ? std::to_string(at(2, 0)) + "," + std::to_string(at(3, 1)) + ","
				+ std::to_string(at(1, 0)) + "," + std::to_string(at(2, 2)) : "no read");
		});
		device.ReadTextureAsync(smoke.AreaDepth, rhi::TextureState::DepthWrite, [](bool ok, std::vector<uint8_t> px, uint32_t, uint32_t) {
			float depth[16] = {};
			if (ok && px.size() == sizeof depth)
				std::memcpy(depth, px.data(), sizeof depth);
			const bool good = ok && depth[2] == 0.25f && depth[7] == 0.25f && depth[1] == 1.0f && depth[10] == 1.0f;
			Check("areaClearDepth", good, std::to_string(depth[2]) + "," + std::to_string(depth[1]));
		});
		smoke.PitchedReadStarted.store(true, std::memory_order_release);
		ReadCompressedChecks(smoke);
		device.ReadBufferAsync(smoke.PitchedRead, 0, (uint64_t)smoke.PitchedPitch * 2, [pitch = smoke.PitchedPitch](bool ok, std::vector<uint8_t> bytes) {
			bool good = ok && pitch == 256 && bytes.size() == (size_t)pitch * 2;
			for (uint32_t y = 0; good && y < 2; ++y)
				for (uint32_t x = 0; x < 4; ++x)
					good = good && bytes[y * pitch + x * 4] == 16 * x + 4 * y;
			Check("pitchedRead", good, ok && bytes.size() == (size_t)pitch * 2
				? std::to_string(bytes[4]) + "," + std::to_string(bytes[pitch + 12]) + " at pitch " + std::to_string(pitch) : "no read");
		});
		device.ReadBufferAsync(smoke.ComputeResult, 4, 8, [](bool ok, std::vector<uint8_t> bytes) {
			uint32_t words[2] = {};
			if (ok && bytes.size() == sizeof words)
				std::memcpy(words, bytes.data(), sizeof words);
			const bool good = ok && words[0] == kComputeSource[1] * 2 + 1 && words[1] == kComputeSource[2] * 2 + 1;
			Check("bufferRead", good, std::to_string(words[0]) + "," + std::to_string(words[1]));
		});
		device.ReadTextureAsync(smoke.UintTarget, rhi::TextureState::RenderTarget, [](bool ok, std::vector<uint8_t> px, uint32_t, uint32_t) {
			uint32_t texel = 0;
			if (ok && px.size() == sizeof texel)
				std::memcpy(&texel, px.data(), sizeof texel);
			char detail[16];
			std::snprintf(detail, sizeof detail, "%08x", texel);
			Check("uintAttribute", ok && texel == kUintValue, ok ? detail : "no read");
		});
		device.ReadTextureAsync(smoke.LinesTarget, rhi::TextureState::RenderTarget, [](bool ok, std::vector<uint8_t> px, uint32_t, uint32_t) {
			const auto at = [&px](uint32_t x, uint32_t y) { return (int)px[(y * 8 + x) * 4]; };
			const bool good = ok && px.size() == 256 && at(4, 2) == 255 && at(4, 4) == 255 && at(4, 3) == 0 && at(0, 0) == 0;
			Check("lines", good, ok && px.size() == 256 ? std::to_string(at(4, 2)) + "," + std::to_string(at(4, 4)) + "," + std::to_string(at(4, 3)) : "no read");
		});
		device.ReadTextureAsync(smoke.ReloadTarget, rhi::TextureState::RenderTarget, [result = smoke.ReloadResult](bool ok, std::vector<uint8_t> px, uint32_t, uint32_t) {
			const bool good = ok && px.size() == 4 && px[0] == 10 && px[1] == 200 && px[2] == 30;
			Check("reload", good, (ok && px.size() == 4 ? std::to_string(px[0]) + "," + std::to_string(px[1]) + "," + std::to_string(px[2]) : "no read") + " " + result);
		});
		if (rhi::IsValid(smoke.Rg16Target))
		{
			device.ReadTextureAsync(smoke.Rg16Target, rhi::TextureState::RenderTarget, [](bool ok, std::vector<uint8_t> px, uint32_t, uint32_t) {
				uint16_t rg[2] = {};
				if (ok && px.size() == sizeof rg)
					std::memcpy(rg, px.data(), sizeof rg);
				const bool good = ok && std::abs((int)rg[0] - 32768) <= 1 && std::abs((int)rg[1] - 16384) <= 1;
				Check("rg16", good, std::to_string(rg[0]) + "," + std::to_string(rg[1]));
			});
		}
	}

	// The smoke's frames as a WebGpuPresenter client, and what it saw of the
	// presenter: the calls' order each frame, the slot each call and each
	// pass's list carried, and the threads the passes recorded on.
	class SmokeClient final : public rhi::FrameClient
	{
	public:
		explicit SmokeClient(Smoke& smoke) : m_Smoke(smoke) {}

		void Update(const rhi::FrameUpdate& update) override
		{
			m_Calls = "update";
			m_Slot = update.FrameSlot;
			m_SlotsOk = m_SlotsOk && update.FrameSlot < rhi::kFramesInFlight && (m_Frames == 0 || update.FrameSlot != m_PreviousSlot)
				&& &update.Presenter == m_Smoke.Presenter.get() && update.Offscreen == m_Smoke.Presenter->IsOffscreen();
			m_Smoke.Width = update.Width;
			m_Smoke.Height = update.Height;
		}

		void Publish(const rhi::WindowFrame& frame) override
		{
			m_Calls += " publish";
			m_SlotsOk = m_SlotsOk && frame.Slot == m_Slot && frame.IsMain && frame.WindowIndex == 0 && frame.SlotBase == 0;
		}

		void RecordTargets(const rhi::FrameRecord& record) override
		{
			m_Calls += " targets";
			m_SlotsOk = m_SlotsOk && record.Frame.Slot == m_Slot && record.Width == m_Smoke.Width && record.Height == m_Smoke.Height;

			// The offscreen work: four passes, each declaring what it writes,
			// recorded side by side.
			Smoke& smoke = m_Smoke;
			rg::RenderGraph graph(smoke.Transients, 1);
			const rg::RGBuffer computed = graph.ImportBuffer(smoke.ComputeResult, rhi::BufferState::Undefined);
			const rg::RGTexture cubeFace = graph.Import(smoke.CubeFaceView, rhi::TextureState::Undefined);
			const rg::RGTexture depth = graph.Import(smoke.Depth, rhi::TextureState::Undefined);

			auto& compute = graph.AddPass("smoke.compute");
			compute.Write(computed, rhi::BufferState::Storage);
			compute.SetExecute([this](rhi::CommandList& list, const rg::PassResources&) {
				Note(list);
				list.BindPipeline(m_Smoke.ComputePipeline);
				const rhi::ResourceBinding bindings[] = { rhi::ResourceBinding::Of(m_Smoke.ComputeSource), rhi::ResourceBinding::Of(m_Smoke.ComputeResult) };
				list.SetResources(bindings);
				list.Dispatch(1, 1, 1);
			});

			auto& cube = graph.AddPass("smoke.cubeFace");
			cube.Write(cubeFace, rhi::TextureState::RenderTarget);
			cube.SetExecute([this](rhi::CommandList& list, const rg::PassResources&) {
				Note(list);
				rhi::AttachmentDesc face;
				face.Colors[0] = m_Smoke.CubeFaceView;
				face.ColorCount = 1;
				face.LoadColor = true;
				for (int c = 0; c < 4; ++c)
					face.ClearValues[0][c] = kCubeClear[c];
				list.BeginRendering({ &face, 1 });
				list.EndRendering();
			});

			auto& depthPass = graph.AddPass("smoke.depth");
			depthPass.Write(depth, rhi::TextureState::DepthWrite);
			depthPass.SetExecute([this](rhi::CommandList& list, const rg::PassResources&) {
				Note(list);
				rhi::AttachmentDesc target;
				target.ColorCount = 0;
				target.Depth = m_Smoke.Depth;
				target.LoadDepth = true;
				list.BeginRendering({ &target, 1 });
				list.SetViewport(0.0f, (float)kDepthSize, (float)kDepthSize, -(float)kDepthSize);
				list.SetScissor(0, 0, kDepthSize, kDepthSize);
				list.BindPipeline(m_Smoke.DepthPipeline);
				list.BindVertexBuffer(m_Smoke.Quad);
				list.PushConstants(rhi::kPushStageVertex, 0, &kDepthQuad, sizeof kDepthQuad);
				list.Draw(6);
				list.EndRendering();
			});

			// Its targets are its own: no declared access, kept for its effect.
			auto& checks = graph.AddPass("smoke.checks");
			checks.SetExecute([this](rhi::CommandList& list, const rg::PassResources&) {
				Note(list);
				RecordChecks(m_Smoke, list);
			});

			graph.Compile();
			graph.PreCreateTransients(*smoke.Device);
			record.RecordGraph(graph);
			graph.RecordFinalStates();
		}

		void RecordSwapchain(rhi::SwapchainGraph& swapchain, const rhi::FrameRecord& record) override
		{
			m_Calls += " swapchain";
			m_SlotsOk = m_SlotsOk && record.Frame.Slot == m_Slot;
			// The canvas's depth: imported once, at the target's size.
			const rg::RGTexture depth = swapchain.Depth();
			m_DepthOk = swapchain.HasDepth() && swapchain.Depth() == depth && swapchain.DepthFormat() == rhi::Format::D32_SFLOAT
				&& swapchain.Width() == m_Smoke.Width && swapchain.Height() == m_Smoke.Height
				&& swapchain.ColourFormat() == m_Smoke.Presenter->TargetFormat();

			// The presenter's own scope over the target and its depth (loaded:
			// the presenter's clear pass cleared both).
			auto& scope = swapchain.Graph().AddPass("smoke.scope");
			scope.Write(swapchain.Image(), rhi::TextureState::RenderTarget);
			scope.Write(depth, rhi::TextureState::DepthWrite);
			rhi::SwapchainGraph* target = &swapchain;
			scope.SetExecute([this, target](rhi::CommandList& list, const rg::PassResources&) {
				Note(list);
				target->BeginRendering(list, false);
				list.EndRendering();
			});

			const rg::RGTexture image = swapchain.Image();
			auto& main = swapchain.Graph().AddPass("smoke.main");
			main.Write(image, rhi::TextureState::RenderTarget);
			main.Read(swapchain.Graph().Import(m_Smoke.Depth, rhi::TextureState::DepthWrite), rhi::TextureState::DepthShaderRead);
			main.SetExecute([this, image](rhi::CommandList& list, const rg::PassResources& resources) {
				Note(list);
				DrawMain(list, resources.GetTexture(image));
			});
		}

		void SwapchainRecorded(const rg::RenderGraph&, const rhi::FrameRecord&) override { m_Calls += " recorded"; }

		void FrameRecorded(uint32_t frameSlot) override
		{
			m_Calls += " done";
			m_SlotsOk = m_SlotsOk && frameSlot == m_Slot;
			m_OrderOk = m_OrderOk && m_Calls == "update publish targets swapchain recorded done";
			m_PreviousSlot = m_Slot;
			m_SlotsSeen |= 1u << m_Slot;
			++m_Frames;
		}

		bool ClearColour(uint32_t, float rgba[4]) override
		{
			rgba[0] = m_Smoke.Clear[0];
			rgba[1] = m_Smoke.Clear[1];
			rgba[2] = m_Smoke.Clear[2];
			rgba[3] = 1.0f;
			return true;
		}

		void Report() const
		{
			Check("presenter.order", m_OrderOk && m_Frames > 0, m_Calls + " (" + std::to_string(m_Frames) + " frames)");
			Check("presenter.slots", m_SlotsOk && m_ListSlotsOk.load() && m_SlotsSeen == 3u,
				"slots seen " + std::to_string(m_SlotsSeen) + ", list slots " + (m_ListSlotsOk.load() ? "match" : "differ"));
			const int off = m_OffMain.load(), on = m_OnMain.load();
			Check("presenter.workers", off > 0, std::to_string(off) + " passes on workers, " + std::to_string(on) + " on the main thread");
			Check("presenter.depth", m_DepthOk, m_DepthOk ? "D32, at the target's size" : "missing or misplaced");
		}

	private:
		// Record threads: which thread recorded, and the slot its list had.
		void Note(const rhi::CommandList& list)
		{
			if (list.FrameSlot() != m_Slot)
				m_ListSlotsOk = false;
			if (std::this_thread::get_id() == m_Smoke.MainThread)
				++m_OnMain;
			else
				++m_OffMain;
		}

		void DrawMain(rhi::CommandList& list, rhi::TextureHandle frameTarget);

		Smoke& m_Smoke;
		std::string m_Calls;
		uint32_t m_Slot = 0, m_PreviousSlot = 0, m_SlotsSeen = 0;
		int m_Frames = 0;
		bool m_OrderOk = true, m_SlotsOk = true, m_DepthOk = false;
		std::atomic<bool> m_ListSlotsOk{ true };
		std::atomic<int> m_OnMain{ 0 }, m_OffMain{ 0 };
	};

	void SmokeClient::DrawMain(rhi::CommandList& list, rhi::TextureHandle frameTarget)
	{
		Smoke& smoke = m_Smoke;
		rhi::AttachmentDesc target;
		target.Colors[0] = frameTarget;
		target.ColorCount = 1;
		target.LoadColor = false; // the presenter cleared it to the clear colour
		list.BeginLabel("smoke.main", true);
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
		const rhi::ResourceBinding compareResources[] = { rhi::ResourceBinding::Of(smoke.Depth), rhi::ResourceBinding::Of(smoke.Colours) };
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
		list.EndLabel();
	}

	void Present(Smoke& smoke, SmokeClient& client, const Frame& frame)
	{
		if (!smoke_paused())
		{
			const double t = frame.Time;
			smoke.Clear[0] = (float)(0.5 + 0.5 * std::sin(t * 2.0));
			smoke.Clear[1] = (float)(0.5 + 0.5 * std::sin(t * 2.0 + 2.0));
			smoke.Clear[2] = (float)(0.5 + 0.5 * std::sin(t * 2.0 + 4.0));
		}
		const bool read = smoke_take_read_request();
		if (read)
		{
			// The frame's target, read right after this frame's submit.
			const int clear[3] = { (int)std::lround(smoke.Clear[0] * 255), (int)std::lround(smoke.Clear[1] * 255), (int)std::lround(smoke.Clear[2] * 255) };
			smoke.Presenter->ReadTargetAsync([clear](bool ok, std::vector<uint8_t> pixels, uint32_t width, uint32_t height) {
				if (ok)
				{
					for (const Probe& p : Probes(width, height))
					{
						const uint8_t* px = pixels.data() + ((size_t)p.Y * width + p.X) * 4;
						const int* want = p.Clear ? clear : p.Rgb;
						smoke_report_probe((int)p.X, (int)p.Y, px[0], px[1], px[2], px[3], want[0], want[1], want[2]);
					}
				}
				smoke_report_read_done(ok ? 1 : 0, (int)width, (int)height);
			});
		}

		const uint64_t presented = smoke.Presenter->FramesPresented();
		smoke.Presenter->Present();
		if (smoke.Presenter->FramesPresented() == presented)
			return;

		if (read)
		{
			ReadChecks(smoke);
			client.Report();
			smoke.Device->ReadTextureAsync(smoke.CubeXView, rhi::TextureState::ShaderRead, [](bool ok, std::vector<uint8_t> texels, uint32_t width, uint32_t) {
				uint16_t texel[4] = {};
				const bool read = ok && width == kCubeSize && texels.size() >= sizeof texel;
				if (read)
					std::memcpy(texel, texels.data(), sizeof texel);
				bool match = read;
				for (uint32_t c = 0; c < 4; ++c)
					match = match && texel[c] == ToHalf(kCubeFaces[0][c]);
				smoke_report_face_read(read ? 1 : 0, texel[0], texel[1], texel[2], texel[3], match ? 1 : 0);
			});
		}
		// The reload lands at frame 30: what the checks' read shows after.
		if (smoke.Drawn + 1 == 30)
		{
			rhi::ShaderDesc after;
			after.Wgsl = kReloadAfter;
			after.Stage = rhi::ShaderStage::Fragment;
			const rhi::Device::ShaderReloadResult result = smoke.Device->ReloadShader("smoke_reload", after);
			smoke.ReloadResult = "matched " + std::to_string(result.Matched) + " shaders " + std::to_string(result.Shaders) + " pipelines "
				+ std::to_string(result.Pipelines);
		}
		smoke_report_timing(smoke.TimedPasses, smoke.Device->HasTextureFormatsTier1() ? 1 : 0, smoke.Device->HasTimestampQuery() ? 1 : 0);
		smoke_report_frame(++smoke.Drawn, smoke.Clear[0], smoke.Clear[1], smoke.Clear[2], (int)smoke.Device->CachedResourceGroups());
	}

	void Start(Smoke& smoke)
	{
		webgpu::WebGpuDevice& device = *smoke.Device;
		webgpu::WebGpuPresenterDesc presenterDesc;
		presenterDesc.Offscreen = smoke_offscreen() != 0;
		presenterDesc.OffscreenWidth = 320;
		presenterDesc.OffscreenHeight = 200;
		smoke.Presenter = std::make_unique<webgpu::WebGpuPresenter>(device, presenterDesc);
		smoke.MainThread = std::this_thread::get_id();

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
		desc.ColorAttachmentFormats[0] = smoke.Presenter->TargetFormat();
		desc.ColorAttachmentCount = 1;
		desc.PushConstantSize = sizeof(Push);
		desc.PushConstantStages = rhi::kPushStageVertex | rhi::kPushStageFragment;
		smoke.Pipeline = device.CreatePipeline(desc, "smoke");

		const float vertices[] = { -0.25f, -0.25f, 0.25f, -0.25f, 0.0f, 0.25f };
		smoke.Vertices = device.CreateBuffer({ sizeof vertices, false, rhi::BufferUsage::Vertex }, "smoke.vertices");
		device.SetBufferData(smoke.Vertices, vertices, sizeof vertices, 0);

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
		depthTexture.Usage |= rhi::TextureUsage::DepthTarget;
		smoke.Depth = device.CreateTexture(depthTexture, nullptr, 0, "smoke.depth");
		smoke.CompareSampler = device.CreateSampler({ .Linear = false, .Repeat = false, .CompareEnable = true, .Compare = rhi::CompareOp::Less },
			"smoke.compareSampler");
		// The depth's own sampler compares: the shadow slot binds it without
		// naming one.
		device.SetTextureSampler(smoke.Depth, smoke.CompareSampler, rhi::TextureState::DepthShaderRead);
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
		cubeTexture.Usage |= rhi::TextureUsage::ColorTarget;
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
		CreateChecks(smoke);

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
		auto client = std::make_unique<SmokeClient>(smoke);
		SmokeClient& smokeClient = *client;
		smoke.Client = std::move(client);
		rhi::FrameClient* const clients[] = { smoke.Client.get() };
		smoke.Presenter->SetClients(clients);
		smoke.Frames.Add(Phase::Present, 100, "smoke.present", [&smoke, &smokeClient](const Frame& frame) { Present(smoke, smokeClient, frame); });
		emscripten_set_main_loop_arg([](void* user) {
			if (!static_cast<Smoke*>(user)->Frames.RunFrame())
				emscripten_cancel_main_loop();
		}, &smoke, 0, false);
		HEARTH_LOG_INFO(LogSmoke, "running: {}x{} canvas, drawing into {}", smoke.Window->FramebufferSize().first,
			smoke.Window->FramebufferSize().second, smoke.Presenter->IsOffscreen() ? "the presenter's offscreen image" : "the canvas");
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
	// The passes record on loom's workers (they exist before main returns:
	// -sPTHREAD_POOL_SIZE).
	static loom::Pool pool(loom::PoolConfig{ .workerCount = 3 });
	rhi::DeviceRequest request;
	request.Canvas = smoke->Window->CanvasSelector();
	request.TimingSink = &smoke->Timing;
	rhi::RequestDevice(request, [smoke](std::unique_ptr<rhi::Device> device) {
		if (!device)
			return;
		// The web build's device is WebGPU's.
		smoke->Device.reset(static_cast<webgpu::WebGpuDevice*>(device.release()));
		Check("device.request", true, "the device arrived through rhi::RequestDevice");
		Start(*smoke);
	});
	return 0;
}
