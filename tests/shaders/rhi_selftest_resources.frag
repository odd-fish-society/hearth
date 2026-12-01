#version 450
#extension GL_EXT_nonuniform_qualifier : require

// The RHI self-test's resource-table check: each pixel of a 7x1 target
// reads one slot kind through the sampled-image and sampler arrays and
// writes what it read to red. The table's uints follow the test's own push
// block (the layout's PushOffset 16); a texture slot's uint packs the image's
// slot (low 20 bits) and the sampler's (above).

layout(push_constant) uniform PushConstants
{
	uint u_SetFirst;    // the set's entries (Device::ResourceSetEntry)
	uint u_SetSecond;
	float u_Reference;
	uint u_Pad;
	uint r_Colour;      // Texture
	uint r_Depth;       // TextureUnfilterable (a depth texture read by value)
	uint r_Shadow;      // ShadowTexture
	uint r_Values;      // Buffer
	uint r_Cube;        // Texture, cube
	uint r_Set;         // TextureSet (0: the entries travel above)
	uint r_Nearest;     // Texture with an explicit sampler
} pc;

layout(set = 0, binding = 1) readonly buffer Values
{
	uint values[];
} u_Buffers[];
layout(set = 0, binding = 2) uniform texture2D u_Images[];
layout(set = 0, binding = 2) uniform textureCube u_Cubes[];
layout(set = 0, binding = 3) uniform sampler u_Samplers[];

layout(location = 0) out vec4 o_Colour;

uint Image(uint packed) { return packed & 0xFFFFFu; }
uint Sampler(uint packed) { return packed >> 20; }

void main()
{
	const int x = int(gl_FragCoord.x);
	float value = 0.0;
	if (x == 0)
		value = texture(sampler2D(u_Images[Image(pc.r_Colour)], u_Samplers[Sampler(pc.r_Colour)]), vec2(0.5)).r;
	else if (x == 1)
		value = texelFetch(sampler2D(u_Images[Image(pc.r_Depth)], u_Samplers[Sampler(pc.r_Depth)]), ivec2(0), 0).r;
	else if (x == 2)
		value = texture(sampler2DShadow(u_Images[Image(pc.r_Shadow)], u_Samplers[Sampler(pc.r_Shadow)]), vec3(0.5, 0.5, pc.u_Reference));
	else if (x == 3)
		value = float(u_Buffers[pc.r_Values].values[0]) / 255.0;
	else if (x == 4)
		value = texture(samplerCube(u_Cubes[Image(pc.r_Cube)], u_Samplers[Sampler(pc.r_Cube)]), vec3(1.0, 0.0, 0.0)).r;
	else if (x == 5)
		value = texture(sampler2D(u_Images[Image(pc.u_SetSecond)], u_Samplers[Sampler(pc.u_SetSecond)]), vec2(0.5)).r;
	else if (x == 6)
		value = texture(sampler2D(u_Images[Image(pc.r_Nearest)], u_Samplers[Sampler(pc.r_Nearest)]), vec2(0.5)).r;
	o_Colour = vec4(value, 0.0, 0.0, 1.0);
}
