#version 450
#extension GL_EXT_nonuniform_qualifier : require

// The RHI self-test's array check: pixel 0 samples layer 2 of a 2D array,
// pixel 1 the +X face of cube 1 of a cube array, each through its resource
// table slot (a packed image + sampler index), and writes it to red.

layout(push_constant) uniform PushConstants
{
	uint r_Array;     // Texture, Texture2DArray
	uint r_CubeArray; // Texture, CubeArray
} pc;

layout(set = 0, binding = 2) uniform texture2DArray u_Arrays[];
layout(set = 0, binding = 2) uniform textureCubeArray u_CubeArrays[];
layout(set = 0, binding = 3) uniform sampler u_Samplers[];

layout(location = 0) out vec4 o_Colour;

uint Image(uint packed) { return packed & 0xFFFFFu; }
uint Sampler(uint packed) { return packed >> 20; }

void main()
{
	float value = 0.0;
	if (int(gl_FragCoord.x) == 0)
		value = texture(sampler2DArray(u_Arrays[Image(pc.r_Array)], u_Samplers[Sampler(pc.r_Array)]), vec3(0.5, 0.5, 2.0)).r;
	else
		value = texture(samplerCubeArray(u_CubeArrays[Image(pc.r_CubeArray)], u_Samplers[Sampler(pc.r_CubeArray)]), vec4(1.0, 0.0, 0.0, 1.0)).r;
	o_Colour = vec4(value, 0.0, 0.0, 1.0);
}
