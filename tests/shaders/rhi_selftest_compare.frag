#version 450
#extension GL_EXT_nonuniform_qualifier : require

// The RHI self-test's comparison-sampler check: one depth texture through
// two comparison samplers from the bindless set, each comparing the same
// reference with the texel; red is the first's result, green the second's.

layout(push_constant) uniform PushConstants
{
	uint u_FirstIndex;
	uint u_SecondIndex;
	float u_Reference;
} pc;

layout(binding = 0) uniform sampler2DShadow u_Shadows[];

layout(location = 0) out vec4 o_Colour;

void main()
{
	vec3 at = vec3(0.5, 0.5, pc.u_Reference);
	o_Colour = vec4(texture(u_Shadows[pc.u_FirstIndex], at), texture(u_Shadows[pc.u_SecondIndex], at), 0.0, 1.0);
}
