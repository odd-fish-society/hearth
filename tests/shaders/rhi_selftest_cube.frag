#version 450
#extension GL_EXT_nonuniform_qualifier : require

// The RHI self-test's cube check, one texel per column: the cube's +X face
// at level 0, its +Y face at level 1, and +Y through a cube view of level
// 1 alone (its level 0).

layout(push_constant) uniform PushConstants
{
	uint u_CubeIndex;
	uint u_ViewIndex;
} pc;

layout(binding = 0) uniform samplerCube u_Cubes[];

layout(location = 0) out vec4 o_Colour;

void main()
{
	int column = int(gl_FragCoord.x);
	if (column == 0)
		o_Colour = textureLod(u_Cubes[pc.u_CubeIndex], vec3(1.0, 0.0, 0.0), 0.0);
	else if (column == 1)
		o_Colour = textureLod(u_Cubes[pc.u_CubeIndex], vec3(0.0, 1.0, 0.0), 1.0);
	else
		o_Colour = textureLod(u_Cubes[pc.u_ViewIndex], vec3(0.0, 1.0, 0.0), 0.0);
}
