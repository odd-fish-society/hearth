#version 450

// The vertex stage's uint, its bytes as the colour (R the lowest).

layout(location = 0) flat in uint v_Value;

layout(location = 0) out vec4 o_Colour;

void main()
{
	o_Colour = unpackUnorm4x8(v_Value);
}
