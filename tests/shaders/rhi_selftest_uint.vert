#version 450

// The RHI self-test's integer vertex attribute: a position and a uint the
// fragment shader unpacks to a colour.

layout(location = 0) in vec2 a_Position;
layout(location = 1) in uint a_Value;

layout(location = 0) flat out uint v_Value;

void main()
{
	v_Value = a_Value;
	gl_Position = vec4(a_Position, 0.0, 1.0);
}
