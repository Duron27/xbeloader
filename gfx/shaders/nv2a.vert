#version 450

layout(location = 0) in vec4 in_pos;
layout(location = 1) in vec4 in_col;
layout(location = 2) in vec2 in_uv;

layout(location = 0) out vec4 v_col;
layout(location = 1) out vec2 v_uv;

void main()
{
    gl_Position = in_pos;
    v_col = in_col;
    v_uv = in_uv;
}
