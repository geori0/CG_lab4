#version 450

layout(location = 0) in vec3 in_position;

layout(std140, set = 0, binding = 0) uniform ModelUniform {
    mat4 model;
} model_uniforms;

layout(push_constant) uniform ShadowPushConstants {
    mat4 light_projection;
} push;

void main() {
    gl_Position = push.light_projection * model_uniforms.model * vec4(in_position, 1.0);
}
