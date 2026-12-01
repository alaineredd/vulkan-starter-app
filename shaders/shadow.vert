#version 450
layout(location = 0) in vec3 inPosition;

layout(set = 0, binding = 0) uniform SceneUBO {
    mat4 view;
    mat4 proj;
    vec4 cameraPos;
    vec4 dirDirection;
    vec4 dirColorIntensity;
    vec4 ambient;
    ivec4 counts;
    mat4 lightViewProj;
} scene;

layout(set = 1, binding = 0) uniform ModelUBO {
    mat4 model;
    vec4 albedo;
    vec4 specular;
    vec4 material;
} objectData;

void main() {
    gl_Position = scene.lightViewProj * objectData.model * vec4(inPosition, 1.0);
}
