/* Vulkan 1.0 NV2A renderer shared by the PC host (SDL2 surface) and the
 * Xbox 360 (vulkan4xenon VK_KHR_display surface). */
#ifndef XB360_VK_NV2A_H
#define XB360_VK_NV2A_H

#include <stdint.h>
#include <vulkan/vulkan.h>

#include "guest.h"
#include "nv2a_pgraph.h"

typedef struct VkNv2aConfig {
    const Guest *guest;
    /* On PC (SDL2): caller creates instance + surface and passes them in.
     * On 360 (__XSDK__): pass VK_NULL_HANDLE for both and vk_nv2a creates the
     * vulkan4xenon instance and VK_KHR_display surface automatically. */
    VkInstance instance;
    VkSurfaceKHR surface;
    uint32_t width;
    uint32_t height;
    const char *shader_cache_dir;    /* optional (used by vulkan4xenon) */
    void (*log)(void *user, const char *line);
    void *log_user;
    void (*on_frame)(void *user, uint64_t frame_num);
    void *on_frame_user;
} VkNv2aConfig;

typedef struct VkNv2a VkNv2a;

VkNv2a *vk_nv2a_create(const VkNv2aConfig *cfg);
void vk_nv2a_destroy(VkNv2a *v);

/* Fills Nv2aCallbacks suitable for xk_set_gpu(k, &cb, v). */
void vk_nv2a_callbacks(Nv2aCallbacks *cb);

uint64_t vk_nv2a_frames_presented(const VkNv2a *v);

#endif
