/* Vulkan 1.0 NV2A renderer for PC (standard Vulkan) and Xbox 360 (vulkan4xenon).
 *
 * Accumulates clears and decoded triangle draws per frame, uploads any new/changed
 * NV2A textures before vkCmdBeginRenderPass, renders to the swapchain at 1280x720,
 * and presents on NV2A flip. If a frame flips with 0 3D draws, falls back to
 * displaying the guest CPU framebuffer at fb_offset so splash screens & Bink show. */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __XSDK__
#include "vulkan4xenon.h"
#endif

#include "nv2a_spv.h"
#include "vk_nv2a.h"

enum {
    MAX_SWAP_IMAGES  = 4,
    MAX_TEX_CACHE    = 64,
    MAX_FRAME_DRAWS  = 4096,
    MAX_FRAME_VERTS  = 131072,
    VBUF_BYTES       = MAX_FRAME_VERTS * sizeof(Nv2aVert),
    STAGE_BYTES      = 4u << 20, /* 4 MB texture staging (up to 1024x1024 RGBA8) */
    NUM_PIPELINES    = 6,        /* 3 blend modes x 2 depth modes */
};

typedef struct TexEntry {
    int used;
    uint32_t offset, fmt, w, h, hash;
    uint64_t last_frame;
    VkImage image;
    VkDeviceMemory mem;
    VkImageView view;
    VkDescriptorSet desc;
} TexEntry;

typedef struct QueuedDraw {
    uint32_t first_vert;
    uint32_t vert_count;
    int pipe_idx;
    int has_tex;
    Nv2aTexDesc tex;
    uint32_t tex_hash;
} QueuedDraw;

struct VkNv2a {
    VkNv2aConfig cfg;
    int owns_instance;
    int owns_surface;

    VkInstance instance;
    VkPhysicalDevice phys;
    VkDevice device;
    VkQueue queue;
    uint32_t qfam;
    VkSurfaceKHR surface;
    VkSwapchainKHR swapchain;
    VkFormat swap_fmt;
    VkExtent2D extent;
    uint32_t img_count;
    VkImage swap_imgs[MAX_SWAP_IMAGES];
    VkImageView swap_views[MAX_SWAP_IMAGES];
    VkFramebuffer framebuffers[MAX_SWAP_IMAGES];

    VkFormat depth_fmt;
    VkImage depth_img;
    VkDeviceMemory depth_mem;
    VkImageView depth_view;

    VkRenderPass rp;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout pipe_layout;
    VkPipeline pipes[NUM_PIPELINES];
    VkDescriptorPool dpool;
    VkSampler sampler;

    VkCommandPool cmd_pool;
    VkCommandBuffer cmd;
    VkFence fence;
    VkSemaphore sem_avail;
    VkSemaphore sem_done;

    /* Host-visible coherent vertex buffer & texture staging buffer */
    VkBuffer vbuf;
    VkDeviceMemory vbuf_mem;
    Nv2aVert *vbuf_map;

    VkBuffer stage;
    VkDeviceMemory stage_mem;
    uint8_t *stage_map;

    /* 1x1 white fallback texture + LRU cache */
    TexEntry white_tex;
    TexEntry cache[MAX_TEX_CACHE];
    uint8_t *decode_tmp;

    /* Pending frame state */
    float clear_rgba[4];
    int clear_seen;
    Nv2aVert *cpu_verts;
    uint32_t vert_count;
    QueuedDraw *draws;
    int *draw_tex_slot;
    uint32_t draw_count;

    uint64_t frames;
};

static void vk_log(const VkNv2a *v, const char *fmt, ...)
{
    char line[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(line, sizeof line, fmt, ap);
    va_end(ap);
    if (v && v->cfg.log)
        v->cfg.log(v->cfg.log_user, line);
    else
        fprintf(stderr, "[vk_nv2a] %s\n", line);
}

static uint32_t find_mem_type(VkPhysicalDevice phys, uint32_t bits, VkMemoryPropertyFlags props)
{
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & props) == props)
            return i;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if (bits & (1u << i))
            return i;
    return 0;
}

static int create_buffer(VkNv2a *v, VkDeviceSize size, VkBufferUsageFlags usage,
                         VkBuffer *buf, VkDeviceMemory *mem, void **mapped)
{
    /* Round to 4 KB so vulkan4xenon staging & UBO alignments are always satisfied. */
    size = (size + 4095u) & ~4095ull;
    VkBufferCreateInfo bi = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    if (vkCreateBuffer(v->device, &bi, NULL, buf) != VK_SUCCESS)
        return 0;
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(v->device, *buf, &mr);
    VkMemoryAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = find_mem_type(v->phys, mr.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
    };
    if (vkAllocateMemory(v->device, &ai, NULL, mem) != VK_SUCCESS)
        return 0;
    if (vkBindBufferMemory(v->device, *buf, *mem, 0) != VK_SUCCESS)
        return 0;
    if (mapped && vkMapMemory(v->device, *mem, 0, size, 0, mapped) != VK_SUCCESS)
        return 0;
    return 1;
}

static void destroy_tex_entry(VkNv2a *v, TexEntry *e)
{
    if (!e->used) return;
    if (e->view) vkDestroyImageView(v->device, e->view, NULL);
    if (e->image) vkDestroyImage(v->device, e->image, NULL);
    if (e->mem) vkFreeMemory(v->device, e->mem, NULL);
    e->view = VK_NULL_HANDLE;
    e->image = VK_NULL_HANDLE;
    e->mem = VK_NULL_HANDLE;
    e->used = 0;
}

static int create_tex_image(VkNv2a *v, TexEntry *e, uint32_t w, uint32_t h)
{
    VkImageCreateInfo ii = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .extent = { w, h, 1 },
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VkResult r;
    if ((r = vkCreateImage(v->device, &ii, NULL, &e->image)) != VK_SUCCESS) {
        vk_log(v, "create_tex_image(%ux%u): vkCreateImage=%d", w, h, (int)r);
        return 0;
    }
    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(v->device, e->image, &mr);
    VkMemoryAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = find_mem_type(v->phys, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
    };
    if ((r = vkAllocateMemory(v->device, &ai, NULL, &e->mem)) != VK_SUCCESS) {
        vk_log(v, "create_tex_image(%ux%u): vkAllocateMemory(%llu)=%d",
               w, h, (unsigned long long)mr.size, (int)r);
        return 0;
    }
    if ((r = vkBindImageMemory(v->device, e->image, e->mem, 0)) != VK_SUCCESS) {
        vk_log(v, "create_tex_image(%ux%u): vkBindImageMemory=%d", w, h, (int)r);
        return 0;
    }
    VkImageViewCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = e->image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
    };
    if ((r = vkCreateImageView(v->device, &vi, NULL, &e->view)) != VK_SUCCESS) {
        vk_log(v, "create_tex_image(%ux%u): vkCreateImageView=%d", w, h, (int)r);
        return 0;
    }
    if (!e->desc) {
        VkDescriptorSetAllocateInfo dsai = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = v->dpool,
            .descriptorSetCount = 1,
            .pSetLayouts = &v->dsl,
        };
        if ((r = vkAllocateDescriptorSets(v->device, &dsai, &e->desc)) != VK_SUCCESS) {
            vk_log(v, "create_tex_image(%ux%u): vkAllocateDescriptorSets=%d", w, h, (int)r);
            return 0;
        }
    }
    VkDescriptorImageInfo dii = {
        .sampler = v->sampler,
        .imageView = e->view,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    VkWriteDescriptorSet wds = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = e->desc,
        .dstBinding = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .pImageInfo = &dii,
    };
    vkUpdateDescriptorSets(v->device, 1, &wds, 0, NULL);
    e->w = w;
    e->h = h;
    e->used = 1;
    return 1;
}

static void record_upload_tex(VkNv2a *v, VkCommandBuffer cmd, VkImage img,
                              uint32_t w, uint32_t h, VkDeviceSize stage_off)
{
    VkImageMemoryBarrier b1 = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = img,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
    };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, NULL, 0, NULL, 1, &b1);

    VkBufferImageCopy region = {
        .bufferOffset = stage_off,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .imageOffset = { 0, 0, 0 },
        .imageExtent = { w, h, 1 },
    };
    vkCmdCopyBufferToImage(cmd, v->stage, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    VkImageMemoryBarrier b2 = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = img,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
    };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         0, 0, NULL, 0, NULL, 1, &b2);
}

static uint32_t quick_tex_hash(const Guest *g, const Nv2aTexDesc *t)
{
    uint32_t h = 2166136261u ^ t->offset ^ (t->palette << 3) ^ (t->fmt << 16)
               ^ (t->width << 8) ^ t->height;
    const uint8_t *p = guest_ptr(g, t->offset, 64);
    if (p) {
        for (int i = 0; i < 64; i += 4)
            h = (h ^ le32(p + i)) * 16777619u;
    }
    return h;
}

static int find_or_alloc_tex(VkNv2a *v, const Nv2aTexDesc *t, uint32_t hash, int *needs_upload)
{
    *needs_upload = 0;
    for (int i = 0; i < MAX_TEX_CACHE; i++) {
        TexEntry *e = &v->cache[i];
        if (e->used && e->offset == t->offset && e->fmt == t->fmt
                && e->w == t->width && e->h == t->height && e->hash == hash) {
            e->last_frame = v->frames;
            return i;
        }
    }
    /* Pick a free or oldest slot. */
    int pick = 0;
    for (int i = 0; i < MAX_TEX_CACHE; i++) {
        if (!v->cache[i].used) { pick = i; break; }
        if (v->cache[i].last_frame < v->cache[pick].last_frame) pick = i;
    }
    TexEntry *e = &v->cache[pick];
    if (e->used && (e->w != t->width || e->h != t->height))
        destroy_tex_entry(v, e);
    if (!e->used && !create_tex_image(v, e, t->width, t->height))
        return -1;
    e->offset = t->offset;
    e->fmt = t->fmt;
    e->hash = hash;
    e->last_frame = v->frames;
    *needs_upload = 1;
    return pick;
}

/* ── pipeline & device setup ──────────────────────────────── */

static int create_pipelines(VkNv2a *v)
{
    VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo vsci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof nv2a_vert_spv,
        .pCode = nv2a_vert_spv,
    };
    VkShaderModuleCreateInfo fsci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof nv2a_frag_spv,
        .pCode = nv2a_frag_spv,
    };
    if (vkCreateShaderModule(v->device, &vsci, NULL, &vs) != VK_SUCCESS
            || vkCreateShaderModule(v->device, &fsci, NULL, &fs) != VK_SUCCESS) {
        vk_log(v, "vkCreateShaderModule failed");
        return 0;
    }

    VkPipelineShaderStageCreateInfo stages[2] = {
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main" },
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main" },
    };
    VkVertexInputBindingDescription bind = {
        .binding = 0,
        .stride = sizeof(Nv2aVert),
        .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
    };
    VkVertexInputAttributeDescription attrs[3] = {
        { 0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0 },
        { 1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16 },
        { 2, 0, VK_FORMAT_R32G32_SFLOAT, 32 },
    };
    VkPipelineVertexInputStateCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1,
        .pVertexBindingDescriptions = &bind,
        .vertexAttributeDescriptionCount = 3,
        .pVertexAttributeDescriptions = attrs,
    };
    VkPipelineInputAssemblyStateCreateInfo ia = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };
    VkPipelineViewportStateCreateInfo vp = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .scissorCount = 1,
    };
    VkPipelineRasterizationStateCreateInfo rs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .lineWidth = 1.0f,
    };
    VkPipelineMultisampleStateCreateInfo ms = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    VkDynamicState dyn_states[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dyn = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 2,
        .pDynamicStates = dyn_states,
    };

    for (int i = 0; i < NUM_PIPELINES; i++) {
        int blend = i % 3;
        int depth = i / 3;
        VkPipelineColorBlendAttachmentState cba = {
            .blendEnable = blend != 0 ? VK_TRUE : VK_FALSE,
            .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
            .dstColorBlendFactor = blend == 2 ? VK_BLEND_FACTOR_ONE : VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            .colorBlendOp = VK_BLEND_OP_ADD,
            .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
            .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            .alphaBlendOp = VK_BLEND_OP_ADD,
            .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT
                            | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
        };
        VkPipelineColorBlendStateCreateInfo cb = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            .attachmentCount = 1,
            .pAttachments = &cba,
        };
        VkPipelineDepthStencilStateCreateInfo ds = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
            .depthTestEnable = depth ? VK_TRUE : VK_FALSE,
            .depthWriteEnable = depth ? VK_TRUE : VK_FALSE,
            .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
        };
        VkGraphicsPipelineCreateInfo pci = {
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            .stageCount = 2,
            .pStages = stages,
            .pVertexInputState = &vi,
            .pInputAssemblyState = &ia,
            .pViewportState = &vp,
            .pRasterizationState = &rs,
            .pMultisampleState = &ms,
            .pDepthStencilState = &ds,
            .pColorBlendState = &cb,
            .pDynamicState = &dyn,
            .layout = v->pipe_layout,
            .renderPass = v->rp,
            .subpass = 0,
        };
        if (vkCreateGraphicsPipelines(v->device, VK_NULL_HANDLE, 1, &pci, NULL, &v->pipes[i]) != VK_SUCCESS) {
            vk_log(v, "vkCreateGraphicsPipelines %d failed", i);
            vkDestroyShaderModule(v->device, vs, NULL);
            vkDestroyShaderModule(v->device, fs, NULL);
            return 0;
        }
    }
    vkDestroyShaderModule(v->device, vs, NULL);
    vkDestroyShaderModule(v->device, fs, NULL);
    return 1;
}

static int upload_white_tex(VkNv2a *v)
{
    if (!create_tex_image(v, &v->white_tex, 1, 1))
        return 0;
    uint8_t px[4] = { 255, 255, 255, 255 };
    memcpy(v->stage_map, px, 4);
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    vkBeginCommandBuffer(v->cmd, &bi);
    record_upload_tex(v, v->cmd, v->white_tex.image, 1, 1, 0);
    vkEndCommandBuffer(v->cmd);
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &v->cmd,
    };
    vkResetFences(v->device, 1, &v->fence);
    vkQueueSubmit(v->queue, 1, &si, v->fence);
    vkWaitForFences(v->device, 1, &v->fence, VK_TRUE, UINT64_MAX);
    return 1;
}

VkNv2a *vk_nv2a_create(const VkNv2aConfig *cfg)
{
    VkNv2a *v = calloc(1, sizeof *v);
    if (!v || !cfg) { free(v); return NULL; }
    v->cfg = *cfg;
    v->extent.width = cfg->width ? cfg->width : 1280;
    v->extent.height = cfg->height ? cfg->height : 720;

    v->cpu_verts = malloc(sizeof(Nv2aVert) * MAX_FRAME_VERTS);
    v->draws = malloc(sizeof(QueuedDraw) * MAX_FRAME_DRAWS);
    v->draw_tex_slot = malloc(sizeof(int) * MAX_FRAME_DRAWS);
    v->decode_tmp = malloc(STAGE_BYTES);
    if (!v->cpu_verts || !v->draws || !v->draw_tex_slot || !v->decode_tmp) {
        vk_nv2a_destroy(v);
        return NULL;
    }

#ifdef __XSDK__
    if (cfg->shader_cache_dir && cfg->shader_cache_dir[0])
        v4x_set_shader_cache(cfg->shader_cache_dir);
#endif

    if (cfg->instance) {
        v->instance = cfg->instance;
    } else {
        static const char *const exts[] = {
            VK_KHR_SURFACE_EXTENSION_NAME,
#ifdef __XSDK__
            VK_KHR_DISPLAY_EXTENSION_NAME,
#endif
        };
        VkApplicationInfo ai = {
            .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
            .pApplicationName = "xbox360",
            .apiVersion = VK_API_VERSION_1_0,
        };
        VkInstanceCreateInfo ici = {
            .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            .pApplicationInfo = &ai,
            .enabledExtensionCount = sizeof exts / sizeof exts[0],
            .ppEnabledExtensionNames = exts,
        };
        if (vkCreateInstance(&ici, NULL, &v->instance) != VK_SUCCESS) {
            vk_log(v, "vkCreateInstance failed");
            vk_nv2a_destroy(v);
            return NULL;
        }
        v->owns_instance = 1;
    }

    uint32_t pcount = 8;
    VkPhysicalDevice pdevs[8];
    if (vkEnumeratePhysicalDevices(v->instance, &pcount, pdevs) != VK_SUCCESS || pcount == 0) {
        vk_log(v, "no Vulkan physical device");
        vk_nv2a_destroy(v);
        return NULL;
    }
    v->phys = pdevs[0];
    for (uint32_t i = 0; i < pcount; i++) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(pdevs[i], &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            v->phys = pdevs[i];
            break;
        }
    }

    if (cfg->surface) {
        v->surface = cfg->surface;
    } else {
#ifdef __XSDK__
        uint32_t dc = 1, mc = 1;
        VkDisplayPropertiesKHR disp;
        VkDisplayModePropertiesKHR mode;
        if (vkGetPhysicalDeviceDisplayPropertiesKHR(v->phys, &dc, &disp) != VK_SUCCESS
                || vkGetDisplayModePropertiesKHR(v->phys, disp.display, &mc, &mode) != VK_SUCCESS) {
            vk_log(v, "VK_KHR_display query failed");
            vk_nv2a_destroy(v);
            return NULL;
        }
        VkDisplaySurfaceCreateInfoKHR dsci = {
            .sType = VK_STRUCTURE_TYPE_DISPLAY_SURFACE_CREATE_INFO_KHR,
            .displayMode = mode.displayMode,
            .planeIndex = 0,
            .transform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
            .alphaMode = VK_DISPLAY_PLANE_ALPHA_OPAQUE_BIT_KHR,
            .imageExtent = mode.parameters.visibleRegion,
        };
        if (vkCreateDisplayPlaneSurfaceKHR(v->instance, &dsci, NULL, &v->surface) != VK_SUCCESS) {
            vk_log(v, "vkCreateDisplayPlaneSurfaceKHR failed");
            vk_nv2a_destroy(v);
            return NULL;
        }
        v->extent = mode.parameters.visibleRegion;
        v->owns_surface = 1;
#else
        vk_log(v, "no VkSurfaceKHR provided on host");
        vk_nv2a_destroy(v);
        return NULL;
#endif
    }

    uint32_t qcount = 8;
    VkQueueFamilyProperties qprops[8];
    vkGetPhysicalDeviceQueueFamilyProperties(v->phys, &qcount, qprops);
    v->qfam = 0;
    for (uint32_t i = 0; i < qcount; i++) {
        VkBool32 sup = VK_FALSE;
        vkGetPhysicalDeviceSurfaceSupportKHR(v->phys, i, v->surface, &sup);
        if ((qprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && sup) {
            v->qfam = i;
            break;
        }
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = v->qfam,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    static const char *const dev_exts[] = { VK_KHR_SWAPCHAIN_EXTENSION_NAME };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = 1,
        .ppEnabledExtensionNames = dev_exts,
    };
    if (vkCreateDevice(v->phys, &dci, NULL, &v->device) != VK_SUCCESS) {
        vk_log(v, "vkCreateDevice failed");
        vk_nv2a_destroy(v);
        return NULL;
    }
    vkGetDeviceQueue(v->device, v->qfam, 0, &v->queue);

    /* Swapchain */
    VkSurfaceCapabilitiesKHR caps;
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(v->phys, v->surface, &caps);
    if (caps.currentExtent.width != 0xFFFFFFFFu && caps.currentExtent.width > 0)
        v->extent = caps.currentExtent;
    uint32_t min_imgs = caps.minImageCount < 2 ? 2 : caps.minImageCount;
    if (caps.maxImageCount && min_imgs > caps.maxImageCount)
        min_imgs = caps.maxImageCount;
    v->swap_fmt = VK_FORMAT_B8G8R8A8_UNORM;

    VkSwapchainCreateInfoKHR sci = {
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        .surface = v->surface,
        .minImageCount = min_imgs,
        .imageFormat = v->swap_fmt,
        .imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
        .imageExtent = v->extent,
        .imageArrayLayers = 1,
        .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
        .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
        .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
        .presentMode = VK_PRESENT_MODE_FIFO_KHR,
        .clipped = VK_TRUE,
    };
    if (vkCreateSwapchainKHR(v->device, &sci, NULL, &v->swapchain) != VK_SUCCESS) {
        vk_log(v, "vkCreateSwapchainKHR failed");
        vk_nv2a_destroy(v);
        return NULL;
    }
    v->img_count = MAX_SWAP_IMAGES;
    vkGetSwapchainImagesKHR(v->device, v->swapchain, &v->img_count, v->swap_imgs);

    /* Depth image (prefer D24_UNORM_S8_UINT, fallback D32_SFLOAT) */
    VkFormatProperties fp;
    vkGetPhysicalDeviceFormatProperties(v->phys, VK_FORMAT_D24_UNORM_S8_UINT, &fp);
    v->depth_fmt = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)
                 ? VK_FORMAT_D24_UNORM_S8_UINT : VK_FORMAT_D32_SFLOAT;
    VkImageCreateInfo di = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = v->depth_fmt,
        .extent = { v->extent.width, v->extent.height, 1 },
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (vkCreateImage(v->device, &di, NULL, &v->depth_img) != VK_SUCCESS) {
        vk_nv2a_destroy(v);
        return NULL;
    }
    VkMemoryRequirements dmr;
    vkGetImageMemoryRequirements(v->device, v->depth_img, &dmr);
    VkMemoryAllocateInfo dai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = dmr.size,
        .memoryTypeIndex = find_mem_type(v->phys, dmr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
    };
    if (vkAllocateMemory(v->device, &dai, NULL, &v->depth_mem) != VK_SUCCESS
            || vkBindImageMemory(v->device, v->depth_img, v->depth_mem, 0) != VK_SUCCESS) {
        vk_nv2a_destroy(v);
        return NULL;
    }
    VkImageViewCreateInfo dvi = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = v->depth_img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = v->depth_fmt,
        .subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 },
    };
    if (vkCreateImageView(v->device, &dvi, NULL, &v->depth_view) != VK_SUCCESS) {
        vk_nv2a_destroy(v);
        return NULL;
    }

    /* Render pass */
    VkAttachmentDescription atts[2] = {
        {
            .format = v->swap_fmt,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
        },
        {
            .format = v->depth_fmt,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        },
    };
    VkAttachmentReference cref = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
    VkAttachmentReference dref = { 1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
    VkSubpassDescription sub = {
        .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount = 1,
        .pColorAttachments = &cref,
        .pDepthStencilAttachment = &dref,
    };
    VkRenderPassCreateInfo rpci = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .attachmentCount = 2,
        .pAttachments = atts,
        .subpassCount = 1,
        .pSubpasses = &sub,
    };
    if (vkCreateRenderPass(v->device, &rpci, NULL, &v->rp) != VK_SUCCESS) {
        vk_nv2a_destroy(v);
        return NULL;
    }

    for (uint32_t i = 0; i < v->img_count; i++) {
        VkImageViewCreateInfo iv = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = v->swap_imgs[i],
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = v->swap_fmt,
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
        };
        if (vkCreateImageView(v->device, &iv, NULL, &v->swap_views[i]) != VK_SUCCESS) {
            vk_nv2a_destroy(v);
            return NULL;
        }
        VkImageView fb_atts[2] = { v->swap_views[i], v->depth_view };
        VkFramebufferCreateInfo fbi = {
            .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            .renderPass = v->rp,
            .attachmentCount = 2,
            .pAttachments = fb_atts,
            .width = v->extent.width,
            .height = v->extent.height,
            .layers = 1,
        };
        if (vkCreateFramebuffer(v->device, &fbi, NULL, &v->framebuffers[i]) != VK_SUCCESS) {
            vk_nv2a_destroy(v);
            return NULL;
        }
    }

    /* Descriptors & Sampler */
    VkDescriptorSetLayoutBinding dslb = {
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
    };
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &dslb,
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &v->dsl,
    };
    VkDescriptorPoolSize dps = {
        .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .descriptorCount = MAX_TEX_CACHE + 4,
    };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = MAX_TEX_CACHE + 4,
        .poolSizeCount = 1,
        .pPoolSizes = &dps,
    };
    VkSamplerCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
    };
    if (vkCreateDescriptorSetLayout(v->device, &dslci, NULL, &v->dsl) != VK_SUCCESS
            || vkCreatePipelineLayout(v->device, &plci, NULL, &v->pipe_layout) != VK_SUCCESS
            || vkCreateDescriptorPool(v->device, &dpci, NULL, &v->dpool) != VK_SUCCESS
            || vkCreateSampler(v->device, &smci, NULL, &v->sampler) != VK_SUCCESS
            || !create_pipelines(v)) {
        vk_nv2a_destroy(v);
        return NULL;
    }

    /* Commands & sync */
    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = v->qfam,
    };
    if (vkCreateCommandPool(v->device, &cpci, NULL, &v->cmd_pool) != VK_SUCCESS) {
        vk_nv2a_destroy(v);
        return NULL;
    }
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = v->cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkFenceCreateInfo fci = {
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        .flags = VK_FENCE_CREATE_SIGNALED_BIT,
    };
    VkSemaphoreCreateInfo smi = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
    if (vkAllocateCommandBuffers(v->device, &cbai, &v->cmd) != VK_SUCCESS
            || vkCreateFence(v->device, &fci, NULL, &v->fence) != VK_SUCCESS
            || vkCreateSemaphore(v->device, &smi, NULL, &v->sem_avail) != VK_SUCCESS
            || vkCreateSemaphore(v->device, &smi, NULL, &v->sem_done) != VK_SUCCESS) {
        vk_nv2a_destroy(v);
        return NULL;
    }

    if (!create_buffer(v, VBUF_BYTES, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                       &v->vbuf, &v->vbuf_mem, (void **)&v->vbuf_map)
            || !create_buffer(v, STAGE_BYTES, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                              &v->stage, &v->stage_mem, (void **)&v->stage_map)
            || !upload_white_tex(v)) {
        vk_nv2a_destroy(v);
        return NULL;
    }

    vk_log(v, "vk_nv2a ready (%ux%u, %u swap images)",
           (unsigned)v->extent.width, (unsigned)v->extent.height, (unsigned)v->img_count);
    return v;
}

void vk_nv2a_destroy(VkNv2a *v)
{
    if (!v) return;
    if (v->device) {
        vkDeviceWaitIdle(v->device);
        destroy_tex_entry(v, &v->white_tex);
        for (int i = 0; i < MAX_TEX_CACHE; i++)
            destroy_tex_entry(v, &v->cache[i]);
        if (v->vbuf) vkDestroyBuffer(v->device, v->vbuf, NULL);
        if (v->vbuf_mem) vkFreeMemory(v->device, v->vbuf_mem, NULL);
        if (v->stage) vkDestroyBuffer(v->device, v->stage, NULL);
        if (v->stage_mem) vkFreeMemory(v->device, v->stage_mem, NULL);
        if (v->sem_avail) vkDestroySemaphore(v->device, v->sem_avail, NULL);
        if (v->sem_done) vkDestroySemaphore(v->device, v->sem_done, NULL);
        if (v->fence) vkDestroyFence(v->device, v->fence, NULL);
        if (v->cmd_pool) vkDestroyCommandPool(v->device, v->cmd_pool, NULL);
        for (int i = 0; i < NUM_PIPELINES; i++)
            if (v->pipes[i]) vkDestroyPipeline(v->device, v->pipes[i], NULL);
        if (v->sampler) vkDestroySampler(v->device, v->sampler, NULL);
        if (v->dpool) vkDestroyDescriptorPool(v->device, v->dpool, NULL);
        if (v->pipe_layout) vkDestroyPipelineLayout(v->device, v->pipe_layout, NULL);
        if (v->dsl) vkDestroyDescriptorSetLayout(v->device, v->dsl, NULL);
        for (uint32_t i = 0; i < v->img_count; i++) {
            if (v->framebuffers[i]) vkDestroyFramebuffer(v->device, v->framebuffers[i], NULL);
            if (v->swap_views[i]) vkDestroyImageView(v->device, v->swap_views[i], NULL);
        }
        if (v->rp) vkDestroyRenderPass(v->device, v->rp, NULL);
        if (v->depth_view) vkDestroyImageView(v->device, v->depth_view, NULL);
        if (v->depth_img) vkDestroyImage(v->device, v->depth_img, NULL);
        if (v->depth_mem) vkFreeMemory(v->device, v->depth_mem, NULL);
        if (v->swapchain) vkDestroySwapchainKHR(v->device, v->swapchain, NULL);
        vkDestroyDevice(v->device, NULL);
    }
    if (v->owns_surface && v->surface)
        vkDestroySurfaceKHR(v->instance, v->surface, NULL);
    if (v->owns_instance && v->instance)
        vkDestroyInstance(v->instance, NULL);
    free(v->cpu_verts);
    free(v->draws);
    free(v->draw_tex_slot);
    free(v->decode_tmp);
    free(v);
}

/* ── NV2A callbacks ───────────────────────────────────────── */

static void cb_clear(void *user, uint32_t color_argb, uint32_t flags,
                     uint32_t x, uint32_t y, uint32_t w, uint32_t h,
                     uint32_t color_offset, uint32_t surf_w, uint32_t surf_h)
{
    VkNv2a *v = user;
    (void)x; (void)y; (void)w; (void)h; (void)color_offset; (void)surf_w; (void)surf_h;
    if ((flags & 0xF0u) && v->draw_count == 0) {
        v->clear_rgba[0] = ((color_argb >> 16) & 0xFFu) / 255.0f;
        v->clear_rgba[1] = ((color_argb >> 8) & 0xFFu) / 255.0f;
        v->clear_rgba[2] = (color_argb & 0xFFu) / 255.0f;
        v->clear_rgba[3] = ((color_argb >> 24) & 0xFFu) / 255.0f;
        v->clear_seen = 1;
    }
}

static void cb_draw(void *user, const Nv2aDrawBatch *b)
{
    VkNv2a *v = user;
    if (!b || !b->count || v->draw_count >= MAX_FRAME_DRAWS)
        return;
    if (v->vert_count + b->count > MAX_FRAME_VERTS)
        return;

    memcpy(&v->cpu_verts[v->vert_count], b->verts, b->count * sizeof(Nv2aVert));
    int blend = 0;
    if (b->blend_enable)
        blend = (b->blend_dst == 1) ? 2 : 1; /* ONE -> additive, else alpha blend */
    int depth = b->depth_test ? 1 : 0;

    QueuedDraw *d = &v->draws[v->draw_count++];
    d->first_vert = v->vert_count;
    d->vert_count = b->count;
    d->pipe_idx = depth * 3 + blend;
    d->has_tex = b->tex0.enabled;
    d->tex = b->tex0;
    d->tex_hash = b->tex0.enabled ? quick_tex_hash(v->cfg.guest, &b->tex0) : 0;
    v->vert_count += b->count;
}

static void cb_flip(void *user, uint32_t fb_offset, uint32_t width, uint32_t height, uint32_t pitch)
{
    VkNv2a *v = user;
    uint32_t img_idx = 0;
    (void)fb_offset; (void)width; (void)height; (void)pitch;

    vkWaitForFences(v->device, 1, &v->fence, VK_TRUE, UINT64_MAX);
    if (vkAcquireNextImageKHR(v->device, v->swapchain, UINT64_MAX, v->sem_avail,
                              VK_NULL_HANDLE, &img_idx) != VK_SUCCESS) {
        v->vert_count = 0;
        v->draw_count = 0;
        v->clear_seen = 0;
        return;
    }
    vkResetFences(v->device, 1, &v->fence);
    vkResetCommandBuffer(v->cmd, 0);

    if (v->vert_count)
        memcpy(v->vbuf_map, v->cpu_verts, v->vert_count * sizeof(Nv2aVert));

    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    vkBeginCommandBuffer(v->cmd, &bi);

    /* Phase 1: resolve & upload any textures needed this frame BEFORE the render pass.
     * Decode into cached RAM first, then memcpy into write-combined staging memory. */
    VkDeviceSize stage_pos = 0;
    for (uint32_t i = 0; i < v->draw_count; i++) {
        QueuedDraw *d = &v->draws[i];
        v->draw_tex_slot[i] = -1;
        if (!d->has_tex) continue;
        int need_up = 0;
        int slot = find_or_alloc_tex(v, &d->tex, d->tex_hash, &need_up);
        if (slot < 0) continue;
        if (need_up) {
            VkDeviceSize bytes = (VkDeviceSize)d->tex.width * d->tex.height * 4;
            VkDeviceSize aligned = (stage_pos + 4095u) & ~4095ull;
            if (aligned + bytes <= STAGE_BYTES
                    && nv2a_decode_texture_rgba8(v->cfg.guest, &d->tex, v->decode_tmp)) {
                memcpy(v->stage_map + aligned, v->decode_tmp, (size_t)bytes);
                record_upload_tex(v, v->cmd, v->cache[slot].image,
                                  d->tex.width, d->tex.height, aligned);
                stage_pos = aligned + bytes;
                v->draw_tex_slot[i] = slot;
            }
        } else {
            v->draw_tex_slot[i] = slot;
        }
    }

    /* Phase 2: render pass + draws. */
    VkClearValue clears[2];
    clears[0].color.float32[0] = v->clear_seen ? v->clear_rgba[0] : 0.0f;
    clears[0].color.float32[1] = v->clear_seen ? v->clear_rgba[1] : 0.0f;
    clears[0].color.float32[2] = v->clear_seen ? v->clear_rgba[2] : 0.0f;
    clears[0].color.float32[3] = 1.0f;
    clears[1].depthStencil.depth = 1.0f;
    clears[1].depthStencil.stencil = 0;

    VkRenderPassBeginInfo rpbi = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = v->rp,
        .framebuffer = v->framebuffers[img_idx],
        .renderArea = { { 0, 0 }, v->extent },
        .clearValueCount = 2,
        .pClearValues = clears,
    };
    vkCmdBeginRenderPass(v->cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

    VkViewport vp = { 0.0f, 0.0f, (float)v->extent.width, (float)v->extent.height, 0.0f, 1.0f };
    VkRect2D sc = { { 0, 0 }, v->extent };
    vkCmdSetViewport(v->cmd, 0, 1, &vp);
    vkCmdSetScissor(v->cmd, 0, 1, &sc);

    if (v->draw_count && v->vert_count) {
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(v->cmd, 0, 1, &v->vbuf, &off);
        int cur_pipe = -1;
        VkDescriptorSet cur_desc = VK_NULL_HANDLE;
        for (uint32_t i = 0; i < v->draw_count; i++) {
            const QueuedDraw *d = &v->draws[i];
            if (d->pipe_idx != cur_pipe) {
                vkCmdBindPipeline(v->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, v->pipes[d->pipe_idx]);
                cur_pipe = d->pipe_idx;
            }
            VkDescriptorSet ds = (v->draw_tex_slot[i] >= 0)
                               ? v->cache[v->draw_tex_slot[i]].desc : v->white_tex.desc;
            if (ds != cur_desc) {
                vkCmdBindDescriptorSets(v->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        v->pipe_layout, 0, 1, &ds, 0, NULL);
                cur_desc = ds;
            }
            vkCmdDraw(v->cmd, d->vert_count, 1, d->first_vert, 0);
        }
    }

    vkCmdEndRenderPass(v->cmd);
    vkEndCommandBuffer(v->cmd);

    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &v->sem_avail,
        .pWaitDstStageMask = &wait_stage,
        .commandBufferCount = 1,
        .pCommandBuffers = &v->cmd,
        .signalSemaphoreCount = 1,
        .pSignalSemaphores = &v->sem_done,
    };
    vkQueueSubmit(v->queue, 1, &si, v->fence);

    VkPresentInfoKHR pi = {
        .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &v->sem_done,
        .swapchainCount = 1,
        .pSwapchains = &v->swapchain,
        .pImageIndices = &img_idx,
    };
    vkQueuePresentKHR(v->queue, &pi);

    v->frames++;
    v->vert_count = 0;
    v->draw_count = 0;
    v->clear_seen = 0;

    if (v->cfg.on_frame)
        v->cfg.on_frame(v->cfg.on_frame_user, v->frames);
}

void vk_nv2a_callbacks(Nv2aCallbacks *cb)
{
    if (!cb) return;
    cb->on_clear = cb_clear;
    cb->on_draw = cb_draw;
    cb->on_flip = cb_flip;
}

uint64_t vk_nv2a_frames_presented(const VkNv2a *v) { return v ? v->frames : 0; }
