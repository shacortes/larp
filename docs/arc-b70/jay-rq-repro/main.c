/*
 * Headless Vulkan reproducer: compute shader + ray query at a required
 * subgroup size (SIMD width). No window, no swapchain, no surface.
 *
 * The shader checks every candidate and committed hit against values known
 * analytically, and counts mistakes per local invocation (= SIMD lane when
 * the subgroup size is 32).
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define CHECK(x)                                                              \
   do {                                                                       \
      VkResult r_ = (x);                                                      \
      if (r_ != VK_SUCCESS) {                                                 \
         fprintf(stderr, "%s:%d: %s failed: %d\n", __FILE__, __LINE__, #x,    \
                 r_);                                                         \
         exit(2);                                                             \
      }                                                                       \
   } while (0)

static VkPhysicalDevice pdev;
static VkDevice dev;

/* Extension entrypoints are not exported by the loader */
static PFN_vkGetAccelerationStructureBuildSizesKHR pGetBuildSizes;
static PFN_vkCreateAccelerationStructureKHR pCreateAS;
static PFN_vkCmdBuildAccelerationStructuresKHR pCmdBuildAS;
static PFN_vkGetAccelerationStructureDeviceAddressKHR pGetASAddress;

struct buffer {
   VkBuffer buf;
   VkDeviceMemory mem;
   void *map;
   VkDeviceAddress addr;
};

static struct buffer
make_buffer(VkDeviceSize size, VkBufferUsageFlags usage)
{
   struct buffer b = { 0 };
   VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = size,
      .usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
   };
   CHECK(vkCreateBuffer(dev, &bci, NULL, &b.buf));

   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(dev, b.buf, &req);

   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(pdev, &mp);
   const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   uint32_t type = UINT32_MAX;
   for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
      if ((req.memoryTypeBits & (1u << i)) &&
          (mp.memoryTypes[i].propertyFlags & want) == want) {
         type = i;
         break;
      }
   }
   if (type == UINT32_MAX) {
      fprintf(stderr, "no host-visible memory type\n");
      exit(2);
   }

   VkMemoryAllocateFlagsInfo fi = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   VkMemoryAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &fi,
      .allocationSize = req.size,
      .memoryTypeIndex = type,
   };
   CHECK(vkAllocateMemory(dev, &ai, NULL, &b.mem));
   CHECK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
   CHECK(vkMapMemory(dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map));

   VkBufferDeviceAddressInfo dai = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = b.buf,
   };
   b.addr = vkGetBufferDeviceAddress(dev, &dai);
   return b;
}

static VkQueue queue;
static VkCommandPool pool;

/* Submit and wait. Returns false on timeout or device loss. */
static bool
submit_wait(VkCommandBuffer cmd, uint64_t timeout_ms)
{
   VkFence fence;
   VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
   CHECK(vkCreateFence(dev, &fci, NULL, &fence));

   VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cmd,
   };
   VkResult r = vkQueueSubmit(queue, 1, &si, fence);
   if (r == VK_SUCCESS)
      r = vkWaitForFences(dev, 1, &fence, VK_TRUE, timeout_ms * 1000000ull);

   if (r != VK_SUCCESS) {
      fprintf(stderr, "submit/wait: %s (%d)\n",
              r == VK_TIMEOUT ? "TIMEOUT - GPU probably hung" :
              r == VK_ERROR_DEVICE_LOST ? "DEVICE LOST - GPU was reset" :
                                          "error",
              r);
      return false;
   }

   vkDestroyFence(dev, fence, NULL);
   return true;
}

static VkCommandBuffer
begin_cmd(void)
{
   VkCommandBuffer cmd;
   VkCommandBufferAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   CHECK(vkAllocateCommandBuffers(dev, &ai, &cmd));
   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   CHECK(vkBeginCommandBuffer(cmd, &bi));
   return cmd;
}

static VkAccelerationStructureKHR
build_as(VkAccelerationStructureTypeKHR type,
         const VkAccelerationStructureGeometryKHR *geom,
         uint32_t prim_count,
         uint32_t scratch_align,
         VkDeviceAddress *out_addr)
{
   VkAccelerationStructureBuildGeometryInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = type,
      .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
      .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
      .geometryCount = 1,
      .pGeometries = geom,
   };
   VkAccelerationStructureBuildSizesInfoKHR sizes = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
   };
   pGetBuildSizes(
      dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info, &prim_count,
      &sizes);

   struct buffer storage =
      make_buffer(sizes.accelerationStructureSize,
                  VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);
   struct buffer scratch = make_buffer(sizes.buildScratchSize + scratch_align,
                                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

   VkAccelerationStructureKHR as;
   VkAccelerationStructureCreateInfoKHR ci = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
      .buffer = storage.buf,
      .size = sizes.accelerationStructureSize,
      .type = type,
   };
   CHECK(pCreateAS(dev, &ci, NULL, &as));

   info.dstAccelerationStructure = as;
   info.scratchData.deviceAddress =
      (scratch.addr + scratch_align - 1) & ~(VkDeviceAddress) (scratch_align - 1);

   VkAccelerationStructureBuildRangeInfoKHR range = {
      .primitiveCount = prim_count,
   };
   const VkAccelerationStructureBuildRangeInfoKHR *ranges = &range;

   VkCommandBuffer cmd = begin_cmd();
   pCmdBuildAS(cmd, 1, &info, &ranges);
   CHECK(vkEndCommandBuffer(cmd));
   if (!submit_wait(cmd, 30000))
      exit(3);

   VkAccelerationStructureDeviceAddressInfoKHR ai = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
      .accelerationStructure = as,
   };
   *out_addr = pGetASAddress(dev, &ai);
   return as;
}

static uint32_t *
read_file(const char *path, size_t *size)
{
   FILE *f = fopen(path, "rb");
   if (!f) {
      perror(path);
      exit(2);
   }
   fseek(f, 0, SEEK_END);
   *size = ftell(f);
   fseek(f, 0, SEEK_SET);
   uint32_t *data = malloc(*size);
   if (fread(data, 1, *size, f) != *size) {
      perror(path);
      exit(2);
   }
   fclose(f);
   return data;
}

struct stats {
   uint32_t err[32], overflow[32], cand[32], rays[32];
   uint32_t sgsize;
};

struct push {
   uint32_t seed, iters, max_steps, flags;
};

int
main(int argc, char **argv)
{
   uint32_t subgroup = 32, groups = 4096, iters = 64, dispatches = 200;
   uint32_t max_steps = 64, timeout_ms = 20000;
   bool two_queries = false;
   const char *spv_dir = ".";

   for (int i = 1; i < argc; i++) {
      const char *a = argv[i];
      const char *v = i + 1 < argc ? argv[i + 1] : "0";
      if (!strcmp(a, "--subgroup")) subgroup = atoi(v), i++;
      else if (!strcmp(a, "--groups")) groups = atoi(v), i++;
      else if (!strcmp(a, "--iters")) iters = atoi(v), i++;
      else if (!strcmp(a, "--dispatches")) dispatches = atoi(v), i++;
      else if (!strcmp(a, "--max-steps")) max_steps = atoi(v), i++;
      else if (!strcmp(a, "--timeout-ms")) timeout_ms = atoi(v), i++;
      else if (!strcmp(a, "--spv-dir")) spv_dir = v, i++;
      else if (!strcmp(a, "--two-queries")) two_queries = true;
      else {
         fprintf(stderr,
                 "usage: %s [--subgroup 0|8|16|32] [--groups N] [--iters N]\n"
                 "          [--dispatches N] [--max-steps N (0 = unbounded,\n"
                 "          can hang the GPU)] [--two-queries]\n"
                 "          [--timeout-ms N] [--spv-dir DIR]\n",
                 argv[0]);
         return 2;
      }
   }

   /* Instance: no surface/WSI extensions at all. */
   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "jay-rq-repro",
      .apiVersion = VK_API_VERSION_1_3,
   };
   VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance inst;
   CHECK(vkCreateInstance(&ici, NULL, &inst));

   VkPhysicalDevice pdevs[16];
   uint32_t npdev = 16;
   vkEnumeratePhysicalDevices(inst, &npdev, pdevs);
   const char *want_idx = getenv("JAYRQ_DEVICE");
   for (uint32_t i = 0; i < npdev; i++) {
      VkPhysicalDeviceProperties p;
      vkGetPhysicalDeviceProperties(pdevs[i], &p);
      if (want_idx ? (uint32_t) atoi(want_idx) == i :
                     (p.vendorID == 0x8086 &&
                      p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)) {
         pdev = pdevs[i];
         break;
      }
   }
   if (!pdev) {
      fprintf(stderr, "no discrete Intel GPU; set JAYRQ_DEVICE=<index>\n");
      return 2;
   }

   VkPhysicalDeviceAccelerationStructurePropertiesKHR asp = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR,
   };
   VkPhysicalDeviceVulkan13Properties p13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES,
      .pNext = &asp,
   };
   VkPhysicalDeviceVulkan12Properties p12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES,
      .pNext = &p13,
   };
   VkPhysicalDeviceProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = &p12,
   };
   vkGetPhysicalDeviceProperties2(pdev, &props);
   printf("device: %s\ndriver: %s %s\nsubgroup sizes: %u..%u, requested %u\n",
          props.properties.deviceName, p12.driverName, p12.driverInfo,
          p13.minSubgroupSize, p13.maxSubgroupSize, subgroup);
   printf("env: INTEL_JAY_RAY_QUERY=%s INTEL_DEBUG=%s\n",
          getenv("INTEL_JAY_RAY_QUERY") ? getenv("INTEL_JAY_RAY_QUERY") : "(unset)",
          getenv("INTEL_DEBUG") ? getenv("INTEL_DEBUG") : "(unset)");

   uint32_t nqf = 16, qf = UINT32_MAX;
   VkQueueFamilyProperties qfp[16];
   vkGetPhysicalDeviceQueueFamilyProperties(pdev, &nqf, qfp);
   for (uint32_t i = 0; i < nqf; i++) {
      if (qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
         qf = i;
         break;
      }
   }

   VkPhysicalDeviceRayQueryFeaturesKHR f_rq = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
      .rayQuery = VK_TRUE,
   };
   VkPhysicalDeviceAccelerationStructureFeaturesKHR f_as = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
      .pNext = &f_rq,
      .accelerationStructure = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &f_as,
      .subgroupSizeControl = VK_TRUE,
      .computeFullSubgroups = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &f13,
      .bufferDeviceAddress = VK_TRUE,
   };
   const char *exts[] = {
      VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
      VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
      VK_KHR_RAY_QUERY_EXTENSION_NAME,
   };
   float prio = 1.0f;
   VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = qf,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };
   VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f12,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
      .enabledExtensionCount = 3,
      .ppEnabledExtensionNames = exts,
   };
   CHECK(vkCreateDevice(pdev, &dci, NULL, &dev));
   vkGetDeviceQueue(dev, qf, 0, &queue);

#define LOAD(var, name) var = (PFN_##name) vkGetDeviceProcAddr(dev, #name)
   LOAD(pGetBuildSizes, vkGetAccelerationStructureBuildSizesKHR);
   LOAD(pCreateAS, vkCreateAccelerationStructureKHR);
   LOAD(pCmdBuildAS, vkCmdBuildAccelerationStructuresKHR);
   LOAD(pGetASAddress, vkGetAccelerationStructureDeviceAddressKHR);

   VkCommandPoolCreateInfo pci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = qf,
   };
   CHECK(vkCreateCommandPool(dev, &pci, NULL, &pool));

   /* BLAS: 4 quads covering [-10,10]^2 at z = 1..4, split so that points
    * with y < x are in the even triangle of each quad.
    */
   const VkBufferUsageFlags as_in =
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
   struct buffer vbuf = make_buffer(16 * 3 * sizeof(float), as_in);
   struct buffer ibuf = make_buffer(24 * sizeof(uint32_t), as_in);
   float *v = vbuf.map;
   uint32_t *idx = ibuf.map;
   for (unsigned q = 0; q < 4; q++) {
      const float z = q + 1;
      const float quad[4][3] = {
         { -10, -10, z }, { 10, -10, z }, { 10, 10, z }, { -10, 10, z },
      };
      memcpy(&v[q * 12], quad, sizeof(quad));
      const uint32_t tri[6] = { 0, 1, 2, 0, 2, 3 };
      for (unsigned k = 0; k < 6; k++)
         idx[q * 6 + k] = q * 4 + tri[k];
   }

   uint32_t salign = asp.minAccelerationStructureScratchOffsetAlignment;
   if (salign == 0)
      salign = 1;

   VkAccelerationStructureGeometryKHR blas_geom = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .geometry.triangles = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
         .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
         .vertexData.deviceAddress = vbuf.addr,
         .vertexStride = 3 * sizeof(float),
         .maxVertex = 15,
         .indexType = VK_INDEX_TYPE_UINT32,
         .indexData.deviceAddress = ibuf.addr,
      },
      /* Not opaque: every intersection is a candidate, reported once. */
      .flags = VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR,
   };
   VkDeviceAddress blas_addr, tlas_addr;
   build_as(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, &blas_geom, 8,
            salign, &blas_addr);

   /* TLAS: 4 instances, shifted by 4 in z, custom index = instance number */
   struct buffer inst_buf =
      make_buffer(4 * sizeof(VkAccelerationStructureInstanceKHR), as_in);
   VkAccelerationStructureInstanceKHR *insts = inst_buf.map;
   for (unsigned i = 0; i < 4; i++) {
      insts[i] = (VkAccelerationStructureInstanceKHR) {
         .transform.matrix = {
            { 1, 0, 0, 0 }, { 0, 1, 0, 0 }, { 0, 0, 1, 4.0f * i },
         },
         .instanceCustomIndex = i,
         .mask = 0xff,
         .accelerationStructureReference = blas_addr,
      };
   }

   VkAccelerationStructureGeometryKHR tlas_geom = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
      .geometry.instances = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
         .data.deviceAddress = inst_buf.addr,
      },
   };
   VkAccelerationStructureKHR tlas =
      build_as(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, &tlas_geom, 4,
               salign, &tlas_addr);

   struct buffer sbuf =
      make_buffer(sizeof(struct stats), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

   /* Descriptors */
   VkDescriptorSetLayoutBinding binds[2] = {
      { 0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
        VK_SHADER_STAGE_COMPUTE_BIT, NULL },
      { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT,
        NULL },
   };
   VkDescriptorSetLayoutCreateInfo dslci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 2,
      .pBindings = binds,
   };
   VkDescriptorSetLayout dsl;
   CHECK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl));

   VkDescriptorPoolSize psz[2] = {
      { VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1 },
      { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1 },
   };
   VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 2,
      .pPoolSizes = psz,
   };
   VkDescriptorPool dpool;
   CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dpool));

   VkDescriptorSetAllocateInfo dsai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = dpool,
      .descriptorSetCount = 1,
      .pSetLayouts = &dsl,
   };
   VkDescriptorSet dset;
   CHECK(vkAllocateDescriptorSets(dev, &dsai, &dset));

   VkWriteDescriptorSetAccelerationStructureKHR was = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 1,
      .pAccelerationStructures = &tlas,
   };
   VkDescriptorBufferInfo dbi = { sbuf.buf, 0, VK_WHOLE_SIZE };
   VkWriteDescriptorSet writes[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .pNext = &was,
         .dstSet = dset,
         .dstBinding = 0,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
      },
      {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = dset,
         .dstBinding = 1,
         .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo = &dbi,
      },
   };
   vkUpdateDescriptorSets(dev, 2, writes, 0, NULL);

   /* Pipeline */
   char path[4096];
   snprintf(path, sizeof(path), "%s/%s", spv_dir,
            two_queries ? "rq2.spv" : "rq1.spv");
   size_t spv_size;
   uint32_t *spv = read_file(path, &spv_size);
   VkShaderModuleCreateInfo smci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = spv_size,
      .pCode = spv,
   };
   VkShaderModule mod;
   CHECK(vkCreateShaderModule(dev, &smci, NULL, &mod));

   VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0,
                               sizeof(struct push) };
   VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &dsl,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &pcr,
   };
   VkPipelineLayout layout;
   CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &layout));

   VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
      .requiredSubgroupSize = subgroup,
   };
   VkComputePipelineCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = subgroup ? &rss : NULL,
         .flags = subgroup ?
            VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = mod,
         .pName = "main",
      },
      .layout = layout,
   };
   VkPipeline pipe;
   CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe));
   printf("pipeline compiled; %u dispatches x %u groups x 32 x %u iters, "
          "max_steps %u%s\n",
          dispatches, groups, iters, max_steps,
          max_steps ? "" : " (UNBOUNDED)");
   fflush(stdout);

   uint64_t tot_err = 0, tot_ovf = 0, tot_rays = 0;
   uint64_t lane_err[32] = { 0 }, lane_ovf[32] = { 0 };
   int rc = 0;

   for (uint32_t d = 0; d < dispatches; d++) {
      memset(sbuf.map, 0, sizeof(struct stats));

      struct push pc = { 0x1234567u + d * 7919u, iters, max_steps, 0 };
      VkCommandBuffer cmd = begin_cmd();
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0,
                              1, &dset, 0, NULL);
      vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                         sizeof(pc), &pc);
      vkCmdDispatch(cmd, groups, 1, 1);
      CHECK(vkEndCommandBuffer(cmd));

      if (!submit_wait(cmd, timeout_ms)) {
         printf("dispatch %u: FAILED (hang/reset)\n", d);
         fflush(stdout);
         rc = 3;
         break;
      }
      vkFreeCommandBuffers(dev, pool, 1, &cmd);

      const struct stats *st = sbuf.map;
      uint64_t e = 0, o = 0, r = 0, c = 0;
      for (unsigned l = 0; l < 32; l++) {
         e += st->err[l];
         o += st->overflow[l];
         r += st->rays[l];
         c += st->cand[l];
         lane_err[l] += st->err[l];
         lane_ovf[l] += st->overflow[l];
      }
      tot_err += e;
      tot_ovf += o;
      tot_rays += r;

      if (e || o || d == 0 || (d + 1) % 20 == 0) {
         printf("dispatch %u: subgroup %u rays %llu cand %llu err %llu "
                "overflow %llu\n",
                d, st->sgsize, (unsigned long long) r, (unsigned long long) c,
                (unsigned long long) e, (unsigned long long) o);
         fflush(stdout);
      }
   }

   printf("\nper-lane (local invocation) errors / overflows:\n");
   for (unsigned l = 0; l < 32; l++) {
      printf("  %2u: %10llu / %10llu%s", l, (unsigned long long) lane_err[l],
             (unsigned long long) lane_ovf[l], (l % 2) ? "\n" : "");
   }
   printf("total rays %llu, errors %llu, overflows %llu\n",
          (unsigned long long) tot_rays, (unsigned long long) tot_err,
          (unsigned long long) tot_ovf);

   if (rc == 0 && (tot_err || tot_ovf))
      rc = 1;
   printf("%s\n", rc == 0 ? "PASS" : rc == 1 ? "FAIL (wrong results)" :
                                               "FAIL (GPU hang or reset)");
   return rc;
}
