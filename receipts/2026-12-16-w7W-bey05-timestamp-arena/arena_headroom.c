/* BEY-05 r6: measure kernel-VM timestamp arena headroom.
 * vkCreateQueryPool(TIMESTAMP) binds each pool's BO into the shared 64MiB
 * IOVA_KERN_TIMESTAMP_RANGE. Bisect the largest single pool, then count
 * concurrent 64K-query (512KiB) pools the arena accepts. Comparing this
 * number over time tells whether the arena drains monotonically (leaked
 * mappings from faulted jobs) or recovers. */
#include <stdio.h>
#include <stdlib.h>
#include <vulkan/vulkan.h>

int main(void) {
    VkInstance inst;
    VkInstanceCreateInfo ii = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    if (vkCreateInstance(&ii, NULL, &inst) != VK_SUCCESS) { puts("no instance"); return 1; }
    uint32_t n = 8;
    VkPhysicalDevice devs[8];
    vkEnumeratePhysicalDevices(inst, &n, devs);
    if (!n) { puts("no device"); return 1; }
    float prio = 1.f;
    VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0, .queueCount = 1, .pQueuePriorities = &prio};
    VkDeviceCreateInfo di = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1, .pQueueCreateInfos = &qi};
    VkDevice d;
    if (vkCreateDevice(devs[0], &di, NULL, &d) != VK_SUCCESS) { puts("no vkdevice"); return 1; }

    VkQueryPoolCreateInfo pi = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_TIMESTAMP};
    uint32_t maxok = 0;
    for (uint32_t q = 1u << 22; q >= 64; q >>= 1) {
        pi.queryCount = q;
        VkQueryPool pool;
        VkResult r = vkCreateQueryPool(d, &pi, NULL, &pool);
        printf("single %u (%lluB) -> %d\n", q, (unsigned long long)q * 8, r);
        if (r == VK_SUCCESS) { maxok = q; vkDestroyQueryPool(d, pool, NULL); break; }
    }
    printf("max_single_queries=%u\n", maxok);

    VkQueryPool pools[512];
    int ok = 0;
    pi.queryCount = 65536;
    for (; ok < 512; ok++) {
        VkResult r = vkCreateQueryPool(d, &pi, NULL, &pools[ok]);
        if (r != VK_SUCCESS) { printf("pool64k[%d] -> %d\n", ok, r); break; }
    }
    for (int i = 0; i < ok; i++) vkDestroyQueryPool(d, pools[i], NULL);
    printf("concurrent_64k_pools=%d total_bytes=%lld\n", ok, (long long)ok * 524288);
    return 0;
}
