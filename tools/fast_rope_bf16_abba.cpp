// SPDX-License-Identifier: MIT
// Compare two fast_rope.comp USE_BF16 SPIR-V binaries built with identical defines.
// c++ -O2 -std=c++20 tools/fast_rope_bf16_abba.cpp -lvulkan -o rope-abba
// ./rope-abba BASE.spv HEAD.spv [half-split]
// ABBA rows end with timestamp-derived microseconds per dispatch, in run order.
#include <vulkan/vulkan.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <bit>
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

static void ok(VkResult r) { if (r) throw std::runtime_error(std::to_string(r)); }
struct Params {
    uint32_t count, operation, lhs_size, rhs_size, reduce_size, output_size, lhs_offset, rhs_offset, output_offset, aux_size, aux_offset, matrix_m, matrix_n, matrix_k, flags;
    float alpha, beta;
    uint32_t dims, shape[4], in_strides[4], out_strides[4];
};
static_assert(sizeof(Params) == 120);
struct Harness {
    VkInstance instance;
    VkPhysicalDevice phys;
    VkDevice dev;
    VkQueue queue;
    VkCommandPool pool;
    VkCommandBuffer cmd;
    VkDescriptorPool descriptors;
    VkQueryPool ticks;
    VkPhysicalDeviceMemoryProperties mem;
    VkPhysicalDeviceProperties props;
    struct Buffer { VkBuffer b; VkDeviceMemory m; void* ptr; size_t n; };
    struct Pipe { VkPipeline p; VkPipelineLayout l; VkDescriptorSet s; VkDescriptorSetLayout d; };
    std::vector<Buffer> buffers;
    std::vector<Pipe> pipes;
    Harness() {
        VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO}; ai.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ic{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ic.pApplicationInfo = &ai;
#ifdef __APPLE__
        const char* instance_ext = VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME;
        ic.enabledExtensionCount = 1; ic.ppEnabledExtensionNames = &instance_ext;
        ic.flags = VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
#endif
        ok(vkCreateInstance(&ic, nullptr, &instance));
        uint32_t n = 1; auto r = vkEnumeratePhysicalDevices(instance, &n, &phys);
        if (r != VK_INCOMPLETE) ok(r);
        if (!n) throw std::runtime_error("no device");
        vkGetPhysicalDeviceProperties(phys, &props);
        std::cerr << props.deviceName << " type=" << props.deviceType << " driver=" << props.driverVersion << " api=" << props.apiVersion << "\n";
        vkGetPhysicalDeviceMemoryProperties(phys, &mem);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, nullptr);
        std::vector<VkQueueFamilyProperties> qp(n); vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, qp.data());
        uint32_t family = 0; while (family < n && (!(qp[family].queueFlags & VK_QUEUE_COMPUTE_BIT) || !qp[family].timestampValidBits)) ++family;
        if (family == n) throw std::runtime_error("no timestamped compute queue");
        float prio = 1;
        VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; q.queueFamilyIndex = family; q.queueCount = 1; q.pQueuePriorities = &prio;
        VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dc.queueCreateInfoCount = 1; dc.pQueueCreateInfos = &q;
#ifdef __APPLE__
        const char* dev_ext = "VK_KHR_portability_subset";
        dc.enabledExtensionCount = 1; dc.ppEnabledExtensionNames = &dev_ext;
#endif
        ok(vkCreateDevice(phys, &dc, nullptr, &dev)); vkGetDeviceQueue(dev, family, 0, &queue);
        VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cp.queueFamilyIndex = family;
        ok(vkCreateCommandPool(dev, &cp, nullptr, &pool));
        VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; ca.commandPool = pool; ca.commandBufferCount = 1;
        ok(vkAllocateCommandBuffers(dev, &ca, &cmd));
        VkDescriptorPoolSize ds{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16};
        VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dp.maxSets = 3; dp.poolSizeCount = 1; dp.pPoolSizes = &ds;
        ok(vkCreateDescriptorPool(dev, &dp, nullptr, &descriptors));
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; qi.queryType = VK_QUERY_TYPE_TIMESTAMP; qi.queryCount = 2;
        ok(vkCreateQueryPool(dev, &qi, nullptr, &ticks));
    }
    Buffer buf(size_t bytes) {
        Buffer b{}; b.n = bytes;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bi.size = bytes; bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        ok(vkCreateBuffer(dev, &bi, nullptr, &b.b));
        VkMemoryRequirements req; vkGetBufferMemoryRequirements(dev, b.b, &req);
        const auto flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        uint32_t i = 0; for (; i < mem.memoryTypeCount; ++i) if ((req.memoryTypeBits & (1u<<i)) && (mem.memoryTypes[i].propertyFlags & flags) == flags) break;
        if (i == mem.memoryTypeCount) throw std::runtime_error("no coherent host memory type");
        VkMemoryAllocateInfo ma{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ma.memoryTypeIndex = i; ma.allocationSize = req.size;
        ok(vkAllocateMemory(dev, &ma, nullptr, &b.m)); ok(vkBindBufferMemory(dev, b.b, b.m, 0)); ok(vkMapMemory(dev, b.m, 0, bytes, 0, &b.ptr));
        buffers.push_back(b); return b;
    }
    Pipe pipe(const char* path, std::initializer_list<Buffer> bufs) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) throw std::runtime_error(path);
        size_t nbytes = in.tellg();
        if (!nbytes || nbytes % 4) throw std::runtime_error(path);
        std::vector<uint32_t> words(nbytes / 4);
        in.seekg(0);
        if (!in.read(reinterpret_cast<char*>(words.data()), nbytes)) throw std::runtime_error(path);
        VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; si.codeSize = nbytes; si.pCode = words.data();
        VkShaderModule shader; ok(vkCreateShaderModule(dev, &si, nullptr, &shader));
        Pipe p{}; std::vector<VkDescriptorSetLayoutBinding> bindings;
        for (unsigned i = 0; i < bufs.size(); ++i) bindings.push_back({i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; dl.bindingCount = bindings.size(); dl.pBindings = bindings.data();
        ok(vkCreateDescriptorSetLayout(dev, &dl, nullptr, &p.d));
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params)};
        VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; li.setLayoutCount = 1; li.pSetLayouts = &p.d; li.pushConstantRangeCount = 1; li.pPushConstantRanges = &range;
        ok(vkCreatePipelineLayout(dev, &li, nullptr, &p.l));
        VkComputePipelineCreateInfo pi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO}; pi.layout = p.l;
        pi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}; pi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; pi.stage.module = shader; pi.stage.pName = "main";
        ok(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pi, nullptr, &p.p)); vkDestroyShaderModule(dev, shader, nullptr);
        VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; da.descriptorPool = descriptors; da.descriptorSetCount = 1; da.pSetLayouts = &p.d;
        ok(vkAllocateDescriptorSets(dev, &da, &p.s));
        uint32_t i = 0;
        for (auto b : bufs) {
            VkDescriptorBufferInfo info{b.b, 0, b.n};
            VkWriteDescriptorSet wr{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; wr.dstSet = p.s; wr.dstBinding = i++; wr.descriptorCount = 1; wr.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wr.pBufferInfo = &info;
            vkUpdateDescriptorSets(dev, 1, &wr, 0, nullptr);
        }
        pipes.push_back(p); return p;
    }
    void dispatch(Pipe p, const Params& pc, unsigned x, unsigned y) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.p);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.l, 0, 1, &p.s, 0, nullptr);
        vkCmdPushConstants(cmd, p.l, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, x, y, 1);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    template<class F> double bench(F f, unsigned reps) {
        ok(vkResetCommandPool(dev, pool, 0));
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; ok(vkBeginCommandBuffer(cmd, &begin));
        vkCmdResetQueryPool(cmd, ticks, 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ticks, 0);
        for (unsigned i = 0; i < reps; ++i) f();
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ticks, 1);
        ok(vkEndCommandBuffer(cmd));
        VkSubmitInfo sub{VK_STRUCTURE_TYPE_SUBMIT_INFO}; sub.commandBufferCount = 1; sub.pCommandBuffers = &cmd;
        ok(vkQueueSubmit(queue, 1, &sub, VK_NULL_HANDLE)); ok(vkQueueWaitIdle(queue));
        uint64_t t[2]; ok(vkGetQueryPoolResults(dev, ticks, 0, 2, sizeof(t), t, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        return (t[1]-t[0]) * double(props.limits.timestampPeriod) / reps / 1000;
    }
    ~Harness() {
        for (auto p : pipes) { vkDestroyPipeline(dev,p.p,nullptr); vkDestroyPipelineLayout(dev,p.l,nullptr); vkDestroyDescriptorSetLayout(dev,p.d,nullptr); }
        for (auto b : buffers) { vkUnmapMemory(dev,b.m); vkDestroyBuffer(dev,b.b,nullptr); vkFreeMemory(dev,b.m,nullptr); }
        vkDestroyQueryPool(dev,ticks,nullptr); vkDestroyDescriptorPool(dev,descriptors,nullptr); vkDestroyCommandPool(dev,pool,nullptr); vkDestroyDevice(dev,nullptr); vkDestroyInstance(instance,nullptr);
    }
};

int main(int argc, char** argv) {
    if (argc != 3 && (argc != 4 || std::string_view(argv[3]) != "half-split")) return 2;
    Harness h;
    constexpr unsigned capacity = 6u * 1024 * 1024;
    auto input = h.buf(capacity), output = h.buf(capacity);
    auto offsets = h.buf(32), freqs = h.buf(4096);
    auto* x = static_cast<uint16_t*>(input.ptr);
    auto* y = static_cast<uint16_t*>(output.ptr);
    std::mt19937 rng(1337);
    for (unsigned j = 0; j < capacity / 2; ++j) {
        auto f = float(int(rng() % 8193) - 4096) / 1024.0f;
        x[j] = j % 97 == 1 ? 0x8000 : (j % 113 == 7 ? 0x0001 : std::bit_cast<uint32_t>(f) >> 16);
    }
    auto* o = static_cast<int*>(offsets.ptr);
    o[1] = -17;
    o[3] = 2047;
    auto* f = static_cast<float*>(freqs.ptr);
    for (unsigned i = 0; i < 1024; ++i) f[i] = powf(10000.0f, float(i) / 256.0f);
    auto a = h.pipe(argv[1], {input, output, offsets, freqs});
    auto b = h.pipe(argv[2], {input, output, offsets, freqs});
    auto test = [&](unsigned width, unsigned rot, unsigned time, unsigned heads, unsigned batches,
                    bool traditional, bool forward, bool transpose, bool strided,
                    unsigned max_groups, bool measure) {
        Params p{};
        p.shape[0] = heads; p.shape[1] = time; p.shape[2] = width;
        p.dims = rot / 2;
        p.count = heads * time * batches * width / 2;
        p.output_offset = 12; p.lhs_offset = strided ? 3 : 2;
        p.rhs_offset = 1; p.aux_offset = 5; p.matrix_m = batches > 1 ? 2 : 0;
        p.in_strides[2] = strided ? 2 : 1;
        unsigned row = width * p.in_strides[2] + (strided ? 5 : 0);
        p.in_strides[0] = transpose ? row : (time * row);
        p.in_strides[1] = transpose ? heads * row : row;
        p.out_strides[0] = time * (width + 8); p.out_strides[1] = width + 8; p.out_strides[2] = 1;
        p.alpha = 0.75f; p.beta = logf(500000.0f) / p.dims;
        p.flags = (forward ? 1u : 0u) | (traditional ? 2u : 0u) | (transpose ? 4u : 0u) | (width != rot ? 8u : 0u);
        unsigned groups = std::min(max_groups, (p.count + 255) / 256);
        unsigned physical = 64 + heads * time * batches * (width + 8);
        auto run = [&](auto pipe, unsigned n) {
            return h.bench([&] { h.dispatch(pipe, p, groups, 1); }, n);
        };
        std::fill(y, y + physical, 0x7fc1);
        run(a, 1);
        const std::vector<uint16_t> reference(y, y + physical);
        std::fill(y, y + physical, 0x7fc1);
        run(b, 1);
        for (unsigned j = 0; j < physical; ++j) {
            if (reference[j] != y[j]) {
                std::cerr << "parity mismatch " << width << '/' << rot << ' ' << time << ' ' << heads << ' ' << p.flags << " index=" << j << ' ' << std::hex << reference[j] << " != " << y[j] << '\n';
                exit(1);
            }
            const bool touched = j >= 12 && (j - 12) / (width + 8) < heads * time * batches && (j - 12) % (width + 8) < width;
            if (touched == (y[j] == 0x7fc1)) throw std::runtime_error("output coverage");
        }
        if (!measure) return;
        std::cout << "ABBA " << width << ' ' << rot << ' ' << time << ' ' << heads << ' ' << p.flags << ' ' << groups;
        const unsigned reps = time >= 128 ? 8 : 32;
        run(a, reps); run(b, reps);
        for (unsigned i = 0; i < 5; ++i) {
            for (auto pipe : {a, b, b, a}) std::cout << ' ' << run(pipe, reps);
        }
        std::cout << '\n' << std::flush;
    };
    bool half_split = argc == 4;
    unsigned cases = 0;
    for (unsigned w : {4, 12, 64, 128, 256}) {
        for (bool partial : {false, true}) for (bool traditional : {false, true}) {
            if ((partial && w == 4) || (half_split && (traditional || partial))) continue;
            for (bool fw : {false, true}) for (bool t : {false, true}) for (bool s : {false, true}) {
                test(w, partial ? ((w / 2) & ~3u) : w, 17, 5, 2, traditional, fw, t, s, 2, false);
                ++cases;
            }
        }
    }
    std::cout << "bit-exact cases=" << cases << '\n';
    test(128, 128, 1, 32, 1, false, true, false, false, 65535, true);
    test(128, 128, 256, 32, 1, false, true, true, false, 65535, true);
    test(256, 256, 128, 16, 1, false, true, false, false, 65535, true);
    if (!half_split) test(256, 64, 256, 16, 1, false, true, true, false, 65535, true);
}
