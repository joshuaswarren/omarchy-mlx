// SPDX-License-Identifier: MIT
// Direct Vulkan SealKV dispatch; see abba.json for build and invocation.
#include <vulkan/vulkan.h>
#include <algorithm>
#include <cassert>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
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
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) throw std::runtime_error("software Vulkan");
        vkGetPhysicalDeviceMemoryProperties(phys, &mem);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, nullptr);
        std::vector<VkQueueFamilyProperties> qp(n); vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, qp.data());
        uint32_t family = 0; while (family < n && (!(qp[family].queueFlags & VK_QUEUE_COMPUTE_BIT) || !qp[family].timestampValidBits)) ++family;
        if (family == n) throw std::runtime_error("no timestamped compute queue");
        float prio = 1;
        VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; q.queueFamilyIndex = family; q.queueCount = 1; q.pQueuePriorities = &prio;
        VkPhysicalDeviceFeatures f{}; f.shaderInt16 = VK_TRUE;
        VkPhysicalDevice16BitStorageFeatures f16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES}; f16.storageBuffer16BitAccess = VK_TRUE;
        VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dc.queueCreateInfoCount = 1; dc.pQueueCreateInfos = &q; dc.pEnabledFeatures = &f; dc.pNext = &f16;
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
        const auto flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        uint32_t i = 0; for (; i < mem.memoryTypeCount; ++i) if ((req.memoryTypeBits & (1u<<i)) && (mem.memoryTypes[i].propertyFlags & flags) == flags) break;
        if (i == mem.memoryTypeCount) throw std::runtime_error("no coherent host memory type");
        VkMemoryAllocateInfo ma{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ma.memoryTypeIndex = i; ma.allocationSize = req.size;
        ok(vkAllocateMemory(dev, &ma, nullptr, &b.m)); ok(vkBindBufferMemory(dev, b.b, b.m, 0)); ok(vkMapMemory(dev, b.m, 0, bytes, 0, &b.ptr));
        buffers.push_back(b); return b;
    }
    Pipe pipe(const char* path, std::initializer_list<Buffer> bufs) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) throw std::runtime_error(path);
        size_t nbytes = in.tellg(); in.seekg(0); std::vector<uint32_t> words(nbytes/4); in.read(reinterpret_cast<char*>(words.data()), nbytes);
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
    if (argc != 9 && argc != 10) { std::cerr << "usage: bench dim keys group bits a.spv rounds reps pattern [b.spv]\n"; return 2; }
    const unsigned d = std::stoi(argv[1]), keys = std::stoi(argv[2]), gs = std::stoi(argv[3]), bits = std::stoi(argv[4]);
    const unsigned rounds = std::stoi(argv[6]), reps = std::stoi(argv[7]), pattern = std::stoi(argv[8]);
    const unsigned batches = pattern == 3 ? 2 : 1, heads = 8, blocks = keys / 16;
    const unsigned headstride = d * (keys + (pattern == 3 ? 3 : 0)), batchstride = heads * headstride, offset = pattern == 3 ? 7 : 0;
    assert(keys % 16 == 0);
    Harness h;
    auto in = h.buf(2ull * (offset + batches*batchstride));
    auto packed = h.buf(size_t(batches) * heads*keys*d*bits/8), scales = h.buf(2ull * batches*heads*keys*d/gs);
    auto biases = h.buf(scales.n), means = h.buf(2ull*batches*heads*blocks*d);
    std::mt19937 rng(1337);
    auto* v = static_cast<uint16_t*>(in.ptr);
    for (unsigned i = 0; i < in.n/2; ++i) {
        float ramp = float(int(i%d)-int(d/2))/float(d/2);
        float x = float(int(rng()%8193)-4096)/4096 + ramp;
        if (pattern == 1) x = -2.25f;
        if (pattern == 2) x = i % 2 ? -0.0f : 0.0f;
        if (pattern == 4) x = i % 2 ? -1.0e-32f : 1.0e-32f;
        if (pattern == 5) x = i % 2 ? -1.0e30f : 1.0e30f;
        if (pattern == 6 && i%997==1) x = i % 3 ? INFINITY : NAN;
        v[i] = std::bit_cast<uint32_t>(x)>>16;
    }
    auto a = h.pipe(argv[5], {in,packed,scales,biases,means});
    auto b = argc == 10 ? h.pipe(argv[9], {in,packed,scales,biases,means}) : a;
    Params params{};
    params.count = batches*heads*blocks;
    params.operation = bits; params.reduce_size = gs; params.lhs_offset = offset;
    params.matrix_m = batches; params.matrix_n = heads; params.matrix_k = 16; params.dims = d;
    params.shape[0] = headstride; params.shape[1] = blocks; params.shape[2] = d; params.shape[3] = batchstride;
    auto seal = [&](auto p) { h.dispatch(p,params,blocks,batches*heads); };
    h.bench([&] {seal(a);}, 8);
    if (argc == 10) {
        std::vector<std::vector<uint8_t>> ref;
        for (auto x : {packed,scales,biases,means}) {
            auto* ptr = static_cast<uint8_t*>(x.ptr);
            ref.emplace_back(ptr, ptr+x.n);
            std::memset(x.ptr,0xa7,x.n);
        }
        h.bench([&] {seal(b);}, 8);
        unsigned i = 0;
        for (auto x : {packed,scales,biases,means}) {
            if (std::memcmp(ref[i].data(),x.ptr,x.n)) {
                auto* ptr = static_cast<uint8_t*>(x.ptr);
                size_t diffs = 0;
                for (size_t j=0; j<x.n; ++j) diffs += ptr[j]!=ref[i][j];
                std::cerr << "output " << i << " mismatched bytes " << diffs << " / " << x.n << '\n';
                return 1;
            }
            ++i;
        }
    }
    std::cout << h.props.deviceName << ", hd=" << d << ", keys=" << keys << ", group=" << gs << ", bits=" << bits << ", pattern=" << pattern;
    if (argc == 10) std::cout << ", " << packed.n+scales.n+biases.n+means.n << " identical bytes (q/s/b/mean)";
    std::cout << '\n';
    for (unsigned i = 0; i < rounds; ++i) {
        if (argc == 9) std::cout << h.bench([&] {seal(a);},reps) << '\n';
        else {
            for (auto p : {a,b,b,a}) std::cout << h.bench([&] {seal(p);},reps) << ' ';
            std::cout << '\n';
        }
    }
}
