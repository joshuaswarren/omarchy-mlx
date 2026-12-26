// SPDX-License-Identifier: MIT
// Compare two softmax_suffix.comp SPIR-V binaries for the same storage type.
// c++ -O2 -std=c++20 tools/softmax_suffix_abba.cpp -lvulkan -o softmax-abba
// ./softmax-abba f32|f16|bf16 BASE.spv HEAD.spv
// ABBA rows report timestamp microseconds per dispatch, in run order.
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
};
static_assert(sizeof(Params) == 60);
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
    explicit Harness(bool fp16, bool bf16) {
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
        VkPhysicalDeviceFeatures f{};
        f.shaderInt16 = bf16;
        VkPhysicalDeviceShaderFloat16Int8Features narrow{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
        narrow.shaderFloat16 = fp16;
        VkPhysicalDevice16BitStorageFeatures storage{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
        storage.storageBuffer16BitAccess = fp16 || bf16;
        storage.pNext = &narrow;
        VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dc.queueCreateInfoCount = 1; dc.pQueueCreateInfos = &q;
        dc.pEnabledFeatures = &f;
        dc.pNext = &storage;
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
    if (argc != 4) return 2;
    const std::string_view format = argv[1];
    const bool fp16 = format == "f16", bf16 = format == "bf16";
    if (format != "f32" && !fp16 && !bf16) return 2;
    const bool narrow = fp16 || bf16;
    auto encode = [&](float value) -> uint32_t {
        if (fp16) return std::bit_cast<uint16_t>(static_cast<_Float16>(value));
        if (bf16) return std::bit_cast<uint32_t>(value) >> 16u;
        return std::bit_cast<uint32_t>(value);
    };
    auto decode = [&](uint32_t value) -> float {
        if (fp16) return static_cast<float>(std::bit_cast<_Float16>(uint16_t(value)));
        return std::bit_cast<float>(bf16 ? value << 16u : value);
    };
    Harness h(fp16, bf16);
    constexpr unsigned elements = 4194304;
    auto input = h.buf(elements * (narrow ? 2 : 4));
    auto output = h.buf(input.n), sink = h.buf(64);
    auto write = [&](Harness::Buffer buf, size_t i, uint32_t value) {
        if (narrow) static_cast<uint16_t*>(buf.ptr)[i] = value;
        else static_cast<uint32_t*>(buf.ptr)[i] = value;
    };
    auto read = [&](size_t i) -> uint32_t {
        return narrow ? static_cast<uint16_t*>(output.ptr)[i] : static_cast<uint32_t*>(output.ptr)[i];
    };
    auto a = h.pipe(argv[2], {input, sink, output});
    auto b = h.pipe(argv[3], {input, sink, output});
    unsigned cases = 0;
    auto test = [&](unsigned width, unsigned rows, bool causal, bool has_sink,
                    bool exceptional, unsigned groups, bool measure) {
        Params p{};
        p.reduce_size = width; p.output_size = rows;
        p.lhs_offset = 5; p.rhs_offset = 3; p.output_offset = 7;
        p.operation = has_sink ? 1 : 0; p.flags = causal ? 1 : 0;
        p.matrix_m = 7; p.matrix_n = 3;
        p.aux_size = 41;
        p.aux_offset = uint32_t(measure ? int(width) - 34 : -5);
        unsigned extent = p.output_offset + width * rows + 11;
        if (extent > elements) throw std::runtime_error("fixture too large");
        std::mt19937 rng(27);
        for (unsigned j = 0; j < extent; ++j) {
            float x = float(int(rng() % 257) - 128) / 16.0f;
            if (exceptional && j % 13 == 0) x = j % 2 ? INFINITY : NAN;
            write(input, j, encode(x));
        }
        for (unsigned j = 0; j < 3; ++j) write(sink, p.rhs_offset + j, encode(float(j) - 1.25f));
        auto run = [&](auto pipe, unsigned count) {
            return h.bench([&] { h.dispatch(pipe, p, groups, 1); }, count);
        };
        const auto sentinel = encode(-123.0f);
        for (unsigned j = 0; j < extent; ++j) write(output, j, sentinel);
        run(a, 1);
        std::vector<uint32_t> reference(extent);
        for (unsigned j = 0; j < extent; ++j) {
            reference[j] = read(j);
            write(output, j, sentinel);
        }
        run(b, 1);
        for (unsigned j = 0; j < extent; ++j) {
            auto x = reference[j];
            auto y = read(j);
            if (x != y && !(std::isnan(decode(x)) && std::isnan(decode(y)))) {
                std::cerr << "parity mismatch " << width << ' ' << causal << ' ' << has_sink << ' ' << exceptional << " index=" << j << '\n';
                std::exit(1);
            }
            if (j < p.output_offset || j >= p.output_offset + width * rows) {
                if (y != sentinel) throw std::runtime_error("write outside output");
            } else {
                const unsigned position = j - p.output_offset;
                const int valid = std::bit_cast<int>(p.aux_offset) + int((position / width) % p.aux_size) + 1;
                if (y == sentinel || (causal && int(position % width) >= valid && y != 0)) {
                    throw std::runtime_error("wrong output coverage or masked lane");
                }
            }
        }
        ++cases;
        if (!measure) return;
        const unsigned reps = 4;
        run(a, reps); run(b, reps);
        std::cout << "ABBA " << format << ' ' << width << ' ' << rows << ' ' << causal << ' ' << has_sink;
        for (unsigned i = 0; i < 5; ++i) {
            for (auto pipe : {a, b, b, a}) std::cout << ' ' << run(pipe, reps);
        }
        std::cout << '\n' << std::flush;
        if (const char* path = std::getenv("SOFTMAX_DUMP"); path && width == 1024) {
            std::ofstream(path, std::ios::binary).write(static_cast<char*>(output.ptr), extent * (narrow ? 2 : 4));
        }
    };
    for (unsigned width : {1, 31, 255, 256, 257, 511, 512, 513, 767, 768, 769, 1023, 1024, 1025, 2048, 4095}) {
        for (bool causal : {false, true}) for (bool sinked : {false, true}) for (bool exceptional : {false, true}) {
            test(width, 45, causal, sinked, exceptional, 17, false);
        }
    }
    for (unsigned width : {128, 513, 1024, 2048, 4096}) {
        test(width, 512, true, false, false, 512, true);
    }
    std::cout << "parity cases=" << cases << '\n';
}
