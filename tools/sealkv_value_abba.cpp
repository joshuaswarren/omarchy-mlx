// SPDX-License-Identifier: MIT
// SealKV and affine Q4/Q8 P1 scratch parity and Vulkan GPU timestamp ABBA.
// Derived from receipts/2026-12-26-sealkv-parallel-pack/bench.cpp.
// Usage: probe A.spv B.spv Kbits Vbits HD R sealed tail Q mask group block reps [scratch.bin]
// mask: 0=none, 1=broadcast, 2=per-head, 3=broadcast all-masked; reps=0 checks parity only.
// For affine Split-K use sealed=k_len, tail=0 and block=affine.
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
    uint32_t timestamp_bits;
    struct Buffer { VkBuffer b; VkDeviceMemory m; void* ptr; size_t n; };
    struct Pipe { VkPipeline p; VkPipelineLayout l; VkDescriptorSet s; VkDescriptorSetLayout d; };
    std::vector<Buffer> buffers;
    std::vector<Pipe> pipes;
    Harness() {
        VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO}; ai.apiVersion = VK_API_VERSION_1_3;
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
        VkPhysicalDeviceSubgroupProperties sg{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &sg};
        vkGetPhysicalDeviceProperties2(phys, &p2);
        props = p2.properties;
        if (sg.subgroupSize != 32 || !(sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
            !(sg.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT)) {
            throw std::runtime_error("KV decode requires subgroup32 with arithmetic");
        }
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) throw std::runtime_error("software Vulkan");
        vkGetPhysicalDeviceMemoryProperties(phys, &mem);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, nullptr);
        std::vector<VkQueueFamilyProperties> qp(n); vkGetPhysicalDeviceQueueFamilyProperties(phys, &n, qp.data());
        uint32_t family = 0; while (family < n && (!(qp[family].queueFlags & VK_QUEUE_COMPUTE_BIT) || !qp[family].timestampValidBits)) ++family;
        if (family == n) throw std::runtime_error("no timestamped compute queue");
        timestamp_bits = qp[family].timestampValidBits;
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
        VkDescriptorPoolSize ds{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 32};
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
        const auto end = in.tellg();
        if (end <= 0 || end % 4 != 0) throw std::runtime_error("invalid SPIR-V size");
        const size_t nbytes = size_t(end);
        in.seekg(0);
        std::vector<uint32_t> words(nbytes/4);
        if (!in.read(reinterpret_cast<char*>(words.data()), nbytes)) throw std::runtime_error("cannot read SPIR-V");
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
    void dispatch(Pipe p, const Params& pc, unsigned x, unsigned y, unsigned z) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.p);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.l, 0, 1, &p.s, 0, nullptr);
        vkCmdPushConstants(cmd, p.l, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, x, y, z);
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
        const uint64_t mask = timestamp_bits == 64 ? ~uint64_t(0) : (uint64_t(1) << timestamp_bits) - 1;
        return ((t[1]-t[0]) & mask) * double(props.limits.timestampPeriod) / reps / 1000;
    }
    ~Harness() {
        for (auto p : pipes) { vkDestroyPipeline(dev,p.p,nullptr); vkDestroyPipelineLayout(dev,p.l,nullptr); vkDestroyDescriptorSetLayout(dev,p.d,nullptr); }
        for (auto b : buffers) { vkUnmapMemory(dev,b.m); vkDestroyBuffer(dev,b.b,nullptr); vkFreeMemory(dev,b.m,nullptr); }
        vkDestroyQueryPool(dev,ticks,nullptr); vkDestroyDescriptorPool(dev,descriptors,nullptr); vkDestroyCommandPool(dev,pool,nullptr); vkDestroyDevice(dev,nullptr); vkDestroyInstance(instance,nullptr);
    }
};
int main(int argc, char** argv) try {
    if (argc != 14 && argc != 15) return 2;
    auto arg=[&](int i){return unsigned(std::stoi(argv[i]));};
    unsigned K=arg(3), V=arg(4), D=arg(5), R=arg(6), S=arg(7), T=arg(8), Q=arg(9), M=arg(10);
    unsigned H=8, heads=H*R, n=S+T, blocks=(n+127)/128, kcols=D*K/32, vcols=D*V/32;
    bool affine=std::strcmp(argv[12],"affine")==0;
    unsigned G=arg(11), B=affine ? 1 : arg(12), reps=arg(13);
    if (affine && (T || K!=V || (R==3 && D!=128))) return 2;
    if ((G!=32 && G!=64) || !B || !std::has_single_bit(B) || B>128 || !n || !Q || Q>8 || M>3 ||
        (D!=128 && D!=256) || (R!=1 && R!=2 && !(affine && R==3) && R!=4 && R!=8) ||
        !((K==4 && (V==4 || V==2)) || (K==8 && V==8))) return 2;
    unsigned scols=D/G, sz=affine ? 1 : (S+B-1)/B+3, cap=S+5;
    Params p{};
    p.count=(sz<<16)|T; p.operation=G; p.reduce_size=scols+1; p.rhs_size=cap*p.reduce_size;
    p.output_size=13; p.lhs_size=17; p.lhs_offset=3; p.rhs_offset=5; p.aux_size=D+4;
    p.aux_offset=9; p.matrix_m=heads; p.matrix_n=H; p.matrix_k=S; p.flags=(std::countr_zero(B)<<8)|(M!=0);
    p.alpha=1.0f/std::sqrt(float(D)); p.dims=n*2+1;
    p.shape[0]=Q*p.aux_size+4; p.shape[2]=kcols+2; p.shape[1]=cap*p.shape[2]; p.shape[3]=5;
    p.in_strides[0]=M==2 ? Q*p.dims+3 : 0; p.in_strides[2]=scols+3;
    p.in_strides[1]=cap*p.in_strides[2]; p.in_strides[3]=2;
    p.out_strides[1]=7; p.out_strides[2]=vcols+3; p.out_strides[0]=cap*p.out_strides[2]; p.out_strides[3]=11;
    Harness h;
    std::cout << h.props.deviceName << " api=" << h.props.apiVersion << " driver=" << h.props.driverVersion
              << " subgroup=32 timestamp_bits=" << h.timestamp_bits << '\n';
    std::cout << "CASE " << K << ' ' << V << ' ' << D << ' ' << R << ' ' << S << ' ' << T
              << ' ' << Q << ' ' << M << ' ' << G << ' ' << argv[12] << ' ' << reps << '\n';
    auto q=h.buf(2ull*(p.lhs_offset+heads*p.shape[0]));
    auto kq=h.buf(4ull*(p.rhs_offset+H*p.shape[1])); auto ks=h.buf(2ull*(p.aux_offset+H*p.in_strides[1]));
    auto kb=h.buf(2ull*(p.out_strides[1]+H*p.in_strides[1]));
    auto vq=h.buf(4ull*(p.lhs_size+H*p.out_strides[0])); auto vs=h.buf(2ull*(p.output_size+H*p.rhs_size));
    auto vb=h.buf(2ull*(p.out_strides[3]+H*p.rhs_size));
    auto km=h.buf(2ull*H*sz*D), vm=h.buf(km.n), kt=h.buf(2ull*H*std::max(1u,T)*D), vt=h.buf(kt.n);
    unsigned mask_rows=M==2 ? heads : 1;
    auto mask=h.buf(2ull*(p.shape[3]+mask_rows*std::max(1u,p.in_strides[0])+Q*p.dims));
    auto aout=h.buf(4ull*Q*heads*blocks*(D+4)), bout=h.buf(aout.n);
    std::mt19937 rng(18128);
    for (auto b:{kq,vq}) for(size_t i=0;i<b.n/4;++i) static_cast<uint32_t*>(b.ptr)[i]=rng();
    for (auto b:{q,ks,kb,vs,vb,km,vm,kt,vt,mask}) for(size_t i=0;i<b.n/2;++i) {
        float x=float(int(rng()%257)-128)/512.0f;
        if(b.b==ks.b||b.b==vs.b) x=std::abs(x)/32.0f;
        if(b.b==mask.b && (M==3 || i%19==0)) x=-INFINITY;
        static_cast<uint16_t*>(b.ptr)[i]=std::bit_cast<uint32_t>(x)>>16;
    }
    auto pipe=[&](const char* path,Harness::Buffer out){
        if(affine) return h.pipe(path,{q,kq,ks,kb,vq,vs,vb,out,mask});
        return h.pipe(path,{q,kq,ks,kb,vq,vs,vb,out,km,vm,kt,vt,mask});
    };
    auto a=pipe(argv[1],aout), b=pipe(argv[2],bout);
    auto run=[&](auto pipeline,unsigned reps){return h.bench([&]{h.dispatch(pipeline,p,blocks,R==1?heads:H,Q);},reps);};
    std::memset(aout.ptr,0xcd,aout.n); std::memset(bout.ptr,0xef,bout.n);
    run(a,1); run(b,1);
    if(std::memcmp(aout.ptr,bout.ptr,aout.n)) {std::cerr<<"MISMATCH\n"; return 1;}
    std::cout << "PARITY "<< aout.n << " bytes\n";
    if (argc == 15) {
        std::ofstream dump(argv[14], std::ios::binary);
        dump.write(static_cast<const char*>(aout.ptr), aout.n);
        dump.write(static_cast<const char*>(bout.ptr), bout.n);
        if (!dump) return 2;
    }
    if (!reps) return 0;
    run(a,reps); run(b,reps); run(b,reps); run(a,reps);
    for(int i=0;i<9;++i){
        double a1=run(a,reps), b1=run(b,reps), b2=run(b,reps), a2=run(a,reps);
        std::cout << "ABBA " << i << ' ' << a1 << ' ' << b1 << ' ' << b2 << ' ' << a2 << std::endl;
    }
} catch (const std::exception& e) {std::cerr << e.what() << '\n'; return 1;}
