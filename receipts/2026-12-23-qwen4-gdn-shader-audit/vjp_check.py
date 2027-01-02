"""Run gated_delta_vjp.comp (save + backward) on one Vulkan device against a float64 numpy reference.

usage: vjp_check.py <dir> <variant> [...]   with <dir>/<variant>.SAVE.spv and <dir>/<variant>.BACK.spv
"""
import sys

import numpy as np
import vulkan as vk

D = 128


def bf16(x):
    """float32 -> bf16 bits, round to nearest even (finite inputs)."""
    b = np.asarray(x, np.float32).reshape(-1).view(np.uint32)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def widen(h, shape):
    return (h.astype(np.uint32) << 16).view(np.float32).reshape(shape)


def forward(q, k, v, g, beta, h0):
    S, trace, out = h0, [], []
    for t in range(q.shape[1]):
        dec = S * g[:, t, :, None, None]
        u = v[:, t] - np.einsum("bhij,bhj->bhi", dec, k[:, t])
        d = u * beta[:, t, :, None]
        new = dec + d[..., None] * k[:, t, :, None, :]
        trace.append((S, dec, u, d, new))
        out.append(np.einsum("bhij,bhj->bhi", new, q[:, t]))
        S = new
    return np.stack(out, 1), S, trace


def reference(q, k, v, g, beta, h0, co, ch):
    _, _, trace = forward(q, k, v, g, beta, h0)
    dq, dk, dv, dg, db = (np.zeros_like(a) for a in (q, k, v, g, beta))
    A = ch.copy()
    for t in reversed(range(q.shape[1])):
        S, dec, u, d, new = trace[t]
        dq[:, t] = np.einsum("bhij,bhi->bhj", new, co[:, t])
        A = A + co[:, t, :, :, None] * q[:, t, :, None, :]
        w = np.einsum("bhij,bhj->bhi", A, k[:, t])
        bw = beta[:, t, :, None] * w
        dv[:, t] = bw
        db[:, t] = (w * u).sum(-1)
        dk[:, t] = np.einsum("bhij,bhi->bhj", A, d) - np.einsum("bhij,bhi->bhj", dec, bw)
        A = A - bw[..., None] * k[:, t, :, None, :]
        dg[:, t] = (A * S).sum((-1, -2))
        A = A * g[:, t, :, None, None]
    return dict(q=dq, k=dk, v=dv, g=dg, beta=db, h0=A)


def check_reference(args, ref):
    """Central differences along one random direction per argument."""
    names, rng = ["q", "k", "v", "g", "beta", "h0"], np.random.default_rng(9)
    co, ch = args[6], args[7]
    loss = lambda a: (lambda r: (r[0] * co).sum() + (r[1] * ch).sum())(forward(*a))
    for i, n in enumerate(names):
        step = rng.standard_normal(args[i].shape)
        lo, hi = list(args[:6]), list(args[:6])
        lo[i], hi[i] = args[i] - 1e-5 * step, args[i] + 1e-5 * step
        fd, an = (loss(hi) - loss(lo)) / 2e-5, (ref[n] * step).sum()
        assert abs(fd - an) <= 1e-5 * max(abs(an), 1.0), (n, fd, an)


class Gpu:
    def __init__(self):
        app = vk.VkApplicationInfo(apiVersion=vk.VK_MAKE_VERSION(1, 3, 0))
        self.inst = vk.vkCreateInstance(vk.VkInstanceCreateInfo(pApplicationInfo=app), None)
        self.pd = vk.vkEnumeratePhysicalDevices(self.inst)[0]
        print("device:", vk.vkGetPhysicalDeviceProperties(self.pd).deviceName)
        f11 = vk.VkPhysicalDeviceVulkan11Features(storageBuffer16BitAccess=1)
        info = vk.VkDeviceCreateInfo(
            pNext=f11,
            pQueueCreateInfos=[vk.VkDeviceQueueCreateInfo(queueFamilyIndex=0, pQueuePriorities=[1.0])],
            pEnabledFeatures=vk.VkPhysicalDeviceFeatures(shaderInt16=1))
        self.dev = vk.vkCreateDevice(self.pd, info, None)
        self.queue = vk.vkGetDeviceQueue(self.dev, 0, 0)
        self.cmds = vk.vkCreateCommandPool(self.dev, vk.VkCommandPoolCreateInfo(queueFamilyIndex=0), None)
        binds = [vk.VkDescriptorSetLayoutBinding(
            binding=i, descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount=1,
            stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT) for i in range(16)]
        self.dsl = vk.vkCreateDescriptorSetLayout(
            self.dev, vk.VkDescriptorSetLayoutCreateInfo(pBindings=binds), None)
        self.layout = vk.vkCreatePipelineLayout(self.dev, vk.VkPipelineLayoutCreateInfo(
            pSetLayouts=[self.dsl], pPushConstantRanges=[vk.VkPushConstantRange(
                stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT, offset=0, size=120)]), None)

    def buffer(self, data):
        raw = np.ascontiguousarray(data).tobytes()
        buf = vk.vkCreateBuffer(self.dev, vk.VkBufferCreateInfo(
            size=len(raw), usage=vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT), None)
        req = vk.vkGetBufferMemoryRequirements(self.dev, buf)
        props = vk.vkGetPhysicalDeviceMemoryProperties(self.pd)
        want = vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
        idx = next(i for i in range(props.memoryTypeCount) if req.memoryTypeBits >> i & 1
                   and props.memoryTypes[i].propertyFlags & want == want)
        mem = vk.vkAllocateMemory(self.dev, vk.VkMemoryAllocateInfo(
            allocationSize=req.size, memoryTypeIndex=idx), None)
        vk.vkBindBufferMemory(self.dev, buf, mem, 0)
        view = vk.vkMapMemory(self.dev, mem, 0, len(raw), 0)
        view[:] = raw
        return buf, view, len(raw)

    def run(self, spv, bufs, words, groups):
        code = open(spv, "rb").read()
        mod = vk.vkCreateShaderModule(
            self.dev, vk.VkShaderModuleCreateInfo(codeSize=len(code), pCode=code), None)
        stage = vk.VkPipelineShaderStageCreateInfo(
            stage=vk.VK_SHADER_STAGE_COMPUTE_BIT, module=mod, pName="main")
        pipe = vk.vkCreateComputePipelines(self.dev, None, 1, [vk.VkComputePipelineCreateInfo(
            stage=stage, layout=self.layout)], None)[0]
        pool = vk.vkCreateDescriptorPool(self.dev, vk.VkDescriptorPoolCreateInfo(
            maxSets=1, pPoolSizes=[vk.VkDescriptorPoolSize(
                type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount=16)]), None)
        ds = vk.vkAllocateDescriptorSets(self.dev, vk.VkDescriptorSetAllocateInfo(
            descriptorPool=pool, pSetLayouts=[self.dsl]))[0]
        vk.vkUpdateDescriptorSets(self.dev, 16, [vk.VkWriteDescriptorSet(
            dstSet=ds, dstBinding=i, descriptorCount=1,
            descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            pBufferInfo=[vk.VkDescriptorBufferInfo(buffer=bufs[i][0], offset=0, range=bufs[i][2])])
            for i in range(16)], 0, None)
        cb = vk.vkAllocateCommandBuffers(self.dev, vk.VkCommandBufferAllocateInfo(
            commandPool=self.cmds, level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY, commandBufferCount=1))[0]
        vk.vkBeginCommandBuffer(cb, vk.VkCommandBufferBeginInfo())
        vk.vkCmdBindPipeline(cb, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipe)
        vk.vkCmdBindDescriptorSets(cb, vk.VK_PIPELINE_BIND_POINT_COMPUTE, self.layout, 0, 1, [ds], 0, None)
        push = vk.ffi.new("uint32_t[30]", words)
        vk.vkCmdPushConstants(cb, self.layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 120, push)
        vk.vkCmdDispatch(cb, *groups)
        vk.vkEndCommandBuffer(cb)
        vk.vkQueueSubmit(self.queue, 1, [vk.VkSubmitInfo(pCommandBuffers=[cb])], None)
        vk.vkQueueWaitIdle(self.queue)


def case(gpu, root, variants, B, H, T):
    rng = np.random.default_rng(1000 * B + T)
    unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
    raw = dict(
        q=unit(rng.standard_normal((B, T, H, D))), k=unit(rng.standard_normal((B, T, H, D))),
        v=rng.uniform(-1, 1, (B, T, H, D)), g=rng.uniform(0.3, 0.999, (B, T, H)),
        beta=rng.uniform(0, 1, (B, T, H)), co=rng.uniform(-1, 1, (B, T, H, D)))
    bits = {n: bf16(a) for n, a in raw.items()}
    f = {n: widen(bits[n], raw[n].shape).astype(np.float64) for n in raw}
    h0 = rng.uniform(-1, 1, (B, H, D, D)).astype(np.float32)
    ch = rng.uniform(-1, 1, (B, H, D, D)).astype(np.float32)
    args = (f["q"], f["k"], f["v"], f["g"], f["beta"], h0.astype(np.float64), f["co"], ch.astype(np.float64))
    ref = reference(*args)
    check_reference(args, ref)
    n_ckpt = (T + 15) // 16
    words = [0] * 30
    words[11], words[12], words[13], words[17], words[27] = D, D, H, T, 1
    for name in variants:
        buf = gpu.buffer
        q, k, v, g, b = (buf(bits[n]) for n in ("q", "k", "v", "g", "beta"))
        pad = buf(np.zeros(4, np.uint32))
        cache = buf(np.zeros(B * H * n_ckpt * D * D, np.float32))
        save = list(words)
        save[22] = n_ckpt
        gpu.run(f"{root}/{name}.SAVE.spv", [q, k, v, g, b, buf(h0), cache, g] + [pad] * 8, save, (H, D // 32, B))
        shapes = dict(q=(B, T, H, D), k=(B, T, H, D), v=(B, T, H, D), g=(B, T, H), beta=(B, T, H), h0=(B, H, D, D))
        out = {n: buf(np.zeros(s, np.uint16 if n == "v" else np.float32)) for n, s in shapes.items()}
        back = list(words)
        back[28] = n_ckpt
        gpu.run(f"{root}/{name}.BACK.spv",
                [q, k, v, g, b, buf(bits["co"]), buf(ch), cache, out["q"], out["k"], out["v"], out["g"],
                 out["beta"], out["h0"], g, pad], back, (1, D // 4, B * H))
        line = []
        for n, s in shapes.items():
            got = np.frombuffer(bytes(out[n][1]), np.uint16 if n == "v" else np.float32)
            got = widen(got, s) if n == "v" else got.reshape(s)
            err = [np.linalg.norm(got[i] - ref[n][i]) / np.linalg.norm(ref[n][i]) for i in range(B)]
            line.append(f"d{n}=" + "/".join(f"{e:.1e}" for e in err))
        print(f"B={B} H={H} T={T} {name:10s} rel L2 per batch row: " + " ".join(line), flush=True)


if __name__ == "__main__":
    gpu = Gpu()
    for shape in ((1, 2, 1), (1, 2, 17), (2, 2, 1), (2, 2, 17), (2, 2, 33)):
        case(gpu, sys.argv[1], sys.argv[2:], *shape)
