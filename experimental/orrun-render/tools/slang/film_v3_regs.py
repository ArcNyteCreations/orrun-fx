"""Film v3 probe: the driver's own statistics for film's kernel (registers, spills, local memory), from
VK_KHR_pipeline_executable_properties, so the speed work measures what limits the GPU instead of guessing.

The SPIR-V is film_main (compute) for a skin + Principled + lamps mesh scene, dumped from lavapipe with
MESA_SPIRV_DUMP_PATH (SlangPy gives no access to its SPIR-V). This script builds a pipeline layout from the
SPIR-V's own decorations, creates the compute pipeline with statistics capture and prints every statistic the
driver reports as REGS <json> lines. Run by slang-render.yml (cmd=this file, target=obelisk gpu=4090); needs the
`vulkan` package (pip), installed below if missing.

Probes are tools/slang/probe/<name>.spv.gz, not kept in the repo: make one with
MESA_SHADER_CACHE_DISABLE=true MESA_SPIRV_DUMP_PATH=<dir> and one film render on lavapipe, gzip the largest .spirv
there, commit it on a scratch branch and dispatch this script on that branch (docs/plans/film-v3.md has the results).
"""

from __future__ import annotations

import gzip
import json
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def ensure_vulkan():
    try:
        import vulkan  # noqa: F401, PLC0415
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "vulkan"])


def words(blob: bytes):
    return struct.unpack(f"<{len(blob) // 4}I", blob)


def reflect(blob: bytes):
    """(set -> {binding: (descriptor kind, count)}, push constant bytes) from SPIR-V decorations."""
    w = words(blob)
    i = 5
    deco, types, consts, vars_ = {}, {}, {}, []
    block = set()
    pc = False
    while i < len(w):
        op, n = w[i] & 0xFFFF, w[i] >> 16
        a = w[i + 1:i + n]
        if op == 71:  # OpDecorate
            if a[1] in (33, 34):  # Binding, DescriptorSet
                deco.setdefault(a[0], {})[a[1]] = a[2]
            elif a[1] == 2:
                block.add(a[0])
        elif op == 43:  # OpConstant
            consts[a[1]] = a[2]
        elif op in (21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 32, 5341):
            types[a[0]] = (op, a)
        elif op == 59:  # OpVariable
            vars_.append((a[0], a[1], a[2]))
        if n == 0:
            break
        i += n
    sets: dict[int, dict[int, tuple[str, int]]] = {}
    for rtype, rid, sc in vars_:
        if sc == 9:
            pc = True
        if rid not in deco or 34 not in deco[rid]:
            continue
        ptr = types[rtype][1]
        t = ptr[2]
        count = 1
        while types[t][0] in (28, 29):
            ta = types[t][1]
            count *= consts.get(ta[2], 1) if types[t][0] == 28 else 256
            t = ta[1]
        op, ta = types[t]
        if op == 5341:
            kind = "as"
        elif op == 26:
            kind = "sampler"
        elif op == 27:
            kind = "combined"
        elif op == 25:  # OpTypeImage: dim ta[2], sampled ta[6]
            buf = ta[2] == 5
            kind = ("uniform_texel" if ta[6] == 1 else "storage_texel") if buf else ("sampled" if ta[6] == 1 else "storage_image")
        elif sc == 12:
            kind = "storage"
        elif sc == 2:
            kind = "uniform" if t in block else "storage"
        else:
            kind = "storage"
        sets.setdefault(deco[rid][34], {})[deco[rid][33]] = (kind, count)
    return sets, (256 if pc else 0)


def main() -> int:
    ensure_vulkan()
    import vulkan as vk  # noqa: PLC0415

    for spv in sorted((HERE / "probe").glob("*.spv.gz")):
        probe(vk, spv)
    return 0


_DEV = {}


def probe(vk, spv: Path) -> None:
    blob = gzip.decompress(spv.read_bytes())
    sets, pc = reflect(blob)
    if not _DEV:
        _DEV.update(make_device(vk))
    dev, name, exec_props = _DEV["dev"], _DEV["name"], _DEV["exec_props"]
    pl = _layout(vk, dev, sets, pc)
    _rest(vk, dev, name, exec_props, blob, pl, spv)
def make_device(vk) -> dict:
    app = vk.VkApplicationInfo(apiVersion=vk.VK_MAKE_VERSION(1, 3, 0))
    inst = vk.vkCreateInstance(vk.VkInstanceCreateInfo(pApplicationInfo=app), None)
    phys = vk.vkEnumeratePhysicalDevices(inst)
    pd = max(phys, key=lambda p: vk.vkGetPhysicalDeviceProperties(p).deviceType == vk.VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
    name = vk.vkGetPhysicalDeviceProperties(pd).deviceName
    have = {e.extensionName for e in vk.vkEnumerateDeviceExtensionProperties(pd, None)}
    want = [e for e in ("VK_KHR_pipeline_executable_properties", "VK_KHR_acceleration_structure", "VK_KHR_ray_query",
                        "VK_KHR_deferred_host_operations", "VK_KHR_ray_tracing_pipeline",
                        "VK_KHR_shader_float_controls2", "VK_EXT_shader_atomic_float", "VK_KHR_shader_clock",
                        "VK_NV_shader_invocation_reorder", "VK_EXT_shader_atomic_float2") if e in have]
    exec_props = "VK_KHR_pipeline_executable_properties" in have
    # every core and extension feature the device has (the kernel's SPIR-V may use any of them)
    f_exec = vk.VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR(
        sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR) if exec_props else None
    f_rq = vk.VkPhysicalDeviceRayQueryFeaturesKHR(sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
                                                  pNext=f_exec if f_exec is not None else vk.ffi.NULL)
    f_as = vk.VkPhysicalDeviceAccelerationStructureFeaturesKHR(
        sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, pNext=f_rq)
    f13 = vk.VkPhysicalDeviceVulkan13Features(sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, pNext=f_as)
    f12 = vk.VkPhysicalDeviceVulkan12Features(sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, pNext=f13)
    f11 = vk.VkPhysicalDeviceVulkan11Features(sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, pNext=f12)
    f2 = vk.VkPhysicalDeviceFeatures2(sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, pNext=f11)
    vk.vkGetPhysicalDeviceFeatures2(pd, f2)
    qi = vk.VkDeviceQueueCreateInfo(queueFamilyIndex=0, queueCount=1, pQueuePriorities=[1.0])
    dev = vk.vkCreateDevice(pd, vk.VkDeviceCreateInfo(pNext=f2, queueCreateInfoCount=1, pQueueCreateInfos=[qi],
                                                       enabledExtensionCount=len(want), ppEnabledExtensionNames=want),
                            None)
    return {"dev": dev, "name": name, "exec_props": exec_props}


def _layout(vk, dev, sets, pc):
    kinds = {"as": vk.VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, "sampler": vk.VK_DESCRIPTOR_TYPE_SAMPLER,
             "combined": vk.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, "sampled": vk.VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
             "storage_image": vk.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
             "uniform_texel": vk.VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
             "storage_texel": vk.VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
             "uniform": vk.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, "storage": vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}
    layouts = []
    for s in range(max(sets) + 1 if sets else 0):
        bs = [vk.VkDescriptorSetLayoutBinding(binding=b, descriptorType=kinds[k], descriptorCount=c,
                                              stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT)
              for b, (k, c) in sorted(sets.get(s, {}).items())]
        layouts.append(vk.vkCreateDescriptorSetLayout(dev, vk.VkDescriptorSetLayoutCreateInfo(
            bindingCount=len(bs), pBindings=bs or vk.ffi.NULL), None))
    pcr = [vk.VkPushConstantRange(stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT, offset=0, size=pc)] if pc else []
    pl = vk.vkCreatePipelineLayout(dev, vk.VkPipelineLayoutCreateInfo(
        setLayoutCount=len(layouts), pSetLayouts=layouts or vk.ffi.NULL, pushConstantRangeCount=len(pcr),
        pPushConstantRanges=pcr or vk.ffi.NULL), None)
    return pl


def _rest(vk, dev, name, exec_props, blob, pl, spv):
    mod = vk.vkCreateShaderModule(dev, vk.VkShaderModuleCreateInfo(codeSize=len(blob), pCode=blob), None)
    flags = vk.VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR | vk.VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR \
        if exec_props else 0
    stage = vk.VkPipelineShaderStageCreateInfo(stage=vk.VK_SHADER_STAGE_COMPUTE_BIT, module=mod, pName="main")
    pipe = vk.vkCreateComputePipelines(dev, vk.VK_NULL_HANDLE, 1, [vk.VkComputePipelineCreateInfo(
        flags=flags, stage=stage, layout=pl)], None)[0]
    print("REGS " + json.dumps({"spv": spv.name, "device": name, "pipeline": "created", "exec_props": exec_props}),
          flush=True)
    if not exec_props:
        return
    get_ex = vk.vkGetDeviceProcAddr(dev, "vkGetPipelineExecutablePropertiesKHR")
    get_st = vk.vkGetDeviceProcAddr(dev, "vkGetPipelineExecutableStatisticsKHR")
    exes = get_ex(dev, vk.VkPipelineInfoKHR(pipeline=pipe))
    for k, ex in enumerate(exes):
        stats = get_st(dev, vk.VkPipelineExecutableInfoKHR(pipeline=pipe, executableIndex=k))
        out = {}
        for st in stats:
            v = st.value
            out[vk.ffi.string(st.name).decode() if not isinstance(st.name, str) else st.name] = [
                int(st.format), int(v.u64) & 0xFFFFFFFF, int(v.u64) >> 32]
        print("REGS " + json.dumps({"spv": spv.name, "executable": str(ex.name), "stats": out}), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
