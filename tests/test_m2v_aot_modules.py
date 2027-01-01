"""The metal2vk modules the wheel ships, read on the CPU.

overlay/mlx/backend/omarchy/m2v_aot holds one SPIR-V module and one reflection
record per verified custom kernel, plus manifest.json. The route trusts the
record and hands the module to the driver. A module can pass every check the
route makes and still hold an instruction with the wrong meaning, because the
mistakes that matter here are valid SPIR-V: a barrier that names no memory, a
subgroup operation over the wrong scope, a bfloat16 buffer bound at the wrong
stride. Only the instruction shows them.

Everything here reads files. No compiler, no SPIR-V tools, no GPU.
"""

import json
import re
import struct
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "overlay" / "mlx" / "backend" / "omarchy"
AOT = BACKEND / "m2v_aot"

MAGIC = 0x07230203
OP_EXTENSION, OP_ENTRY_POINT, OP_EXECUTION_MODE, OP_CAPABILITY = 10, 15, 16, 17
OP_TYPE_INT, OP_TYPE_FLOAT, OP_TYPE_VECTOR, OP_TYPE_ARRAY = 21, 22, 23, 28
OP_TYPE_RUNTIME_ARRAY, OP_TYPE_STRUCT, OP_TYPE_POINTER = 29, 30, 32
OP_CONSTANT, OP_SPEC_CONSTANT, OP_VARIABLE = 43, 50, 59
OP_DECORATE, OP_MEMBER_DECORATE = 71, 72
OP_CONTROL_BARRIER = 224
# OpGroupNonUniformElect .. OpGroupNonUniformQuadSwap
GROUP_OPS = {
    333: "Elect", 334: "All", 335: "Any", 336: "AllEqual", 337: "Broadcast",
    338: "BroadcastFirst", 339: "Ballot", 340: "InverseBallot",
    341: "BallotBitExtract", 342: "BallotBitCount", 343: "BallotFindLSB",
    344: "BallotFindMSB", 345: "Shuffle", 346: "ShuffleXor", 347: "ShuffleUp",
    348: "ShuffleDown", 349: "IAdd", 350: "FAdd", 351: "IMul", 352: "FMul",
    353: "SMin", 354: "UMin", 355: "FMin", 356: "SMax", 357: "UMax",
    358: "FMax", 359: "BitwiseAnd", 360: "BitwiseOr", 361: "BitwiseXor",
    362: "LogicalAnd", 363: "LogicalOr", 364: "LogicalXor",
    365: "QuadBroadcast", 366: "QuadSwap",
}


def group_op_capability(opcode):
    if opcode == 333:
        return "GroupNonUniform"
    if opcode <= 336:
        return "GroupNonUniformVote"
    if opcode <= 344:
        return "GroupNonUniformBallot"
    if opcode <= 346:
        return "GroupNonUniformShuffle"
    if opcode <= 348:
        return "GroupNonUniformShuffleRelative"
    if opcode <= 364:
        return "GroupNonUniformArithmetic"
    return "GroupNonUniformQuad"


CAPABILITIES = {
    1: "Shader", 9: "Float16", 10: "Float64", 11: "Int64", 12: "Int64Atomics",
    22: "Int16",
    39: "Int8", 41: "SparseResidency", 42: "MinLod",
    61: "GroupNonUniform", 62: "GroupNonUniformVote",
    63: "GroupNonUniformArithmetic", 64: "GroupNonUniformBallot",
    65: "GroupNonUniformShuffle", 66: "GroupNonUniformShuffleRelative",
    67: "GroupNonUniformClustered", 68: "GroupNonUniformQuad",
    4433: "StorageBuffer16BitAccess",
    4441: "VariablePointersStorageBuffer", 4442: "VariablePointers",
    4448: "StorageBuffer8BitAccess",
    5345: "VulkanMemoryModel", 5346: "VulkanMemoryModelDeviceScope",
    6022: "CooperativeMatrixKHR",
    6033: "AtomicFloat32AddEXT",
}
# The VkDeviceCreateInfo feature bits a module needs enabled in device.cpp for
# each capability it declares (Vulkan specification, SPIR-V capabilities table).
# GroupNonUniform* capabilities are gated by VkPhysicalDeviceSubgroupProperties
# (supportedOperations + VK_SHADER_STAGE_COMPUTE_BIT in supportedStages) rather
# than device-create feature bits, so validate_dispatch maps all eight onto
# M2vDeviceFeatures subgroup fields while device.cpp has no enable assignment
# for them; extended subgroup operand widths (8/16/64-bit int or 16-bit float)
# additionally require shaderSubgroupExtendedTypes at dispatch.
CAPABILITY_FEATURES = {
    "Shader": (),
    "Int8": ("shaderInt8",),
    "Int16": ("shaderInt16",),
    "Int64": ("shaderInt64",),
    "StorageBuffer8BitAccess": ("storageBuffer8BitAccess",),
    "StorageBuffer16BitAccess": ("storageBuffer16BitAccess",),
    "GroupNonUniform": (),
    "GroupNonUniformVote": (),
    "GroupNonUniformArithmetic": (),
    "GroupNonUniformBallot": (),
    "GroupNonUniformShuffle": (),
    "GroupNonUniformShuffleRelative": (),
    "GroupNonUniformClustered": (),
    "GroupNonUniformQuad": (),
    "VariablePointersStorageBuffer": ("variablePointersStorageBuffer",),
    "VariablePointers": ("variablePointers",),
    "VulkanMemoryModel": ("vulkanMemoryModel",),
    "VulkanMemoryModelDeviceScope": (
        "vulkanMemoryModel",
        "vulkanMemoryModelDeviceScope",
    ),
    "CooperativeMatrixKHR": ("cooperativeMatrix",),
    # Sparse textures: VkPhysicalDeviceFeatures::sparseBinding (page binding)
    # has no OpCapability; CapabilityReport.sparse_binding reports that device
    # enable pair. These two are the shader-visible capabilities. The device
    # chain enables none of their features (sparse residency is audited off),
    # so a module declaring either one takes the translator fallback.
    # SparseResidency covers the OpImageSparse* family and needs both bits,
    # matching m2v_route.cpp.
    "SparseResidency": ("sparseResidency", "shaderResourceResidency"),
    "MinLod": ("shaderResourceMinLod",),
    # The record does not say which storage class an atomic touches, matching
    # m2v_route.cpp: both bits are needed so either class is legal.
    "Int64Atomics": ("shaderBufferInt64Atomics", "shaderSharedInt64Atomics"),
    "AtomicFloat32AddEXT": ("shaderBufferFloat32AtomicAdd", "shaderSharedFloat32AtomicAdd"),
}
# A storage buffer whose elements are this wide needs this feature as well
# (VUID-RuntimeSpirv-storageBuffer8BitAccess-06328 and its 16-bit twin).
STORAGE_WIDTH_FEATURES = {8: "storageBuffer8BitAccess", 16: "storageBuffer16BitAccess"}
# Features the shipped modules need that device.cpp never enables (issue
# 2763), with the number of modules that need each. The modules run on the
# Mesa drivers the kernels are verified on, which do not check; the Vulkan
# contract still asks for the feature. This is a ratchet: it may only shrink.
# When device.cpp enables one of these, delete its line. A new module must
# not add to it.
FEATURES_NOT_ENABLED = {}

DECORATION_SPEC_ID, DECORATION_ARRAY_STRIDE, DECORATION_NON_WRITABLE = 1, 6, 24
DECORATION_BINDING, DECORATION_DESCRIPTOR_SET = 33, 34
STORAGE_WORKGROUP, STORAGE_PUSH_CONSTANT, STORAGE_BUFFER = 4, 9, 12
SCOPE_DEVICE, SCOPE_WORKGROUP, SCOPE_SUBGROUP = 1, 2, 3
# Acquire, Release, AcquireRelease, SequentiallyConsistent
SEMANTICS_ORDER = 0x2 | 0x4 | 0x8 | 0x10
SEMANTICS_UNIFORM_MEMORY, SEMANTICS_WORKGROUP_MEMORY = 0x40, 0x100
SEMANTICS_STORAGE = 0x40 | 0x80 | 0x100 | 0x200 | 0x400 | 0x800
PUSH_REGIONS = {"PushConstantRegionOffset", "PushConstantRegionGroupOffset",
                "PushConstantNumWorkgroups"}
# One element of each Metal scalar a kernel can bind, first match wins, so
# bfloat16_t stands before float. A struct buffer has no row, and a vector
# buffer does not match its scalar's row: each layout needs a rule of its own
# before a module with one ships.
METAL_ELEMENTS = (
    ("bfloat16_t", ("int", 16)),
    ("half", ("float", 16)),
    ("int64_t", ("int", 64)),
    ("int8_t", ("int", 8)),
    ("uint32_t", ("int", 32)),
    ("int32_t", ("int", 32)),
    ("float", ("float", 32)),
)


class SpirvError(ValueError):
    pass


class Module:
    """The declarations and the few instructions these checks read."""

    def __init__(self, data):
        if len(data) < 20 or len(data) % 4:
            raise SpirvError(f"{len(data)} bytes is not a header plus whole words")
        words = struct.unpack(f"<{len(data) // 4}I", data)
        if words[0] != MAGIC:
            raise SpirvError(f"magic is 0x{words[0]:08x}")
        self.version = ((words[1] >> 16) & 0xFF, (words[1] >> 8) & 0xFF)
        self.capabilities, self.extensions, self.entry_points = [], [], []
        self.constants, self.types, self.variables = {}, {}, {}
        self.decorations, self.read_only_blocks = {}, set()
        self.barriers, self.group_ops, self.fixed_local_size = [], [], False
        at = 5
        while at < len(words):
            count, opcode = words[at] >> 16, words[at] & 0xFFFF
            if count == 0 or at + count > len(words):
                raise SpirvError(f"the instruction at word {at} runs past the module")
            self._read(opcode, words[at + 1:at + count])
            at += count

    @staticmethod
    def _string(words):
        raw = struct.pack(f"<{len(words)}I", *words)
        end = raw.find(b"\x00")
        if end < 0:
            raise SpirvError("a string has no terminator")
        return raw[:end].decode("utf-8")

    def _read(self, opcode, a):
        if opcode == OP_CAPABILITY:
            self.capabilities.append(CAPABILITIES.get(a[0], f"capability {a[0]}"))
        elif opcode == OP_EXTENSION:
            self.extensions.append(self._string(a))
        elif opcode == OP_ENTRY_POINT:
            self.entry_points.append((a[0], self._string(a[2:])))
        elif opcode == OP_EXECUTION_MODE and a[1] == 17:  # LocalSize
            self.fixed_local_size = True
        elif opcode in (OP_CONSTANT, OP_SPEC_CONSTANT):
            self.constants[a[1]] = a[2]
        elif opcode == OP_TYPE_INT:
            self.types[a[0]] = ("int", a[1])
        elif opcode == OP_TYPE_FLOAT:
            self.types[a[0]] = ("float", a[1])
        elif opcode == OP_TYPE_VECTOR:
            self.types[a[0]] = ("vector", a[1], a[2])
        elif opcode in (OP_TYPE_ARRAY, OP_TYPE_RUNTIME_ARRAY):
            self.types[a[0]] = ("array", a[1])
        elif opcode == OP_TYPE_STRUCT:
            self.types[a[0]] = ("struct", tuple(a[1:]))
        elif opcode == OP_TYPE_POINTER:
            self.types[a[0]] = ("pointer", a[2])
        elif opcode == OP_VARIABLE:
            self.variables[a[1]] = (a[0], a[2])
        elif opcode == OP_DECORATE:
            self.decorations.setdefault(a[0], {})[a[1]] = a[2] if len(a) > 2 else True
        elif opcode == OP_MEMBER_DECORATE:
            if a[1] == 0 and a[2] == DECORATION_NON_WRITABLE:
                self.read_only_blocks.add(a[0])
        elif opcode == OP_CONTROL_BARRIER:
            self.barriers.append(tuple(a[:3]))
        elif opcode in GROUP_OPS:
            self.group_ops.append((opcode, a[2]))

    def constant(self, ident):
        if ident not in self.constants:
            raise SpirvError(f"%{ident} is not a scalar constant")
        return self.constants[ident]

    def spec_ids(self):
        return sorted(d[DECORATION_SPEC_ID] for d in self.decorations.values()
                      if DECORATION_SPEC_ID in d)

    def storage_class_count(self, storage):
        return sum(1 for _, s in self.variables.values() if s == storage)

    def bound(self):
        """{(set, binding): variable} for every variable with both decorations."""
        out = {}
        for variable in self.variables:
            d = self.decorations.get(variable, {})
            if DECORATION_BINDING in d and DECORATION_DESCRIPTOR_SET in d:
                out[(d[DECORATION_DESCRIPTOR_SET], d[DECORATION_BINDING])] = variable
        return out

    def buffer(self, variable):
        """(storage class, element kind, element bits, array stride, read only)
        of a bound variable: the first member of its block, through one array."""
        pointer, storage = self.variables[variable]
        block_id = self.types[pointer][1]
        block = self.types[block_id]
        if block[0] != "struct" or not block[1]:
            return storage, "other", 0, None, False
        member = block[1][0]
        element, stride = self.types[member], None
        if element[0] == "array":
            stride = self.decorations.get(member, {}).get(DECORATION_ARRAY_STRIDE)
            element = self.types[element[1]]
        read_only = (block_id in self.read_only_blocks or
                     DECORATION_NON_WRITABLE in self.decorations.get(variable, {}))
        if element[0] in ("int", "float"):
            return storage, element[0], element[1], stride, read_only
        return storage, element[0], 0, stride, read_only


def gate_table(route_source):
    found = re.search(
        r'// M2V_GATE_TABLE_BEGIN\n.*?R"json\((.*?)\)json";\n// M2V_GATE_TABLE_END',
        route_source, re.S)
    if not found:
        raise ValueError("no gate table between the M2V_GATE_TABLE markers")
    return json.loads(found.group(1))["kernels"]


def base_name(entry):
    """m2v::kernel_base_name: no custom_kernel_ prefix, no __ template suffix."""
    name = entry[len("custom_kernel_"):] if entry.startswith("custom_kernel_") else entry
    cut = name.find("__")
    return name[:cut] if cut >= 0 else name


def set_problems(manifest, gate, files):
    """Manifest, gate table and the file list say the same thing."""
    problems = []
    expected = {"manifest.json"}
    for base, row in sorted(manifest.items()):
        if row.get("base") != base or base_name(row.get("entry", "")) != base:
            problems.append(f"{base}: base and entry name disagree")
        if base not in gate:
            problems.append(f"{base}: in the manifest, not in the gate table")
            continue
        routed = gate[base]["state"] in ("verified", "unverified")
        if (row["state"] == "verified") != routed:
            problems.append(f"{base}: manifest says {row['state']}, the gate "
                            f"table says {gate[base]['state']}")
        if row["state"] == "verified":
            expected |= {row["key"] + ".spv", row["key"] + ".json"}
    for base in sorted(set(gate) - set(manifest)):
        problems.append(f"{base}: in the gate table, not in the manifest")
    for name in sorted(expected - set(files)):
        problems.append(f"{name}: a verified kernel's file is missing")
    for name in sorted(set(files) - expected):
        problems.append(f"{name}: no verified manifest entry owns this file")
    return problems


def module_problems(entry, record, data):
    """One module against its record and against what the instructions must be."""
    try:
        module = Module(data)
    except SpirvError as error:
        return [f"does not parse: {error}"]
    problems = []
    if module.version > (1, 6):
        problems.append(f"SPIR-V {module.version} is newer than Vulkan 1.3 takes")
    if module.entry_points != [(5, entry)]:  # GLCompute
        problems.append(f"entry points are {module.entry_points}")
    if record.get("name") != entry:
        problems.append("the record names another kernel")
    if sorted(module.capabilities) != sorted(record.get("capabilities", [])):
        problems.append("the record's capabilities are not the module's")
    if sorted(module.extensions) != sorted(record.get("extensions", [])):
        problems.append("the record's extensions are not the module's")
    for capability in module.capabilities:
        if capability not in CAPABILITY_FEATURES:
            problems.append(f"{capability} has no row in CAPABILITY_FEATURES")
    cooperative = "CooperativeMatrixKHR" in module.capabilities
    if bool(record.get("uses_cooperative_matrix")) != cooperative:
        problems.append("uses_cooperative_matrix is not what the module declares")

    # The workgroup size: the backend specialises ids 0, 1, 2.
    if module.fixed_local_size or record.get("workgroup_size_spec_constant_ids") != [0, 1, 2]:
        problems.append("the workgroup size is not driven by spec constants 0,1,2")
    elif not {0, 1, 2} <= set(module.spec_ids()):
        problems.append(f"the module's spec ids are {module.spec_ids()}")

    # Bindings: what validate_dispatch accepts, and the same set in the module.
    bound = module.bound()
    args = record.get("kernel", {}).get("args", [])
    ordinals = [a.get("ordinal") for a in args]
    if not args or ordinals != sorted(set(ordinals)):
        problems.append("argument ordinals are missing, repeated or out of order")
    for position, arg in enumerate(args):
        where = f"argument {arg.get('metal_name', position)}"
        if (arg.get("kind"), arg.get("set"), arg.get("binding")) != ("storage_buffer", 0, position):
            problems.append(f"{where}: not a storage buffer at set 0, slot {position}")
            continue
        if (0, position) not in bound:
            problems.append(f"{where}: the module binds nothing at slot {position}")
            continue
        storage, kind, bits, stride, read_only = module.buffer(bound[(0, position)])
        metal = arg.get("metal_type", "")
        if storage != STORAGE_BUFFER:
            problems.append(f"{where}: storage class {storage}")
        want = next((e for name, e in METAL_ELEMENTS if name in metal), None)
        # clspv binds a buffer the kernel reads through more than one type as
        # bytes; then the kernel's own offsets carry the packing.
        if want is None:
            problems.append(f"{where}: {metal} has no row in METAL_ELEMENTS")
        elif (kind, bits) not in (want, ("int", 8)):
            problems.append(f"{where}: {metal} is bound as {kind}{bits}")
        elif stride is not None and stride * 8 != bits:
            problems.append(f"{where}: {kind}{bits} elements at stride {stride}")
        if " constant " in f" {metal}" and not read_only:
            problems.append(f"{where}: constant memory is writable in the module")
    if set(bound) != {(0, position) for position in range(len(args))}:
        problems.append("the module binds a slot the record does not list")
    if "bfloat16_t" in json.dumps(args) and "half" not in json.dumps(args):
        if "Float16" in module.capabilities:
            problems.append("a bfloat16 kernel declares Float16: bfloat16 is "
                            "not IEEE half and must stay 16-bit integers")

    regions = record.get("push_constant_regions", {})
    for name in sorted(set(regions) - PUSH_REGIONS):
        problems.append(f"push constant {name} is one the route does not fill")
    if bool(regions) != bool(module.storage_class_count(STORAGE_PUSH_CONSTANT)):
        problems.append("push constant regions and the module's block disagree")

    # Barriers: valid SPIR-V lets a barrier name no memory, or memory the
    # module does not have. Either one orders nothing.
    try:
        for execution, memory, semantics in module.barriers:
            scope = module.constant(execution), module.constant(memory)
            bits = module.constant(semantics)
            if scope[0] not in (SCOPE_WORKGROUP, SCOPE_SUBGROUP):
                problems.append(f"a barrier synchronises scope {scope[0]}")
            if scope[1] not in (SCOPE_DEVICE, SCOPE_WORKGROUP, SCOPE_SUBGROUP):
                problems.append(f"a barrier's memory scope is {scope[1]}")
            if not bits & SEMANTICS_ORDER:
                problems.append(f"a barrier with semantics 0x{bits:x} orders nothing")
            if not bits & SEMANTICS_STORAGE:
                problems.append(f"a barrier with semantics 0x{bits:x} names no storage class")
            if (bits & SEMANTICS_WORKGROUP_MEMORY and
                    not bits & SEMANTICS_UNIFORM_MEMORY and
                    not module.storage_class_count(STORAGE_WORKGROUP)):
                problems.append("a barrier names only workgroup memory and "
                                "the module has none")
        # Subgroup operations: over the subgroup, with the capability declared.
        for opcode, scope in module.group_ops:
            name = "OpGroupNonUniform" + GROUP_OPS[opcode]
            if module.constant(scope) != SCOPE_SUBGROUP:
                problems.append(f"{name} runs over scope {module.constant(scope)}")
            if group_op_capability(opcode) not in module.capabilities:
                problems.append(f"{name} without {group_op_capability(opcode)}")
    except SpirvError as error:
        problems.append(f"a scope or semantics operand: {error}")
    return problems


def needed_features(module):
    """Device features the module needs: by capability and by buffer width."""
    features = set()
    for capability in module.capabilities:
        features.update(CAPABILITY_FEATURES.get(capability, ()))
    for variable in module.bound().values():
        storage, kind, bits, _, _ = module.buffer(variable)
        if storage == STORAGE_BUFFER and bits in STORAGE_WIDTH_FEATURES:
            features.add(STORAGE_WIDTH_FEATURES[bits])
    return features


def without_comments(source):
    """C++ text with its comments removed, so a commented-out line counts for
    nothing."""
    source = re.sub(r"/\*.*?\*/", " ", source, flags=re.S)
    return re.sub(r"//[^\n]*", "", source)


def features_not_enabled(modules, device_source):
    """{feature: [bases]} for needed features device.cpp never assigns. This
    reads the text: it sees an assignment outside comments, not whether the
    build reaches it."""
    code = without_comments(device_source)
    missing = {}
    for base, module in sorted(modules.items()):
        for feature in needed_features(module):
            if not re.search(rf"\benabled\w*\.(?:features\.)?{feature}\s*=", code):
                missing.setdefault(feature, []).append(base)
    return missing


def load():
    manifest = json.loads((AOT / "manifest.json").read_text())
    gate = gate_table((BACKEND / "m2v_route.cpp").read_text())
    files = sorted(p.name for p in AOT.iterdir())
    shipped = {}
    for base, row in manifest.items():
        record, module = AOT / (row["key"] + ".json"), AOT / (row["key"] + ".spv")
        # A missing file is set_problems' to report, not a crash here.
        if row["state"] == "verified" and record.is_file() and module.is_file():
            shipped[base] = (row["entry"], json.loads(record.read_text()),
                             module.read_bytes())
    return manifest, gate, files, shipped


def patched_constant(data, ident, value):
    """A copy of the module with scalar constant %ident set to value."""
    words = list(struct.unpack(f"<{len(data) // 4}I", data))
    at = 5
    while at < len(words):
        count, opcode = words[at] >> 16, words[at] & 0xFFFF
        if opcode == OP_CONSTANT and words[at + 2] == ident:
            words[at + 3] = value
            return struct.pack(f"<{len(words)}I", *words)
        at += count
    raise AssertionError(f"no OpConstant %{ident}")


def patched_decoration(data, decoration, old, new):
    """A copy with the first OpDecorate of that decoration and value changed."""
    words = list(struct.unpack(f"<{len(data) // 4}I", data))
    at = 5
    while at < len(words):
        count, opcode = words[at] >> 16, words[at] & 0xFFFF
        if (opcode == OP_DECORATE and count == 4 and
                words[at + 2] == decoration and words[at + 3] == old):
            words[at + 3] = new
            return struct.pack(f"<{len(words)}I", *words)
        at += count
    raise AssertionError(f"no decoration {decoration} with value {old}")


class ShippedModules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest, cls.gate, cls.files, cls.shipped = load()

    def test_manifest_gate_table_and_files_agree(self):
        self.assertEqual(set_problems(self.manifest, self.gate, self.files), [])
        self.assertTrue(self.shipped)

    def test_each_module_matches_its_record_and_its_instructions_mean_what_they_must(self):
        problems = {base: found for base, (entry, record, data) in sorted(self.shipped.items())
                    if (found := module_problems(entry, record, data))}
        self.assertEqual(problems, {})

    def test_the_cases_these_checks_exist_for_are_shipped(self):
        # A check over nothing passes. Each family below must be present, or
        # the corresponding check has stopped testing anything.
        barriers = subgroup = bf16 = bytes_bound = constant = 0
        for entry, record, data in self.shipped.values():
            module = Module(data)
            barriers += bool(module.barriers)
            subgroup += bool(module.group_ops)
            for position, arg in enumerate(record["kernel"]["args"]):
                _, kind, bits, _, _ = module.buffer(module.bound()[(0, position)])
                metal = arg["metal_type"]
                bf16 += "bfloat16_t" in metal and (kind, bits) == ("int", 16)
                bytes_bound += (kind, bits) == ("int", 8)
                constant += " constant " in f" {metal}"
        for count in (barriers, subgroup, bf16, bytes_bound, constant):
            self.assertGreater(count, 0)

    def test_device_features_the_modules_need_and_device_cpp_never_enables(self):
        modules = {base: Module(data) for base, (_, _, data) in self.shipped.items()}
        missing = features_not_enabled(modules, (BACKEND / "device.cpp").read_text())
        self.assertEqual({feature: len(bases) for feature, bases in missing.items()},
                         FEATURES_NOT_ENABLED, missing)

    def test_validate_dispatch_maps_every_capability_the_modules_declare(self):
        # The route-side half of the same contract (#2763): every capability a
        # shipped record declares is either Shader (no device requirement) or
        # named in m2v_route.cpp's capability->feature map, including all
        # GroupNonUniform* subgroup capabilities.
        source = (BACKEND / "m2v_route.cpp").read_text()
        mapped = set(re.findall(r'\{"(\w+)",\s*&M2vDeviceFeatures::', source))
        declared = {capability
                    for _, record, _ in self.shipped.values()
                    for capability in record.get("capabilities", [])}
        core = {"Shader"}
        unmapped = declared - mapped - core
        self.assertEqual(unmapped, set(), unmapped)
        # Pin the parity capabilities added for Metal parity (#2763).
        for cap in (
            "StorageBuffer8BitAccess",
            "VulkanMemoryModelDeviceScope",
            "GroupNonUniform",
            "GroupNonUniformVote",
            "GroupNonUniformArithmetic",
            "GroupNonUniformBallot",
            "GroupNonUniformShuffle",
            "GroupNonUniformShuffleRelative",
            "GroupNonUniformClustered",
            "GroupNonUniformQuad",
        ):
            self.assertIn(cap, mapped, cap)


class EachCheckFailsOnItsOwnDrift(unittest.TestCase):
    """The checks above pass today. Each one must also fail on the mistake it
    is there for, shown on a changed copy held in memory."""

    @classmethod
    def setUpClass(cls):
        cls.manifest, cls.gate, cls.files, cls.shipped = load()
        cls.with_barrier = next(base for base, (_, _, data) in sorted(cls.shipped.items())
                                if Module(data).barriers)
        cls.with_group_op = next(base for base, (_, _, data) in sorted(cls.shipped.items())
                                 if Module(data).group_ops)

    def problems(self, base, record=None, data=None):
        entry, shipped_record, shipped_data = self.shipped[base]
        return module_problems(entry, shipped_record if record is None else record,
                               shipped_data if data is None else data)

    def assertProblem(self, problems, text):
        self.assertTrue(any(text in p for p in problems), problems)

    def changed_record(self, base):
        return json.loads(json.dumps(self.shipped[base][1]))

    def test_a_barrier_that_names_no_storage_class(self):
        data = self.shipped[self.with_barrier][2]
        semantics = Module(data).barriers[0][2]
        self.assertProblem(self.problems(self.with_barrier, data=patched_constant(data, semantics, 0x8)),
                           "names no storage class")
        self.assertProblem(self.problems(self.with_barrier, data=patched_constant(data, semantics, 0x100)),
                           "orders nothing")

    def test_a_barrier_over_the_wrong_scope(self):
        data = self.shipped[self.with_barrier][2]
        execution = Module(data).barriers[0][0]
        self.assertProblem(self.problems(self.with_barrier, data=patched_constant(data, execution, 4)),
                           "a barrier synchronises scope 4")

    def test_a_subgroup_operation_over_the_workgroup(self):
        data = self.shipped[self.with_group_op][2]
        scope = Module(data).group_ops[0][1]
        self.assertProblem(self.problems(self.with_group_op, data=patched_constant(data, scope, SCOPE_WORKGROUP)),
                           "runs over scope 2")

    def test_a_bfloat16_buffer_at_the_wrong_stride(self):
        base = next(b for b, (_, record, data) in sorted(self.shipped.items())
                    if any("bfloat16_t" in a["metal_type"] and
                           Module(data).buffer(Module(data).bound()[(0, i)])[1:4] == ("int", 16, 2)
                           for i, a in enumerate(record["kernel"]["args"])))
        data = patched_decoration(self.shipped[base][2], DECORATION_ARRAY_STRIDE, 2, 4)
        self.assertProblem(self.problems(base, data=data), "int16 elements at stride 4")

    def test_a_record_that_disagrees_with_its_module(self):
        base = self.with_group_op
        record = self.changed_record(base)
        record["capabilities"].remove("Shader")
        self.assertProblem(self.problems(base, record=record), "capabilities are not the module's")
        record = self.changed_record(base)
        record["kernel"]["args"][0]["binding"] = 1
        self.assertProblem(self.problems(base, record=record), "not a storage buffer at set 0, slot 0")
        record = self.changed_record(base)
        record["kernel"]["args"].pop()
        self.assertProblem(self.problems(base, record=record), "binds a slot the record does not list")
        record = self.changed_record(base)
        record["kernel"]["args"][0]["metal_type"] = "const device float*"
        self.assertProblem(self.problems(base, record=record), "is bound as")
        record = self.changed_record(base)
        record["workgroup_size_spec_constant_ids"] = [3, 4, 5]
        self.assertProblem(self.problems(base, record=record), "spec constants 0,1,2")

    def test_a_metal_type_with_no_rule(self):
        # A type the table does not know fails by name, and a type it knows
        # is held to its own width: half is IEEE, 16 bits, never 32.
        base = self.with_group_op
        record = self.changed_record(base)
        record["kernel"]["args"][0]["metal_type"] = "const device MyStruct*"
        self.assertProblem(self.problems(base, record=record), "MyStruct* has no row in METAL_ELEMENTS")
        float_arg = next((b, i) for b, (_, r, d) in sorted(self.shipped.items())
                         for i, a in enumerate(r["kernel"]["args"])
                         if Module(d).buffer(Module(d).bound()[(0, i)])[1:3] == ("float", 32))
        record = self.changed_record(float_arg[0])
        record["kernel"]["args"][float_arg[1]]["metal_type"] = "const device half*"
        self.assertProblem(self.problems(float_arg[0], record=record), "half* is bound as float32")
        for metal, want in (("device half*", ("float", 16)), ("const device uint8_t*", ("int", 8)),
                            ("device int8_t*", ("int", 8)), ("device bfloat16_t*", ("int", 16)),
                            ("const constant uint32_t*", ("int", 32)), ("device float*", ("float", 32))):
            self.assertEqual(next(e for name, e in METAL_ELEMENTS if name in metal), want, metal)

    def test_a_cut_or_foreign_module(self):
        data = self.shipped[self.with_barrier][2]
        self.assertProblem(self.problems(self.with_barrier, data=data[:-4]), "does not parse")
        self.assertProblem(self.problems(self.with_barrier, data=b"\x00" * 4 + data[4:]), "does not parse")
        other = next(base for base in sorted(self.shipped) if base != self.with_barrier)
        self.assertProblem(self.problems(other, data=data), "entry points are")

    def test_a_manifest_gate_table_or_file_list_that_drifted(self):
        base = sorted(self.shipped)[0]
        key = self.manifest[base]["key"]
        self.assertProblem(set_problems(self.manifest, self.gate, [f for f in self.files if f != key + ".spv"]),
                           "a verified kernel's file is missing")
        self.assertProblem(set_problems(self.manifest, self.gate, self.files + ["0" * 64 + ".spv"]),
                           "no verified manifest entry owns this file")
        gate = json.loads(json.dumps(self.gate))
        gate[base]["state"] = "failed"
        self.assertProblem(set_problems(self.manifest, gate, self.files), "the gate table says failed")
        del gate[base]
        self.assertProblem(set_problems(self.manifest, gate, self.files), "not in the gate table")
        manifest = json.loads(json.dumps(self.manifest))
        del manifest[base]
        self.assertProblem(set_problems(manifest, self.gate, self.files), "not in the manifest")

    def test_the_feature_ratchet_moves_when_device_cpp_does(self):
        # On device text written here, not on device.cpp: this case must keep
        # passing on the day device.cpp enables the feature.
        modules = {base: Module(data) for base, (_, _, data) in self.shipped.items()}
        feature = sorted(set().union(*(needed_features(m) for m in modules.values())))[0]
        self.assertIn(feature, features_not_enabled(modules, ""))
        for enables in (f"  enabled12.{feature} = VK_TRUE;\n",
                        f"  enabled2.features.{feature} =\n      hw.x ? VK_TRUE : VK_FALSE;\n"):
            self.assertNotIn(feature, features_not_enabled(modules, enables), enables)
        # A commented-out assignment, a read of the capability and a longer
        # name enable nothing.
        for inert in (f"  // enabled12.{feature} = VK_TRUE;\n",
                      f"  /* enabled12.{feature} =\n     VK_TRUE; */\n",
                      f"  caps.{feature} = f12.{feature} == VK_TRUE;\n",
                      f"  enabled12.{feature}Extra = VK_TRUE;\n"):
            self.assertIn(feature, features_not_enabled(modules, inert), inert)


if __name__ == "__main__":
    unittest.main()
