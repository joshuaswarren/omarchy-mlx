"""Contract pin for the G14C 4-member Multi GEMV with member-0 resnorm
epilogue (W9C-RESNORM-4M card): the predicate, its env kill-switch, and —
once the kernel lands — the binding layout and group-formation rule.

The first block asserts what already exists (the predicate); the dispatch
assertions fail until the kernel + fused_chain fold land."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEVICE_H = ROOT / "overlay/mlx/backend/omarchy/device.h"
FUSED_CHAIN = ROOT / "overlay/mlx/backend/omarchy/fused_chain.cpp"
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/qmm_vec.comp"
CMAKE = ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"


class TestG14cResnorm4m(unittest.TestCase):
    def test_predicate_exists_and_is_pure(self) -> None:
        dh = DEVICE_H.read_text()
        m = re.search(
            r"inline bool qmm_g14c_resnorm_4m_default_part\(\s*const std::string& device_name\) \{(.*?)\n\}",
            dh,
            re.DOTALL,
        )
        assert m is not None, "predicate missing from device.h"
        body = m.group(1)
        self.assertIn('std::getenv("MLX_OMARCHY_RESNORM_4M")', body)
        self.assertIn('device_name.find("G14C")', body)

    def test_member0_resnorm_fold_accepts_multi_member_groups(self) -> None:
        """The fold at the `members.size() != 1` check must admit a 4-member
        group when member 0 carries the epilogue and the device gate is on."""
        fc = FUSED_CHAIN.read_text()
        self.assertIn(
            "qmm_g14c_resnorm_4m_default_part",
            fc,
            msg="fused_chain does not consult the resnorm-4m gate yet",
        )

    def test_shader_variant_and_kernel_enum(self) -> None:
        cml = CMAKE.read_text()
        self.assertIn("QMM_MULTI_4M_RESNORM", cml + SHADER.read_text(),
                      msg="4M+resnorm shader variant not declared")
        compute_h = (ROOT / "overlay/mlx/backend/omarchy/compute.h").read_text()
        compute_cpp = (ROOT / "overlay/mlx/backend/omarchy/compute.cpp").read_text()
        self.assertIn("QmmVecQ4MultiSubgroupBF16R2S16W2UpfrontFastResnorm4M",
                      compute_h + compute_cpp)


if __name__ == "__main__":
    unittest.main()
