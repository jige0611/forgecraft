"""
回归测试: 可复现性相关的三个已修缺陷

1. `compute_manufacturability_detail` 新增 `weights` 键后, CLI 收尾遍历会抛
   `KeyError: 'score'` —— 表现为每次进化跑完都崩溃退出。
2. MJCF 里的 `<size ...>` 会让 MuJoCo 给每个 mjData 分配数 GB 的 arena,
   并行评估时报 "Could not allocate memory"，且失败被静默记为 0 分。
3. actuator 曾按图的边生成, 会为固定关节 / 不可达边 / 环中被截断的节点
   写出指向不存在关节的 `<motor>`, 编译期报 "unknown transmission target"。
"""

import re

import mujoco
import numpy as np

from forgecraft.config import EvolutionConfig
from forgecraft.core.generator import BodyGenerator
from forgecraft.core.loader import load_catalog
from forgecraft.evaluation.metrics import compute_manufacturability_detail
from forgecraft.evolution.operators import apply_mutations, crossover
from forgecraft.simulation.builder import build_mjcf_model


def _parts_and_generator(seed=7):
    cat = load_catalog()
    parts = cat.to_part_specs()
    return parts, BodyGenerator(parts, seed=seed)


class TestManufacturabilityDetailShape:
    def test_every_entry_exposes_score(self):
        """除 overall 外的每个条目都必须是带 score/detail 的字典。"""
        parts, gen = _parts_and_generator()
        body = gen.generate_random_body(min_parts=4, max_parts=8)
        detail = compute_manufacturability_detail(body)

        assert "overall" in detail
        assert "weights" in detail
        for name, entry in detail.items():
            if name in ("overall", "weights"):
                continue
            assert isinstance(entry, dict), f"{name} 不是字典"
            assert "score" in entry, f"{name} 缺少 score, CLI 收尾会 KeyError"
            assert "detail" in entry


class TestMjcfMemoryFootprint:
    def test_no_size_element(self):
        """不得输出 <size>: MuJoCo 3.x 会据此把 arena 撑到数 GB。"""
        parts, gen = _parts_and_generator()
        body = gen.generate_random_body(min_parts=4, max_parts=8)
        xml, _, _, _ = build_mjcf_model(body, parts)
        assert "<size" not in xml

        model = mujoco.MjModel.from_xml_string(xml)
        arena = getattr(model, "narena", 0)
        # 正常形态应在数十 MB 以内; 5.6 GB 是旧版 nstack 触发的量级
        assert arena < 512 * 1024 * 1024, f"arena 异常: {arena / 1e6:.1f} MB"


class TestActuatorTargets:
    def test_every_motor_references_an_existing_joint(self):
        parts, gen = _parts_and_generator()
        cfg = EvolutionConfig()
        rng = np.random.RandomState(0)

        for _ in range(10):
            a = gen.generate_random_body(min_parts=4, max_parts=8)
            b = gen.generate_random_body(min_parts=4, max_parts=8)
            body = crossover(a, b, rng=rng)
            body = apply_mutations(body, cfg, catalog=parts, rng=rng)
            xml, _, _, _ = build_mjcf_model(body, parts)

            joints = set(re.findall(r'<joint name="([^"]+)"', xml))
            motors = re.findall(r'<motor[^>]*joint="([^"]+)"', xml)
            missing = [m for m in motors if m not in joints]
            assert not missing, f"actuator 指向不存在的关节: {missing[:3]}"


class TestCrossoverMorphologiesCompile:
    def test_compiles_after_repeated_crossover_and_mutation(self):
        """交叉会产生 _x 链与环; 这些形态必须仍能编译, 而不是整轮评估作废。"""
        parts, gen = _parts_and_generator()
        cfg = EvolutionConfig()
        rng = np.random.RandomState(0)

        failures = []
        for i in range(30):
            a = gen.generate_random_body(min_parts=4, max_parts=8)
            b = gen.generate_random_body(min_parts=4, max_parts=8)
            body = a
            for _ in range(4):
                body = crossover(body, b, rng=rng)
                body = apply_mutations(body, cfg, catalog=parts, rng=rng)
            try:
                xml, _, _, _ = build_mjcf_model(body, parts)
                mujoco.MjModel.from_xml_string(xml)
            except Exception as exc:  # noqa: BLE001
                failures.append(f"#{i}: {exc}")

        assert not failures, "以下形态编译失败: " + "; ".join(failures[:3])
