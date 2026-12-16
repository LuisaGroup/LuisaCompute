#!/usr/bin/env python
"""Fixture-driven tests for scripts/profiling parsers (no GPU, no vendor tools).

Run with:
  python -m unittest discover -s scripts/test -p "test_profiling_parsers.py" -v
"""

from __future__ import annotations

import ast
import json
import os
import re
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "profiling"))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_bottleneck  # noqa: E402
import capture_ncu  # noqa: E402
import capture_ngfx  # noqa: E402
import dump_isa  # noqa: E402
import lc_prof_common as common  # noqa: E402


class SkillDocPathTests(unittest.TestCase):
    def test_referenced_repo_paths_exist(self):
        # Plan risk mitigation (P6): every repo path named by the new profiling
        # skill/docs must resolve. Keep the pattern scoped to files this plan owns
        # so pre-existing unrelated prose in lc_optimize is not asserted.
        path_pattern = re.compile(
            r"(?:scripts/(?:profiling|test)/[A-Za-z0-9_.-]+\.py"
            r"|scripts/rdc_(?:report|analyze)\.py"
            r"|docs/source/performance/profiling\.md"
            r"|src/tests/(?:benchmark/benchmark_kernel_profile\.cpp"
            r"|common/kernel_profile_corpus\.h"
            r"|unit/runtime/test_block_size_bench\.cpp)"
            r"|\.agents/skills/gpu-profiling/SKILL\.md)"
        )
        files = [
            ROOT / ".agents" / "skills" / "gpu-profiling" / "SKILL.md",
            ROOT / "docs" / "source" / "performance" / "profiling.md",
        ]
        missing = []
        for path in files:
            text = path.read_text(encoding="utf-8", errors="replace")
            for match in path_pattern.finditer(text):
                rel = match.group(0).rstrip(".,);:`")
                if not (ROOT / rel).exists():
                    missing.append((str(path.relative_to(ROOT)), rel))
        self.assertEqual(missing, [], f"missing referenced repo paths: {missing}")


class NcuParserTests(unittest.TestCase):
    def test_raw_csv_and_normalization(self):
        text = "\n".join([
            '"ID","Kernel Name","Block Size","Grid Size","launch__registers_per_thread",'
            '"launch__shared_mem_per_block_static","launch__shared_mem_per_block_dynamic",'
            '"sm__warps_active.avg.pct_of_peak_sustained_active",'
            '"sm__throughput.avg.pct_of_peak_sustained_elapsed",'
            '"gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",'
            '"dram__bytes_read.sum","dram__bytes_write.sum","gpu__time_duration.avg",'
            '"smsp__pcsamp_warps_issue_stalled_long_scoreboard",'
            '"smsp__pcsamp_warps_issue_stalled_long_scoreboard_not_issued",'
            '"smsp__pcsamp_warps_issue_stalled_barrier"',
            '"","","","","register/thread","byte/block","byte/block","%","%","%",'
            '"Kbyte","Mbyte","us","warp","warp","warp"',
            '"0","luisa_kernel_luisa_prof_elementwise_256_abc123",'
            '"(256, 1, 1)","(32768, 2, 1)","32","1024","0","93.5","98.7","10.6",'
            '"4.096","21.78432","778.624","0","41","17"',
        ])
        rows = common.parse_ncu_raw_csv(text)
        self.assertEqual(len(rows), 1)
        report = common.normalize_ncu_report(rows, kernel="luisa_prof_elementwise_256")
        self.assertEqual(report["block"], [256, 1, 1])
        self.assertEqual(report["grid"], [32768, 2, 1])
        self.assertEqual(report["registers_per_thread"], 32)
        self.assertEqual(report["shared_mem_per_block_bytes"], 1024)
        self.assertAlmostEqual(report["occupancy_pct"], 93.5)
        self.assertAlmostEqual(report["sol_sm_pct"], 98.7)
        self.assertAlmostEqual(report["sol_memory_pct"], 10.6)
        # 4.096 Kbyte + 21.78432 Mbyte
        self.assertAlmostEqual(report["dram_bytes"], 4.096 * 1024 + 21.78432 * 1024 * 1024, places=2)
        self.assertAlmostEqual(report["duration_ms"], 0.778624, places=5)
        # An occupancy limit metric must never be reported as an occupancy percent.
        no_occ = common.normalize_ncu_report(
            common.parse_ncu_raw_csv(
                '"Kernel Name","launch__occupancy_limit_registers"\n"","registers"\n'
                '"k","8"\n'
            ),
            kernel="k",
        )
        self.assertIsNone(no_occ["occupancy_pct"])
        self.assertIn("long_scoreboard", report["stalls"])
        self.assertIn("barrier", report["stalls"])
        self.assertNotIn("long_scoreboard_not_issued", report["stalls"])
        self.assertAlmostEqual(sum(report["stalls"].values()), 100.0, places=1)

    def test_source_csv_hotspots(self):
        text = "\n".join([
            '"Kernel Name","luisa_kernel_demo"',
            '"Address","Source","Warp Stall Sampling (All Samples)"',
            '"0x10"," MOV R1, c[0x0][0x28]","10"',
            '"0x20"," FFMA R3, R1, R2, R4","90"',
            '"0x30"," EXIT","0"',
        ])
        report = common.normalize_ncu_report(
            common.parse_ncu_raw_csv(
                '"Kernel Name","Block Size","Grid Size"\n"","",""\n"luisa_kernel_demo","(64, 1, 1)","(8, 1, 1)"\n'
            ),
            kernel="luisa_kernel_demo",
            source_text=text,
        )
        self.assertEqual(len(report["hotspots"]), 3)
        self.assertEqual(report["hotspots"][0]["pc"], "0x20")
        self.assertEqual(report["hotspots"][0]["metric"], 90.0)

    def test_cuda_kernel_regex_excludes_init(self):
        regex = capture_ncu.kernel_regex("cuda", "elementwise", "256", "luisa_prof_")
        self.assertTrue(regex.startswith("^luisa_kernel_luisa_prof_elementwise_256_"))
        main = "luisa_kernel_luisa_prof_elementwise_256_f6c4ea2056240d7b"
        init = "luisa_kernel_luisa_prof_elementwise_256_init_65fac5c80113d7fe"
        import re
        self.assertRegex(main, regex)
        self.assertNotRegex(init, regex)


class NsysParserTests(unittest.TestCase):
    def test_sqlite_normalization(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "nsys.sqlite"
            con = sqlite3.connect(str(db))
            con.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
            con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL ("
                        "start INTEGER, end INTEGER, demangledName INTEGER, "
                        "shortName INTEGER, gridX INTEGER, gridY INTEGER, gridZ INTEGER, "
                        "blockX INTEGER, blockY INTEGER, blockZ INTEGER, "
                        "registersPerThread INTEGER, streamId INTEGER)")
            con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME ("
                        "start INTEGER, end INTEGER, nameId INTEGER)")
            con.executemany("INSERT INTO StringIds(id, value) VALUES (?, ?)", [
                (1, "luisa_kernel_luisa_prof_elementwise_256_abc"),
                (2, "luisa_kernel_luisa_prof_elementwise_256_init_def"),
                (3, "cuLaunchKernel"),
            ])
            con.executemany(
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                [
                    (1_000_000, 1_500_000, 2, 2, 32, 1, 1, 256, 1, 1, 16, 1),
                    (2_000_000, 3_000_000, 1, 1, 32, 2, 1, 256, 1, 1, 20, 1),
                    (4_000_000, 4_750_000, 1, 1, 32, 2, 1, 256, 1, 1, 20, 1),
                ])
            con.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?)", [
                (900_000, 950_000, 3),
                (1_900_000, 1_980_000, 3),
            ])
            con.commit()
            con.close()
            report = common.parse_nsys_sqlite(db, kernel="elementwise")
            self.assertEqual(report["kernel_count"], 3)
            self.assertEqual(report["selected_kernel"]["name"],
                             "luisa_kernel_luisa_prof_elementwise_256_abc")
            self.assertEqual(report["selected_kernel"]["count"], 2)
            self.assertAlmostEqual(report["selected_kernel"]["total_ms"], 1.75, places=4)
            self.assertEqual(report["launch_gaps_ms"]["count"], 2)
            self.assertAlmostEqual(report["launch_gaps_ms"]["max"], 1.0, places=4)
            self.assertEqual(report["api_overhead"]["top"][0]["name"], "cuLaunchKernel")
            self.assertEqual(report["api_overhead"]["top"][0]["count"], 2)


class ManifestTests(unittest.TestCase):
    def test_manifest_loading_and_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "shaders.jsonl"
            records = [
                {"schema": 1, "backend": "cuda", "shader_name": "luisa_prof_elementwise_256_init",
                 "symbol": "luisa_kernel_luisa_prof_elementwise_256_init_aa",
                 "artifact_path": "a.ptx", "artifact_format": "ptx"},
                {"schema": 1, "backend": "cuda", "shader_name": "luisa_prof_elementwise_256",
                 "symbol": "luisa_kernel_luisa_prof_elementwise_256_bb",
                 "artifact_path": "b.ptx", "artifact_format": "ptx"},
            ]
            manifest.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
            loaded = common.load_manifest(manifest)
            self.assertEqual(len(loaded), 2)
            selected = common.select_manifest_entry(loaded, "elementwise")
            self.assertEqual(selected["shader_name"], "luisa_prof_elementwise_256")
            self.assertEqual(common.select_manifest_entry(loaded, "elementwise_init")["shader_name"],
                             "luisa_prof_elementwise_256_init")
            self.assertIsNone(common.select_manifest_entry(loaded, "does_not_exist"))


class IsaParserTests(unittest.TestCase):
    def test_sass_parser(self):
        text = """
            .sectioninfo @"SHI_REGISTERS=16"
            .text.foo:
              /*0000*/ MOV R1, c[0x0][0x28] ;
              /*0010*/ @P0 FFMA R3, R1, R2, R4 ;
              /*0020*/ STL [R1], R2 ;
              /*0030*/ BRA 0x40 ;
              /*0040*/ EXIT ;
        """
        parsed = dump_isa.parse_sass_text(text)
        self.assertEqual(parsed["instructions"], 5)
        self.assertEqual(parsed["registers_per_thread"], 16)
        self.assertEqual(parsed["branches"], 1)
        self.assertEqual(parsed["spills"], 1)
        self.assertEqual(parsed["opcode_histogram"]["MOV"], 1)
        self.assertEqual(parsed["opcode_histogram"]["FFMA"], 1)

    def test_spirv_parser(self):
        text = """
               OpCapability Shader
               %1 = OpExtInstImport "GLSL.std.450"
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main"
               %3 = OpLoad %uint %ptr
               OpStore %out %3
               OpBranchConditional %cond %a %b
        """
        parsed = dump_isa.parse_spirv_disassembly(text)
        self.assertEqual(parsed["instructions"], 7)
        self.assertEqual(parsed["branches"], 1)
        self.assertEqual(parsed["opcode_histogram"]["OpLoad"], 1)
        self.assertEqual(parsed["opcode_histogram"]["OpStore"], 1)

    def test_dxil_parser(self):
        text = """
        ; shader hash: abc
        define void @main() {
        entry:
          %a = load float, ptr %p
          %b = fadd float %a, 1.0
          br label %exit
        exit:
          ret void
        }
        """
        parsed = dump_isa.parse_dxil_disassembly(text)
        self.assertGreaterEqual(parsed["instructions"], 3)
        self.assertEqual(parsed["branches"], 1)
        self.assertEqual(parsed["opcode_histogram"].get("load"), 1)
        self.assertEqual(parsed["opcode_histogram"].get("fadd"), 1)

    def test_dump_entry_mock_tools(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ptx = tmp_path / "shader.ptx"
            ptx.write_text(".version 8.0\n.target sm_89\n", encoding="utf-8")
            manifest = tmp_path / "shaders.jsonl"
            record = {
                "schema": 1, "backend": "cuda", "shader_name": "luisa_prof_demo_256",
                "symbol": "luisa_kernel_luisa_prof_demo_256_0123456789abcdef",
                "artifact_path": str(ptx), "artifact_format": "ptx",
            }
            manifest.write_text(json.dumps(record) + "\n", encoding="utf-8")
            fake_tools = {
                "ptxas": tmp_path / "ptxas.exe",
                "nvdisasm": tmp_path / "nvdisasm.exe",
                "cuobjdump": None,
            }
            for tool in ("ptxas", "nvdisasm"):
                fake_tools[tool].write_text("", encoding="utf-8")
            calls = []

            def fake_run(cmd, **kwargs):
                calls.append([str(c) for c in cmd])
                exe = Path(cmd[0]).name
                if exe == "ptxas.exe":
                    return common.CommandResult(cmd, 0, "")
                if exe == "nvdisasm.exe":
                    return common.CommandResult(
                        cmd, 0,
                        ".sectioninfo @\"SHI_REGISTERS=24\"\n"
                        "/*0000*/ MOV R1, c[0x0][0x28] ;\n"
                        "/*0010*/ FFMA R2, R1, R3, R4 ;\n"
                        "/*0020*/ BRA 0x30 ;\n")
                return common.CommandResult(cmd, 0, "")

            def fake_find(name, **kwargs):
                return fake_tools.get(name)

            with mock.patch.object(common, "find_tool", side_effect=fake_find), \
                    mock.patch.object(common, "run_logged", side_effect=fake_run):
                rc, payload = dump_isa.dump_entry(
                    manifest_path=manifest, record=record, kernel="demo",
                    gpu="RTX 4060", arch="", requested_tool="auto",
                    run_dir=None, output_json=tmp_path / "reports" / "isa_demo.json",
                    raw_dir=tmp_path / "artifacts", timeout=30.0, log_path=None,
                )
            self.assertEqual(rc, common.EXIT_OK, payload)
            self.assertEqual(payload["instructions"], 3)
            self.assertEqual(payload["branches"], 1)
            self.assertEqual(payload["registers"]["registers_per_thread"], 24)
            self.assertEqual(payload["arch"], "sm_89")
            self.assertTrue(Path(payload["json_path"]).is_file())
            self.assertTrue(any("ptxas.exe" in call[0] for call in calls))
            self.assertTrue(any("-arch=sm_89" in call for call in calls))

    def test_dump_dx_uses_manifest_disassembly(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dxil = tmp_path / "demo.dxil"
            dxil.write_bytes(b"DXBC")
            disasm = tmp_path / "demo.dump.ll"
            disasm.write_text("%a = load float, ptr %p\n%r = ret void\n", encoding="utf-8")
            manifest = tmp_path / "shaders.jsonl"
            record = {
                "schema": 1, "backend": "dx", "shader_name": "luisa_prof_demo_256",
                "symbol": "luisa_prof_demo_256", "artifact_path": str(dxil),
                "artifact_format": "dxil", "disassembly_path": str(disasm),
            }
            manifest.write_text(json.dumps(record) + "\n", encoding="utf-8")
            rc, payload = dump_isa.dump_entry(
                manifest_path=manifest, record=record, kernel="demo",
                gpu="", arch="", requested_tool="auto", run_dir=None,
                output_json=tmp_path / "isa_demo.json", raw_dir=tmp_path / "artifacts",
            )
            self.assertEqual(rc, common.EXIT_OK, payload)
            self.assertEqual(payload["tool"], "manifest-disassembly")
            self.assertGreater(payload["instructions"], 0)


class PixParserTests(unittest.TestCase):
    def test_pix_event_csv(self):
        text = "\n".join([
            'Queue ID,Name,Global ID,GPU Duration (ns),PSO',
            '0,"luisa_prof_divergent_256",10,120000,"luisa_prof_divergent_256_pso"',
            '0,"Buffer upload",11,5000,""',
        ])
        report = common.parse_pix_event_csv(text)
        self.assertEqual(report["event_count"], 2)
        self.assertEqual(len(report["dispatches"]), 1)
        self.assertAlmostEqual(report["dispatches"][0]["duration_ms"], 0.12)
        self.assertIn("luisa_prof_divergent_256_pso", report["psos"])


class BottleneckRuleTests(unittest.TestCase):
    def test_memory_bound(self):
        analysis = analyze_bottleneck.build_bottleneck_analysis(
            kernel="k",
            ncu={"sol_memory_pct": 82.0, "sol_sm_pct": 21.0, "occupancy_pct": 70.0,
                 "stalls": {"long_scoreboard": 41.0, "barrier": 2.0}},
            isa=None, cost=None, nsys=None, benchmark=None,
        )
        self.assertEqual(analysis["verdict"], "memory-bound")
        self.assertTrue(analysis["hypotheses"][0]["evidence"])
        self.assertNotIn("ncu report absent (offline-only analysis)", analysis["missing_evidence"])

    def test_compute_bound(self):
        analysis = analyze_bottleneck.build_bottleneck_analysis(
            kernel="k",
            ncu={"sol_sm_pct": 91.0, "sol_memory_pct": 20.0, "occupancy_pct": 80.0,
                 "stalls": {"math_pipe_throttle": 33.0}},
            isa=None, cost=None, nsys=None, benchmark=None,
        )
        self.assertEqual(analysis["verdict"], "compute-bound")

    def test_latency_and_spills(self):
        analysis = analyze_bottleneck.build_bottleneck_analysis(
            kernel="k",
            ncu={"sol_sm_pct": 30.0, "sol_memory_pct": 20.0, "occupancy_pct": 12.0,
                 "registers_per_thread": 128,
                 "stalls": {"long_scoreboard": 30.0, "wait": 10.0}},
            isa={"spills": 4, "instructions": 100, "branches": 2, "opcode_histogram": {}},
            cost={"spill_bytes": 2048.0, "theoretical_occupancy": 0.25},
            nsys=None, benchmark=None,
        )
        labels = [h["label"] for h in analysis["hypotheses"]]
        self.assertIn("register-spills", labels)
        self.assertIn("latency-occupancy-bound", labels)

    def test_divergence_and_barrier(self):
        analysis = analyze_bottleneck.build_bottleneck_analysis(
            kernel="k",
            ncu={"sol_sm_pct": 30.0, "sol_memory_pct": 20.0, "occupancy_pct": 55.0,
                 "stalls": {"branch_resolving": 22.0, "barrier": 15.0}},
            isa={"spills": 0, "instructions": 100, "branches": 20,
                 "opcode_histogram": {}},
            cost=None, nsys=None, benchmark=None,
        )
        labels = [h["label"] for h in analysis["hypotheses"]]
        self.assertIn("divergence", labels)
        self.assertIn("barrier-sync", labels)

    def test_offline_only_has_hypothesis_and_missing_evidence(self):
        analysis = analyze_bottleneck.build_bottleneck_analysis(
            kernel="k",
            ncu=None,
            isa={"instructions": 100, "branches": 2, "spills": 0,
                 "opcode_histogram": {"OpLoad": 40, "OpStore": 20, "OpFAdd": 10}},
            cost={"theoretical_occupancy": 0.8},
            nsys=None,
            benchmark={"kernels": [{"kernel": "k", "ms_per_dispatch": 1.2}]},
        )
        self.assertGreaterEqual(len(analysis["hypotheses"]), 1)
        self.assertTrue(analysis["hypotheses"][0]["evidence"])
        self.assertIn("ncu report absent (offline-only analysis)", analysis["missing_evidence"])
        self.assertIn("nsys timeline absent", analysis["missing_evidence"])

    def test_analysis_markdown_contains_sections(self):
        analysis = analyze_bottleneck.build_bottleneck_analysis(
            kernel="k",
            ncu={"sol_sm_pct": 91.0, "sol_memory_pct": 20.0, "occupancy_pct": 80.0,
                 "stalls": {"math_pipe_throttle": 33.0}},
            isa={"instructions": 10, "branches": 1, "spills": 0,
                 "opcode_histogram": {"FFMA": 5}},
            cost=None, nsys=None, benchmark=None,
        )
        md = analyze_bottleneck.analysis_markdown(analysis)
        for needle in ("Ranked hypotheses", "Key metrics", "ISA extract", "SOL SM"):
            self.assertIn(needle, md)


class ToolDiscoveryTests(unittest.TestCase):
    def test_no_absolute_or_ad_hoc_paths_in_profiling_scripts(self):
        scripts = sorted((ROOT / "scripts" / "profiling").glob("*.py")) + [
            ROOT / "scripts" / "rdc_report.py",
            ROOT / "scripts" / "rdc_analyze.py",
            ROOT / "scripts" / "calibrate_cost_model.py",
        ]
        drive_path = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]")
        posix_root = re.compile(
            r"(?<![A-Za-z0-9_])/(?:home|Users|usr|opt|Applications|mnt|media|var|tmp|etc)(?:/|\\)"
        )
        offenders = []
        for path in scripts:
            text = path.read_text(encoding="utf-8", errors="replace")
            if ".kimix_cache" in text:
                offenders.append(str(path.relative_to(ROOT)))
                continue
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
                    continue
                value = node.value
                if drive_path.search(value) or posix_root.search(value):
                    offenders.append(str(path.relative_to(ROOT)))
                    break
        self.assertEqual(offenders, [])

    def test_platform_specific_executable_names(self):
        with mock.patch.object(common, "_is_windows", return_value=True):
            self.assertEqual(common._tool_executable_names("renderdoccmd")[0], "renderdoccmd.exe")
        with mock.patch.object(common, "_is_windows", return_value=False):
            self.assertEqual(common._tool_executable_names("renderdoccmd")[0], "renderdoccmd")

    def test_program_roots_are_env_derived_without_hardcoded_fallback(self):
        with mock.patch.object(common, "_is_windows", return_value=True):
            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(common._windows_program_roots(), [])

    def test_env_override_accepts_install_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            filename = common._tool_executable_names("renderdoccmd")[0]
            exe = root / filename
            exe.write_text("stub", encoding="utf-8")
            with mock.patch.dict(os.environ, {"RENDERDOC_DIR": str(root)}):
                with mock.patch.object(common, "_known_tool_candidates", return_value=[]):
                    found = common.find_tool("renderdoccmd", include_cache=False)
            self.assertEqual(found, exe.resolve())

    def test_explicit_install_directory_and_app_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            direct = root / "direct"
            direct.mkdir()
            exe = direct / "renderdoccmd"
            exe.write_text("stub", encoding="utf-8")
            bundle = root / "RenderDoc.app" / "Contents" / "MacOS"
            bundle.mkdir(parents=True)
            bundle_exe = bundle / "renderdoccmd"
            bundle_exe.write_text("stub", encoding="utf-8")
            with mock.patch.object(common, "_is_windows", return_value=False):
                self.assertEqual(common.resolve_tool("renderdoccmd", str(direct)), exe.resolve())
                self.assertEqual(
                    common.resolve_tool("renderdoccmd", str(root / "RenderDoc.app")),
                    bundle_exe.resolve(),
                )

    def test_cache_paths_are_portable(self):
        for path in common.profiling_env_cache_paths():
            self.assertNotIn(".kimix_cache", str(path))
            self.assertEqual(path.name, "profiling_env.json")

    def test_missing_known_candidate_falls_back_to_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            bogus = Path(tmp) / "missing" / "ncu.exe"
            real = Path(tmp) / "ncu.exe"
            real.write_text("stub", encoding="utf-8")
            with mock.patch.object(common, "_resolve_env_override", return_value=None):
                with mock.patch.object(common, "_known_tool_candidates", return_value=[bogus]):
                    with mock.patch.object(common.shutil, "which",
                                          side_effect=lambda name: str(real) if name in ("ncu", "ncu.exe") else None):
                        found = common.find_tool("ncu", include_cache=False)
            self.assertEqual(found, real.resolve())

    def test_existing_known_candidate_precedes_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            known = Path(tmp) / "known" / "ncu.exe"
            known.parent.mkdir()
            known.write_text("stub", encoding="utf-8")
            other = Path(tmp) / "other" / "ncu.exe"
            other.parent.mkdir()
            other.write_text("stub", encoding="utf-8")
            with mock.patch.object(common, "_resolve_env_override", return_value=None):
                with mock.patch.object(common, "_known_tool_candidates", return_value=[known]):
                    with mock.patch.object(common.shutil, "which", return_value=str(other)):
                        found = common.find_tool("ncu", include_cache=False)
            self.assertEqual(found, known.resolve())


class CaptureNgfxCliTests(unittest.TestCase):
    def test_output_dir_is_forwarded(self):
        with tempfile.TemporaryDirectory() as tmp:
            custom = Path(tmp) / "custom-out"
            captured = {}

            def fake_capture(**kwargs):
                captured.update(kwargs)
                return common.EXIT_OK, {
                    "capture_path": str(custom / "trace.ngfx-gputrace"),
                    "capture_bytes": 0,
                    "export_status": "manual",
                    "export_note": "manual",
                }

            with mock.patch.object(capture_ngfx.common, "require_tool", return_value=Path("ngfx")):
                with mock.patch.object(capture_ngfx.common, "default_benchmark_exe", return_value=Path("bench")):
                    with mock.patch.object(capture_ngfx.common, "prepare_run_dir", return_value=Path(tmp) / "run"):
                        with mock.patch.object(capture_ngfx.common, "write_run_metadata"):
                            with mock.patch.object(capture_ngfx, "capture", side_effect=fake_capture):
                                rc = capture_ngfx.main([
                                    "--backend", "vk", "--kernel", "elementwise",
                                    "--output-dir", str(custom),
                                ])
            self.assertEqual(rc, common.EXIT_OK)
            self.assertEqual(captured.get("output_dir"), custom)


if __name__ == "__main__":
    unittest.main()
